#!/usr/bin/env python
"""Check the in-process YuE (RL path) on your GPU before training. ~10 min.

  1. generate one short song in-process; every section present, audio length
     matches what YuE generated, section starts recorded
  2. log-probs: recomputing them gives the same numbers; with fresh LoRA
     adapters the policy equals the reference (adapters off)
  3. one GRPO update (advantage +1): gradients reach the LoRA weights and the
     sampled tokens become MORE likely afterwards; the reference does not move
  4. (with --config) the reward runs on it with boundaries_source = generator
  5. timing and peak GPU memory, for planning the RL run

    CUDA_VISIBLE_DEVICES=1 python scripts/yue_rl_smoke.py --yue_repo external/YuE \
        --prompts configs/prompts.json --prompt_index 0 --max_new_tokens 500 \
        --config configs/rl_grpo.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from formadherence.audio_io import add_extractor_args, build_extractor, spec_from_args  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yue_repo", default="external/YuE")
    ap.add_argument("--stage1", default="m-a-p/YuE-s1-7B-anneal-en-cot")
    ap.add_argument("--stage2", default="m-a-p/YuE-s2-1B-general")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--prompts", default="configs/prompts.json")
    ap.add_argument("--prompt_index", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=500,
                    help="per section; 500 tokens = 5 s, enough for the check")
    ap.add_argument("--decode", default="final", choices=["final", "recon16k"])
    ap.add_argument("--stage2_batch_size", type=int, default=16)
    ap.add_argument("--check_stage2", action="store_true",
                    help="also run infer.py's original stage-2 loop on the first 12 s and "
                         "compare with the fast one (codes + time)")
    ap.add_argument("--config", default=None, help="rl_reward RunConfig, to also test the reward")
    ap.add_argument("--out_dir", default="runs/smoke")
    ap.add_argument("--reward_noise", action="store_true",
                    help="decode the SAME stage-1 tokens with 3 stage-2 settings and compare "
                         "rewards: how much of the reward stage 1 cannot control (needs --config)")
    ap.add_argument("--only_reward_noise", action="store_true",
                    help="skip the update checks (faster); implies --reward_noise")
    ap.add_argument("--update_steps", type=int, default=5)
    ap.add_argument("--update_lr", type=float, default=1e-4)
    add_extractor_args(ap)
    args = ap.parse_args()

    import torch
    from formadherence.integration import YuEGenerator
    ok = []

    def check(name, cond, detail=""):
        ok.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")

    p = json.load(open(args.prompts))[args.prompt_index]
    gen = YuEGenerator(args.yue_repo, args.stage1, args.stage2, device=args.device,
                       max_new_tokens=args.max_new_tokens, decode=args.decode,
                       stage2_batch_size=args.stage2_batch_size,
                       lora={"r": 8, "alpha": 16}, work_dir=args.out_dir, keep_files=True)
    t = time.time()
    gen._lazy_load()
    print(f"[load] {time.time() - t:.0f} s, GPU {torch.cuda.memory_allocated() / 2**30:.1f} GB")

    # 1. generation
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    song = gen.generate(p["target_form"], p["lyrics"], p.get("genre", ""), seed=0)
    t_gen = time.time() - t
    m = song.meta
    dur = len(song.audio) / song.sample_rate
    print(f"[generate] form {p['target_form']} in {t_gen:.0f} s {m['timing_s']} -> {m['audio_path']}")
    print(f"           section frames {m['segment_frames']} starts {[round(x, 1) for x in m['section_starts_s']]}")
    check("one generated section per letter", len(m["segment_frames"]) == len(p["target_form"]),
          f"({len(m['segment_frames'])} vs {len(p['target_form'])})")
    check("audio length matches generated length", abs(dur - m["generated_duration_s"]) < 1.0,
          f"(audio {dur:.1f} s, generated {m['generated_duration_s']:.1f} s)")
    n_act = int(m["yue_action_mask"].sum())
    check("log-probs for every sampled token", song.token_logprobs.numel() == n_act,
          f"({n_act} tokens, mean log-prob {song.token_logprobs.mean().item():.3f})")
    print(f"           sections that hit max_new_tokens (forced end): {m['forced_eoa']}")

    if args.check_stage2:
        # Where do fast and infer.py's stage 2 differ? 12 s = 2 chunks per track.
        # A = infer.py exactly (per track, batch 2, no cache); compare with
        # B = cache only, C = both tracks in one batch only, D = fast (both).
        vocals, insts = gen._split_tracks(song.token_ids, gen.mmtokenizer.soa, gen.mmtokenizer.eoa)
        rows = [gen._stage2_offsets(np.concatenate(t, axis=1)[:, :600]).reshape(2, 300)
                for t in (vocals, insts)]

        def run(combined, cache):
            t = time.time()
            if combined:
                r = gen._stage2_rows(np.concatenate(rows), use_cache=cache)
                out = [r[:2], r[2:]]
            else:
                out = [gen._stage2_rows(x, use_cache=cache) for x in rows]
            return out, time.time() - t

        with gen._in_yue_dir():
            res = {k: run(*v) for k, v in {"A infer.py": (False, False), "B cache only": (False, True),
                                           "C one batch only": (True, False),
                                           "D fast (cache + one batch)": (True, True)}.items()}
        gen_pos = (np.arange(res["A infer.py"][0][0].shape[1]) % 8) != 0   # skip forced codebook-0
        a = res["A infer.py"][0]
        print("  stage 2, 12 s: agreement with infer.py on generated tokens (vocals / instruments), time")
        agree = {}
        for k, (out, t) in res.items():
            agree[k] = [float(np.mean(o[:, gen_pos] == ref[:, gen_pos])) for o, ref in zip(out, a)]
            print(f"    {k:28} {agree[k][0]:6.1%} / {agree[k][1]:6.1%}   {t:5.0f} s")
        own_noise = min(agree["C one batch only"])
        check("fast stage 2 differs from infer.py no more than infer.py differs from itself "
              "when only the batch changes", min(agree["D fast (cache + one batch)"]) >= own_noise - 0.05,
              f"(D {min(agree['D fast (cache + one batch)']):.1%} vs C {own_noise:.1%})")

    if args.only_reward_noise:
        args.reward_noise = True
    if args.reward_noise:
        if not args.config:
            sys.exit("--reward_noise needs --config (the rl_reward config)")
        from formadherence import RunConfig
        from formadherence.integration import FormAdherenceReward
        from formadherence.integration.generators import GeneratedSong
        rf_noise = FormAdherenceReward(build_extractor(spec_from_args(args)),
                                       RunConfig.from_json(args.config).reward)
        vocals, insts = gen._split_tracks(song.token_ids, gen.mmtokenizer.soa, gen.mmtokenizer.eoa)
        v, i = np.concatenate(vocals, axis=1), np.concatenate(insts, axis=1)
        rows = [(f"{'fast' if gen.stage2_fast else 'infer.py loop'}, batch {gen.stage2_batch_size} "
                 "(as generated)", rf_noise(song).scalar)]
        keep = (gen.stage2_fast, gen.stage2_batch_size)
        for label, fast, bs in (("fast, batch 4", True, 4), ("infer.py loop, batch 4", False, 4)):
            gen.stage2_fast, gen.stage2_batch_size = fast, bs
            d = os.path.abspath(os.path.join(args.out_dir, f"noise_{'fast' if fast else 'slow'}_{bs}"))
            os.makedirs(d, exist_ok=True)
            t = time.time()
            with gen._in_yue_dir():
                audio, sr, _ = gen._stage2_and_decode(v, i, os.path.abspath(d))
            alt = GeneratedSong(audio, sr, song.target_form, meta=dict(song.meta))
            rows.append((label, rf_noise(alt).scalar))
            print(f"           decoded '{label}' in {time.time() - t:.0f} s")
        gen.stage2_fast, gen.stage2_batch_size = keep
        vals = np.array([r for _, r in rows])
        print("  reward of the SAME stage-1 tokens under different stage-2 settings:")
        for label, r in rows:
            print(f"    {label:30} {r:.3f}")
        print(f"  spread from stage 2 alone: std {vals.std():.3f}, range {vals.max() - vals.min():.3f} "
              f"(compare: reward spread between seeds in the pilot ~0.126)")
        if args.only_reward_noise:
            return

    # 2. consistency
    lp2 = gen.score_tokens(song, model=None, with_grad=False)
    d = (lp2 - song.token_logprobs).abs().max().item()
    check("recomputed log-probs match", d < 0.05, f"(max diff {d:.4f})")
    ref = gen.score_tokens(song, model="reference", with_grad=False)
    d = (ref - song.token_logprobs).abs().max().item()
    check("fresh adapters: policy == reference", d < 0.05, f"(max diff {d:.4f})")

    # 3. a few updates on this song with advantage +1
    params = gen.trainable_parameters()
    dtypes = sorted({str(q.dtype).replace("torch.", "") for q in params})
    check("LoRA weights kept in float32 (small updates are not rounded away)",
          dtypes == ["float32"], f"({dtypes})")
    opt = torch.optim.AdamW(params, lr=args.update_lr, weight_decay=0.0)
    gains, t_bwd = [], 0.0
    for k in range(args.update_steps):
        opt.zero_grad()
        t = time.time()
        loss = gen.grpo_backward(song, advantage=1.0, clip_ratio=0.2, kl_coeff=0.05,
                                 ref_model="reference")
        t_bwd = time.time() - t
        if k == 0:
            gn = torch.sqrt(sum((q.grad.float() ** 2).sum() for q in params
                                if q.grad is not None)).item()
            check("gradients reach the LoRA weights", gn > 0,
                  f"(grad norm {gn:.3e}, loss {loss:.4f}, {t_bwd:.0f} s)")
        opt.step()
        new = gen.score_tokens(song, model=None, with_grad=False)
        gains.append((new - song.token_logprobs).mean().item())
    print(f"           mean log-prob change after each update (lr {args.update_lr:g}): "
          + " ".join(f"{g:+.4f}" for g in gains))
    check("advantage +1 makes the sampled tokens more likely", gains[-1] > 0 and gains[-1] > gains[0],
          "(rising over the updates)")
    ref2 = gen.score_tokens(song, model="reference", with_grad=False)
    check("reference unchanged by the updates", (ref2 - ref).abs().max().item() < 0.05)
    peak = torch.cuda.max_memory_allocated() / 2**30

    # 4. reward
    if args.config:
        from formadherence import RunConfig
        from formadherence.integration import FormAdherenceReward
        cfg = RunConfig.from_json(args.config)
        rf = FormAdherenceReward(build_extractor(spec_from_args(args)), cfg.reward)
        out = rf(song)
        check("reward uses the generator's section starts",
              out.meta.get("boundaries_source") == "generator", f"({out.meta.get('boundaries_source')})")
        print(f"           reward {out.scalar:.3f} axes {np.round(out.axes, 3)} penalties "
              f"{ {k: round(v, 3) for k, v in out.penalties.items()} }")
    print(f"\n[cost] generate {t_gen:.0f} s for {m['generated_duration_s']:.0f} s of audio "
          f"(stage 1 {m['timing_s']['stage1']} s, stage 2 {m['timing_s']['stage2']} s, decode "
          f"{m['timing_s']['decode']} s); update {t_bwd:.0f} s; peak GPU {peak:.1f} GB")
    print("ALL PASS" if all(ok) else f"{ok.count(False)} FAILED -- send me this output")


if __name__ == "__main__":
    main()
