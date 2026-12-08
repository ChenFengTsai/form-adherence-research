#!/usr/bin/env python
"""Generate an evaluation corpus with the in-process YuE: base model, or base +
a trained LoRA adapter. Same generator, same stage-2 settings as RL training,
so before/after numbers are comparable. Writes a corpus.json that
score_corpus.py reads (with section starts, so no segmentation).

    # base YuE on the held-out prompts, 4 seeds each
    CUDA_VISIBLE_DEVICES=1 python scripts/generate_eval.py --prompts configs/prompts_heldout.json \
        --out_dir outputs/eval_base --n_seeds 4
    # after RL
    CUDA_VISIBLE_DEVICES=1 python scripts/generate_eval.py --prompts configs/prompts_heldout.json \
        --out_dir outputs/eval_rl_step20 --n_seeds 4 --adapter runs/rl/adapter_step20
    # score both the same way
    python scripts/score_corpus.py --corpus outputs/eval_base/corpus.json --config configs/eval_sfb.json \
        --reward_config configs/rl_grpo.json --out_csv results/eval_base.csv

Seeds are the same for every model, so each prompt/seed pair is compared
like for like. Re-running resumes. --prompt_ids 1,5,9 (or 0-8) limits a run to
some prompts but keeps the full file's numbering, e.g. to add seeds 4-11 to the
ABAB prompts of an existing run: --n_seeds 12 --prompt_ids 1,5,9.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def parse_ids(text):
    """'1,5,9' or '0-8' or '0-8,20' -> set of ints"""
    out = set()
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part.strip():
            out.add(int(part))
    return out


def save_tokens(song, run_dir):
    """stage-1 tokens + per-section spans, for offline training (train_offline.py)"""
    import numpy as np
    m = song.meta
    np.savez_compressed(os.path.join(run_dir, "tokens.npz"),
                        token_ids=np.asarray(song.token_ids, dtype=np.int64),
                        spans=np.asarray(m["yue_spans"], dtype=np.int64),
                        action_mask=np.asarray(m["yue_action_mask"], dtype=bool))
    return os.path.join(run_dir, "tokens.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_seeds", type=int, default=4)
    ap.add_argument("--seed_from", type=int, default=0,
                    help="first seed (e.g. 4 with --n_seeds 12 = seeds 4-11 only)")
    ap.add_argument("--prompt_ids", default=None,
                    help="only these prompt indices, e.g. 1,5,9 (numbering of the full prompts "
                         "file, so new songs pair with earlier runs)")
    ap.add_argument("--adapter", default=None, help="runs/rl/adapter_stepN (None = base YuE)")
    ap.add_argument("--yue_repo", default="external/YuE")
    ap.add_argument("--stage1", default="m-a-p/YuE-s1-7B-anneal-en-cot")
    ap.add_argument("--stage2", default="m-a-p/YuE-s2-1B-general")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max_new_tokens", type=int, default=3000)
    ap.add_argument("--allow_mixed_attn", action="store_true",
                    help="allow adding songs made with a different attention implementation "
                         "(sdpa vs flash-attn) to this corpus -- fine for a training pool, "
                         "never for an evaluation")
    ap.add_argument("--stage2_batch_size", type=int, default=16,
                    help="16 on a 48 GB card; 4 on a 24 GB card")
    args = ap.parse_args()

    from formadherence.integration import YuEGenerator
    lora = None
    if args.adapter:
        with open(os.path.join(args.adapter, "adapter_config.json")) as f:
            ac = json.load(f)
        lora = {"r": ac["r"], "alpha": ac["lora_alpha"],
                "target_modules": sorted(ac["target_modules"])}
    model_name = "YuE" if not args.adapter else f"YuE+{os.path.basename(args.adapter.rstrip('/'))}"
    gen = YuEGenerator(args.yue_repo, args.stage1, args.stage2, device=args.device,
                       max_new_tokens=args.max_new_tokens,
                       stage2_batch_size=args.stage2_batch_size, lora=lora,
                       work_dir=args.out_dir, keep_files=True, compute_old_logprobs=False)
    if args.adapter:
        gen.load_adapter(args.adapter)
    prompts = json.load(open(args.prompts))
    os.makedirs(args.out_dir, exist_ok=True)
    cpath = os.path.join(args.out_dir, "corpus.json")
    corpus = json.load(open(cpath)) if os.path.exists(cpath) else []
    done = {(c["prompt_index"], c["seed"]) for c in corpus}
    # sdpa and flash-attn give slightly different numbers: one corpus, one implementation
    attn = gen.attn_implementation
    if attn == "flash_attention_2":
        import importlib.util
        if importlib.util.find_spec("flash_attn") is None:
            attn = "sdpa"                                   # the generator will fall back
    seen = {c.get("attn_implementation") for c in corpus} - {None}
    if seen and seen != {attn} and not args.allow_mixed_attn:
        sys.exit(f"{cpath} holds songs made with {sorted(seen)} but this node would use {attn}. "
                 "Mixing them would bias any comparison. Use a node with the same setup, a new "
                 "--out_dir, or --allow_mixed_attn (training pools only).")
    print(f"[attn] {attn}")
    only = parse_ids(args.prompt_ids) if args.prompt_ids else None
    for pi, p in enumerate(prompts):
        if only is not None and pi not in only:
            continue
        for seed in range(args.seed_from, args.n_seeds):
            if (pi, seed) in done:
                continue
            t = time.time()
            try:
                song = gen.generate(p["target_form"], p["lyrics"], p.get("genre", ""), seed=seed)
            except Exception as e:                            # keep going; report at the end
                print(f"[fail] prompt {pi} seed {seed}: {type(e).__name__}: {e}")
                continue
            m = song.meta
            corpus.append({"audio": m["audio_path"], "target_form": p["target_form"],
                           "genre": p.get("genre", ""), "seed": seed, "prompt_index": pi,
                           "song": p.get("song", ""), "model": model_name,
                           "section_starts_s": m["section_starts_s"],
                           "segment_frames": m["segment_frames"],
                           "truncated_sections": m["truncated_sections"],
                           "tokens": save_tokens(song, m["run_dir"]),
                           "forced_eoa": m["forced_eoa"],
                           "attn_implementation": gen.attn_implementation})
            with open(cpath, "w") as f:
                json.dump(corpus, f, indent=1)
            print(f"[ok] prompt {pi} {p['target_form']:7} seed {seed}  "
                  f"{m['generated_duration_s']:.0f} s audio in {time.time() - t:.0f} s  {m['timing_s']}")
    print(f"[done] {len(corpus)} songs in {cpath}")


if __name__ == "__main__":
    main()
