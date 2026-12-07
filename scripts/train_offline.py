#!/usr/bin/env python
"""Offline training of YuE stage 1 on a scored pool of its own songs.

  rft  rejection-sampling fine-tuning: for each prompt keep its best song
       (clearly above that prompt's mean reward, not a copy) and raise its
       likelihood. Simple and stable.
  dpo  direct preference optimization: for each prompt, prefer its best song
       over its worst (length-normalized log-ratios against the frozen base,
       i.e. the adapters switched off).

Section 0 is context only by default (--skip_sections 0): it has nothing
earlier to repeat or contrast with, so imitating it mostly memorizes one
opening; what makes a song a winner is how the later sections relate to it.

Why offline: online GRPO waits ~20 min for every song on one card. Here the
pool is generated once, in parallel on every free GPU (generate_eval.py with
--prompt_ids shards), and each selected song is trained on for several epochs.
Repeat (new pool from the trained adapter -> select -> train) for expert iteration.

    # 1. pool: 27 training prompts x 8 seeds, split over 3 GPUs (tokens are saved)
    CUDA_VISIBLE_DEVICES=1 python scripts/generate_eval.py --prompts configs/prompts_train_short.json --out_dir outputs/pool_a --n_seeds 8 --prompt_ids 0-8
    CUDA_VISIBLE_DEVICES=2 python scripts/generate_eval.py --prompts configs/prompts_train_short.json --out_dir outputs/pool_b --n_seeds 8 --prompt_ids 9-17
    CUDA_VISIBLE_DEVICES=6 python scripts/generate_eval.py --prompts configs/prompts_train_short.json --out_dir outputs/pool_c --n_seeds 8 --prompt_ids 18-26
    # 2. score each shard
    for s in a b c; do python scripts/score_corpus.py --corpus outputs/pool_$s/corpus.json --config configs/eval_sfb.json \
        --reward_config configs/rl_grpo.json --out_csv results/pool_$s.csv; done
    # 3. train (minutes)
    CUDA_VISIBLE_DEVICES=1 python scripts/train_offline.py --mode rft --pool outputs/pool_{a,b,c}/corpus.json \
        --scores results/pool_{a,b,c}.csv --out_dir runs/rft1

Then evaluate runs/rft1/adapter_final on the held-out prompts exactly as before.
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def load_pool(corpora, score_csvs):
    """-> {prompt_index: [song dicts with reward, axes, tokens path]}"""
    scores = {}
    for path in score_csvs:
        for r in csv.DictReader(open(path)):
            scores[os.path.abspath(r["file"])] = r
    by_prompt, missing = defaultdict(list), 0
    for path in corpora:
        for c in json.load(open(path)):
            r = scores.get(os.path.abspath(c["audio"]))
            if r is None or not c.get("tokens") or not os.path.exists(c["tokens"]):
                missing += 1
                continue
            by_prompt[int(c["prompt_index"])].append({
                **c, "reward": float(r["reward"]), "variation": float(r["reward_V"])})
    return by_prompt, missing


def select(by_prompt, mode, top_k=1, min_margin=0.05, min_gap=0.1, min_variation=0.9):
    """rft: list of chosen songs. dpo: list of (chosen, rejected) pairs."""
    out = []
    for pi, songs in sorted(by_prompt.items()):
        if len(songs) < 2:
            continue
        rewards = np.array([s["reward"] for s in songs])
        order = np.argsort(-rewards)
        ok = [songs[i] for i in order if songs[i]["variation"] >= min_variation]
        if mode == "rft":
            out += [s for s in ok[:top_k] if s["reward"] >= rewards.mean() + min_margin]
        else:
            worst = [songs[i] for i in order[::-1]]
            for k in range(top_k):
                if k < len(ok) and k < len(worst) and ok[k]["reward"] - worst[k]["reward"] >= min_gap \
                        and ok[k] is not worst[k]:
                    out.append((ok[k], worst[k]))
    return out


def train_mask(spans, action_mask, skip_sections=(0,)):
    """Which sampled tokens are training targets. Sections in skip_sections
    (default: section 0, which has nothing earlier to repeat or contrast with)
    stay in the context but are not imitated. Returns (mask, kept spans)."""
    mask = np.array(action_mask, dtype=bool, copy=True)
    for k, (c0, g0, g1) in enumerate(spans):
        if k in skip_sections:
            mask[g0:g1] = False
    kept = [s for s in spans if mask[s[1]:s[2]].any()]     # no forward pass for empty sections
    return mask, kept


def to_song(entry, skip_sections=(0,)):
    from formadherence.integration.generators import GeneratedSong
    z = np.load(entry["tokens"])
    spans = [tuple(int(v) for v in s) for s in z["spans"]]
    mask, kept = train_mask(spans, z["action_mask"], skip_sections)
    return GeneratedSong(np.zeros(1, np.float32), 16000, entry["target_form"],
                         token_ids=z["token_ids"],
                         meta={"yue_spans": kept, "yue_action_mask": mask})


def dpo_coefficient(pol_w, ref_w, pol_l, ref_l, beta):
    """DPO on length-normalized log-ratios: loss = -log sigmoid(z),
    z = beta * ((pol_w - ref_w) - (pol_l - ref_l)). Returns (loss, z, c) where
    c = d loss / d pol_w = -beta * sigmoid(-z) (and d loss / d pol_l = -c)."""
    z = beta * ((pol_w - ref_w) - (pol_l - ref_l))
    sig_neg = 1.0 / (1.0 + np.exp(z))
    return float(np.logaddexp(0.0, -z)), float(z), float(-beta * sig_neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rft", "dpo"], default="rft")
    ap.add_argument("--pool", nargs="+", required=True, help="corpus.json files (generate_eval.py)")
    ap.add_argument("--scores", nargs="+", required=True, help="their score_corpus.py CSVs")
    ap.add_argument("--yue_repo", default="external/YuE")
    ap.add_argument("--stage1", default="m-a-p/YuE-s1-7B-anneal-en-cot")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--top_k", type=int, default=1, help="songs (rft) or pairs (dpo) per prompt")
    ap.add_argument("--min_margin", type=float, default=0.05,
                    help="rft: chosen must beat its prompt's mean reward by this much")
    ap.add_argument("--min_gap", type=float, default=0.1, help="dpo: reward gap within a pair")
    ap.add_argument("--min_variation", type=float, default=0.9, help="skip copies as winners")
    ap.add_argument("--beta", type=float, default=2.0, help="dpo strength (length-normalized)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4, help="songs (rft) or pairs (dpo) per update")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--resume_adapter", default=None, help="start from an adapter (next round)")
    ap.add_argument("--out_dir", default="runs/rft1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_sections", default="0",
                    help="sections not used as training targets (still context); "
                         "default 0 = the opening; '' = train on every section")
    args = ap.parse_args()

    by_prompt, missing = load_pool(args.pool, args.scores)
    items = select(by_prompt, args.mode, args.top_k, args.min_margin, args.min_gap,
                   args.min_variation)
    n_songs = sum(len(v) for v in by_prompt.values())
    print(f"[pool] {n_songs} scored songs with tokens over {len(by_prompt)} prompts"
          + (f" ({missing} skipped: no score or no tokens.npz)" if missing else ""))
    if args.mode == "rft":
        print(f"[select] {len(items)} winners, mean reward {np.mean([s['reward'] for s in items]):.3f} "
              f"(pool mean {np.mean([s['reward'] for v in by_prompt.values() for s in v]):.3f})")
    else:
        print(f"[select] {len(items)} pairs, mean gap "
              f"{np.mean([w['reward'] - l['reward'] for w, l in items]):.3f}")
    if not items:
        sys.exit("nothing selected -- lower --min_margin / --min_gap or generate more seeds")

    import torch
    from formadherence.integration import YuEGenerator
    gen = YuEGenerator(args.yue_repo, args.stage1, args.stage1, device=args.device,
                       lora={"r": args.lora_r, "alpha": args.lora_alpha}, load_decoders=False,
                       work_dir=os.path.join(args.out_dir, "unused"))
    if args.resume_adapter:
        gen.load_adapter(args.resume_adapter)
    params = gen.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "selection.json"), "w") as f:
        json.dump([s["audio"] for s in items] if args.mode == "rft"
                  else [[w["audio"], l["audio"]] for w, l in items], f, indent=1)

    rng = np.random.default_rng(args.seed)
    log = open(os.path.join(args.out_dir, "train_log.jsonl"), "a")
    songs = {}

    skip = tuple(int(x) for x in args.skip_sections.split(",") if x.strip())
    print(f"[targets] sections {list(skip) if skip else 'none'} are context only, not imitated")

    def song(e):
        if e["audio"] not in songs:
            songs[e["audio"]] = to_song(e, skip)
        return songs[e["audio"]]

    ref = {}
    if args.mode == "dpo":                          # reference log-probs, once
        for w, l in items:
            for e in (w, l):
                if e["audio"] not in ref:
                    ref[e["audio"]] = float(gen.score_tokens(song(e), model="reference",
                                                             with_grad=False).mean())
    for ep in range(args.epochs):
        t0 = time.time()
        order = rng.permutation(len(items))
        stats = defaultdict(list)
        for b0 in range(0, len(order), args.batch):
            batch = [items[i] for i in order[b0:b0 + args.batch]]
            opt.zero_grad()
            for it in batch:
                if args.mode == "rft":
                    lp = gen.logprob_backward(song(it), weight=-1.0, scale=1.0 / len(batch))
                    stats["chosen_logp"].append(lp)
                else:
                    w, l = it
                    pw = float(gen.score_tokens(song(w), with_grad=False).mean())
                    pl = float(gen.score_tokens(song(l), with_grad=False).mean())
                    loss, z, c = dpo_coefficient(pw, ref[w["audio"]], pl, ref[l["audio"]], args.beta)
                    gen.logprob_backward(song(w), weight=c, scale=1.0 / len(batch))
                    gen.logprob_backward(song(l), weight=-c, scale=1.0 / len(batch))
                    stats["loss"].append(loss)
                    stats["acc"].append(float(z > 0))
                    stats["margin"].append(z / args.beta)
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            stats["grad"].append(gn)
        rec = {"epoch": ep, **{k: float(np.mean(v)) for k, v in stats.items()},
               "seconds": round(time.time() - t0)}
        print("[epoch]", json.dumps(rec))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        gen.save_adapter(os.path.join(args.out_dir, f"adapter_epoch{ep + 1}"))
    gen.save_adapter(os.path.join(args.out_dir, "adapter_final"))
    print(f"[done] {os.path.join(args.out_dir, 'adapter_final')}")


if __name__ == "__main__":
    main()
