#!/usr/bin/env python
"""Print the commands to generate and score a pool (or an eval set) split over
several GPUs. Writes nothing; copy the output into a shell (or tmux panes).

    python scripts/make_shards.py --prompts configs/prompts_train_v2.json \
        --out outputs/pool_r1 --gpus 1,2,6:small --n_seeds 6

  --gpus 1,2,6:small   ':small' = 24 GB card -> --stage2_batch_size 4 and
                       half the share of prompts (it runs stage 2 ~4x slower)
  --adapter DIR        generate with a trained adapter (next round, or eval)

Each shard gets a contiguous --prompt_ids range of the SAME prompts file, so
prompt_index means the same thing in every shard (train_offline.py,
best_of_n.py and compare_eval.py group by it).
"""

import argparse
import json


def split_ranges(n, weights):
    """n prompts -> contiguous (lo, hi) per weight, sizes proportional to weights."""
    tot = float(sum(weights))
    cuts, acc = [0], 0.0
    for w in weights:
        acc += w
        cuts.append(int(round(n * acc / tot)))
    cuts[-1] = n
    return [(cuts[i], cuts[i + 1] - 1) for i in range(len(weights)) if cuts[i + 1] > cuts[i]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True, help="prefix: shards go to <out>_<gpu>")
    ap.add_argument("--gpus", required=True, help="e.g. 1,2,6:small")
    ap.add_argument("--n_seeds", type=int, default=6)
    ap.add_argument("--seed_from", type=int, default=0)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max_new_tokens", type=int, default=3000)
    ap.add_argument("--config", default="configs/eval_sfb.json")
    ap.add_argument("--reward_config", default="configs/rl_grpo.json")
    ap.add_argument("--cache_dir", default="$DATA/cache/embeddings")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    n = len(json.load(open(args.prompts)))
    gpus = []
    for g in args.gpus.split(","):
        gid, _, tag = g.partition(":")
        gpus.append((gid.strip(), tag.strip() == "small"))
    ranges = split_ranges(n, [0.5 if small else 1.0 for _, small in gpus])
    name = args.out.rstrip("/").split("/")[-1]

    print(f"# {n} prompts x seeds {args.seed_from}..{args.n_seeds - 1} over {len(ranges)} GPUs")
    print("# 1. generate (one per GPU, e.g. in separate tmux panes; re-running resumes)")
    shards = []
    for (gid, small), (lo, hi) in zip(gpus, ranges):
        out = f"{args.out}_{gid}"
        shards.append(out)
        cmd = (f"CUDA_VISIBLE_DEVICES={gid} python scripts/generate_eval.py --prompts {args.prompts} "
               f"--out_dir {out} --n_seeds {args.n_seeds} --prompt_ids {lo}-{hi} "
               f"--max_new_tokens {args.max_new_tokens}")
        if args.seed_from:
            cmd += f" --seed_from {args.seed_from}"
        if small:
            cmd += " --stage2_batch_size 4"
        if args.adapter:
            cmd += f" --adapter {args.adapter}"
        print(f"{cmd}   # prompts {lo}-{hi} ({hi - lo + 1})")
    print("\n# 2. score each shard (CPU or any GPU; can start on a shard while others still generate)")
    csvs = []
    for out in shards:
        csv = f"{args.results}/{name}_{out.rstrip('/').split('_')[-1]}.csv"
        csvs.append(csv)
        print(f"python scripts/score_corpus.py --corpus {out}/corpus.json --config {args.config} "
              f"--reward_config {args.reward_config} --cache_dir {args.cache_dir} --out_csv {csv}")
    corpora = " ".join(f"{o}/corpus.json" for o in shards)
    print("\n# 3. best-of-N analysis (free: uses the scores above)")
    print(f"python scripts/best_of_n.py --scores {' '.join(csvs)} --corpus {corpora} "
          f"--save_json {args.results}/{name}_bon.json")
    print("\n# 4. offline training on the pool")
    print(f"python scripts/train_offline.py --mode rft --pool {corpora} --scores {' '.join(csvs)} "
          f"--out_dir runs/rft_{name}")


if __name__ == "__main__":
    main()
