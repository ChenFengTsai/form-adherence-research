#!/usr/bin/env python
"""Before vs after RL on the same prompts and seeds (CSV files from
score_corpus.py). Pairs songs by (prompt_index, seed) and reports the mean
change with a 95% bootstrap interval, how often the trained model wins (sign
test), and a Wilcoxon signed-rank test, which also uses how much each song
changed. Overall and per form.

    python scripts/compare_eval.py --base results/eval_base.csv --new results/eval_rl_step20.csv
"""

import argparse
import csv
from collections import defaultdict
from math import comb

import numpy as np


def load(paths):
    """one or more CSVs (e.g. shards generated on different GPUs)"""
    out = {}
    for path in paths:
        for r in csv.DictReader(open(path)):
            out[(r["prompt_index"], r["seed"])] = r
    return out


def sign_p(wins, n):
    """two-sided sign test"""
    if n == 0:
        return float("nan")
    k = max(wins, n - wins)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def bootstrap_ci(d, n=10000, seed=0):
    """95% bootstrap interval of the mean paired change"""
    if len(d) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(d):
    """two-sided Wilcoxon signed-rank p (uses the size of each change, not
    only its sign); None without scipy"""
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return None
    d = d[d != 0]
    if len(d) < 5:
        return float("nan")
    return float(wilcoxon(d).pvalue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, nargs="+", help="one or more CSVs")
    ap.add_argument("--new", required=True, nargs="+", help="one or more CSVs")
    ap.add_argument("--metrics", default="reward,overall,reward_D,reward_S,reward_V")
    args = ap.parse_args()
    a, b = load(args.base), load(args.new)
    keys = sorted(set(a) & set(b))
    print(f"{len(keys)} paired songs ({len(a)} base, {len(b)} new)")
    attn_a = {a[k].get("attn", "") for k in keys} - {""}
    attn_b = {b[k].get("attn", "") for k in keys} - {""}
    if attn_a and attn_b and attn_a != attn_b:
        print(f"WARNING: base songs were made with {sorted(attn_a)} and new songs with "
              f"{sorted(attn_b)}. sdpa and flash-attn differ slightly; regenerate one side "
              "on the same setup before trusting this comparison.")
    groups = defaultdict(list)
    for k in keys:
        groups["all"].append(k)
        groups[a[k]["form"]].append(k)
    for m in args.metrics.split(","):
        if m not in a[keys[0]] or a[keys[0]][m] == "":
            continue
        print(f"\n{m}:")
        for g, ks in groups.items():
            d = np.array([float(b[k][m]) - float(a[k][m]) for k in ks])
            wins, n = int((d > 0).sum()), int((d != 0).sum())
            lo, hi = bootstrap_ci(d)
            wp = wilcoxon_p(d)
            print(f"   {g:8} n={len(ks):3}  base {np.mean([float(a[k][m]) for k in ks]):.3f} -> "
                  f"new {np.mean([float(b[k][m]) for k in ks]):.3f}  change {d.mean():+.3f} "
                  f"[95% CI {lo:+.3f}, {hi:+.3f}]  new better in {wins}/{n}  "
                  f"(sign p={sign_p(wins, n):.3g}"
                  + (f", Wilcoxon p={wp:.3g})" if wp is not None else ")"))


if __name__ == "__main__":
    main()
