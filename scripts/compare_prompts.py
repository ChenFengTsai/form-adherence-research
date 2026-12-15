#!/usr/bin/env python
"""Compare two models on the same held-out prompts, with the PROMPT (and the
song) as the unit -- not single songs.

Why not compare_eval.py's seed pairing: once the weights change, the same seed
gives an unrelated song (pilot 2: the per-pair SD equalled sqrt(2) x the seed
spread, i.e. zero correlation), and the 4 songs of one prompt are not
independent. So each model's songs are averaged per prompt first, and the
test is on the per-prompt differences.

Two levels are reported:
  prompts  each held-out prompt (song x form) is one unit        -> main test
  songs    each held-out lyric set is one unit (its forms        -> conservative:
           averaged), since the forms of a song share lyrics        generalization
                                                                     to new lyrics
For each: mean A, mean B, difference, 95% CI (bootstrap over units), Wilcoxon
signed-rank p, paired t-test p, share of units that improved, effect size dz.

Primary endpoint (fix it before looking): reward, all forms, prompt level.

    python scripts/compare_prompts.py \
        --a results/eval_base_v2_*.csv --a_name base \
        --b results/eval_rft1_v2_*.csv --b_name rft1 --save_json results/cmp_base_rft1.json
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

METRICS = ["reward", "overall", "own_beats_all_wrong", "reward_D", "reward_S", "reward_V"]


def to_float(x):
    if x in (None, ""):
        return None
    s = str(x).strip().lower()
    if s in ("true", "false"):
        return 1.0 if s == "true" else 0.0
    try:
        return float(x)
    except ValueError:
        return None


def load(paths):
    rows = []
    for p in paths:
        for r in csv.DictReader(open(p)):
            if to_float(r.get("reward")) is not None:
                rows.append(r)
    return rows


def per_unit(rows, metrics, key):
    """{unit: {metric: mean over its songs}, '_n': songs, '_form': form}"""
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    out = {}
    for u, rs in g.items():
        d = {"_n": len(rs), "_form": rs[0].get("form", ""), "_song": rs[0].get("song", "")}
        for m in metrics:
            v = [to_float(r.get(m)) for r in rs]
            v = [x for x in v if x is not None]
            d[m] = float(np.mean(v)) if v else None
        out[u] = d
    return out


def boot_ci(diffs, n_boot=10000, seed=0):
    d = np.asarray(diffs, float)
    if len(d) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def tests(diffs):
    from scipy import stats
    d = np.asarray(diffs, float)
    out = {"p_wilcoxon": float("nan"), "p_ttest": float("nan")}
    if len(d) >= 2 and np.any(d != 0):
        out["p_wilcoxon"] = float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
        out["p_ttest"] = float(stats.ttest_1samp(d, 0.0).pvalue)
    sd = d.std(ddof=1) if len(d) > 1 else float("nan")
    out["dz"] = float(d.mean() / sd) if sd and sd > 0 else float("nan")
    return out


def compare(ua, ub, metric, units=None):
    common = sorted(set(ua) & set(ub) if units is None else set(units) & set(ua) & set(ub))
    pairs = [(ua[u][metric], ub[u][metric]) for u in common
             if ua[u][metric] is not None and ub[u][metric] is not None]
    if not pairs:
        return None
    a, b = np.array(pairs).T
    d = b - a
    lo, hi = boot_ci(d)
    return {"n": len(d), "a": float(a.mean()), "b": float(b.mean()), "diff": float(d.mean()),
            "ci": [lo, hi], "share_up": float(np.mean(d > 0)), "share_down": float(np.mean(d < 0)),
            **tests(d)}


def fmt(r, star_p=0.05):
    if r is None:
        return "   (no data)"
    sig = "*" if r["p_wilcoxon"] < star_p else " "
    return (f"n={r['n']:3d}  {r['a']:.3f} -> {r['b']:.3f}  diff {r['diff']:+.3f}{sig} "
            f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  p_wilcoxon={r['p_wilcoxon']:.3g}  "
            f"p_t={r['p_ttest']:.3g}  up {r['share_up']:.0%} / down {r['share_down']:.0%}  dz={r['dz']:+.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True, help="score CSVs of model A (e.g. base)")
    ap.add_argument("--b", nargs="+", required=True, help="score CSVs of model B (e.g. rft)")
    ap.add_argument("--a_name", default="A")
    ap.add_argument("--b_name", default="B")
    ap.add_argument("--metrics", default=",".join(METRICS))
    ap.add_argument("--save_json", default=None)
    args = ap.parse_args()

    ra, rb = load(args.a), load(args.b)
    metrics = [m for m in args.metrics.split(",") if ra and to_float(ra[0].get(m)) is not None]
    pa = per_unit(ra, metrics, lambda r: str(r["prompt_index"]))
    pb = per_unit(rb, metrics, lambda r: str(r["prompt_index"]))
    common = sorted(set(pa) & set(pb), key=int)

    print(f"{args.a_name}: {len(ra)} songs over {len(pa)} prompts | "
          f"{args.b_name}: {len(rb)} songs over {len(pb)} prompts | {len(common)} prompts in both")
    only = (set(pa) ^ set(pb))
    if only:
        print(f"[warn] prompts in only one model: {sorted(only, key=int)[:20]} (left out)")
    uneven = [p for p in common if pa[p]["_n"] != pb[p]["_n"]]
    if uneven:
        print(f"[warn] {len(uneven)} prompts have a different number of songs per model "
              f"(e.g. prompt {uneven[0]}: {pa[uneven[0]]['_n']} vs {pb[uneven[0]]['_n']}); "
              "a shard may be unfinished")
    bad_song = [p for p in common if pa[p]["_song"] != pb[p]["_song"] or pa[p]["_form"] != pb[p]["_form"]]
    if bad_song:
        raise SystemExit(f"prompt_index {bad_song[0]} is a different song/form in the two runs: "
                         "were they made from the same prompts file?")

    by_form = defaultdict(list)
    for p in common:
        by_form[pa[p]["_form"]].append(p)

    # song level: average each song's prompts first (only prompts present in both)
    sa = per_unit([r for r in ra if str(r["prompt_index"]) in common], metrics, lambda r: r.get("song", ""))
    sb = per_unit([r for r in rb if str(r["prompt_index"]) in common], metrics, lambda r: r.get("song", ""))

    summary = {"a": args.a_name, "b": args.b_name, "n_prompts": len(common),
               "n_songs": len(set(sa) & set(sb)), "prompt_level": {}, "song_level": {}}
    print(f"\nPRIMARY: reward, all forms, prompt level ({args.b_name} - {args.a_name})")
    prim = compare(pa, pb, "reward", common)
    print("   " + fmt(prim))
    print(f"\n== prompt level (unit = held-out prompt; * = Wilcoxon p < 0.05) ==")
    for m in metrics:
        print(f" {m}")
        for gname, units in [("all", common)] + sorted(by_form.items()):
            r = compare(pa, pb, m, units)
            summary["prompt_level"].setdefault(m, {})[gname] = r
            print(f"   {gname:7s} " + fmt(r))
    print(f"\n== song level (unit = held-out lyric set, its forms averaged; conservative) ==")
    for m in metrics:
        r = compare(sa, sb, m)
        summary["song_level"][m] = r
        print(f"   {m:20s} " + fmt(r))
    print("\nnotes: per-form rows have few prompts each (13), read them as descriptive;"
          "\n       reward_V should not drop (a drop = more copy-like songs);"
          "\n       own_beats_all_wrong chance level is 25% (3 wrong forms).")
    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(summary, f, indent=1)
        print(f"[saved] {args.save_json}")


if __name__ == "__main__":
    main()