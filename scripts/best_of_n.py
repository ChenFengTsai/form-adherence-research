#!/usr/bin/env python
"""Best-of-N analysis from songs you already scored: if you generate N songs
per prompt and keep the one with the highest reward, how good is it?

Uses every song: for a prompt with k scored songs, the expected value of the
pick among N songs drawn at random (without replacement) is computed exactly,
not by resampling:

    E[best of N] = sum_i  C(i, N-1) / C(k, N) * value(song i)

with songs sorted by reward ascending and i = how many songs rank below song
i. The pick is always made by REWARD; the value can be any CSV column
(reward, overall = evaluation score, own_beats_all_wrong, the axes), so you
can see whether picking by reward also raises the evaluation score and the
mismatch check, and through which axis (variation should not drop).

Uncertainty: the gain over N=1 is bootstrapped over PROMPTS (the songs of one
prompt are not independent), and the share of prompts whose gain is > 0 is
reported next to it.

    python scripts/best_of_n.py --scores results/pool_r1_*.csv \
        --corpus outputs/pool_r1_*/corpus.json --save_json results/pool_r1_bon.json

  --corpus      also checks whether sections that hit the token cap (forced
                end) or fell outside YuE's context go with lower reward,
                comparing songs WITHIN the same prompt
  --listen_out  writes blind A/B pairs for the listening test: per prompt, the
                reward-best song vs a random other song (or the worst, with
                --listen_contrast worst), A/B order randomized, audio copied
                under neutral names; the answer key goes to a separate file

On held-out prompts this is the inference-time result to report next to RFT
(what reranking gets you; RFT tries to put that gain into the weights). On
the training pool it shows how much headroom RFT has to learn from.
"""

import argparse
import csv
import json
import os
import random
import shutil
from collections import defaultdict
from math import comb

import numpy as np

DEFAULT_METRICS = "reward,overall,own_beats_all_wrong,reward_D,reward_S,reward_V"


def to_float(x):
    if x in (None, ""):
        return None
    if isinstance(x, str) and x.strip().lower() in ("true", "false"):
        return 1.0 if x.strip().lower() == "true" else 0.0
    try:
        return float(x)
    except ValueError:
        return None


def expected_best(reward, value, n):
    """Exact E[value of the reward-best song] over random n-subsets of the
    k songs. None if k < n."""
    reward = np.asarray(reward, float)
    value = np.asarray(value, float)
    k = len(reward)
    if n < 1 or k < n:
        return None
    order = np.argsort(reward, kind="stable")
    total = comb(k, n)
    w = np.array([comb(i, n - 1) for i in range(k)], float) / total
    return float(np.dot(w, value[order]))


def load_rows(paths, corpora=()):
    meta = {}
    for path in corpora:
        for c in json.load(open(path)):
            if c.get("audio"):
                meta[os.path.abspath(c["audio"])] = c
    rows = []
    for path in paths:
        for r in csv.DictReader(open(path)):
            if to_float(r.get("reward")) is None:
                continue
            c = meta.get(os.path.abspath(r["file"]))
            if c is not None:
                fe = c.get("forced_eoa") or []
                r["_forced"] = float(any(fe))
                r["_n_forced"] = float(sum(bool(x) for x in fe))
                r["_truncated"] = float(bool(c.get("truncated_sections")))
                r["_song"] = c.get("song", r.get("song", ""))
            rows.append(r)
    return rows


def group_prompts(rows):
    g = defaultdict(list)
    for r in rows:
        g[str(r["prompt_index"])].append(r)
    return g


def bon_table(prompts, metric, max_n):
    """{n: per-prompt expected best values (dict prompt -> value)}"""
    out = {}
    for n in range(1, max_n + 1):
        vals = {}
        for p, rs in prompts.items():
            v = [to_float(r.get(metric)) for r in rs]
            if any(x is None for x in v):
                continue
            e = expected_best([to_float(r["reward"]) for r in rs], v, n)
            if e is not None:
                vals[p] = e
        if vals:
            out[n] = vals
    return out


def cluster_ci(gains, n_boot=5000, seed=0):
    g = np.asarray(gains, float)
    if len(g) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = g[rng.integers(0, len(g), size=(n_boot, len(g)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def within_prompt_effect(prompts, flag):
    """mean reward(flag=1) - mean reward(flag=0), within prompts that have both."""
    diffs = []
    for rs in prompts.values():
        a = [to_float(r["reward"]) for r in rs if r.get(flag) == 1.0]
        b = [to_float(r["reward"]) for r in rs if r.get(flag) == 0.0]
        if a and b:
            diffs.append(np.mean(a) - np.mean(b))
    return diffs


def write_listening_pairs(prompts, out_dir, contrast, copy_audio, seed):
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    pairs, key = [], []
    for k, (p, rs) in enumerate(sorted(prompts.items(), key=lambda x: int(x[0]))):
        if len(rs) < 2:
            continue
        rs = sorted(rs, key=lambda r: to_float(r["reward"]))
        top = rs[-1]
        other = rs[0] if contrast == "worst" else rng.choice(rs[:-1])
        a, b = (top, other) if rng.random() < 0.5 else (other, top)
        pid = f"pair_{k:03d}"
        paths = []
        for tag, r in (("A", a), ("B", b)):
            src = r["file"]
            if copy_audio and os.path.exists(src):
                dst = os.path.join(out_dir, f"{pid}_{tag}{os.path.splitext(src)[1] or '.wav'}")
                shutil.copyfile(src, dst)
                paths.append(os.path.basename(dst))
            else:
                paths.append(src)
        pairs.append({"pair": pid, "form": top["form"], "song": top.get("song", ""),
                      "audio_A": paths[0], "audio_B": paths[1]})
        key.append({"pair": pid, "reward_best": "A" if a is top else "B",
                    "reward_A": a["reward"], "reward_B": b["reward"], "prompt_index": p,
                    "seed_A": a.get("seed", ""), "seed_B": b.get("seed", ""),
                    "file_A": a["file"], "file_B": b["file"]})
    for name, rows in (("pairs.csv", pairs), ("key_DO_NOT_SHARE.csv", key)):
        if rows:
            with open(os.path.join(out_dir, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    return len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="score_corpus.py CSVs (with reward)")
    ap.add_argument("--corpus", nargs="*", default=[], help="their corpus.json (forced-end check)")
    ap.add_argument("--metrics", default=DEFAULT_METRICS)
    ap.add_argument("--max_n", type=int, default=0, help="0 = the largest k every prompt has")
    ap.add_argument("--save_json", default=None)
    ap.add_argument("--listen_out", default=None)
    ap.add_argument("--listen_contrast", choices=["random", "worst"], default="random")
    ap.add_argument("--no_copy", action="store_true", help="list original paths instead of copying")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = load_rows(args.scores, args.corpus)
    if not rows:
        raise SystemExit("no rows with a reward column (score with --reward_config)")
    prompts = group_prompts(rows)
    ks = [len(v) for v in prompts.values()]
    max_n = args.max_n or min(ks)
    print(f"{len(rows)} songs over {len(prompts)} prompts (songs per prompt: min {min(ks)}, "
          f"max {max(ks)}); best-of-N for N = 1..{max_n}")
    metrics = [m for m in args.metrics.split(",") if to_float(rows[0].get(m)) is not None]

    forms = defaultdict(dict)
    for p, rs in prompts.items():
        forms[rs[0]["form"]][p] = rs
    groups = {"all": prompts, **dict(sorted(forms.items()))}
    summary = {"n_songs": len(rows), "n_prompts": len(prompts), "max_n": max_n, "groups": {}}

    for gname, gp in groups.items():
        print(f"\n== {gname}: {len(gp)} prompts ==")
        header = "   N  " + "".join(f"{m:>22}" for m in metrics)
        print(header)
        tables = {m: bon_table(gp, m, max_n) for m in metrics}
        gsum = {}
        for n in range(1, max_n + 1):
            line = f"  {n:2d}  "
            for m in metrics:
                t = tables[m]
                if n not in t or 1 not in t:
                    line += f"{'-':>22}"
                    continue
                ps = sorted(set(t[n]) & set(t[1]))
                mean = float(np.mean([t[n][p] for p in ps]))
                if n == 1:
                    line += f"{mean:>22.3f}"
                    gsum.setdefault(m, {})[n] = {"mean": mean, "n_prompts": len(ps)}
                    continue
                gains = [t[n][p] - t[1][p] for p in ps]
                lo, hi = cluster_ci(gains, seed=args.seed)
                pos = float(np.mean(np.asarray(gains) > 0))
                line += f"{mean:>8.3f} ({np.mean(gains):+.3f}{'*' if lo > 0 else ' '})    "
                gsum.setdefault(m, {})[n] = {"mean": mean, "gain": float(np.mean(gains)),
                                             "ci": [lo, hi], "share_prompts_up": pos,
                                             "n_prompts": len(ps)}
            print(line)
        if max_n > 1 and "reward" in gsum and max_n in gsum["reward"]:
            r = gsum["reward"][max_n]
            print(f"   reward, best of {max_n} vs 1: {r['gain']:+.3f} "
                  f"[95% CI over prompts {r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}], "
                  f"up in {r['share_prompts_up']:.0%} of prompts")
        summary["groups"][gname] = gsum
    print("\n(* = 95% CI of the gain over N=1, bootstrapped over prompts, excludes 0)")
    if "reward_V" in metrics:
        print("check: reward_V should not fall with N -- if it does, picking by reward favours copies")

    if args.corpus and any("_forced" in r for r in rows):
        print("\n== do generation limits cost reward? (within-prompt comparison) ==")
        for flag, label in (("_forced", "a section hit the token cap (forced end)"),
                            ("_truncated", "a section fell outside YuE's context")):
            share = float(np.mean([r[flag] for r in rows if flag in r]))
            d = within_prompt_effect(prompts, flag)
            if d:
                lo, hi = cluster_ci(d, seed=args.seed)
                print(f"   {label}: {share:.0%} of songs; reward {np.mean(d):+.3f} vs songs "
                      f"without it [95% CI {lo:+.3f}, {hi:+.3f}] over {len(d)} prompts")
                summary[flag] = {"share": share, "diff": float(np.mean(d)), "ci": [lo, hi],
                                 "n_prompts": len(d)}
            else:
                print(f"   {label}: {share:.0%} of songs (no prompt has both kinds)")

    if args.listen_out:
        k = write_listening_pairs(prompts, args.listen_out, args.listen_contrast,
                                  not args.no_copy, args.seed)
        print(f"\n[listen] {k} blind A/B pairs in {args.listen_out}/pairs.csv "
              f"(answer key: key_DO_NOT_SHARE.csv)")
    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(summary, f, indent=1)
        print(f"[saved] {args.save_json}")


if __name__ == "__main__":
    main()
