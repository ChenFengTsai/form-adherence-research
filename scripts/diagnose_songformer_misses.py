#!/usr/bin/env python
"""Which boundaries does SongFormer miss, and where do its spare cuts land?

Uses the SAME cuts the metric uses (the K-1 strongest peaks of SongFormer's
boundary score, K = number of annotated sections), matches them one-to-one
with the annotated boundaries within --tol seconds, and describes every miss
and every spare cut. The answer says what to fix:

  - misses concentrated on one kind of change (e.g. verse -> pre-chorus)
        -> that change is hard to hear, or annotated differently
  - misses next to short sections
        -> resolution / minimum-gap limits
  - misses where SongFormer's score is flat ("saw nothing")
        -> no evidence; needs other features (e.g. Foote on our embeddings)
  - misses where SongFormer's OWN segmentation has a boundary but the peak was
    outranked -> the peak-picking / count step, not the model
  - spare cuts in the middle of long sections
        -> internal changes (breakdowns, solos) that look like boundaries

    python scripts/diagnose_songformer_misses.py \
        --manifest data/msa/songformbench_manifest.json \
        --songformer_dir $DATA/cache/songformer \
        --save_json results/sfb_songformer_misses.json \
        --save_csv results/sfb_songformer_misses.csv
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from formadherence import songformer as sf  # noqa: E402
from formadherence.audio_io import track_id  # noqa: E402
from formadherence.labels import collapse_runs  # noqa: E402
from formadherence.manifest import load_manifests  # noqa: E402

LEN_BINS = [(0, 4), (4, 8), (8, 15), (15, 30), (30, 1e9)]


def match(est, ref, tol):
    """Greedy one-to-one matching by distance -> (pairs, unmatched_ref, unmatched_est)."""
    cand = sorted((abs(e - r), i, j) for i, e in enumerate(est)
                  for j, r in enumerate(ref) if abs(e - r) <= tol)
    ue, ur, pairs = set(), set(), []
    for _, i, j in cand:
        if i not in ue and j not in ur:
            ue.add(i)
            ur.add(j)
            pairs.append((i, j))
    return pairs, [j for j in range(len(ref)) if j not in ur], [i for i in range(len(est)) if i not in ue]


def local_peaks(curve):
    c = np.asarray(curve)
    idx = np.where((c[1:-1] >= c[:-2]) & (c[1:-1] > c[2:]))[0] + 1
    return idx[np.argsort(-c[idx])]                   # strongest first


def len_bin(x):
    for lo, hi in LEN_BINS:
        if lo <= x < hi:
            return f"{lo:g}-{hi:g} s" if hi < 1e8 else f">{lo:g} s"
    return "?"


def rate_table(rows, key, title, min_n=8, top=20):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r["missed"])
    items = [(k, len(v), float(np.mean(v))) for k, v in groups.items()]
    items.sort(key=lambda x: (-x[2], -x[1]))
    shown = [x for x in items if x[1] >= min_n][:top]
    print(f"\n  {title}")
    print(f"    {'':34s} boundaries   missed")
    for k, n, m in shown:
        print(f"    {str(k):34s} {n:9d}   {100 * m:5.1f}%")
    if len(shown) < len(items):
        print(f"    ({len(items) - len(shown)} rarer groups not shown; all are in --save_json)")
    return {str(k): {"n": n, "miss_rate": m} for k, n, m in items}   # all groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/msa/songformbench_manifest.json")
    ap.add_argument("--songformer_dir", required=True)
    ap.add_argument("--frame_rate", type=float, default=2.0)
    ap.add_argument("--tol", type=float, default=3.0)
    ap.add_argument("--min_gap_s", type=float, default=3.0)
    ap.add_argument("--extra", type=int, default=3,
                    help="candidate pool = K-1+extra strongest peaks (as in averaging over sets)")
    ap.add_argument("--collapse_repeats", action="store_true",
                    help="merge runs of identical adjacent letters (ABBA -> ABA) first")
    ap.add_argument("--songformer_silence_mask", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="drop SongFormer boundaries at segments it labels silence (default on)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save_json", default="")
    ap.add_argument("--save_csv", default="")
    args = ap.parse_args()
    fr = args.frame_rate

    items = load_manifests(args.manifest, limit=args.limit)
    brows, srows, songs = [], [], []
    n_skip = 0
    for it in items:
        tid = track_id(it)
        got = sf.load(args.songformer_dir, tid)
        if got is None:
            n_skip += 1
            continue
        curve, fps, dur, own = got
        T = int(np.load(it["emb"], mmap_mode="r").shape[0])
        letters = [str(x) for x in it["labels"]]
        raw = [str(x).lower() for x in it.get("labels_raw", letters)]
        bnds = list(it["boundaries"])
        if args.collapse_repeats:
            keep = [0] + [i for i in range(1, len(letters)) if letters[i] != letters[i - 1]]
            letters, bnds = collapse_runs(letters, bnds)
            raw = [raw[i] for i in keep]
        if args.songformer_silence_mask:
            curve, _ = sf.mask_silence(curve, fps, own)
        ref = [b / fr for b in bnds if 0 < b < T]
        edges = [0.0] + ref + [T / fr]
        K = len(ref) + 1
        cuts = sf.peak_boundaries_s(curve, fps, K - 1, args.min_gap_s)
        own_b = sf.own_boundaries_s(own, dur)
        if args.songformer_silence_mask:
            own_b = sf.drop_near(own_b, sf.silence_times(own))
        pairs, miss_ref, spare_est = match(cuts, ref, args.tol)
        pk = local_peaks(curve)
        pk_t = pk / fps
        n_cand = K - 1 + args.extra
        songs.append({"id": tid, "dataset": it.get("dataset", ""), "n_boundaries": len(ref),
                      "n_missed": len(miss_ref), "own_count": len(own_b) + 1, "annotated_count": K})
        for j, t in enumerate(ref):
            w = (pk_t >= t - args.tol) & (pk_t <= t + args.tol)
            near = np.where(w)[0]
            best_rank = int(near.min()) + 1 if len(near) else None   # rank among all peaks
            lo = max(0, int((t - args.tol) * fps))
            hi = min(len(curve), int((t + args.tol) * fps) + 1)
            pmax = float(np.max(curve[lo:hi])) if hi > lo else 0.0
            lp, ln = edges[j + 1] - edges[j], edges[j + 2] - edges[j + 1]
            if pmax < 0.1:
                evidence = "flat: SongFormer saw nothing (<0.1)"
            elif best_rank is not None and best_rank <= K - 1:
                evidence = "strong peak, in the top K-1"
            elif best_rank is not None and best_rank <= n_cand:
                evidence = f"peak just outside the top K-1 (rank <= K-1+{args.extra})"
            else:
                evidence = "weak peak, far down the ranking"
            brows.append({
                "id": tid, "dataset": it.get("dataset", ""), "index": j, "time_s": round(t, 2),
                "transition": f"{raw[j]} -> {raw[j + 1]}",
                "same_letter": letters[j] == letters[j + 1],
                "len_prev_s": round(lp, 1), "len_next_s": round(ln, 1),
                "shorter_neighbour": len_bin(min(lp, ln)),
                "position": "first" if j == 0 else ("last" if j == len(ref) - 1 else "middle"),
                "missed": j in miss_ref, "max_prob_near": round(pmax, 3),
                "best_peak_rank": best_rank, "evidence": evidence,
                "own_segmentation_has_it": bool(any(abs(o - t) <= args.tol for o in own_b)),
            })
        for i in spare_est:
            t = cuts[i]
            s = int(np.searchsorted(edges, t, side="right") - 1)
            s = min(max(s, 0), len(raw) - 1)
            seg_len = edges[s + 1] - edges[s]
            srows.append({
                "id": tid, "time_s": round(t, 2), "inside": raw[s], "section_len_s": round(seg_len, 1),
                "where_in_section": round((t - edges[s]) / max(seg_len, 1e-9), 2),
                "dist_to_nearest_boundary_s": round(min(abs(t - r) for r in ref), 1) if ref else None,
                "prob": round(float(curve[min(len(curve) - 1, int(round(t * fps)))]), 3),
                "own_segmentation_has_it": bool(any(abs(o - t) <= args.tol for o in own_b)),
            })

    nb, nm = len(brows), sum(r["missed"] for r in brows)
    print(f"[data] {len(songs)} songs ({n_skip} without SongFormer output), {nb} annotated "
          f"boundaries, {nm} missed within {args.tol:g} s ({100 * nm / max(nb, 1):.1f}%), "
          f"{len(srows)} spare cuts")
    out = {"settings": vars(args), "overall": {"boundaries": nb, "missed": nm, "spare": len(srows)}}
    print("\n=== MISSED BOUNDARIES ===")
    out["by_transition"] = rate_table(brows, "transition", "by section change (>= 8 boundaries)")
    out["by_shorter_neighbour"] = rate_table(brows, "shorter_neighbour",
                                             "by length of the shorter neighbouring section", 1)
    out["by_position"] = rate_table(brows, "position", "by position in the song", 1)
    out["by_same_letter"] = rate_table(brows, "same_letter",
                                       "same letter on both sides (e.g. chorus -> chorus)", 1)
    out["by_dataset"] = rate_table(brows, "dataset", "by subset", 1)
    missed = [r for r in brows if r["missed"]]
    ev = Counter(r["evidence"] for r in missed)
    own_has = sum(r["own_segmentation_has_it"] for r in missed)
    print("\n  what SongFormer's score looks like at the missed boundaries")
    for k, v in ev.most_common():
        print(f"    {k:52s} {v:5d}  ({100 * v / max(len(missed), 1):4.1f}%)")
    print(f"    ...and SongFormer's OWN segmentation has a boundary there: {own_has} of "
          f"{len(missed)} ({100 * own_has / max(len(missed), 1):.0f}%)")
    out["missed_evidence"] = dict(ev)
    out["missed_in_own_segmentation"] = own_has
    print("\n=== SPARE CUTS (no annotated boundary within tol) ===")
    if srows:
        ins = Counter(r["inside"] for r in srows)
        print("  inside which section:", ", ".join(f"{k} {v}" for k, v in ins.most_common(8)))
        mid = np.mean([0.2 <= r["where_in_section"] <= 0.8 for r in srows])
        lng = np.mean([r["section_len_s"] >= 30 for r in srows])
        own_sp = np.mean([r["own_segmentation_has_it"] for r in srows])
        dists = [r["dist_to_nearest_boundary_s"] for r in srows if r["dist_to_nearest_boundary_s"] is not None]
        print(f"  in the middle 60% of a section: {100 * mid:.0f}%;  inside a section >= 30 s: "
              f"{100 * lng:.0f}%;  also in SongFormer's own segmentation: {100 * own_sp:.0f}%")
        print(f"  distance to the nearest annotated boundary: median {np.median(dists):.1f} s "
              f"(3-6 s = a near miss that counts as spare; > 6 s = a real extra cut)")
        out["spare"] = {"inside": dict(ins), "middle_share": float(mid), "long_section_share": float(lng),
                        "in_own_segmentation": float(own_sp), "median_dist_s": float(np.median(dists))}
    c = Counter(np.sign(s["own_count"] - s["annotated_count"]) for s in songs)
    print(f"\n=== SongFormer's OWN section count vs annotated ===\n  fewer: {c[-1]}   same: "
          f"{c[0]}   more: {c[1]}  (songs)")
    out["own_count_vs_annotated"] = {"fewer": c[-1], "same": c[0], "more": c[1]}
    print("\nRead: the biggest rows above are what to fix first (see the script's docstring).")
    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        out["songs"] = songs
        with open(args.save_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[saved] {args.save_json}")
    if args.save_csv:
        os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)
        with open(args.save_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(brows[0].keys()))
            w.writeheader()
            w.writerows(brows)
        with open(args.save_csv.replace(".csv", "_spare.csv"), "w", newline="") as f:
            if srows:
                w = csv.DictWriter(f, fieldnames=list(srows[0].keys()))
                w.writeheader()
                w.writerows(srows)
        print(f"[saved] {args.save_csv} (one row per annotated boundary) and *_spare.csv")


if __name__ == "__main__":
    main()
