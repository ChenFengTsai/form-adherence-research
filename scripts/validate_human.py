#!/usr/bin/env python
"""Validity test on annotated songs: does a song score higher on ITS OWN
annotated form than on wrong forms -- and which scale setting discriminates
best? Uses the ANNOTATED boundaries (so segmentation errors don't confound it)
and, optionally, discovered boundaries as a second condition.

    python scripts/validate_human.py --manifest data/msa/songformbench_manifest.json \
        --config configs/eval_sfb.json --limit 150 --n_wrong 5 \
        --save_json results/sfb_validity.json

For every (aggregate, chance_margin) setting it reports:
  pairwise   P(own form scores higher than a given wrong form)   chance 50%
  beats_all  P(own form beats every wrong form)                  chance 1/(k+1)
  own / wrong median overall
Wrong forms: single-letter edits of the true form (a section relabelled to
another letter or a new one) plus other songs' forms of the same length.

OT distances are cached across forms and settings, so the cost is about one
scoring pass per song.

Diagnosing discovered cuts:
  --jitter 0.5,1,2   adds conditions "jitter Xs": the ANNOTATED boundaries moved
                     by Gaussian noise of X seconds -- how precise must cuts be?
  --songformer_sets N   adds "songformer avg" and "songformer max": each form is
                     scored on SongFormer's N most plausible cut sets (from its
                     K+2 strongest peaks), averaged by SongFormer's confidence,
                     or the best set per form (max: flexible, inflates wrong
                     forms -- shown for comparison). Same sets for every form.
  --collapse_repeats   merge runs of identical adjacent letters in every form
                     and in the annotation (ABBA -> ABA); all conditions then
                     use the collapsed forms, so they stay comparable.
  silence rule (ON by default; --no-songformer_silence_mask turns it off): drop
                     SongFormer boundaries at segments it labels silence (the same
                     rule the manifest used for annotated silence).
  --combine_foote 0.25,0.5   adds "sf+foote A" (strongest peaks) and, with
                     --songformer_sets, "sf+foote A avg": SongFormer's boundary
                     score mixed with Foote novelty from the metric's embeddings,
                     (1-A) x SongFormer + A x Foote.
  per-song split     for every non-annotated condition, identification on songs
                     whose cuts ALL fall within 3 s of the annotation vs the rest,
                     next to annotated cuts on the same songs (printed, and saved
                     per song in --save_json under "songs").
"""

import argparse
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import formadherence.metric as M
from formadherence.config import FormAdherenceConfig
from formadherence.manifest import load_manifests
from score_corpus import wrong_forms
from formadherence import songformer as sf
from formadherence.audio_io import track_id
from formadherence.songformbench import boundary_hit_rate
from formadherence.labels import collapse_runs
from formadherence.segmentation import _foote_novelty as foote_novelty

M.enable_ot_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--config", default="configs/eval_sfb.json")
    ap.add_argument("--limit", type=int, default=150, help="0 = all")
    ap.add_argument("--n_wrong", type=int, default=5)
    ap.add_argument("--margins", default="0,0.05,0.1,0.15")
    ap.add_argument("--also_discovered", action="store_true",
                    help="also test with discovered (not annotated) boundaries")
    ap.add_argument("--also_form_aware", action="store_true",
                    help="also test with form-aware cuts, fitted SEPARATELY to the own "
                         "form and to every wrong form (fair: each gets its best cuts)")
    ap.add_argument("--songformer_dir", default="",
                    help="also test SongFormer cuts (strongest boundary peaks, count "
                         "from the form; same cuts for every form of that length)")
    ap.add_argument("--foote_kernel", type=int, default=None,
                    help="override the config's Foote kernel (mp_window) for 'discovered'")
    ap.add_argument("--songformer_sets", type=int, default=0,
                    help="with --songformer_dir: score on N plausible cut sets (e.g. 8)")
    ap.add_argument("--songformer_temp", type=float, default=1.0,
                    help="softmax temperature on SongFormer's set confidence (higher = flatter)")
    ap.add_argument("--collapse_repeats", action="store_true",
                    help="merge runs of identical adjacent letters (ABBA -> ABA) everywhere")
    ap.add_argument("--songformer_silence_mask", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="drop SongFormer boundaries at segments it labels silence (default on)")
    ap.add_argument("--combine_foote", default="",
                    help="comma-separated weights A for (1-A) SongFormer + A Foote, e.g. 0.25,0.5")
    ap.add_argument("--combine_kernel", type=int, default=24,
                    help="Foote kernel (frames) for --combine_foote")
    ap.add_argument("--jitter", default="",
                    help="comma-separated seconds, e.g. 0.5,1,2: annotated cuts + noise")
    ap.add_argument("--report_setting", default="geometric,0.05",
                    help="aggregate,margin used for the per-song split")
    ap.add_argument("--backend", choices=["exact", "sinkhorn", "mean"], default=None,
                    help="override the config's distance (e.g. mean = mean-pooled baseline)")
    ap.add_argument("--save_json", default="")
    args = ap.parse_args()

    with open(args.config) as f:
        base = FormAdherenceConfig.from_dict(json.load(f)["metric"])
    if args.backend:
        base = replace(base, ot_backend=args.backend)
    if args.foote_kernel:
        base = replace(base, mp_window=args.foote_kernel)
    fa_cfg = replace(base, segmentation_method="form_aware")
    print(f"[cfg] distance={base.ot_backend}  kappa={base.contrast_temperature:.3f}")
    margins = [float(x) for x in args.margins.split(",")]
    settings = [(agg, mg) for agg in ("geometric", "mean") for mg in margins]
    items = [it for it in load_manifests(args.manifest, limit=args.limit)
             if all(len(str(l)) == 1 for l in it["labels"])]
    if args.songformer_dir:
        n0 = len(items)
        items = [it for it in items
                 if os.path.exists(os.path.join(args.songformer_dir, f"{track_id(it)}.npz"))]
        print(f"[songformer] {len(items)} of {n0} songs have SongFormer output; "
              f"all conditions use these songs")
    def song_form(it):
        if args.collapse_repeats:
            lab, b = collapse_runs([str(x) for x in it["labels"]], list(it["boundaries"]))
            return "".join(lab), b
        return "".join(str(x) for x in it["labels"]), list(it["boundaries"])
    pool = [song_form(it)[0] for it in items]
    n_masked = [0, 0]                       # songs with a masked silence boundary, boundaries
    rng = np.random.default_rng(0)
    conditions = (["annotated"] + (["discovered"] if args.also_discovered else [])
                  + (["form_aware"] if args.also_form_aware else [])
                  + (["songformer"] if args.songformer_dir else [])
                  + (["songformer avg", "songformer max"]
                     if args.songformer_dir and args.songformer_sets > 1 else []))
    alphas = [float(a) for a in args.combine_foote.split(",") if a.strip()]
    if alphas and not args.songformer_dir:
        raise SystemExit("--combine_foote needs --songformer_dir")
    sf_conds = {}
    if args.songformer_dir:
        sf_conds = {"songformer": (0.0, "top"), "songformer avg": (0.0, "avg"),
                    "songformer max": (0.0, "max")}
        for a in alphas:
            sf_conds[f"sf+foote {a:g}"] = (a, "top")
            conditions.append(f"sf+foote {a:g}")
            if args.songformer_sets > 1:
                sf_conds[f"sf+foote {a:g} avg"] = (a, "avg")
                conditions.append(f"sf+foote {a:g} avg")
    conditions = (conditions
                  + [f"jitter {float(j):g}s" for j in args.jitter.split(",") if j.strip()])
    fr = base.frame_rate
    rep_agg, rep_mg = args.report_setting.split(",")
    rep_key = (rep_agg.strip(), float(rep_mg))
    if rep_key not in settings:
        raise SystemExit(f"--report_setting {args.report_setting} is not among the settings")
    songs_out = []

    res = {c: {s: {"own": [], "wrong": [], "pair": [], "all": []} for s in settings}
           for c in conditions}
    t0 = time.time()
    for k, it in enumerate(items, 1):
        E = np.load(it["emb"])
        form, bounds = song_form(it)
        if len(form) < 2:
            continue
        wrongs = wrong_forms(form, args.n_wrong, rng, pool)
        if not wrongs:
            continue
        M.clear_ot_cache()
        T = len(E)
        ann = [b for b in bounds if 0 < b < T]
        song_rec = {"id": track_id(it), "form": form, "n_boundaries": len(ann), "conds": {}}
        curve_cache, sets_by_alpha = {}, {}
        K = len(form)
        equal_cuts = [round(T * j / K) for j in range(1, K)]

        def sf_curve(alpha):
            if alpha not in curve_cache:
                curve, fps, dur, own = sf.load(args.songformer_dir, track_id(it))
                if args.songformer_silence_mask:
                    curve, nm = sf.mask_silence(curve, fps, own)
                    if alpha == 0.0:
                        n_masked[0] += int(nm > 0)
                        n_masked[1] += nm
                if alpha > 0:
                    nov = foote_novelty(E, kernel_size=args.combine_kernel)
                    curve = sf.combine_with_novelty(curve, fps, nov, fr, alpha)
                    if args.songformer_silence_mask:     # keep silence spots empty
                        curve, _ = sf.mask_silence(curve, fps, own)
                curve_cache[alpha] = (curve, fps)
            return curve_cache[alpha]

        def sf_sets(alpha):
            if alpha not in sets_by_alpha:
                curve, fps = sf_curve(alpha)
                raw = sf.candidate_cut_sets(curve, fps, K - 1, n_sets=args.songformer_sets,
                                            temperature=args.songformer_temp)
                sets = [(b, wt) for b, wt in ((sf.to_frames(t_, fr, T), w_) for t_, w_ in raw)
                        if len(b) == K - 1] or [(equal_cuts, 1.0)]
                tot = sum(wt for _, wt in sets)
                sets_by_alpha[alpha] = [(b, wt / tot) for b, wt in sets]
            return sets_by_alpha[alpha]

        for cond in conditions:
            cut_sets = None            # {form: [(cuts, weight), ...]} for multi-set conditions
            if cond in sf_conds:
                alpha, mode = sf_conds[cond]
                if mode == "top":      # like Foote: strongest peaks, equal cuts if too few
                    curve, fps = sf_curve(alpha)
                    b = sf.to_frames(sf.peak_boundaries_s(curve, fps, K - 1), fr, T)
                    b = b if len(b) == K - 1 else equal_cuts
                    cuts = {x: b for x in [form] + wrongs}
                else:
                    sets = sf_sets(alpha)
                    cut_sets = {x: sets for x in [form] + wrongs}
                    cuts = {x: sets[0][0] for x in [form] + wrongs}   # top set, for F
            elif cond.startswith("jitter "):
                sigma = float(cond.split()[1][:-1])
                jr = np.random.default_rng([k, int(sigma * 1000)])
                jb = sorted(int(round(b + jr.normal(0, sigma) * fr)) for b in ann)
                for i in range(len(jb)):                  # keep order, inside (0, T)
                    jb[i] = min(max(jb[i], 1 if i == 0 else jb[i - 1] + 1), T - (len(jb) - i))
                cuts = {x: jb for x in [form] + wrongs}
            elif cond == "form_aware":
                # each form gets its own fitted cuts
                cuts = {x: [s.start for s in M.score_form_adherence(
                            E, x, config=fa_cfg).segments[1:]] for x in [form] + wrongs}
            else:
                b = bounds if cond == "annotated" else None
                if b is None:   # discover once, then reuse the same cuts for wrong forms
                    r0 = M.score_form_adherence(E, form, config=base)
                    b = [s.start for s in r0.segments[1:]]
                cuts = {x: b for x in [form] + wrongs}
            est = [b / fr for b in cuts[form]]
            ref = [b / fr for b in ann]
            crec = {"f_0.5s": boundary_hit_rate(est, ref, 0.5),
                    "f_3s": boundary_hit_rate(est, ref, 3.0),
                    "all_within_3s": bool(len(est) == len(ref) and
                                          boundary_hit_rate(est, ref, 3.0) == 1.0)}
            if cut_sets is not None:
                crec["n_sets"] = len(cut_sets[form])
                crec["any_set_within_3s"] = any(
                    len(b) == len(ann) and boundary_hit_rate(
                        [x / fr for x in b], ref, 3.0) == 1.0 for b, _ in cut_sets[form])

            def score(x, cfg):
                if cut_sets is None:
                    return M.score_form_adherence(E, x, boundaries=cuts[x], config=cfg).overall
                vals = [M.score_form_adherence(E, x, boundaries=b, config=cfg).overall
                        for b, _ in cut_sets[x]]
                if cond.endswith(" max"):
                    return max(vals)
                return float(sum(v * wt for v, (_, wt) in zip(vals, cut_sets[x])))

            for agg, mg in settings:
                cfg = replace(base, aggregate=agg, chance_margin=mg)
                own = score(form, cfg)
                w = [score(x, cfg) for x in wrongs]
                d = res[cond][(agg, mg)]
                d["own"].append(own)
                d["wrong"].extend(w)
                d["pair"].extend([float(own > x) + 0.5 * float(own == x) for x in w])
                d["all"].append(float(own > max(w)))
                if (agg, mg) == rep_key:
                    crec.update(own=own, wrong=w,
                                pairwise=float(np.mean([float(own > x) + 0.5 * float(own == x)
                                                        for x in w])),
                                beats_all=float(own > max(w)))
            song_rec["conds"][cond] = crec
        songs_out.append(song_rec)
        if k % 10 == 0 or k == len(items):
            print(f"[prog] {k}/{len(items)}  {time.time() - t0:.0f}s", flush=True)

    if args.songformer_silence_mask:
        print(f"\n[silence mask] {n_masked[0]} songs had SongFormer silence segments; "
              f"{n_masked[1]} boundaries masked")
    if args.collapse_repeats:
        print(f"[collapse] runs of identical letters merged; median form length "
              f"{np.median([len(r['form']) for r in songs_out]):.0f} sections")
    out = {}
    chance_all = 1.0 / (args.n_wrong + 1)
    for cond in conditions:
        print(f"\n=== {cond} boundaries: {len(res[cond][settings[0]]['own'])} songs, "
              f"{args.n_wrong} wrong forms each ===")
        print(f"  setting                 pairwise  beats_all   own_med  wrong_med")
        print(f"  (chance)                  50.0%     {100 * chance_all:5.1f}%")
        out[cond] = {}
        for s in settings:
            d = res[cond][s]
            row = dict(pairwise=float(np.mean(d["pair"])), beats_all=float(np.mean(d["all"])),
                       own_median=float(np.median(d["own"])),
                       wrong_median=float(np.median(d["wrong"])))
            out[cond][f"{s[0]} margin={s[1]}"] = row
            print(f"  {s[0]:9} margin={s[1]:.2f}    {100 * row['pairwise']:5.1f}%     "
                  f"{100 * row['beats_all']:5.1f}%     {row['own_median']:.3f}     "
                  f"{row['wrong_median']:.3f}")
    if args.songformer_sets > 1 and songs_out:
        top = np.mean([r["conds"]["songformer"]["all_within_3s"] for r in songs_out])
        anyc = np.mean([r["conds"]["songformer avg"]["any_set_within_3s"] for r in songs_out])
        print(f"\n[songformer sets] songs whose TOP cut set has every boundary within 3 s: "
              f"{100 * top:.0f}%; whose {args.songformer_sets} sets include such a set: "
              f"{100 * anyc:.0f}% (the ceiling for averaging over sets)")
    # ---- per-song split: are the misses where identification is lost?
    split = {}
    others = [c for c in conditions if c != "annotated"]
    if others and songs_out:
        print(f"\n=== per-song split ({rep_key[0]}, margin {rep_key[1]}): songs whose cuts "
              f"are ALL within 3 s of the annotation vs the rest ===")
        print("  condition            group           songs   F@3s   pairwise  beats_all   "
              "| annotated on same songs: pairwise  beats_all")
        for c in others:
            split[c] = {}
            for gname, sel in (("all within 3 s", True), ("some cut off", False)):
                g = [r for r in songs_out if c in r["conds"] and r["conds"][c]["all_within_3s"] == sel]
                if not g:
                    continue
                pw = np.mean([r["conds"][c]["pairwise"] for r in g])
                ba = np.mean([r["conds"][c]["beats_all"] for r in g])
                apw = np.mean([r["conds"]["annotated"]["pairwise"] for r in g])
                aba = np.mean([r["conds"]["annotated"]["beats_all"] for r in g])
                f3 = np.mean([r["conds"][c]["f_3s"] for r in g])
                split[c][gname] = dict(songs=len(g), f_3s=float(f3), pairwise=float(pw),
                                       beats_all=float(ba), annotated_pairwise=float(apw),
                                       annotated_beats_all=float(aba))
                print(f"  {c:20} {gname:15} {len(g):5d}   {f3:5.2f}    {100 * pw:5.1f}%    "
                      f"{100 * ba:5.1f}%   |                    {100 * apw:5.1f}%     "
                      f"{100 * aba:5.1f}%")
        print("  Read: if 'all within 3 s' matches annotated, the loss comes from the songs"
              " with bad cuts;\n  if it is still lower, the metric reacts to small"
              " (< 3 s) boundary differences too (see the jitter rows).")
    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump({"settings": vars(args), "results": out, "per_song_split": split,
                       "songs": songs_out}, f, indent=2)
        print(f"[saved] {args.save_json}")


if __name__ == "__main__":
    main()
