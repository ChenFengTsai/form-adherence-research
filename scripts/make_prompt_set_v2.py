#!/usr/bin/env python
"""Bigger RL prompt set: the 12 original songs plus extra lyric sets.

Why: training on 9 lyric sets mostly teaches those 9 songs, and a held-out
set of 3 songs is 3 data points for any claim about unseen lyrics. Lyrics
cost nothing (the reward needs no annotation), so add many.

Extra lyric sets live in a JSON list (configs/lyrics_extra.json), one object
per song, same shape as make_prompt_set.SONGS:

  {"title": "...", "genres": ["genre a", "genre b"],
   "verses": ["4 lines", "4 lines", "4 lines"], "chorus": "4 lines",
   "bridge": "4 lines", "split": "train" | "heldout"   (optional)}

Numbering is kept compatible with earlier runs:
  * the held-out file starts with the ORIGINAL 12 held-out prompts, in the
    original order, so results/eval_base.csv etc. still pair by
    (prompt_index, seed); new held-out songs are appended after them;
  * the training file is new (the pool is generated fresh anyway).

    python scripts/make_prompt_set_v2.py --extra configs/lyrics_extra.json --out_dir configs
    # -> configs/prompts_train_v2.json, configs/prompts_heldout_v2.json

More lyrics later: append to the JSON (an LLM can draft them; this script
checks the shape) and re-run. Keep held-out songs fixed once you have
evaluated on them.
"""

import argparse
import importlib.util
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_base():
    """SONGS, HELD_OUT, FORMS from make_prompt_set.py (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("make_prompt_set",
                                                  os.path.join(HERE, "make_prompt_set.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lines(text):
    return [x.strip() for x in str(text).split("\n") if x.strip()]


def validate(song, n_lines=4):
    """List of problems with one lyric set (empty = fine)."""
    errs = []
    for key in ("title", "genres", "verses", "chorus", "bridge"):
        if key not in song:
            errs.append(f"missing {key!r}")
    if errs:
        return errs
    g = song["genres"]
    if not isinstance(g, list) or not g or not all(isinstance(x, str) and x.strip() for x in g):
        errs.append("genres must be a non-empty list of strings")
    if not isinstance(song["verses"], list) or len(song["verses"]) != 3:
        errs.append("needs exactly 3 verses (AABA uses all three)")
    else:
        for i, v in enumerate(song["verses"]):
            if len(lines(v)) != n_lines:
                errs.append(f"verse {i + 1} has {len(lines(v))} lines, expected {n_lines}")
    for key in ("chorus", "bridge"):
        if len(lines(song[key])) != n_lines:
            errs.append(f"{key} has {len(lines(song[key]))} lines, expected {n_lines}")
    texts = list(song["verses"]) + [song["chorus"], song["bridge"]] if isinstance(
        song["verses"], list) else []
    if any(("[" in t or "]" in t) for t in texts + [song["title"]]):
        errs.append("no [ or ] in lyrics/title (YuE splits sections on [tag])")
    if song.get("split") not in (None, "train", "heldout"):
        errs.append("split must be 'train' or 'heldout'")
    return errs


def prompts_for(song, forms, k_offset=0):
    """Same construction as make_prompt_set.prompts_for, for any list of forms."""
    out = []
    for k, form in enumerate(forms):
        lyr = {"A": song["verses"][:form.count("A")], "B": song["chorus"]}
        if "C" in form:
            lyr["C"] = song["bridge"]
        out.append({"target_form": form, "genre": song["genres"][(k + k_offset) % len(song["genres"])],
                    "lyrics": lyr, "song": song["title"]})
    return out


def leaked_lines(train_songs, held_songs):
    """Lyric lines shared between a training and a held-out song."""
    def all_lines(s):
        return {x.lower() for t in list(s["verses"]) + [s["chorus"], s["bridge"]] for x in lines(t)}
    held = {}
    for s in held_songs:
        for ln in all_lines(s):
            held.setdefault(ln, s["title"])
    out = []
    for s in train_songs:
        for ln in all_lines(s) & set(held):
            out.append((s["title"], held[ln], ln))
    return out


def build(base, extra, train_forms, heldout_forms, n_heldout_new=0, seed=0):
    """-> (train_prompts, heldout_prompts, info)"""
    titles = [s["title"] for s in base.SONGS]
    problems = {}
    for s in extra:
        e = validate(s)
        if s.get("title") in titles:
            e.append("title already used")
        titles.append(s.get("title"))
        if e:
            problems[s.get("title", "?")] = e
    if problems:
        raise ValueError("lyric sets with problems:\n" + "\n".join(
            f"  {t}: {'; '.join(e)}" for t, e in problems.items()))

    explicit_held = [s for s in extra if s.get("split") == "heldout"]
    explicit_train = [s for s in extra if s.get("split") == "train"]
    rest = [s for s in extra if s.get("split") is None]
    random.Random(seed).shuffle(rest)
    new_held = explicit_held + rest[:n_heldout_new]
    new_train = explicit_train + rest[n_heldout_new:]

    old_held = [(i, s) for i, s in enumerate(base.SONGS) if s["title"] in base.HELD_OUT]
    old_train = [(i, s) for i, s in enumerate(base.SONGS) if s["title"] not in base.HELD_OUT]

    held = []
    for i, s in old_held:                       # identical to make_prompt_set.py, same order
        held.extend(base.prompts_for(s, i))
    n_old_held = len(held)
    off = len(base.SONGS)
    for j, s in enumerate(new_held):
        held.extend(prompts_for(s, heldout_forms, off + j))
    train = []
    for i, s in old_train:
        train.extend(prompts_for(s, train_forms, i))
    for j, s in enumerate(new_train):
        train.extend(prompts_for(s, train_forms, off + len(new_held) + j))

    leaks = leaked_lines([s for _, s in old_train] + new_train,
                         [s for _, s in old_held] + new_held)
    info = {"train_songs": len(old_train) + len(new_train),
            "heldout_songs": len(old_held) + len(new_held),
            "n_old_heldout_prompts": n_old_held, "leaks": leaks,
            "heldout_titles": [s["title"] for _, s in old_held] + [s["title"] for s in new_held]}
    return train, held, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", default="configs/lyrics_extra.json")
    ap.add_argument("--out_dir", default="configs")
    ap.add_argument("--suffix", default="_v2")
    ap.add_argument("--train_forms", default="ABA,ABAB,AABA",
                    help="ABABCB is left out of training: its last chorus falls outside YuE's context")
    ap.add_argument("--heldout_forms", default="ABA,ABAB,AABA,ABABCB",
                    help="forms for NEW held-out songs (the original 12 prompts stay as they are)")
    ap.add_argument("--n_heldout_new", type=int, default=0,
                    help="extra sets WITHOUT a 'split' field to move to held-out (seeded shuffle)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_seeds", type=int, default=6, help="only for the cost estimate")
    ap.add_argument("--min_per_song", type=float, default=6.0,
                    help="GPU minutes per song, only for the cost estimate (~6 for 45 s songs)")
    args = ap.parse_args()

    base = load_base()
    extra = json.load(open(args.extra)) if args.extra and os.path.exists(args.extra) else []
    if not extra:
        print(f"[warn] no extra lyric sets ({args.extra}); only the original 12 songs")
    try:
        train, held, info = build(base, extra, args.train_forms.split(","),
                                  args.heldout_forms.split(","), args.n_heldout_new, args.seed)
    except ValueError as e:
        sys.exit(str(e))

    # the first prompts of the held-out file must equal the old file, or old CSVs mis-pair
    old_path = os.path.join(args.out_dir, "prompts_heldout.json")
    if os.path.exists(old_path):
        old = json.load(open(old_path))
        same = old == held[:len(old)]
        print(f"[check] first {len(old)} held-out prompts "
              + ("match prompts_heldout.json: old eval CSVs still pair by prompt_index"
                 if same else "DIFFER from prompts_heldout.json: do not pair old CSVs with new runs"))
    if info["leaks"]:
        print(f"[warn] {len(info['leaks'])} lyric lines shared between train and held-out songs:")
        for t, h, ln in info["leaks"][:10]:
            print(f"   {t!r} / {h!r}: {ln!r}")

    os.makedirs(args.out_dir, exist_ok=True)
    for name, ps in ((f"prompts_train{args.suffix}.json", train),
                     (f"prompts_heldout{args.suffix}.json", held)):
        with open(os.path.join(args.out_dir, name), "w") as f:
            json.dump(ps, f, indent=1)
        forms = {}
        for p in ps:
            forms[p["target_form"]] = forms.get(p["target_form"], 0) + 1
        print(f"{name}: {len(ps)} prompts  {forms}")
    print(f"songs: {info['train_songs']} train, {info['heldout_songs']} held-out "
          f"({', '.join(info['heldout_titles'])})")
    n = len(train) * args.n_seeds
    print(f"\npool estimate: {len(train)} prompts x {args.n_seeds} seeds = {n} songs, "
          f"~{n * args.min_per_song / 60:.0f} GPU-hours at {args.min_per_song:g} min/song")
    print(f"held-out eval with 4 seeds: {len(held) * 4} songs per model "
          f"(~{len(held) * 4 * args.min_per_song / 60:.0f} GPU-hours)")


if __name__ == "__main__":
    main()
