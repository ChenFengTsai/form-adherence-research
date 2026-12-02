#!/usr/bin/env python
"""Patch YuE's inference/infer.py so every run records where each lyric
section starts (needed for the RL reward and for scoring generated songs
without segmentation), and optionally fix the dropped last section.

What it changes (a backup is kept as infer.py.orig; running twice is safe):

1. segments.json -- right before infer.py joins the per-section codes
   (`vocals = np.concatenate(vocals, ...)`), it writes the number of frames of
   every section to <output_dir>/segments.json. Section k then starts at
   sum(frames[:k]) / 50 s.

2. --fix_last_section -- in the YuE versions we checked,
       run_n_segments = min(args.run_n_segments+1, len(lyrics))
   with a loop over prompt_texts[:run_n_segments] that skips index 0 (the
   instruction) generates only len(lyrics)-1 sections when asked for all of
   them: the LAST lyric section is never generated. This changes len(lyrics)
   to len(lyrics)+1 so all of them are. segments.json shows the count, so you
   can check before and after.

    python scripts/patch_yue_infer.py --infer external/YuE/inference/infer.py --dry_run
    python scripts/patch_yue_infer.py --infer external/YuE/inference/infer.py --fix_last_section

If an anchor line is not found, nothing is written and the script says which
one -- send me that infer.py then.
"""

import argparse
import difflib
import os
import re
import shutil
import sys

MARK = "# [form-adherence patch]"


def patch_text(src: str, fix_last_section: bool):
    lines = src.splitlines(keepends=True)
    notes = []
    if MARK in src:
        return src, ["already patched -- nothing to do"]

    # 1. save per-section frame counts before the codes are joined
    idx = next((i for i, l in enumerate(lines)
                if re.search(r"^\s*vocals\s*=\s*np\.concatenate\(\s*vocals", l)), None)
    if idx is None:
        raise SystemExit("anchor not found: a line `vocals = np.concatenate(vocals, ...)`. "
                         "Send me your infer.py.")
    indent = re.match(r"^(\s*)", lines[idx]).group(1)
    block = [
        f"{indent}{MARK} per-section frame counts -> segments.json\n",
        f"{indent}import json as _fa_json\n",
        f"{indent}_fa_frames = [int(_v.shape[-1]) for _v in vocals]\n",
        f"{indent}with open(os.path.join(args.output_dir, 'segments.json'), 'w') as _fa_f:\n",
        f"{indent}    _fa_json.dump({{'segment_frames': _fa_frames, 'tps': 50, "
        f"'run_n_segments_arg': args.run_n_segments}}, _fa_f)\n",
    ]
    lines[idx:idx] = block
    notes.append(f"segments.json is written before line {idx + 1}: {lines[idx + len(block)].strip()}")

    # 2. optional: generate the last lyric section too
    if fix_last_section:
        pat = re.compile(r"(run_n_segments\s*=\s*min\(\s*args\.run_n_segments\s*\+\s*1\s*,\s*"
                         r"len\(\s*lyrics\s*\))(\s*\))")
        hit = [i for i, l in enumerate(lines) if pat.search(l)]
        if not hit:
            raise SystemExit("anchor not found: `run_n_segments = min(args.run_n_segments+1, "
                             "len(lyrics))` -- your version may already differ. Rerun without "
                             "--fix_last_section, check segments.json, and send me infer.py.")
        for i in hit:
            lines[i] = pat.sub(r"\1+1\2", lines[i]).rstrip("\n") + f"  {MARK} last section\n"
            notes.append(f"line {i + 1}: now generates every lyric section: {lines[i].strip()}")
    if not re.search(r"^\s*import os\b|^\s*import .*\bos\b", src, re.M):
        lines.insert(0, f"import os  {MARK}\n")
        notes.append("added `import os`")
    return "".join(lines), notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer", required=True, help="path to YuE/inference/infer.py")
    ap.add_argument("--fix_last_section", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="print the diff, write nothing")
    args = ap.parse_args()
    with open(args.infer) as f:
        src = f.read()
    new, notes = patch_text(src, args.fix_last_section)
    for n in notes:
        print(f"[patch] {n}")
    if new == src:
        return
    if args.dry_run:
        sys.stdout.writelines(difflib.unified_diff(src.splitlines(True), new.splitlines(True),
                                                   "infer.py", "infer.py (patched)"))
        return
    bak = args.infer + ".orig"
    if not os.path.exists(bak):
        shutil.copyfile(args.infer, bak)
    with open(args.infer, "w") as f:
        f.write(new)
    print(f"[done] patched {args.infer} (original kept as {bak})")


if __name__ == "__main__":
    main()
