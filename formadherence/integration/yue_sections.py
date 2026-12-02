"""Where each lyric section starts in a YuE song -- known from generation, so
the reward needs no segmentation.

How YuE builds a song (stage 1, inference/infer.py): it generates one lyric
section at a time. Each section's audio tokens sit between <SOA> and <EOA>,
interleaved vocal/instrumental (2 tokens per frame) at 50 frames per second
(xcodec), optionally led by a separator token (32016). After the loop the
per-section codes are concatenated, and stage 2 and the decoders keep the
length. So section k starts at (frames of sections 0..k-1) / 50 seconds.

scripts/patch_yue_infer.py makes infer.py write those per-section frame counts
to <output_dir>/segments.json; YuEGenerator (in-process, for RL) computes them
from its own stage-1 ids with segment_frames_from_ids().
"""

from __future__ import annotations

import json
import os

import numpy as np

XCODEC_TPS = 50          # xcodec frames per second
SEP_ID = 32016           # codectool.sep_ids[0] in YuE's stage-1 vocabulary


def segment_frames_from_ids(ids, soa_id: int, eoa_id: int, sep_id: int = SEP_ID,
                            skip_first: bool = False) -> list[int]:
    """Frames per generated section from YuE's stage-1 raw output ids, using
    the same extraction as infer.py: tokens between each <SOA>/<EOA> pair, a
    leading separator dropped, cut to an even length, two tokens per frame.
    skip_first: the first pair is an audio prompt (ICL mode), not a section."""
    ids = np.asarray(ids)
    soa = np.where(ids == soa_id)[0]
    eoa = np.where(ids == eoa_id)[0]
    if len(soa) != len(eoa):
        raise ValueError(f"unpaired <SOA>/<EOA>: {len(soa)} vs {len(eoa)}")
    frames = []
    for i in range(1 if skip_first else 0, len(soa)):
        codec = ids[soa[i] + 1:eoa[i]]
        if len(codec) and codec[0] == sep_id:
            codec = codec[1:]
        frames.append(int(len(codec) // 2))
    return frames


def section_starts_s(segment_frames, tps: float = XCODEC_TPS) -> list[float]:
    """Start time (s) of every section, the first at 0."""
    f = np.concatenate([[0], np.cumsum(segment_frames)[:-1]]) if len(segment_frames) else []
    return [float(x) / tps for x in f]


def starts_to_boundaries(starts_s, frame_rate: float, n_frames: int) -> list[int]:
    """Section starts (s) -> the metric's interior boundary frames."""
    b = [int(round(t * frame_rate)) for t in list(starts_s)[1:]]
    out = []
    for x in b:
        x = min(max(x, 1), n_frames - 1)
        if not out or x > out[-1]:
            out.append(x)
    return out


def read_segments_json(run_dir: str):
    """segments.json written by the patched infer.py (searched recursively
    under run_dir) -> dict with segment_frames, section_starts_s, or None."""
    hits = []
    for dp, _, fns in os.walk(run_dir):
        if "segments.json" in fns:
            hits.append(os.path.join(dp, "segments.json"))
    if not hits:
        return None
    with open(max(hits, key=os.path.getmtime)) as f:
        d = json.load(f)
    frames = [int(x) for x in d["segment_frames"]]
    tps = float(d.get("tps", XCODEC_TPS))
    d["section_starts_s"] = section_starts_s(frames, tps)
    d["duration_s"] = float(sum(frames)) / tps
    return d
