"""Read SongFormer outputs cached by scripts/songformer_extract.py and turn its
frame-level boundary scores into cuts.

SongFormer (ASLP-lab) is a supervised music-structure model. It is trained on
SongFormDB; its authors checked by audio fingerprint that SongFormBench songs
are not in its training data, so testing it on SongFormBench is fair.

Two ways to use it:
  own segmentation   SongFormer decides how many sections there are
                     (its post-processed output)
  count from form    the K-1 strongest peaks of its boundary score, where K is
                     the number of sections the target form asks for -- the
                     same contract as Foote in the metric, so the cuts depend on
                     the form's LENGTH only, never on its letters.

Cache layout (one pair per song, named by the manifest id):
  <dir>/<id>.npz   boundary (raw logits, 1-D), fps, duration_s
  <dir>/<id>.json  SongFormer's own segments [{start, end, label}, ...]
"""

from __future__ import annotations

import json
import os

import numpy as np

from .segmentation import _peaks


def load(cache_dir: str, track: str):
    """-> (boundary probability curve, fps, duration_s, own_segments) or None."""
    p = os.path.join(cache_dir, f"{track}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    curve = 1.0 / (1.0 + np.exp(-np.asarray(z["boundary"], dtype=np.float64)))
    fps = float(z["fps"])
    dur = float(z["duration_s"])
    segs = []
    j = os.path.join(cache_dir, f"{track}.json")
    if os.path.exists(j):
        with open(j) as f:
            segs = json.load(f)
    return curve, fps, dur, segs


SILENCE_LABELS = ("silence", "end")


def mask_silence(curve, fps: float, segments, tol_s: float = 1.0):
    """Remove SongFormer boundary evidence where it marks silence, the same way
    the manifest builder merged annotated silence: into the previous section,
    or into the next one when the song starts with silence. So for every
    segment SongFormer labels silence, its START boundary is masked (its END if
    it is the first segment). Returns (masked curve, number of boundaries masked)."""
    c = np.asarray(curve, dtype=np.float64).copy()
    times = silence_times(segments)
    for t in times:
        lo, hi = int(max(0, (t - tol_s) * fps)), int(min(len(c), (t + tol_s) * fps + 1))
        if hi > lo:
            c[lo:hi] = 0.0
    return c, len(times)


def silence_times(segments):
    """Boundary times that the silence rule removes (see mask_silence)."""
    segs = sorted(segments, key=lambda s: float(s["start"]))
    out = []
    for k, sg in enumerate(segs):
        if str(sg.get("label", "")).lower() in SILENCE_LABELS:
            out.append(float(sg["end"]) if k == 0 else float(sg["start"]))
    return out


def drop_near(times, remove, tol_s: float = 1.0):
    return [t for t in times if all(abs(t - r) > tol_s for r in remove)]


def combine_with_novelty(curve, fps: float, novelty, frame_rate: float,
                         alpha: float = 0.5):
    """(1 - alpha) x SongFormer boundary probability + alpha x Foote novelty.

    Foote novelty (from the metric's own embeddings, at frame_rate) is scaled
    to 0..1 by its 99th percentile and interpolated onto SongFormer's grid.
    Where both agree a boundary gets stronger; a strong Foote change can fill
    a spot where SongFormer is flat. Same contract afterwards: the strongest
    peaks / most plausible cut sets, count from the form."""
    c = np.asarray(curve, dtype=np.float64)
    nov = np.clip(np.asarray(novelty, dtype=np.float64), 0, None)
    pos = nov[nov > 0]
    hi = float(np.percentile(pos, 99)) if len(pos) else 1.0
    n = np.clip(nov / max(hi, 1e-12), 0, 1)
    t = np.arange(len(c)) / fps
    ni = np.interp(t, np.arange(len(n)) / frame_rate, n, left=0.0, right=0.0)
    return (1 - alpha) * c + alpha * ni


def own_boundaries_s(segments, duration_s: float, edge_s: float = 0.5):
    """Interior cut times (s) of SongFormer's own segmentation."""
    out = sorted(float(s["start"]) for s in segments)
    return [t for t in out if edge_s < t < duration_s - edge_s]


def peak_boundaries_s(curve, fps: float, n: int, min_gap_s: float = 3.0,
                      edge_s: float = 1.0):
    """The n strongest boundary-score peaks, at least min_gap_s apart and not
    within edge_s of either end. Returns times in seconds (may be < n)."""
    c = np.asarray(curve, dtype=np.float64).copy()
    e = int(round(edge_s * fps))
    if e > 0:
        c[:e] = 0.0
        c[-e:] = 0.0
    idx = _peaks(c, n, max(1, int(round(min_gap_s * fps))))
    return [i / fps for i in idx]


def candidate_cut_sets(curve, fps: float, n: int, n_sets: int = 8, extra: int = 3,
                       min_gap_s: float = 3.0, edge_s: float = 1.0,
                       temperature: float = 1.0):
    """Several plausible sets of n cuts instead of one.

    Takes the n + extra strongest boundary peaks, considers every way of keeping
    n of them, ranks each set by the summed log-odds of the peaks it keeps
    (SongFormer's own confidence), and returns the n_sets best as
    [(times_s, weight), ...], weights = softmax(score / temperature), best first.
    Depends only on SongFormer's output, never on the form's letters, so every
    candidate form is scored on the same sets."""
    from itertools import combinations
    cand = peak_boundaries_s(curve, fps, n + extra, min_gap_s, edge_s)
    if len(cand) <= n:
        return [(cand, 1.0)]
    c = np.asarray(curve, dtype=np.float64)
    p = np.clip(c[[min(len(c) - 1, int(round(t * fps))) for t in cand]], 1e-6, 1 - 1e-6)
    lo = np.log(p / (1 - p))
    m, total = len(cand), float(lo.sum())
    scored = []
    for drop in combinations(range(m), m - n):
        scored.append((total - float(lo[list(drop)].sum()), drop))
    scored.sort(key=lambda x: -x[0])
    scored = scored[:max(1, n_sets)]
    sc = np.array([x[0] for x in scored])
    w = np.exp((sc - sc.max()) / max(temperature, 1e-9))
    w /= w.sum()
    out = []
    for (score, drop), wi in zip(scored, w):
        keep = [t for i, t in enumerate(cand) if i not in drop]
        out.append((keep, float(wi)))
    return out


def to_frames(times_s, frame_rate: float, n_frames: int):
    """Seconds -> sorted unique interior frame indices on the manifest grid."""
    b = sorted({int(round(t * frame_rate)) for t in times_s})
    return [x for x in b if 0 < x < n_frames]
