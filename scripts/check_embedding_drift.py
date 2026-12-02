#!/usr/bin/env python
"""Do embeddings extracted NOW match the cached ones your calibration used?

A package change (transformers, torch, encodec) can shift CLAP/EnCodec
embeddings slightly, and then generated songs would be scored in a different
space than configs/eval_sfb.json was calibrated in. This re-extracts a few
manifest songs into a temporary folder and compares them with the cache.

    python scripts/check_embedding_drift.py --manifest $M --cache_dir $DATA/cache/embeddings --n 3

Per song: frame-wise cosine similarity between old and new (1.000 = same).
Above 0.999 is the same space; below ~0.99 tell me before scoring.
"""

import argparse
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from formadherence.audio_io import EmbeddingCache, add_extractor_args, spec_from_args  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache_dir", default="cache/embeddings")
    ap.add_argument("--n", type=int, default=3)
    add_extractor_args(ap)
    args = ap.parse_args()
    spec = spec_from_args(args)
    with open(args.manifest) as f:
        songs = json.load(f)
    old = EmbeddingCache(args.cache_dir, spec)
    cached = [s for s in songs if os.path.exists(old.path_for(s["audio"]))][:args.n]
    if not cached:
        sys.exit(f"none of the manifest's songs are cached in {args.cache_dir} with these "
                 "extractor settings -- pass the --cache_dir (and extractor flags) you used")
    with tempfile.TemporaryDirectory() as tmp:
        new = EmbeddingCache(tmp, spec)
        worst = 1.0
        for s in cached:
            a = np.load(old.path_for(s["audio"]))
            b, _ = new.get(s["audio"])
            n = min(len(a), len(b))
            a, b = a[:n], b[:n]
            cos = np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
            worst = min(worst, float(cos.min()))
            print(f"{os.path.basename(s['audio'])[:50]:50} frames {len(a)} | cosine mean "
                  f"{cos.mean():.4f} min {cos.min():.4f}")
    print("[same space]" if worst > 0.999 else
          "[small drift]" if worst > 0.99 else "[DRIFT] embeddings changed -- tell me before scoring")


if __name__ == "__main__":
    main()
