#!/usr/bin/env python
"""Run SongFormer on every song of a manifest and cache, per song:
  <out_dir>/<id>.npz   its frame-level boundary logits (about 8.3 per second)
  <out_dir>/<id>.json  its own segmentation [{start, end, label}, ...]
scripts/diagnose_segmentation.py and scripts/validate_human.py read the cache
(--songformer_dir), so this is the only step that needs SongFormer installed.

Runs in your MAIN environment. Do NOT install SongFormer's requirements.txt
there: it is their whole training setup and pins torch 2.4.0, transformers
4.51.1 and numpy 1.25. Inference needs only a few extra packages:

    pip install --dry-run muq x-transformers ema-pytorch loguru omegaconf einops
    #   ^ lists what pip would change. If it would replace torch, transformers or
    #     numpy, install that one package with --no-deps instead.
    pip install muq x-transformers ema-pytorch loguru omegaconf einops
    python scripts/songformer_extract.py --check_env     # names anything missing

    python scripts/songformer_extract.py \
        --manifest data/msa/songformbench_manifest.json \
        --out_dir $DATA/cache/songformer --device cuda:0
    # first try a few songs:  --limit 3

msaf is not needed: SongFormer imports it only for its evaluation function,
which inference never calls, so a placeholder is used when it is missing.

Model: ASLP-lab/SongFormer from the Hugging Face Hub, loaded with
AutoModel.from_pretrained(trust_remote_code=True) as its model card shows.
It returns only the post-processed segments; the boundary logits are taken by
wrapping its postprocess_functional_structure() call, so nothing in the model
is changed.

Known issue handled here: its window loop can hang when the audio length is
just past a multiple of its window hop (a tail of <= 1024 samples is skipped
without advancing). Such songs are padded with < 0.1 s of silence.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

SR = 24000


# ---- pure helpers (tested without SongFormer) ------------------------------

def pad_against_hang(y, hop_s, sr=SR, tail=1024):
    """Pad so that no window starts with <= `tail` samples left (or exactly at
    the end), which makes SongFormer's loop spin forever."""
    hop = int(round(hop_s * sr))
    if hop <= 0 or len(y) <= hop:
        return y
    r = len(y) % hop
    if r <= 2 * tail:
        y = np.concatenate([y, np.zeros(2 * tail + 1 - r, dtype=y.dtype)])
    return y


def as_1d(x):
    """Tensor / array of boundary logits -> 1-D float32 numpy array."""
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    a = np.squeeze(np.asarray(x, dtype=np.float32))
    if a.ndim == 2:            # (frames, k): keep the last column (positive class)
        a = a[:, -1] if a.shape[1] <= 2 else a[0]
    if a.ndim != 1:
        raise ValueError(f"unexpected boundary logits shape {np.shape(x)}")
    return a


REQUIRED = ("torch", "transformers", "librosa", "muq", "ema_pytorch", "omegaconf",
            "loguru", "safetensors", "x_transformers", "einops", "scipy", "tqdm")
PIP_NAME = {"ema_pytorch": "ema-pytorch", "x_transformers": "x-transformers"}


def stub_msaf():
    """SongFormer's model.py does `from msaf.eval import compute_results`, used
    only for evaluation. Install a placeholder if msaf is not importable.
    Returns True if the placeholder was installed."""
    import types
    try:
        import msaf.eval  # noqa: F401
        return False
    except Exception:
        pass

    def compute_results(*a, **k):
        raise NotImplementedError("msaf placeholder: evaluation is not used here")
    m = types.ModuleType("msaf")
    ev = types.ModuleType("msaf.eval")
    ev.compute_results = compute_results
    m.eval = ev
    sys.modules["msaf"] = m
    sys.modules["msaf.eval"] = ev
    return True


def local_module_names(model_dir):
    """Top-level module names that live inside the downloaded model folder
    (model.py, musicfm/, ...). SongFormer imports them as plain modules."""
    names = set()
    for fn in os.listdir(model_dir):
        p = os.path.join(model_dir, fn)
        if fn.endswith(".py"):
            names.add(fn[:-3])
        elif os.path.isdir(p) and not fn.startswith("."):
            names.add(fn)
    return names


def preflight(model_dir):
    """Say exactly what is missing, instead of transformers' misleading
    'requires the following packages ...: model'."""
    import importlib
    import traceback
    env = os.environ.get("CONDA_DEFAULT_ENV", "?")
    print(f"[env] python {sys.version.split()[0]}, conda env '{env}'", flush=True)
    if sys.version_info[:2] != (3, 10):
        print("[env] note: SongFormer was tested on Python 3.10; other versions "
              "usually work for inference", flush=True)
    missing, pipnames = [], []
    for pkg in REQUIRED:
        try:
            importlib.import_module(pkg)
        except Exception as e:
            missing.append(f"{pkg} ({type(e).__name__}: {e})")
            pipnames.append(PIP_NAME.get(pkg, pkg))
    if missing:
        raise SystemExit("[env] missing packages in this environment:\n  " +
                         "\n  ".join(missing) +
                         "\nInstall them here (check what would change first):\n"
                         f"  pip install --dry-run {' '.join(pipnames)}\n"
                         f"  pip install {' '.join(pipnames)}")
    if stub_msaf():
        print("[env] msaf not installed: using a placeholder (inference never "
              "calls it)", flush=True)
    for name in ("model", "configuration_songformer"):
        if os.path.exists(os.path.join(model_dir, f"{name}.py")):
            try:
                importlib.import_module(name)
            except Exception:
                raise SystemExit(f"[env] SongFormer's own module '{name}.py' failed to "
                                 f"import -- the real error:\n{traceback.format_exc()}")


def skip_local_modules_in_import_check(model_dir):
    """transformers checks every import in the remote code as if it were a pip
    package; SongFormer's own files (model.py, ...) are not. Drop them from the
    check -- they are importable because model_dir is on sys.path."""
    try:
        import transformers.dynamic_module_utils as dmu
    except Exception:
        return
    local = local_module_names(model_dir)
    orig = dmu.get_imports
    dmu.get_imports = lambda f: [m for m in orig(f) if m.split(".")[0] not in local]


def track_id(entry):
    for k in ("salami_id", "id"):
        if entry.get(k) not in (None, ""):
            return str(entry[k])
    return os.path.splitext(os.path.basename(entry.get("audio") or entry["emb"]))[0]


def load_entries(manifest):
    out = []
    for p in manifest.split(","):
        with open(p.strip()) as f:
            out += json.load(f)
    return out


# ---- main ------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="", help="one or more, comma-separated")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--check_env", action="store_true",
                    help="check packages and SongFormer's own modules import, then exit")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--model_dir", default="", help="local copy of ASLP-lab/SongFormer")
    ap.add_argument("--audio_dir", default="",
                    help="only if manifest entries lack an 'audio' path: <audio_dir>/<id>.*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if not args.check_env and (not args.manifest or not args.out_dir):
        raise SystemExit("--manifest and --out_dir are required (or use --check_env)")

    if args.model_dir:
        local_dir = args.model_dir
    else:
        from huggingface_hub import snapshot_download
        local_dir = snapshot_download(repo_id="ASLP-lab/SongFormer", repo_type="model",
                                      ignore_patterns=["SongFormer.pt", "SongFormer.safetensors"])
    sys.path.insert(0, local_dir)
    os.environ["SONGFORMER_LOCAL_DIR"] = local_dir
    preflight(local_dir)
    skip_local_modules_in_import_check(local_dir)
    if args.check_env:
        print("[env] OK: every package and SongFormer module imports in this environment")
        return
    import librosa
    import torch
    from transformers import AutoModel
    print(f"[model] loading SongFormer from {local_dir}", flush=True)
    model = AutoModel.from_pretrained(local_dir, trust_remote_code=True, low_cpu_mem_usage=False)
    model.to(args.device).eval()

    mod = sys.modules[type(model).__module__]
    captured = {}
    orig = mod.postprocess_functional_structure

    def capture(logits, config, *a, **k):
        captured["logits"] = logits
        return orig(logits, config, *a, **k)

    mod.postprocess_functional_structure = capture
    fps = float(getattr(mod, "AFTER_DOWNSAMPLING_FRAME_RATES", 25 / 3))
    hop_s = float(getattr(model.config, "hop_size", 420))
    print(f"[model] boundary frames {fps:.3f}/s, window hop {hop_s:g} s", flush=True)

    audio_idx = {}
    if args.audio_dir:
        for fn in os.listdir(args.audio_dir):
            audio_idx.setdefault(os.path.splitext(fn)[0], os.path.join(args.audio_dir, fn))
    entries = load_entries(args.manifest)
    if args.limit:
        entries = entries[:args.limit]
    os.makedirs(args.out_dir, exist_ok=True)
    t0, done, shown = time.time(), 0, False
    for k, e in enumerate(entries, 1):
        tid = track_id(e)
        npz = os.path.join(args.out_dir, f"{tid}.npz")
        if os.path.exists(npz) and not args.overwrite:
            continue
        path = e.get("audio") or audio_idx.get(tid)
        if not path or not os.path.exists(path):
            print(f"[skip] {tid}: no audio", flush=True)
            continue
        y, _ = librosa.load(path, sr=SR, mono=True)
        dur = len(y) / SR
        y = pad_against_hang(y.astype(np.float32), hop_s)
        captured.clear()
        with torch.no_grad():
            segs = model(y)
        if "logits" not in captured or "boundary_logits" not in captured["logits"]:
            raise SystemExit("could not capture SongFormer's boundary logits "
                             "(its code changed?) -- send me this message")
        raw = captured["logits"]["boundary_logits"]
        b = as_1d(raw)[:int(np.ceil(dur * fps)) + 1]
        if not shown:
            print(f"[check] {tid}: raw boundary logits shape {tuple(np.shape(raw))} -> "
                  f"{len(b)} frames for {dur:.1f} s; own segmentation has {len(segs)} "
                  f"sections", flush=True)
            shown = True
        segs = [{"start": float(s["start"]), "end": float(s["end"]), "label": str(s["label"])}
                for s in segs]
        np.savez(npz, boundary=b, fps=fps, duration_s=dur)
        with open(os.path.join(args.out_dir, f"{tid}.json"), "w") as f:
            json.dump(segs, f)
        done += 1
        if done % 10 == 0 or k == len(entries):
            print(f"  {k}/{len(entries)} songs ({time.time() - t0:.0f}s)", flush=True)
    print(f"[done] {done} new songs in {args.out_dir}")


if __name__ == "__main__":
    main()
