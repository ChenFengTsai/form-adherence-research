#!/usr/bin/env python
"""Did the LoRA adapters learn a direction, or just wander? CPU only.

For each saved adapter (runs/rl/adapter_stepN) this computes the total weight
change it adds to the model, dW = (alpha/r) * B @ A summed over all adapted
layers, and between consecutive checkpoints:
  * the size of the change from the previous checkpoint
  * the cosine between consecutive changes: near 0 = a random walk (the
    gradient is mostly noise); clearly positive = a consistent direction.
A random walk grows ||dW|| like sqrt(steps); a consistent direction like steps.

    python scripts/inspect_adapters.py runs/rl
"""

import glob
import json
import os
import re
import sys

import numpy as np


def load(d):
    from safetensors.numpy import load_file
    w = load_file(os.path.join(d, "adapter_model.safetensors"))
    cfg = json.load(open(os.path.join(d, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    mods = {}
    for k, v in w.items():
        m = re.match(r"(.*)\.lora_([AB])\.weight$", k)
        if m:
            mods.setdefault(m.group(1), {})[m.group(2)] = v.astype(np.float64)
    return {k: (scale * v["B"], v["A"]) for k, v in mods.items()}


def inner(x, y):
    """<B1 A1, B2 A2>_F summed over modules, without forming the matrices."""
    s = 0.0
    for k in x:
        b1, a1 = x[k]
        b2, a2 = y[k]
        s += np.trace((b1.T @ b2) @ (a2 @ a1.T))
    return s


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "runs/rl"
    dirs = sorted(glob.glob(os.path.join(root, "adapter_step*")),
                  key=lambda d: int(re.findall(r"\d+", os.path.basename(d))[-1]))
    if not dirs:
        sys.exit(f"no adapter_step* folders in {root}")
    ws = [load(d) for d in dirs]
    steps = [int(re.findall(r"\d+", os.path.basename(d))[-1]) for d in dirs]
    norms = [np.sqrt(max(inner(w, w), 0)) for w in ws]
    print(f"{'step':>5} {'||dW||':>10} {'change from prev':>17} {'cos(prev change, this change)':>30}")
    prev_inc = None
    for i, (st, w) in enumerate(zip(steps, ws)):
        if i == 0:
            print(f"{st:5d} {norms[0]:10.4f} {norms[0]:17.4f} {'':>30}")
            continue
        # increment = w_i - w_{i-1}; its norm and inner products via expansion
        n2 = inner(w, w) - 2 * inner(w, ws[i - 1]) + inner(ws[i - 1], ws[i - 1])
        inc_norm = np.sqrt(max(n2, 0))
        cos = ""
        if i >= 2:
            a, b, c = ws[i - 2], ws[i - 1], w
            # <b - a, c - b>
            dot = inner(b, c) - inner(b, b) - inner(a, c) + inner(a, b)
            prev_norm = np.sqrt(max(inner(b, b) - 2 * inner(a, b) + inner(a, a), 0))
            cos = f"{dot / (prev_norm * inc_norm + 1e-12):30.3f}"
        print(f"{st:5d} {norms[i]:10.4f} {inc_norm:17.4f} {cos}")
    if len(steps) >= 2:
        growth = np.log(norms[-1] / norms[0]) / np.log(steps[-1] / steps[0])
        print(f"\n||dW|| grows like steps^{growth:.2f}  (0.5 = random walk, 1.0 = steady direction)")


if __name__ == "__main__":
    main()
