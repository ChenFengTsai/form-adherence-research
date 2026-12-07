"""best_of_n.py, make_prompt_set_v2.py, make_shards.py (CPU only)."""

import csv
import importlib.util
import json
import os
import subprocess
import sys
from itertools import combinations

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bon = _load("best_of_n")
mps = _load("make_prompt_set_v2")
shards = _load("make_shards")


def brute_best(reward, value, n):
    picks = [value[max(c, key=lambda i: reward[i])] for c in combinations(range(len(reward)), n)]
    return float(np.mean(picks))


@pytest.mark.parametrize("k", [2, 5, 8])
def test_expected_best_matches_brute_force(k):
    rng = np.random.default_rng(k)
    r, v = rng.random(k), rng.random(k)
    for n in range(1, k + 1):
        assert bon.expected_best(r, v, n) == pytest.approx(brute_best(r, v, n))
    assert bon.expected_best(r, v, 1) == pytest.approx(v.mean())
    assert bon.expected_best(r, v, k) == pytest.approx(v[np.argmax(r)])
    assert bon.expected_best(r, v, k + 1) is None


def test_best_of_n_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    rows, corpus = [], []
    for p in range(6):
        for s in range(6):
            f = str(tmp_path / f"p{p}_s{s}.wav")
            open(f, "wb").write(b"RIFF")
            forced = s % 3 == 0
            rew = 0.6 + 0.05 * rng.standard_normal() - (0.1 if forced else 0.0)
            rows.append({"file": f, "form": "ABA" if p < 3 else "ABAB", "prompt_index": p,
                         "seed": s, "reward": rew, "overall": rew - 0.4,
                         "own_beats_all_wrong": rew > 0.6, "reward_D": rew, "reward_S": rew,
                         "reward_V": 1.0})
            corpus.append({"audio": f, "forced_eoa": [False, forced, False],
                           "truncated_sections": [], "prompt_index": p, "seed": s})
    sc = tmp_path / "s.csv"
    with open(sc, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cj = tmp_path / "c.json"
    cj.write_text(json.dumps(corpus))
    out = tmp_path / "bon.json"
    res = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "best_of_n.py"),
                          "--scores", str(sc), "--corpus", str(cj), "--save_json", str(out),
                          "--listen_out", str(tmp_path / "listen")],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    s = json.load(open(out))
    g = s["groups"]["all"]["reward"]
    assert g[str(6)]["gain"] > 0 and g[str(6)]["share_prompts_up"] == 1.0
    assert s["_forced"]["diff"] < -0.05                     # forced ends cost reward here
    pairs = list(csv.DictReader(open(tmp_path / "listen" / "pairs.csv")))
    key = list(csv.DictReader(open(tmp_path / "listen" / "key_DO_NOT_SHARE.csv")))
    assert len(pairs) == len(key) == 6
    assert all(os.path.exists(tmp_path / "listen" / p["audio_A"]) for p in pairs)
    assert "reward" not in pairs[0]                          # no answer in the rater file


def test_prompt_set_keeps_old_heldout_numbering_and_validates():
    base = mps.load_base()
    extra = json.load(open(os.path.join(ROOT, "configs", "lyrics_extra.json")))
    train, held, info = mps.build(base, extra, ["ABA", "ABAB", "AABA"],
                                  ["ABA", "ABAB", "AABA", "ABABCB"])
    old = []
    for i, s in enumerate(base.SONGS):
        if s["title"] in base.HELD_OUT:
            old.extend(base.prompts_for(s, i))
    assert held[:len(old)] == old
    assert not info["leaks"]
    assert {p["song"] for p in train}.isdisjoint({p["song"] for p in held})
    assert all(p["target_form"] != "ABABCB" for p in train)
    bad = dict(extra[0], title="new one", verses=extra[0]["verses"][:2])
    with pytest.raises(ValueError, match="3 verses"):
        mps.build(base, [bad], ["ABA"], ["ABA"])
    bad = dict(extra[0], title="x", chorus="[chorus] one\ntwo\nthree\nfour")
    with pytest.raises(ValueError, match="no \\["):
        mps.build(base, [bad], ["ABA"], ["ABA"])


def test_split_ranges_cover_all_prompts():
    for n, w in ((93, [1, 1, 0.5]), (52, [1, 1, 1]), (5, [1, 1, 1, 1, 1, 1])):
        r = shards.split_ranges(n, w)
        covered = [i for lo, hi in r for i in range(lo, hi + 1)]
        assert covered == list(range(n))
