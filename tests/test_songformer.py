"""SongFormer boundary test: extraction (with a fake SongFormer), cache reading,
peak picking, and both evaluation scripts."""

import json
import os
import runpy
import sys
import types

import numpy as np
import pytest

from formadherence import songformer as sf

HERE = os.path.dirname(__file__)
EXTRACT = os.path.join(HERE, "..", "scripts", "songformer_extract.py")
FPS = 25 / 3


def _ext():
    return runpy.run_path(EXTRACT, run_name="sfx")


def test_pad_against_hang():
    pad = _ext()["pad_against_hang"]
    hop = 420 * 24000
    for n in (hop + 5, hop + 1024, 2 * hop, 2 * hop + 2000):
        y = pad(np.zeros(n, np.float32), 420)
        assert len(y) % hop > 2048                      # no tiny/empty last window
    y = np.zeros(hop + 50_000, np.float32)
    assert len(pad(y, 420)) == len(y)                   # long enough tail: untouched
    assert len(pad(np.zeros(1000, np.float32), 420)) == 1000


def test_as_1d_shapes():
    as_1d = _ext()["as_1d"]
    v = np.arange(10, dtype=np.float32)
    for x in (v, v[None], v[None, :, None], np.stack([-v, v], 1)):
        assert np.allclose(as_1d(x), v)

    class FakeTensor:
        def detach(self):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return v[None]
    assert np.allclose(as_1d(FakeTensor()), v)


def _curve(true_s, dur, rng, extra=()):
    n = int(np.ceil(dur * FPS))
    t = np.arange(n) / FPS
    logit = -4 + rng.normal(0, 0.3, n)
    for b in true_s:
        logit += 7 * np.exp(-0.5 * ((t - b) / 0.4) ** 2)
    for b in extra:                                     # weaker false peaks
        logit += 3 * np.exp(-0.5 * ((t - b) / 0.4) ** 2)
    return logit


def test_peaks_and_frames():
    rng = np.random.default_rng(0)
    true = [12.0, 40.0, 61.5, 90.0]
    c = 1 / (1 + np.exp(-_curve(true, 120, rng, extra=[25.0, 75.0])))
    got = sf.peak_boundaries_s(c, FPS, 4)
    assert max(abs(a - b) for a, b in zip(got, true)) < 0.3
    assert sf.to_frames(got, 2.0, 240) == [24, 80, 123, 180]
    assert sf.own_boundaries_s([{"start": 0.0}, {"start": 12.1}, {"start": 119.8}], 120) == [12.1]


def _write_cache(d, tid, true_s, dur, rng, own=None):
    np.savez(os.path.join(d, f"{tid}.npz"), boundary=_curve(true_s, dur, rng),
             fps=FPS, duration_s=dur)
    edges = [0.0] + list(own if own is not None else true_s) + [dur]
    with open(os.path.join(d, f"{tid}.json"), "w") as f:
        json.dump([{"start": a, "end": b, "label": "verse"} for a, b in zip(edges, edges[1:])], f)


def _manifest(tmp_path, n=8, with_cache=True):
    sys.path.insert(0, HERE)
    from test_form_aware import _song
    cache = tmp_path / "sf"
    cache.mkdir()
    rng = np.random.default_rng(1)
    forms = ["ABACAB", "AABBA", "ABABCB", "ABCBCA"]
    man = []
    for k in range(n):
        form = forms[k % 4]
        lens = list(np.random.default_rng(k).integers(24, 60, size=len(form)))
        E, ref = _song(form, lens, seed=k, bursts=True)
        p = tmp_path / f"s{k}.npy"
        np.save(p, E)
        man.append({"id": f"s{k}", "emb": str(p), "boundaries": [int(x) for x in ref],
                    "labels": list(form)})
        if with_cache and k != n - 1:                   # last song: no SongFormer output
            _write_cache(cache, f"s{k}", [r / 2.0 for r in ref], len(E) / 2.0, rng,
                         own=[r / 2.0 for r in ref][:-1])     # its own count: one short
    (tmp_path / "m.json").write_text(json.dumps(man))
    return tmp_path / "m.json", cache


def test_diagnose_segmentation_with_songformer(tmp_path, monkeypatch):
    mp, cache = _manifest(tmp_path)
    out = tmp_path / "seg.json"
    script = os.path.join(HERE, "..", "scripts", "diagnose_segmentation.py")
    monkeypatch.setattr(sys, "argv", [script, "--manifest", str(mp), "--limit", "0",
                                      "--kernels", "16", "--form_aware_weights", "",
                                      "--songformer_dir", str(cache), "--save_json", str(out)])
    runpy.run_path(script, run_name="__main__")
    r = json.load(open(out))
    assert r["n_songs"] == 7                                    # song without output skipped
    res = r["results"]
    assert res["songformer peaks, native 8.3 fps"]["f"]["0.5"] > 0.95
    assert res["songformer peaks (count from form)"]["f"]["3.0"] > 0.95
    assert 0.7 < res["songformer (own count)"]["f"]["3.0"] < 1.0   # missed one boundary


def test_validate_human_with_songformer(tmp_path, monkeypatch):
    from dataclasses import asdict
    from formadherence.config import FormAdherenceConfig
    mp, cache = _manifest(tmp_path)
    cfg = asdict(FormAdherenceConfig(ot_backend="mean"))
    cfg["axis_weights"] = list(cfg["axis_weights"])
    (tmp_path / "c.json").write_text(json.dumps({"metric": cfg}))
    out = tmp_path / "v.json"
    script = os.path.join(HERE, "..", "scripts", "validate_human.py")
    monkeypatch.setattr(sys, "argv", [script, "--manifest", str(mp), "--config",
                                      str(tmp_path / "c.json"), "--limit", "0", "--n_wrong", "3",
                                      "--margins", "0.05", "--songformer_dir", str(cache),
                                      "--jitter", "0.5,3", "--save_json", str(out)])
    runpy.run_path(script, run_name="__main__")
    full = json.load(open(out))
    r = full["results"]
    assert set(r) == {"annotated", "songformer", "jitter 0.5s", "jitter 3s"}
    assert len(full["songs"]) == 7                              # songs with SongFormer output
    sp = full["per_song_split"]["songformer"]
    assert sp["all within 3 s"]["songs"] >= 6 and sp["all within 3 s"]["f_3s"] == 1.0
    j = [x["conds"]["jitter 3s"] for x in full["songs"]]
    assert np.mean([x["f_3s"] for x in j]) < 1.0                # 3 s noise moves some cuts
    assert all(x["conds"]["annotated"]["f_0.5s"] == 1.0 for x in full["songs"])
    a = r["annotated"]["geometric margin=0.05"]
    s = r["songformer"]["geometric margin=0.05"]
    assert abs(a["pairwise"] - s["pairwise"]) < 0.05            # near-perfect cuts ~ annotated


def test_extract_with_fake_songformer(tmp_path, monkeypatch):
    """The real model hides its boundary logits; the script must capture them."""
    modname = "fake_modeling_songformer"
    fake_mod = types.ModuleType(modname)
    fake_mod.AFTER_DOWNSAMPLING_FRAME_RATES = FPS

    def postprocess_functional_structure(logits, config):
        return [{"label": "verse", "start": 0.0, "end": 5.0},
                {"label": "chorus", "start": 5.0, "end": 10.0}]
    fake_mod.postprocess_functional_structure = postprocess_functional_structure

    class FakeModel:
        config = types.SimpleNamespace(hop_size=420)

        def to(self, d):
            return self

        def eval(self):
            return self

        def __call__(self, y):
            n = int(np.ceil(len(y) / 24000 * FPS)) + 40          # longer than the song
            logits = {"boundary_logits": np.zeros((1, n, 1), np.float32),
                      "function_logits": np.zeros((1, n, 8), np.float32)}
            return sys.modules[modname].postprocess_functional_structure(logits, self.config)
    FakeModel.__module__ = modname
    monkeypatch.setitem(sys.modules, modname, fake_mod)

    tr = types.ModuleType("transformers")
    tr.AutoModel = types.SimpleNamespace(from_pretrained=lambda *a, **k: FakeModel())
    lb = types.ModuleType("librosa")
    lb.load = lambda p, sr, mono: (np.zeros(10 * sr, np.float32), sr)
    th = types.ModuleType("torch")

    class _NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    th.no_grad = _NoGrad
    for name, m in (("transformers", tr), ("librosa", lb), ("torch", th)):
        monkeypatch.setitem(sys.modules, name, m)
    for name in _ext()["REQUIRED"]:
        if name not in ("transformers", "librosa", "torch") and name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))

    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    (tmp_path / "m.json").write_text(json.dumps([{"id": "song1", "emb": "x.npy",
                                                   "audio": str(audio)}]))
    out = tmp_path / "cache"
    monkeypatch.setattr(sys, "argv", [EXTRACT, "--manifest", str(tmp_path / "m.json"),
                                      "--out_dir", str(out), "--model_dir", str(tmp_path),
                                      "--device", "cpu"])
    runpy.run_path(EXTRACT, run_name="__main__")
    curve, fps, dur, own = sf.load(str(out), "song1")
    assert dur == pytest.approx(10.0) and fps == pytest.approx(FPS)
    assert len(curve) == int(np.ceil(10 * FPS)) + 1               # trimmed to the song
    assert [s["label"] for s in own] == ["verse", "chorus"]


def test_preflight_names_the_real_problem(tmp_path, monkeypatch):
    ext = _ext()
    (tmp_path / "model.py").write_text("import not_a_real_package_xyz\n")
    (tmp_path / "musicfm").mkdir()
    assert {"model", "musicfm"} <= ext["local_module_names"](str(tmp_path))
    for name in ext["REQUIRED"]:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(SystemExit, match="not_a_real_package_xyz"):
        ext["preflight"](str(tmp_path))          # the real missing import, not "model"
    monkeypatch.delitem(sys.modules, "muq")
    monkeypatch.setitem(sys.modules, "muq", None)    # import muq -> ImportError
    with pytest.raises(SystemExit, match="muq"):
        ext["preflight"](str(tmp_path))


def test_import_check_skips_local_modules(tmp_path, monkeypatch):
    ext = _ext()
    (tmp_path / "model.py").write_text("")
    dmu = types.ModuleType("transformers.dynamic_module_utils")
    dmu.get_imports = lambda f: ["torch", "model", "musicfm.model.musicfm_25hz", "muq"]
    (tmp_path / "musicfm").mkdir()
    tr = types.ModuleType("transformers")
    tr.dynamic_module_utils = dmu
    monkeypatch.setitem(sys.modules, "transformers", tr)
    monkeypatch.setitem(sys.modules, "transformers.dynamic_module_utils", dmu)
    ext["skip_local_modules_in_import_check"](str(tmp_path))
    assert dmu.get_imports("x") == ["torch", "muq"]


def test_msaf_placeholder(monkeypatch):
    ext = _ext()
    import builtins
    real_import = builtins.__import__

    def no_msaf(name, *a, **k):
        if name.startswith("msaf"):
            raise ImportError("no msaf")
        return real_import(name, *a, **k)
    monkeypatch.delitem(sys.modules, "msaf", raising=False)
    monkeypatch.delitem(sys.modules, "msaf.eval", raising=False)
    monkeypatch.setattr(builtins, "__import__", no_msaf)
    assert ext["stub_msaf"]() is True
    monkeypatch.setattr(builtins, "__import__", real_import)
    from msaf.eval import compute_results
    with pytest.raises(NotImplementedError):
        compute_results()


def test_missing_package_message_gives_pip_names(tmp_path, monkeypatch):
    ext = _ext()
    for name in ext["REQUIRED"]:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "x_transformers", None)      # -> ImportError
    with pytest.raises(SystemExit, match="pip install x-transformers"):
        ext["preflight"](str(tmp_path))


def test_candidate_cut_sets_rank_and_weights():
    t = np.arange(int(120 * FPS)) / FPS
    lg = -6 + 0 * t
    for b, a in ((20, 8), (50, 8), (80, 3.0), (100, 5.0)):   # 80 = weak real, 100 = spurious
        lg = lg + a * np.exp(-0.5 * ((t - b) / 0.4) ** 2)
    c = 1 / (1 + np.exp(-lg))
    sets = sf.candidate_cut_sets(c, FPS, 3, n_sets=4)
    assert len(sets) >= 2 and abs(sum(w for _, w in sets) - 1) < 1e-9
    top = [round(x) for x in sets[0][0]]
    assert top == [20, 50, 100]                      # strongest peaks win the top set
    assert any([round(x) for x in s] == [20, 50, 80] for s, _ in sets)   # truth is a candidate
    assert sets[0][1] >= sets[1][1]
    flat = sf.candidate_cut_sets(c, FPS, 3, n_sets=4, temperature=1e6)
    assert max(w for _, w in flat) - min(w for _, w in flat) < 1e-3


def test_validate_human_songformer_sets(tmp_path, monkeypatch):
    from dataclasses import asdict
    from formadherence.config import FormAdherenceConfig
    mp, cache = _manifest(tmp_path)
    cfg = asdict(FormAdherenceConfig(ot_backend="mean"))
    cfg["axis_weights"] = list(cfg["axis_weights"])
    (tmp_path / "c.json").write_text(json.dumps({"metric": cfg}))
    out = tmp_path / "v.json"
    script = os.path.join(HERE, "..", "scripts", "validate_human.py")
    monkeypatch.setattr(sys, "argv", [script, "--manifest", str(mp), "--config",
                                      str(tmp_path / "c.json"), "--limit", "0", "--n_wrong", "3",
                                      "--margins", "0.05", "--songformer_dir", str(cache),
                                      "--songformer_sets", "4", "--save_json", str(out)])
    runpy.run_path(script, run_name="__main__")
    full = json.load(open(out))
    assert {"songformer", "songformer avg", "songformer max"} <= set(full["results"])
    for s in full["songs"]:
        c = s["conds"]
        assert c["songformer avg"]["any_set_within_3s"] >= c["songformer"]["all_within_3s"]
        assert 1 <= c["songformer avg"]["n_sets"] <= 4


def test_misses_diagnostic_finds_planted_failures(tmp_path, monkeypatch):
    """verse->pre-chorus boundaries get no SongFormer evidence, and a spare
    peak sits in the middle of the long final chorus: the report must say so."""
    raw = ["intro", "verse", "pre-chorus", "chorus", "verse", "pre-chorus", "chorus", "outro"]
    letters = list("ABCDBCDE")
    lens_s = [8, 20, 8, 20, 20, 8, 40, 10]
    rng = np.random.default_rng(0)
    cache = tmp_path / "sf"
    cache.mkdir()
    man = []
    for k in range(6):
        edges = np.cumsum([0] + lens_s)
        ref = [float(x) for x in edges[1:-1]]
        T = int(edges[-1] * 2)
        np.save(tmp_path / f"s{k}.npy", np.zeros((T, 4)))
        man.append({"id": f"s{k}", "emb": str(tmp_path / f"s{k}.npy"),
                    "boundaries": [int(r * 2) for r in ref], "labels": letters, "labels_raw": raw})
        dur = edges[-1]
        t = np.arange(int(np.ceil(dur * FPS))) / FPS
        lg = -6 + rng.normal(0, 0.2, len(t))
        for j, b in enumerate(ref):
            if not (raw[j] == "verse" and raw[j + 1] == "pre-chorus"):
                lg += 8 * np.exp(-0.5 * ((t - b) / 0.4) ** 2)
        spare_at = edges[6] + 20                          # middle of the 40 s chorus
        lg += 5 * np.exp(-0.5 * ((t - spare_at) / 0.4) ** 2)
        lg += 4 * np.exp(-0.5 * ((t - (edges[7] + 5)) / 0.4) ** 2)   # another, in the outro
        np.savez(cache / f"s{k}.npz", boundary=lg, fps=FPS, duration_s=dur)
        own = [{"start": float(a), "end": float(b), "label": "x"} for a, b in zip(edges[:-1], edges[1:])]
        (cache / f"s{k}.json").write_text(json.dumps(own))
    (tmp_path / "m.json").write_text(json.dumps(man))
    out = tmp_path / "r.json"
    script = os.path.join(HERE, "..", "scripts", "diagnose_songformer_misses.py")
    monkeypatch.setattr(sys, "argv", [script, "--manifest", str(tmp_path / "m.json"),
                                      "--songformer_dir", str(cache), "--save_json", str(out),
                                      "--save_csv", str(tmp_path / "r.csv")])
    runpy.run_path(script, run_name="__main__")
    r = json.load(open(out))
    bt = r["by_transition"]
    assert bt["verse -> pre-chorus"]["miss_rate"] == 1.0
    assert bt["chorus -> verse"]["miss_rate"] == 0.0
    assert r["overall"]["missed"] == 12 and r["overall"]["spare"] == 12
    assert r["missed_evidence"].get("flat: SongFormer saw nothing (<0.1)", 0) == 12
    assert r["missed_in_own_segmentation"] == 12          # its own segmentation (planted) has them
    assert r["spare"]["inside"]["chorus"] == 6 and r["spare"]["middle_share"] >= 0.5
    assert os.path.exists(tmp_path / "r_spare.csv")


def test_collapse_runs():
    from formadherence.labels import collapse_runs
    assert collapse_runs(list("ABBACCA"), [10, 20, 30, 40, 50, 60]) == \
        (list("ABACA"), [10, 30, 40, 60])
    assert collapse_runs("AAAA", [1, 2, 3]) == (["A"], [])
    assert collapse_runs("AB")[1] is None


def test_mask_silence_follows_the_manifest_rule():
    t = np.arange(int(100 * FPS)) / FPS
    c = 0.01 + 0 * t
    for b in (3.0, 40.0, 90.0):
        c[int(b * FPS)] = 0.9
    segs = [{"start": 0.0, "end": 3.0, "label": "silence"},      # first: mask its END (3.0)
            {"start": 3.0, "end": 40.0, "label": "verse"},
            {"start": 40.0, "end": 90.0, "label": "chorus"},
            {"start": 90.0, "end": 100.0, "label": "silence"}]   # later: mask its START (90.0)
    m, n = sf.mask_silence(c, FPS, segs)
    assert n == 2 and m[int(3 * FPS)] == 0 and m[int(90 * FPS)] == 0 and m[int(40 * FPS)] == 0.9
    assert sf.silence_times(segs) == [3.0, 90.0]
    assert sf.drop_near([3.2, 40.0, 89.5], [3.0, 90.0]) == [40.0]


def test_validate_human_collapse_and_mask(tmp_path, monkeypatch):
    from dataclasses import asdict
    from formadherence.config import FormAdherenceConfig
    mp, cache = _manifest(tmp_path)
    cfg = asdict(FormAdherenceConfig(ot_backend="mean"))
    cfg["axis_weights"] = list(cfg["axis_weights"])
    (tmp_path / "c.json").write_text(json.dumps({"metric": cfg}))
    out = tmp_path / "v.json"
    script = os.path.join(HERE, "..", "scripts", "validate_human.py")
    monkeypatch.setattr(sys, "argv", [script, "--manifest", str(mp), "--config",
                                      str(tmp_path / "c.json"), "--limit", "0", "--n_wrong", "3",
                                      "--margins", "0.05", "--songformer_dir", str(cache),
                                      "--collapse_repeats", "--songformer_silence_mask",
                                      "--save_json", str(out)])
    runpy.run_path(script, run_name="__main__")
    full = json.load(open(out))
    for s in full["songs"]:
        f = s["form"]
        assert all(a != b for a, b in zip(f, f[1:]))          # no runs left
        assert s["n_boundaries"] == len(f) - 1


def test_combine_with_novelty_fills_a_flat_spot():
    t = np.arange(int(100 * FPS)) / FPS
    lg = -6 + 0 * t
    for b in (20.0, 60.0):                      # SongFormer sees 20 and 60, not 40
        lg = lg + 9 * np.exp(-0.5 * ((t - b) / 0.4) ** 2)
    c = 1 / (1 + np.exp(-lg))
    fr = 2.0
    tt = np.arange(200) / fr
    nov = np.exp(-0.5 * ((tt - 40.0) / 1.5) ** 2) + 0.6 * np.exp(-0.5 * ((tt - 20.0) / 1.5) ** 2)
    assert [round(x) for x in sf.peak_boundaries_s(c, FPS, 3)] != [20, 40, 60]
    cc = sf.combine_with_novelty(c, FPS, nov, fr, alpha=0.5)
    assert [round(x) for x in sf.peak_boundaries_s(cc, FPS, 3)] == [20, 40, 60]
    assert np.allclose(sf.combine_with_novelty(c, FPS, nov, fr, alpha=0.0), c)


def test_validate_human_combine_foote(tmp_path, monkeypatch):
    from dataclasses import asdict
    from formadherence.config import FormAdherenceConfig
    mp, cache = _manifest(tmp_path)
    cfg = asdict(FormAdherenceConfig(ot_backend="mean"))
    cfg["axis_weights"] = list(cfg["axis_weights"])
    (tmp_path / "c.json").write_text(json.dumps({"metric": cfg}))
    out = tmp_path / "v.json"
    script = os.path.join(HERE, "..", "scripts", "validate_human.py")
    monkeypatch.setattr(sys, "argv", [script, "--manifest", str(mp), "--config",
                                      str(tmp_path / "c.json"), "--limit", "0", "--n_wrong", "3",
                                      "--margins", "0.05", "--songformer_dir", str(cache),
                                      "--songformer_sets", "4", "--combine_foote", "0.25,0.5",
                                      "--combine_kernel", "16", "--save_json", str(out)])
    runpy.run_path(script, run_name="__main__")
    r = json.load(open(out))
    assert {"songformer", "songformer avg", "sf+foote 0.25", "sf+foote 0.25 avg",
            "sf+foote 0.5", "sf+foote 0.5 avg"} <= set(r["results"])
    assert r["settings"]["songformer_silence_mask"] is True            # on by default
    for s in r["songs"]:
        assert 1 <= s["conds"]["sf+foote 0.5 avg"]["n_sets"] <= 4
