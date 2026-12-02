"""YuE section starts: token extraction, infer.py patch, CLI generator,
reward and score_corpus using the known boundaries."""

import csv
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from formadherence.integration.yue_sections import (  # noqa: E402
    SEP_ID, read_segments_json, section_starts_s, segment_frames_from_ids,
    starts_to_boundaries)
from formadherence.integration.generators import (  # noqa: E402
    CommandLineGenerator, GeneratedSong)
from formadherence.integration.reward import FormAdherenceReward, RewardConfig  # noqa: E402
from formadherence.synthetic import make_song_embeddings  # noqa: E402
import patch_yue_infer  # noqa: E402

SOA, EOA = 32001, 32002


def _section(n_frames, sep=True, odd=False):
    codes = list(range(40000, 40000 + 2 * n_frames + (1 if odd else 0)))
    return [SOA] + ([SEP_ID] if sep else []) + codes + [EOA]


def test_segment_frames_from_ids_mirrors_infer():
    ids = [1, 2, 3] + _section(100) + [5, 6] + _section(50, sep=False) + _section(7, odd=True)
    assert segment_frames_from_ids(ids, SOA, EOA) == [100, 50, 7]
    assert segment_frames_from_ids(ids, SOA, EOA, skip_first=True) == [50, 7]
    with pytest.raises(ValueError):
        segment_frames_from_ids(ids + [SOA], SOA, EOA)


def test_starts_and_boundaries():
    starts = section_starts_s([500, 1000, 250])          # 10 s, 20 s, 5 s
    assert starts == [0.0, 10.0, 30.0]
    assert starts_to_boundaries(starts, 2.0, 70) == [20, 60]
    # a section shorter than a frame collapses -> fewer boundaries (caller falls back)
    assert starts_to_boundaries([0.0, 10.0, 10.1], 2.0, 70) == [20]


FAKE_INFER = r'''
import argparse, os, re
import numpy as np
parser = argparse.ArgumentParser()
parser.add_argument("--lyrics_txt"); parser.add_argument("--output_dir")
parser.add_argument("--run_n_segments", type=int, default=2)
args = parser.parse_args()

def split_lyrics(lyrics):
    pattern = r"\[(\w+)\](.*?)(?=\[|\Z)"
    segments = re.findall(pattern, lyrics, re.DOTALL)
    return [f"[{seg[0]}]\n{seg[1].strip()}\n\n" for seg in segments]

lyrics = split_lyrics(open(args.lyrics_txt).read())
prompt_texts = ["Generate music from the given lyrics segment by segment."]
prompt_texts += lyrics
run_n_segments = min(args.run_n_segments+1, len(lyrics))
lengths = []
for i, p in enumerate(prompt_texts[:run_n_segments]):
    if i == 0:
        continue
    lengths.append(100 * i)
vocals = []
for n in lengths:
    vocals.append(np.zeros((8, n)))
vocals = np.concatenate(vocals, axis=1)
open(os.path.join(args.output_dir, "n.txt"), "w").write(str(len(lengths)))
'''


def _run_fake(infer, tmp_path, n_sections=4):
    lyr = tmp_path / "lyrics.txt"
    lyr.write_text("\n\n".join(f"[verse]\nline {k}" for k in range(n_sections)))
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    subprocess.run([sys.executable, str(infer), "--lyrics_txt", str(lyr), "--output_dir",
                    str(out), "--run_n_segments", str(n_sections)], check=True)
    return out


def test_patch_records_segments_and_fixes_last_section(tmp_path):
    infer = tmp_path / "infer.py"
    infer.write_text(FAKE_INFER)
    out = _run_fake(infer, tmp_path)
    assert (out / "n.txt").read_text() == "3"            # the off-by-one: 4 asked, 3 made
    assert not (out / "segments.json").exists()

    new, _ = patch_yue_infer.patch_text(FAKE_INFER, fix_last_section=False)
    infer.write_text(new)
    seg = json.loads((_run_fake(infer, tmp_path) / "segments.json").read_text())
    assert seg["segment_frames"] == [100, 200, 300]

    new, notes = patch_yue_infer.patch_text(FAKE_INFER, fix_last_section=True)
    infer.write_text(new)
    out = _run_fake(infer, tmp_path)
    assert (out / "n.txt").read_text() == "4"
    d = read_segments_json(str(out))
    assert d["segment_frames"] == [100, 200, 300, 400]
    assert d["section_starts_s"] == [0.0, 2.0, 6.0, 12.0] and d["duration_s"] == 20.0
    # idempotent; missing anchors fail loudly
    assert patch_yue_infer.patch_text(new, True)[0] == new
    with pytest.raises(SystemExit):
        patch_yue_infer.patch_text("print(1)\n", False)
    with pytest.raises(SystemExit):
        patch_yue_infer.patch_text(FAKE_INFER.replace("len(lyrics))", "len(lyrics)+1)"), True)


def test_patch_script_cli_keeps_backup(tmp_path):
    infer = tmp_path / "infer.py"
    infer.write_text(FAKE_INFER)
    r = subprocess.run([sys.executable, "scripts/patch_yue_infer.py", "--infer", str(infer),
                        "--fix_last_section", "--dry_run"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and "len(lyrics)+1" in r.stdout
    assert infer.read_text() == FAKE_INFER
    subprocess.run([sys.executable, "scripts/patch_yue_infer.py", "--infer", str(infer),
                    "--fix_last_section"], check=True, cwd=ROOT, capture_output=True)
    assert (tmp_path / "infer.py.orig").read_text() == FAKE_INFER
    assert "segments.json" in infer.read_text()


def _fake_yue(tmp_path, frames):
    script = tmp_path / "fake_yue.py"
    script.write_text(
        "import sys, os, json\n"
        "a = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n"
        "os.makedirs(os.path.join(a['--out'], 'vocoder', 'mix'), exist_ok=True)\n"
        "open(os.path.join(a['--out'], 'vocoder', 'mix', 'x_mixed.mp3'), 'w').write('x')\n"
        f"json.dump({{'segment_frames': {frames}, 'tps': 50}}, "
        "open(os.path.join(a['--out'], 'segments.json'), 'w'))\n")
    return (f"{sys.executable} {script} --lyrics {{lyrics_file}} --n {{n_segments}} "
            f"--out {{out_dir}}")


def test_cli_generator_reads_section_starts(tmp_path):
    gen = CommandLineGenerator(_fake_yue(tmp_path, [500, 250, 500]), str(tmp_path / "o"),
                               read_wav=lambda p: (np.zeros(44100 * 25), 44100))
    song = gen.generate("ABA", {"A": "v", "B": "c"}, "pop", seed=1)
    assert song.meta["section_starts_s"] == [0.0, 10.0, 15.0]
    assert song.meta["generated_duration_s"] == 25.0

    gen = CommandLineGenerator(_fake_yue(tmp_path, [500, 250]), str(tmp_path / "o2"),
                               read_wav=lambda p: (np.zeros(1000), 44100))
    with pytest.warns(UserWarning, match="last lyric section"):
        gen.generate("ABA", {"A": "v", "B": "c"}, "pop", seed=1)


def _uneven_song():
    """ABACA with sections of 30/50/30/70/40 frames -- Foote-style discovery
    has no reason to land exactly on them; the generator knows them."""
    rng = np.random.default_rng(3)
    themes = {l: rng.normal(size=32) * 3 for l in "ABC"}
    lens = [30, 50, 30, 70, 40]
    E = np.concatenate([themes[l] + rng.normal(scale=0.4, size=(n, 32))
                        for l, n in zip("ABACA", lens)])
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    starts_frames = np.concatenate([[0], np.cumsum(lens)[:-1]])
    return E, [float(f) / 2.0 for f in starts_frames], list(starts_frames[1:])


def test_reward_uses_generator_boundaries():
    E, starts, truth = _uneven_song()
    audio = np.random.default_rng(0).normal(0, 0.1, len(E) * 500)   # sr 1000, 2 fps
    rf = FormAdherenceReward(extractor=None, config=RewardConfig())
    song = GeneratedSong(audio, 1000, "ABACA", meta={"section_starts_s": starts,
                                                      "generated_duration_s": len(E) / 2})
    out = rf.score_embeddings(E, song)
    assert out.meta["boundaries_source"] == "generator"
    assert [s.start for s in out.form_result.segments[1:]] == truth
    assert abs(out.meta["boundary_duration_gap_s"]) < 1e-6

    # count mismatch (YuE dropped the last section) -> discovered, and said so
    bad = GeneratedSong(audio, 1000, "ABACA", meta={"section_starts_s": starts[:4]})
    assert rf.score_embeddings(E, bad).meta["boundaries_source"].startswith("discovered (generator made 4")
    rf.cfg.use_generator_boundaries = False
    assert rf.score_embeddings(E, song).meta["boundaries_source"] == "discovered"


def test_score_corpus_uses_section_starts(tmp_path):
    E, starts, _ = _uneven_song()
    np.save(tmp_path / "s.npy", E)
    corpus = [{"emb": str(tmp_path / "s.npy"), "target_form": "ABACA", "model": "YuE",
               "section_starts_s": starts},
              {"emb": str(tmp_path / "s.npy"), "target_form": "ABACA", "model": "YuE",
               "section_starts_s": starts[:4]}]
    (tmp_path / "c.json").write_text(json.dumps(corpus))
    r = subprocess.run([sys.executable, "scripts/score_corpus.py", "--corpus",
                        str(tmp_path / "c.json"), "--config", "none.json", "--n_wrong", "0",
                        "--out_csv", str(tmp_path / "s.csv")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    rows = list(csv.DictReader(open(tmp_path / "s.csv")))
    assert rows[0]["boundaries_source"] == "generator"
    assert rows[1]["boundaries_source"].startswith("discovered (4 generated")
