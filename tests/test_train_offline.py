"""Offline RFT / DPO: selection, the DPO gradient coefficient, and the
section-wise log-prob backward (tiny model, needs torch)."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import train_offline  # noqa: E402
from generate_eval import parse_ids  # noqa: E402


def _pool():
    mk = lambda a, r, v=1.0: {"audio": a, "reward": r, "variation": v}  # noqa: E731
    return {0: [mk("p0a", 0.9, 0.2), mk("p0b", 0.8), mk("p0c", 0.5), mk("p0d", 0.4)],
            1: [mk("p1a", 0.62), mk("p1b", 0.60), mk("p1c", 0.61)]}


def test_rft_picks_clear_winner_and_skips_copies():
    sel = train_offline.select(_pool(), "rft", top_k=1, min_margin=0.05)
    # prompt 0: best is a copy (variation 0.2) -> next best 0.8 (mean 0.65 + 0.05 ok)
    # prompt 1: no song beats the mean by 0.05 -> none
    assert [s["audio"] for s in sel] == ["p0b"]


def test_dpo_pairs_best_with_worst():
    sel = train_offline.select(_pool(), "dpo", top_k=1, min_gap=0.1)
    assert [(w["audio"], l["audio"]) for w, l in sel] == [("p0b", "p0d")]


def test_dpo_coefficient_is_the_loss_gradient():
    pw, rw, pl, rl, beta = -1.0, -1.1, -1.2, -1.15, 2.0
    loss, z, c = train_offline.dpo_coefficient(pw, rw, pl, rl, beta)
    eps = 1e-6
    num = (train_offline.dpo_coefficient(pw + eps, rw, pl, rl, beta)[0] - loss) / eps
    assert abs(num - c) < 1e-4
    num_l = (train_offline.dpo_coefficient(pw, rw, pl + eps, rl, beta)[0] - loss) / eps
    assert abs(num_l + c) < 1e-4
    assert z == pytest.approx(beta * ((pw - rw) - (pl - rl)))


def test_parse_ids():
    assert parse_ids("0-3,7") == {0, 1, 2, 3, 7}
    assert parse_ids("1,5,9") == {1, 5, 9}


def test_logprob_backward_matches_autograd():
    torch = pytest.importorskip("torch")
    from test_yue_inprocess import _gen_and_song
    g, song, *_ = _gen_and_song(torch, "logits_to_keep")
    for p in g.stage1.parameters():
        p.grad = None
    g.logprob_backward(song, weight=-1.0, scale=0.5)
    a = [p.grad.clone() for p in g.stage1.parameters()]
    for p in g.stage1.parameters():
        p.grad = None
    (-g.score_tokens(song, with_grad=True).mean() * 0.5).backward()
    for x, y in zip(a, [p.grad for p in g.stage1.parameters()]):
        assert torch.allclose(x, y, atol=1e-6)


def test_section0_is_context_not_target():
    spans = [(0, 10, 22), (5, 26, 35), (0, 40, 50)]
    am = np.zeros(50, bool)
    am[10:22] = am[26:34] = am[40:50] = True
    mask, kept = train_offline.train_mask(spans, am, (0,))
    assert not mask[10:22].any() and mask[26:34].all() and mask[40:50].all()
    assert kept == spans[1:]                         # section 0 needs no forward pass
    m2, k2 = train_offline.train_mask(spans, am, ())
    assert np.array_equal(m2, am) and k2 == spans
    assert am[10:22].all()                           # the saved mask is not modified
