"""In-process YuE: prompt construction and bookkeeping mirror infer.py; the
log-prob / GRPO code is checked on a tiny causal model (needs torch)."""

import os
import sys
import types
from collections import Counter

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from formadherence.integration.generators import build_structured_lyrics  # noqa: E402
from formadherence.integration.yue_inprocess import (  # noqa: E402
    TEXT_TOKENS_END, YuEGenerator, fix_invalid_codes, guidance_for, instruction_text,
    logits_keep_kwarg, next_span, section_prompt_ids, split_lyrics)


def test_split_and_prompts_match_infer():
    text = build_structured_lyrics("ABA", {"A": ["v1 line", "v2 line"], "B": "chorus line"})
    blocks = split_lyrics(text)
    assert blocks == ["[verse]\nv1 line\n\n", "[chorus]\nchorus line\n\n", "[verse]\nv2 line\n\n"]
    assert split_lyrics("[pre-chorus]\nx\n\n[chorus]\ny") == ["[chorus]\ny\n\n"]  # why tags are single words
    instr = instruction_text(" pop  ", blocks)
    assert instr == ("Generate music from the given lyrics segment by segment.\n[Genre] pop\n"
                     + "\n".join(blocks))
    tok = lambda s: [len(s)]                                             # noqa: E731
    p0 = section_prompt_ids(0, "pop", blocks, tok, 1, [16], [7], [8])
    assert p0 == [len(instr), 7, len(blocks[0]), 1, 16]
    p2 = section_prompt_ids(2, "pop", blocks, tok, 1, [16], [7], [8])
    assert p2 == [8, 7, len(blocks[2]), 1, 16]
    assert [guidance_for(k) for k in range(3)] == [1.5, 1.2, 1.2]


def test_next_span_with_context_window():
    assert next_span(0, 50, 300, 13383) == (0, 50, 350)
    assert next_span(350, 20, 300, 13383) == (0, 370, 670)
    # past the window: the model saw only the last max_context tokens
    assert next_span(13000, 20, 300, 13383) == (0, 13020, 13320)
    assert next_span(14000, 20, 300, 13383) == (14020 - 13383, 14020, 14320)


def test_fix_invalid_codes_matches_counter_version():
    rng = np.random.default_rng(0)
    out = rng.integers(-3, 1030, size=(8, 200))
    out[2] = 5                                      # a clean row stays as is
    ref = out.copy()
    for i, line in enumerate(out):
        for j, el in enumerate(line):
            if el < 0 or el > 1023:
                ref[i, j] = sorted(Counter(line).items(), key=lambda x: x[1], reverse=True)[0][0]
    assert np.array_equal(fix_invalid_codes(out), ref)


def test_logits_keep_kwarg():
    class New:
        def forward(self, input_ids, logits_to_keep=0):
            pass

    class Old:
        def forward(self, input_ids, num_logits_to_keep=0):
            pass

    class Peft:
        def get_base_model(self):
            return New()

        def forward(self, input_ids, **kw):
            pass
    assert logits_keep_kwarg(New()) == "logits_to_keep"
    assert logits_keep_kwarg(Old()) == "num_logits_to_keep"
    assert logits_keep_kwarg(Peft()) == "logits_to_keep"


# ---- log-probs and GRPO on a tiny causal model --------------------------

def _tiny(torch, V):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.emb = torch.nn.Embedding(V, 8)
            self.out = torch.nn.Linear(8, V)

        def forward(self, input_ids, use_cache=False, logits_to_keep=0):
            h = self.emb(input_ids).cumsum(1)
            h = h / torch.arange(1, h.shape[1] + 1).view(1, -1, 1)   # causal mean
            logits = self.out(h)
            if logits_to_keep:
                logits = logits[:, -logits_to_keep:]
            return types.SimpleNamespace(logits=logits)
    return Tiny()


def _gen_and_song(torch, keep_kw):
    V = TEXT_TOKENS_END + 30
    g = YuEGenerator.__new__(YuEGenerator)
    g.torch, g.device, g.stage1 = torch, torch.device("cpu"), _tiny(torch, V)
    g.lora, g.gradient_checkpointing, g._loaded = None, False, True
    g._keep_kw = keep_kw
    rng = np.random.default_rng(1)
    # two sections; the second only saw a window (ctx_start 5); last token forced
    ids = np.concatenate([rng.integers(0, 100, 10), rng.integers(TEXT_TOKENS_END, V, 12),
                          rng.integers(0, 100, 4), rng.integers(TEXT_TOKENS_END, V, 9)])
    spans = [(0, 10, 22), (5, 26, 35)]
    mask = np.zeros(len(ids), bool)
    mask[10:22] = True
    mask[26:34] = True                                   # ids[34] = forced <EOA>
    from formadherence.integration.generators import GeneratedSong
    song = GeneratedSong(np.zeros(10), 16000, "AB", token_ids=ids,
                         meta={"yue_spans": spans, "yue_action_mask": mask})
    return g, song, ids, spans, mask


@pytest.mark.parametrize("keep_kw", [None, "logits_to_keep"])
def test_score_tokens_matches_manual(keep_kw):
    torch = pytest.importorskip("torch")
    g, song, ids, spans, mask = _gen_and_song(torch, keep_kw)
    lp = g.score_tokens(song, with_grad=False)
    want = []
    for c0, g0, g1 in spans:
        x = torch.as_tensor(ids[c0:g1]).unsqueeze(0)
        logits = g.stage1(x).logits[0]
        for t in range(g0, g1):
            if mask[t]:
                row = torch.log_softmax(logits[t - c0 - 1, TEXT_TOKENS_END:], -1)
                want.append(row[ids[t] - TEXT_TOKENS_END].item())
    assert lp.shape[0] == mask.sum() == 20
    assert np.allclose(lp.numpy(), want, atol=1e-5)


def test_grpo_backward_equals_all_at_once():
    torch = pytest.importorskip("torch")
    from formadherence.integration.rl_loop import grpo_token_loss
    g, song, *_ = _gen_and_song(torch, "logits_to_keep")
    song.token_logprobs = g.score_tokens(song, with_grad=False) - 0.1   # ratio != 1
    for p in g.stage1.parameters():
        p.grad = None
    loss_a = g.grpo_backward(song, 0.7, 0.2, 0.05, scale=0.5, ref_model=None)
    grads_a = [p.grad.clone() for p in g.stage1.parameters()]
    for p in g.stage1.parameters():
        p.grad = None
    cur = g.score_tokens(song, with_grad=True)
    loss_b = grpo_token_loss(cur, song.token_logprobs, song.token_logprobs, 0.7, 0.2, 0.05)
    (loss_b * 0.5).backward()
    assert abs(loss_a - float(loss_b)) < 1e-5
    for a, b in zip(grads_a, [p.grad for p in g.stage1.parameters()]):
        assert torch.allclose(a, b, atol=1e-6)


def test_yue_code_runs_from_inference_dir(tmp_path):
    inf = tmp_path / "YuE" / "inference"
    inf.mkdir(parents=True)
    (inf / "infer.py").write_text("")
    g = YuEGenerator(str(tmp_path / "YuE"), "m-a-p/s1", "m-a-p/s2", work_dir="runs/x")
    assert os.path.isabs(g.work_dir) and g.stage1_model_path == "m-a-p/s1"
    before = os.getcwd()
    with g._in_yue_dir():
        assert os.getcwd() == str(inf)
    assert os.getcwd() == before


@pytest.mark.parametrize("T,bs", [(1500, 4), (1500, 16), (1730, 3), (250, 4), (3000, 1)])
def test_fast_stage2_same_chunks_and_order_as_infer(T, bs):
    """The fast path must cut the same 6-s chunks + tail as infer.py and put
    every chunk's output back in the same place (both tracks)."""
    class CT:
        global_offset = codebook_size = num_codebooks = 0

        def unflatten(self, x, n_quantizer=1):
            return np.asarray(x).reshape(1, -1)

        def offset_tok_ids(self, x, **kw):
            return np.asarray(x)

        def ids2npy(self, x):
            return np.asarray(x).reshape(1, -1)

    f = lambda row: np.repeat(np.asarray(row) % 1000, 8) + np.tile(np.arange(8), len(row))  # noqa: E731
    g = YuEGenerator.__new__(YuEGenerator)
    g.codectool = g.codectool_stage2 = CT()
    g.stage2_batch_size = bs

    def orig_generate(prompt, batch_size):            # infer.py's row slicing
        c = np.asarray(prompt).reshape(1, -1)
        rows = [c[0, i * 300:(i + 1) * 300] for i in range(batch_size)] if batch_size > 1 else [c.flatten()]
        return np.concatenate([f(r) for r in rows])
    g._stage2_generate = orig_generate
    g._stage2_rows = lambda rows: np.stack([f(r) for r in rows])
    rng = np.random.default_rng(T)
    v, i = rng.integers(0, 1000, (1, T)), rng.integers(0, 1000, (1, T))
    fv, fi = g._stage2_both(v, i)
    assert np.array_equal(fv, g._stage2(v)) and np.array_equal(fi, g._stage2(i))


def test_falls_back_to_sdpa_without_flash_attn(tmp_path, monkeypatch):
    import importlib.util
    inf = tmp_path / "YuE" / "inference"
    inf.mkdir(parents=True)
    (inf / "infer.py").write_text("")
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "flash_attn" else real(name, *a))
    g = YuEGenerator(str(tmp_path / "YuE"), "m-a-p/s1", "m-a-p/s2")
    assert g.attn_implementation == "sdpa"
    g2 = YuEGenerator(str(tmp_path / "YuE"), "m-a-p/s1", "m-a-p/s2", attn_implementation="eager")
    assert g2.attn_implementation == "eager"
