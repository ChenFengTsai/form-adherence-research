"""In-process YuE for RL: hooks 1 (load), 2 (generate) and A (score_tokens).

Written against YuE's inference/infer.py (the copy patched with
scripts/patch_yue_infer.py). Generation mirrors it line for line: same prompt
text, same per-section prompts, same sampling settings (top_p 0.93,
temperature 1.0, repetition penalty 1.1, CFG 1.5 for the first section and
1.2 after, min 100 new tokens, text tokens blocked), same context-window
slicing, same stage 2 and decoding. The differences:

  * every lyric section is generated (infer.py's off-by-one is not copied);
  * the stage-1 model can carry LoRA adapters (peft) so it can be trained,
    and the reference model for the KL term is the same model with the
    adapters switched off -- no second 7B copy on the GPU;
  * torch.compile is off by default (it does not mix well with training);
  * we record, for every section, which tokens the model SAMPLED and which
    context it saw, so score_tokens() can recompute their log-probs exactly.

Which policy do we train? The raw model distribution pi(token | context),
restricted to the audio tokens infer.py allows (ids >= 32002). Sampling used
CFG, repetition penalty and top-p on top of it; like most LLM RL code we
treat those as part of the behaviour, and the importance ratio compares the
raw model before and after the update (old log-probs are recomputed with the
same function right after sampling, so the ratio is exactly 1 at the first
update).

Memory: the score for a long section needs the whole context (up to ~13k
tokens). grpo_backward() back-propagates one section at a time, so only one
section's activations are alive at once; gradient checkpointing is on.
"""

from __future__ import annotations

import os
import random
import re
import shutil
import sys
import types
import uuid
import warnings

import numpy as np

from .generators import GeneratedSong, MusicGenerator, build_structured_lyrics
from .yue_sections import XCODEC_TPS, section_starts_s

INSTRUCTION = "Generate music from the given lyrics segment by segment."
TEXT_TOKENS_END = 32002          # infer.py: BlockTokenRangeProcessor(0, 32002)
SEP_ID = 32016
MAX_CONTEXT_TOTAL = 16384        # infer.py: max_context = 16384 - max_new_tokens - 1


# ---- pure helpers (no torch; unit-tested) --------------------------------

def split_lyrics(lyrics: str) -> list[str]:
    """infer.py's split_lyrics: one '[tag]\\ntext\\n\\n' block per [word] tag."""
    pattern = r"\[(\w+)\](.*?)(?=\[|\Z)"
    segments = re.findall(pattern, lyrics, re.DOTALL)
    return [f"[{seg[0]}]\n{seg[1].strip()}\n\n" for seg in segments]


def instruction_text(genre: str, lyric_blocks: list[str]) -> str:
    return f"{INSTRUCTION}\n[Genre] {genre.strip()}\n" + "\n".join(lyric_blocks)


def section_prompt_ids(k: int, genre: str, lyric_blocks: list[str], tokenize,
                       soa: int, sep_ids: list[int], start_seg: list[int],
                       end_seg: list[int]) -> list[int]:
    """Prompt tokens infer.py feeds before section k (0-based). The first
    section carries the instruction (genre + all lyrics); later ones close the
    previous segment and open the next. No audio-prompt (ICL) mode."""
    text = lyric_blocks[k].replace("[start_of_segment]", "").replace("[end_of_segment]", "")
    if k == 0:
        head = tokenize(instruction_text(genre, lyric_blocks))
        return head + start_seg + tokenize(text) + [soa] + list(sep_ids)
    return end_seg + start_seg + tokenize(text) + [soa] + list(sep_ids)


def guidance_for(k: int) -> float:
    """infer.py: guidance_scale = 1.5 if i <= 1 else 1.2 (i = k + 1)."""
    return 1.5 if k == 0 else 1.2


def next_span(raw_len: int, prompt_len: int, n_new: int, max_context: int):
    """Bookkeeping for one section, in coordinates of the final raw sequence.

    The model sees raw[:raw_len] + prompt (the last max_context tokens of it)
    and samples n_new tokens. Returns (ctx_start, gen_start, gen_end): the
    model's input was raw[ctx_start:gen_start] and it produced
    raw[gen_start:gen_end]."""
    full = raw_len + prompt_len
    return max(0, full - max_context), full, full + n_new


def fix_invalid_codes(output: np.ndarray) -> np.ndarray:
    """infer.py's stage-2 'dirty fix', vectorized: in each row, codes outside
    0..1023 become the row's most frequent value (counted over the row as is)."""
    fixed = output.copy()
    for i, line in enumerate(output):
        bad = (line < 0) | (line > 1023)
        if bad.any():
            vals, counts = np.unique(line, return_counts=True)
            # Counter + sort(reverse) keeps first-seen order among ties
            best = counts.max()
            tied = set(vals[counts == best].tolist())
            most = next(v for v in line.tolist() if v in tied)
            fixed[i, bad] = most
    return fixed


def logits_keep_kwarg(model) -> str | None:
    """Name of the 'only compute the last N logits' argument, if supported."""
    import inspect
    target = getattr(model, "get_base_model", lambda: model)()
    try:
        params = inspect.signature(target.forward).parameters
    except (TypeError, ValueError):
        return None
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in params:
            return name
    return None


# ---- the generator --------------------------------------------------------

class YuEGenerator(MusicGenerator):
    """In-process YuE (needed for RL: on-policy training samples through the
    model it updates). See the module docstring.

    yue_repo_path : the YuE checkout (contains inference/infer.py)
    device        : "cuda:0" etc. Tip: CUDA_VISIBLE_DEVICES=<gpu> and keep
                    "cuda:0", so the reward's CLAP/EnCodec land on the same GPU.
    lora          : None (frozen, generation only) or dict(r=16, alpha=32,
                    dropout=0.0, target_modules=[...]) to make stage 1 trainable
    stage2_fast   : True  = stage 2 keeps its attention cache between frames and
                            runs vocal + instrumental chunks in one batch
                            (same computation, far less of it)
                    False = infer.py's loop exactly (re-reads the whole growing
                            sequence for every frame); scripts/yue_rl_smoke.py
                            --check_stage2 compares the two
    stage2_batch_size: how many 6-s chunks stage 2 runs side by side. Each chunk
                    is processed independently either way, so this changes speed,
                    not the result; infer.py's default is 4, 16 covers 96 s at once.
    decode        : "final"    = infer.py's full output (vocoder 44.1 kHz +
                                 low-frequency post-processing), the audio
                                 your corpus scores were computed on
                    "recon16k" = the 16 kHz codec decode only (faster; check
                                 its scores against "final" before using)
    """

    def __init__(self, yue_repo_path: str, stage1_model: str, stage2_model: str,
                 device: str = "cuda:0", max_new_tokens: int = 3000,
                 repetition_penalty: float = 1.1, top_p: float = 0.93,
                 temperature: float = 1.0, stage2_batch_size: int = 4,
                 decode: str = "final", lora: dict | None = None,
                 gradient_checkpointing: bool = True, attn_implementation: str = "flash_attention_2",
                 work_dir: str = "runs/rollouts", keep_files: bool = False,
                 role_order=None, compute_old_logprobs: bool = True,
                 stage2_fast: bool = True, load_decoders: bool = True):
        if decode not in ("final", "recon16k"):
            raise ValueError("decode must be 'final' or 'recon16k'")
        self.repo = os.path.abspath(yue_repo_path)
        self.inf = os.path.join(self.repo, "inference")
        if not os.path.exists(os.path.join(self.inf, "infer.py")):
            raise FileNotFoundError(f"{self.inf}/infer.py not found -- pass the YuE checkout")
        # hub ids stay as they are; local folders become absolute (we chdir later)
        self.stage1_model_path = os.path.abspath(stage1_model) if os.path.exists(stage1_model) else stage1_model
        self.stage2_model_path = os.path.abspath(stage2_model) if os.path.exists(stage2_model) else stage2_model
        self.device_str = device
        self.max_new_tokens = int(max_new_tokens)
        self.repetition_penalty = repetition_penalty
        self.top_p = top_p
        self.temperature = temperature
        self.stage2_batch_size = stage2_batch_size
        self.decode = decode
        self.lora = lora
        self.gradient_checkpointing = gradient_checkpointing
        if attn_implementation == "flash_attention_2":
            import importlib.util
            if importlib.util.find_spec("flash_attn") is None:
                print("[warn] flash-attn not installed; using sdpa (slower, slightly different "
                      "numerics -- do not compare its songs with flash-attn songs)")
                attn_implementation = "sdpa"
        self.attn_implementation = attn_implementation
        self.work_dir = os.path.abspath(work_dir)   # absolute: YuE code runs from its own folder
        self.keep_files = keep_files
        self.role_order = role_order
        self.compute_old_logprobs = compute_old_logprobs
        self.stage2_fast = stage2_fast
        # False: stage 1 only (offline training on saved tokens; generate() unavailable)
        self.load_decoders = load_decoders
        self._loaded = False

    # -- hook 1: load ---------------------------------------------------

    def _p(self, *rel):
        return os.path.join(self.inf, *rel)

    def _in_yue_dir(self):
        """YuE's own code opens files relative to inference/ (e.g. the codec's
        './xcodec_mini_infer/semantic_ckpts/...'), so run it from there."""
        import contextlib

        @contextlib.contextmanager
        def cd():
            old = os.getcwd()
            os.chdir(self.inf)
            try:
                yield
            finally:
                os.chdir(old)
        return cd()

    def _lazy_load(self):
        if self._loaded:
            return
        with self._in_yue_dir():
            self._load()

    def _load(self):
        for p in (self.inf, self._p("xcodec_mini_infer"),
                  self._p("xcodec_mini_infer", "descriptaudiocodec")):
            if p not in sys.path:
                sys.path.insert(0, p)
        import torch
        from transformers import AutoModelForCausalLM, LogitsProcessor
        from omegaconf import OmegaConf
        from codecmanipulator import CodecManipulator
        from mmtokenizer import _MMSentencePieceTokenizer
        from models.soundstream_hubert_new import SoundStream  # noqa: F401 (eval below)

        self.torch = torch
        self.device = torch.device(self.device_str if torch.cuda.is_available() else "cpu")
        self.mmtokenizer = _MMSentencePieceTokenizer(self._p("mm_tokenizer_v0.2_hf", "tokenizer.model"))
        if self.mmtokenizer.eoa < TEXT_TOKENS_END:
            raise RuntimeError("unexpected tokenizer: <EOA> falls in the blocked text range")

        model = AutoModelForCausalLM.from_pretrained(
            self.stage1_model_path, torch_dtype=torch.bfloat16,
            attn_implementation=self.attn_implementation)
        if self.lora:
            try:
                from peft import LoraConfig, get_peft_model
            except ImportError as e:
                raise ImportError("LoRA training needs peft: pip install peft") from e
            cfg = dict(r=16, alpha=32, dropout=0.0,
                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
            cfg.update(self.lora)
            if self.gradient_checkpointing:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
                model.enable_input_require_grads()
            model = get_peft_model(model, LoraConfig(
                r=cfg["r"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"],
                target_modules=cfg["target_modules"], bias="none", task_type="CAUSAL_LM"))
            # adapters in float32: bf16 would round small optimizer steps away
            for prm in model.parameters():
                if prm.requires_grad:
                    prm.data = prm.data.float()
        else:
            for p in model.parameters():
                p.requires_grad_(False)
        model.to(self.device)
        model.eval()
        self.stage1 = model

        class BlockTokenRangeProcessor(LogitsProcessor):
            def __init__(self, start_id, end_id):
                self.blocked_token_ids = list(range(start_id, end_id))

            def __call__(self, input_ids, scores):
                scores[:, self.blocked_token_ids] = -float("inf")
                return scores
        self._Block = BlockTokenRangeProcessor

        self.codectool = CodecManipulator("xcodec", 0, 1)
        self.codectool_stage2 = CodecManipulator("xcodec", 0, 8)
        self._keep_kw = logits_keep_kwarg(self.stage1)
        if not self.load_decoders:
            self._loaded = True
            return
        mc = OmegaConf.load(self._p("xcodec_mini_infer", "final_ckpt", "config.yaml"))
        import models.soundstream_hubert_new as ssmod
        codec = getattr(ssmod, mc.generator.name)(**mc.generator.config)
        sd = torch.load(self._p("xcodec_mini_infer", "final_ckpt", "ckpt_00360000.pth"),
                        map_location="cpu", weights_only=False)
        codec.load_state_dict(sd["codec_model"])
        self.codec = codec.to(self.device).eval()

        s2 = AutoModelForCausalLM.from_pretrained(
            self.stage2_model_path, torch_dtype=torch.bfloat16,
            attn_implementation=self.attn_implementation)
        for p in s2.parameters():
            p.requires_grad_(False)
        self.stage2 = s2.to(self.device).eval()

        if self.decode == "final":
            from vocoder import build_codec_model
            self.vocal_decoder, self.inst_decoder = build_codec_model(
                self._p("xcodec_mini_infer", "decoders", "config.yaml"),
                self._p("xcodec_mini_infer", "decoders", "decoder_131000.pth"),
                self._p("xcodec_mini_infer", "decoders", "decoder_151000.pth"))
        self._keep_kw = logits_keep_kwarg(self.stage1)
        self._loaded = True

    def trainable_parameters(self):
        self._lazy_load()
        return [p for p in self.stage1.parameters() if p.requires_grad]

    def save_adapter(self, path: str):
        self._lazy_load()
        if not self.lora:
            raise RuntimeError("no LoRA adapters to save (lora=None)")
        self.stage1.save_pretrained(path)

    def load_adapter(self, path: str):
        """Resume: load saved LoRA weights into the current adapters."""
        self._lazy_load()
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        f = os.path.join(path, "adapter_model.safetensors")
        set_peft_model_state_dict(self.stage1, load_file(f))

    # -- hook 2: generate -----------------------------------------------

    def _seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        self.torch.manual_seed(seed)
        self.torch.cuda.manual_seed_all(seed)

    def generate(self, target_form: str, lyrics, genre: str = "",
                 seed: int | None = None) -> GeneratedSong:
        self._lazy_load()
        torch = self.torch
        seed = 0 if seed is None else int(seed)
        self._seed(seed)
        import time
        t0 = time.time()
        structured = build_structured_lyrics(target_form, lyrics, self.role_order)
        blocks = split_lyrics(structured)
        if len(blocks) != len(target_form):
            raise ValueError(f"YuE would see {len(blocks)} lyric sections but the form has "
                             f"{len(target_form)} -- section tags must be single words")
        tok = self.mmtokenizer
        soa, eoa = tok.soa, tok.eoa
        start_seg = tok.tokenize("[start_of_segment]")
        end_seg = tok.tokenize("[end_of_segment]")
        sep_ids = list(self.codectool.sep_ids)
        max_context = MAX_CONTEXT_TOTAL - self.max_new_tokens - 1
        processors = [self._Block(0, TEXT_TOKENS_END), self._Block(SEP_ID, SEP_ID)]
        from transformers import LogitsProcessorList

        raw = None
        spans, forced_eoa, truncated = [], [], []
        self.stage1.eval()
        for k in range(len(blocks)):
            p_ids = section_prompt_ids(k, genre, blocks, tok.tokenize, soa, sep_ids,
                                       start_seg, end_seg)
            prompt = torch.as_tensor(p_ids, device=self.device).unsqueeze(0)
            raw_len = 0 if raw is None else raw.shape[-1]
            input_ids = prompt if raw is None else torch.cat([raw, prompt], dim=1)
            if input_ids.shape[-1] > max_context:
                truncated.append(k)
                input_ids = input_ids[:, -max_context:]
            with torch.no_grad():
                out = self.stage1.generate(
                    input_ids=input_ids, max_new_tokens=self.max_new_tokens,
                    min_new_tokens=100, do_sample=True, top_p=self.top_p,
                    temperature=self.temperature, repetition_penalty=self.repetition_penalty,
                    eos_token_id=eoa, pad_token_id=eoa,
                    logits_processor=LogitsProcessorList(processors),
                    guidance_scale=guidance_for(k))
            new = out[:, input_ids.shape[-1]:]
            forced = new.shape[-1] == 0 or new[0, -1].item() != eoa
            if forced:
                new = torch.cat([new, torch.as_tensor([[eoa]], device=self.device)], dim=1)
            spans.append(next_span(raw_len, prompt.shape[-1], new.shape[-1], max_context))
            forced_eoa.append(bool(forced))
            raw = torch.cat([prompt, new], dim=1) if raw is None else torch.cat([raw, prompt, new], dim=1)

        ids = raw[0].cpu().numpy()
        action = np.zeros(len(ids), dtype=bool)
        for (c0, g0, g1), forced in zip(spans, forced_eoa):
            action[g0:g1 - (1 if forced else 0)] = True

        t_stage1 = time.time() - t0
        vocals, insts = self._split_tracks(ids, soa, eoa)
        frames = [int(v.shape[-1]) for v in vocals]
        run_dir = os.path.join(self.work_dir, f"{target_form}_{seed}_{uuid.uuid4().hex[:6]}")
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "segments.json"), "w") as f:
            import json
            json.dump({"segment_frames": frames, "tps": XCODEC_TPS}, f)
        with self._in_yue_dir():
            audio, sr, audio_path = self._stage2_and_decode(np.concatenate(vocals, axis=1),
                                                            np.concatenate(insts, axis=1), run_dir)
        song = GeneratedSong(
            audio=audio, sample_rate=sr, target_form=target_form,
            token_ids=ids.astype(np.int64),
            meta={"seed": seed, "lyrics": structured, "genre": genre,
                  "segment_frames": frames, "section_starts_s": section_starts_s(frames),
                  "generated_duration_s": sum(frames) / XCODEC_TPS,
                  "yue_spans": spans, "yue_action_mask": action,
                  "forced_eoa": forced_eoa, "truncated_sections": truncated,
                  "timing_s": {"stage1": round(t_stage1, 1),
                               "stage2": round(self._t_stage2, 1),
                               "decode": round(time.time() - t0 - t_stage1 - self._t_stage2, 1)},
                  "run_dir": run_dir if self.keep_files else None,
                  "audio_path": audio_path if self.keep_files else None})
        if truncated:
            warnings.warn(f"sections {truncated} exceeded YuE's context and saw only the last "
                          f"{max_context} tokens -- earlier sections were out of view")
        if not self.keep_files:
            shutil.rmtree(run_dir, ignore_errors=True)
        if self.compute_old_logprobs:
            song.token_logprobs = self.score_tokens(song, model=None, with_grad=False)
        return song

    def _split_tracks(self, ids, soa, eoa):
        """infer.py's post-loop extraction (no ICL prompt -> range_begin 0)."""
        from einops import rearrange
        soa_idx = np.where(ids == soa)[0].tolist()
        eoa_idx = np.where(ids == eoa)[0].tolist()
        if len(soa_idx) != len(eoa_idx):
            raise ValueError(f"invalid pairs of soa and eoa: {len(soa_idx)} vs {len(eoa_idx)}")
        vocals, insts = [], []
        for i in range(len(soa_idx)):
            codec_ids = ids[soa_idx[i] + 1:eoa_idx[i]]
            if codec_ids[0] == SEP_ID:
                codec_ids = codec_ids[1:]
            codec_ids = codec_ids[:2 * (codec_ids.shape[0] // 2)]
            vocals.append(self.codectool.ids2npy(rearrange(codec_ids, "(n b) -> b n", b=2)[0]))
            insts.append(self.codectool.ids2npy(rearrange(codec_ids, "(n b) -> b n", b=2)[1]))
        return vocals, insts

    # stage 2: infer.py's stage2_generate / stage2_inference, in memory
    def _stage2_generate(self, prompt, batch_size):
        torch = self.torch
        tok, ct = self.mmtokenizer, self.codectool
        codec_ids = ct.unflatten(prompt, n_quantizer=1)
        codec_ids = ct.offset_tok_ids(codec_ids, global_offset=ct.global_offset,
                                      codebook_size=ct.codebook_size,
                                      num_codebooks=ct.num_codebooks).astype(np.int32)
        if batch_size > 1:
            codec_ids = np.concatenate([codec_ids[:, i * 300:(i + 1) * 300]
                                        for i in range(batch_size)], axis=0)
            prompt_ids = np.concatenate([np.tile([tok.soa, tok.stage_1], (batch_size, 1)),
                                         codec_ids, np.tile([tok.stage_2], (batch_size, 1))],
                                        axis=1)
        else:
            prompt_ids = np.concatenate([np.array([tok.soa, tok.stage_1]), codec_ids.flatten(),
                                         np.array([tok.stage_2])]).astype(np.int32)[np.newaxis, ...]
        codec_ids = torch.as_tensor(codec_ids).to(self.device)
        prompt_ids = torch.as_tensor(prompt_ids).to(self.device)
        len_prompt = prompt_ids.shape[-1]
        from transformers import LogitsProcessorList
        block = LogitsProcessorList([self._Block(0, 46358), self._Block(53526, tok.vocab_size)])
        for f in range(codec_ids.shape[1]):
            prompt_ids = torch.cat([prompt_ids, codec_ids[:, f:f + 1]], dim=1)
            with torch.no_grad():
                out = self.stage2.generate(input_ids=prompt_ids, min_new_tokens=7,
                                           max_new_tokens=7, eos_token_id=tok.eoa,
                                           pad_token_id=tok.eoa, logits_processor=block)
            assert out.shape[1] - prompt_ids.shape[1] == 7
            prompt_ids = out
        out = prompt_ids.cpu().numpy()[:, len_prompt:]
        return np.concatenate([out[i] for i in range(out.shape[0])], axis=0) \
            if batch_size > 1 else out[0]

    def _stage2(self, prompt):
        prompt = prompt.astype(np.int32)
        bs = self.stage2_batch_size
        dur = prompt.shape[-1] // 50 // 6 * 6
        num_batch = dur // 6
        parts = []
        if num_batch:
            if num_batch <= bs:
                parts.append(self._stage2_generate(prompt[:, :dur * 50], num_batch))
            else:
                n_seg = num_batch // bs + (1 if num_batch % bs else 0)
                for seg in range(n_seg):
                    s, e = seg * bs * 300, min((seg + 1) * bs * 300, dur * 50)
                    cur = bs if seg != n_seg - 1 or num_batch % bs == 0 else num_batch % bs
                    parts.append(self._stage2_generate(prompt[:, s:e], cur))
        if dur * 50 != prompt.shape[-1]:
            parts.append(self._stage2_generate(prompt[:, dur * 50:], 1))
        out = self.codectool_stage2.ids2npy(np.concatenate(parts, axis=0))
        return fix_invalid_codes(out)

    # fast stage 2: same per-chunk computation, cache reused, both tracks batched
    def _stage2_rows(self, rows: np.ndarray, use_cache: bool = True) -> np.ndarray:
        """rows [B, n] of offset stage-1 codes (equal length, independent
        chunks) -> [B, n*8] stage-2 output tokens, like infer.py's
        stage2_generate but continuing from the KV cache between frames
        (use_cache=False: exactly infer.py's per-frame generate)."""
        torch = self.torch
        tok = self.mmtokenizer
        from transformers import LogitsProcessorList
        block = LogitsProcessorList([self._Block(0, 46358), self._Block(53526, tok.vocab_size)])
        B, n = rows.shape
        ids = np.concatenate([np.tile([tok.soa, tok.stage_1], (B, 1)), rows,
                              np.tile([tok.stage_2], (B, 1))], axis=1)
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        codec = torch.as_tensor(rows, dtype=torch.long, device=self.device)
        len_prompt = ids.shape[1]
        cache = None
        for f in range(n):
            ids = torch.cat([ids, codec[:, f:f + 1]], dim=1)
            with torch.no_grad():
                if use_cache:
                    out = self.stage2.generate(
                        input_ids=ids, attention_mask=torch.ones_like(ids),
                        past_key_values=cache, use_cache=True, return_dict_in_generate=True,
                        min_new_tokens=7, max_new_tokens=7, eos_token_id=tok.eoa,
                        pad_token_id=tok.eoa, logits_processor=block)
                    seq, cache = out.sequences, out.past_key_values
                else:
                    seq = self.stage2.generate(
                        input_ids=ids, min_new_tokens=7, max_new_tokens=7,
                        eos_token_id=tok.eoa, pad_token_id=tok.eoa, logits_processor=block)
            assert seq.shape[1] - ids.shape[1] == 7, "stage 2 must emit 7 tokens per frame"
            ids = seq
        return ids[:, len_prompt:].cpu().numpy()

    def _stage2_offsets(self, track):
        ct = self.codectool
        return ct.offset_tok_ids(ct.unflatten(track.astype(np.int32), n_quantizer=1),
                                 global_offset=ct.global_offset, codebook_size=ct.codebook_size,
                                 num_codebooks=ct.num_codebooks).astype(np.int32).reshape(-1)

    def _stage2_both(self, vocals, insts):
        """Both tracks through stage 2: the 6-s chunks (300 frames) of vocals
        and instrumentals share batches, then the shorter tail of each."""
        offs = [self._stage2_offsets(t) for t in (vocals, insts)]
        T = offs[0].shape[0]
        dur = T // 50 // 6 * 6
        jobs = [(ti, c) for ti in range(2) for c in range(dur // 6)]
        outs = {}
        bs = max(1, int(self.stage2_batch_size))
        for i in range(0, len(jobs), bs):
            grp = jobs[i:i + bs]
            res = self._stage2_rows(np.stack([offs[ti][c * 300:(c + 1) * 300] for ti, c in grp]))
            outs.update({j: r for j, r in zip(grp, res)})
        if dur * 50 != T:
            res = self._stage2_rows(np.stack([offs[ti][dur * 50:] for ti in range(2)]))
            outs.update({(ti, "end"): res[ti] for ti in range(2)})
        result = []
        for ti in range(2):
            parts = [outs[(ti, c)] for c in range(dur // 6)]
            if dur * 50 != T:
                parts.append(outs[(ti, "end")])
            result.append(fix_invalid_codes(self.codectool_stage2.ids2npy(np.concatenate(parts))))
        return result

    def _decode16k(self, codes):
        torch = self.torch
        with torch.no_grad():
            w = self.codec.decode(torch.as_tensor(codes.astype(np.int16), dtype=torch.long)
                                  .unsqueeze(0).permute(1, 0, 2).to(self.device))
        return w.cpu().squeeze(0)

    @staticmethod
    def _save_audio(wav, path, sample_rate, rescale=False):
        import torchaudio
        os.makedirs(os.path.dirname(path), exist_ok=True)
        limit = 0.99
        wav = wav * min(limit / wav.abs().max(), 1) if rescale else wav.clamp(-limit, limit)
        torchaudio.save(str(path), wav, sample_rate=sample_rate, encoding="PCM_S",
                        bits_per_sample=16)

    def _stage2_and_decode(self, vocals, insts, run_dir):
        """Returns (mono float audio, sample rate, path of the final file)."""
        import time
        t = time.time()
        if self.stage2_fast:
            v2, i2 = self._stage2_both(vocals, insts)
        else:
            v2, i2 = self._stage2(vocals), self._stage2(insts)
        self._t_stage2 = time.time() - t
        vw, iw = self._decode16k(v2), self._decode16k(i2)
        if self.decode == "recon16k":
            mix = (vw + iw).clamp(-0.99, 0.99).numpy()
            return (mix.mean(0) if mix.ndim == 2 else mix).astype(np.float32), 16000, None
        import soundfile as sf
        from vocoder import process_audio
        from post_process_audio import replace_low_freq_with_energy_matched
        s2 = os.path.join(run_dir, "stage2")
        os.makedirs(s2, exist_ok=True)
        np.save(os.path.join(s2, "song_vtrack.npy"), v2)
        np.save(os.path.join(s2, "song_itrack.npy"), i2)
        rec = os.path.join(run_dir, "recons")
        self._save_audio(vw, os.path.join(rec, "song_vtrack.mp3"), 16000)
        self._save_audio(iw, os.path.join(rec, "song_itrack.mp3"), 16000)
        a, sr = sf.read(os.path.join(rec, "song_itrack.mp3"))
        b, _ = sf.read(os.path.join(rec, "song_vtrack.mp3"))
        recons_mix = os.path.join(rec, "mix", "song_mixed.mp3")
        os.makedirs(os.path.dirname(recons_mix), exist_ok=True)
        sf.write(recons_mix, a + b, sr)
        ns = types.SimpleNamespace(cuda_idx=self.device.index or 0)
        stems = os.path.join(run_dir, "vocoder", "stems")
        inst = process_audio(os.path.join(s2, "song_itrack.npy"), os.path.join(stems, "itrack.mp3"),
                             False, ns, self.inst_decoder, self.codec)
        voc = process_audio(os.path.join(s2, "song_vtrack.npy"), os.path.join(stems, "vtrack.mp3"),
                            False, ns, self.vocal_decoder, self.codec)
        vocoder_mix = os.path.join(run_dir, "vocoder", "mix", "song_mixed.mp3")
        self._save_audio(inst + voc, vocoder_mix, 44100)
        final = os.path.join(run_dir, "song_mixed.mp3")
        replace_low_freq_with_energy_matched(a_file=recons_mix, b_file=vocoder_mix,
                                             c_file=final, cutoff_freq=5500.0)
        from formadherence.audio_io import read_audio
        audio, sr = read_audio(final)
        audio = np.asarray(audio, dtype=np.float32)
        return (audio.mean(1) if audio.ndim == 2 else audio), int(sr), final

    # -- hook A: log-probs of the sampled tokens ---------------------------

    def _model_ctx(self, model):
        """Context manager selecting the policy (None), the reference
        ("reference" = adapters off), or an explicit module."""
        import contextlib
        if model is None:
            return contextlib.nullcontext(self.stage1)
        if isinstance(model, str) and model == "reference":
            if not self.lora:
                return contextlib.nullcontext(self.stage1)   # untrained model = reference
            stage1 = self.stage1

            @contextlib.contextmanager
            def off():
                with stage1.disable_adapter():
                    yield stage1
            return off()
        return contextlib.nullcontext(model)

    def _span_logprobs(self, m, ids, span, mask_np, with_grad):
        """log-probs (float32, 1-D) of the sampled tokens of one section."""
        torch = self.torch
        c0, g0, g1 = span
        x = ids[c0:g1].unsqueeze(0)
        n_keep = g1 - g0 + 1                     # logits at positions g0-1 .. g1-1
        kw = {"use_cache": False}
        if self._keep_kw:
            kw[self._keep_kw] = n_keep
        ctx = torch.enable_grad() if with_grad else torch.no_grad()
        with ctx:
            logits = m(input_ids=x, **kw).logits[0]
            logits = logits[-n_keep:-1]                          # predict raw[g0:g1]
            logp = torch.log_softmax(logits[:, TEXT_TOKENS_END:].float(), dim=-1)
            tgt = (ids[g0:g1] - TEXT_TOKENS_END).clamp(min=0)
            lp = logp.gather(1, tgt.unsqueeze(1)).squeeze(1)
            keep = torch.as_tensor(mask_np[g0:g1], device=lp.device)
            return lp[keep]

    def score_tokens(self, song: GeneratedSong, model=None, with_grad: bool = True):
        """hook A: log-probs of the sampled stage-1 tokens under `model`
        (None = policy, "reference" = adapters off), in sampling order, as a
        1-D float32 tensor. Keeps the graph when with_grad=True (all sections at
        once -- for training prefer grpo_backward, one section at a time)."""
        self._lazy_load()
        torch = self.torch
        ids = torch.as_tensor(song.token_ids, device=self.device)
        mask = song.meta["yue_action_mask"]
        with self._model_ctx(model) as m:
            was = m.training
            m.train(bool(with_grad and self.gradient_checkpointing and self.lora))
            try:
                parts = [self._span_logprobs(m, ids, s, mask, with_grad)
                         for s in song.meta["yue_spans"]]
            finally:
                m.train(was)
        return torch.cat(parts)

    def reference_logprobs(self, song: GeneratedSong):
        """Log-probs of the sampled tokens under the reference (adapters off);
        cached on the song (they do not change during a step)."""
        if song.meta.get("_ref_logprobs") is None:
            song.meta["_ref_logprobs"] = self.score_tokens(song, model="reference",
                                                           with_grad=False)
        return song.meta["_ref_logprobs"]

    def kl_to_reference(self, song: GeneratedSong) -> float:
        """How far the sampling policy has drifted from base YuE on this song:
        mean k3 KL estimate over its sampled tokens (0 = identical)."""
        self._lazy_load()
        if not self.lora or song.token_logprobs is None:
            return 0.0
        d = self.reference_logprobs(song) - song.token_logprobs.to(self.device)
        return float((self.torch.exp(d) - d - 1).mean())

    def logprob_backward(self, song: GeneratedSong, weight: float, scale: float = 1.0,
                         normalize: bool = True) -> float:
        """Back-propagate  weight * (mean, or sum if normalize=False, of the
        sampled tokens' log-probs)  one section at a time. weight -1 = SFT on
        this song (raise its likelihood); DPO passes +/- its coefficient.
        Returns the mean log-prob (before the update)."""
        self._lazy_load()
        torch = self.torch
        ids = torch.as_tensor(song.token_ids, device=self.device)
        mask = song.meta["yue_action_mask"]
        n_total = int(np.asarray(mask).sum()) if normalize else 1
        m = self.stage1
        was = m.training
        m.train(bool(self.gradient_checkpointing and self.lora))
        tot, n = 0.0, 0
        try:
            for s in song.meta["yue_spans"]:
                lp = self._span_logprobs(m, ids, s, mask, with_grad=True)
                ((weight * lp.sum() / n_total) * scale).backward()
                tot += float(lp.detach().sum())
                n += lp.numel()
        finally:
            m.train(was)
        return tot / max(1, n)

    def grpo_backward(self, song: GeneratedSong, advantage: float, clip_ratio: float,
                      kl_coeff: float, scale: float = 1.0, ref_model="reference") -> float:
        """GRPO loss for one song, back-propagated one section at a time
        (same gradient as the all-at-once loss, much less memory). Returns the
        loss value. ref_model: "reference" (adapters off), a module, or None
        (KL against the behaviour log-probs)."""
        self._lazy_load()
        torch = self.torch
        from .rl_loop import grpo_token_terms
        ids = torch.as_tensor(song.token_ids, device=self.device)
        mask = song.meta["yue_action_mask"]
        spans = song.meta["yue_spans"]
        old_all = song.token_logprobs.to(self.device)
        if ref_model is None:
            ref_all = old_all
        elif isinstance(ref_model, str) and ref_model == "reference":
            ref_all = self.reference_logprobs(song)
        else:
            ref_all = self.score_tokens(song, model=ref_model, with_grad=False)
        n_total = old_all.numel()
        total, o, n_clip = 0.0, 0, 0
        m = self.stage1
        was = m.training
        m.train(bool(self.gradient_checkpointing and self.lora))
        try:
            for s in spans:
                cur = self._span_logprobs(m, ids, s, mask, with_grad=True)
                n = cur.numel()
                terms = grpo_token_terms(cur, old_all[o:o + n], ref_all[o:o + n],
                                         float(advantage), clip_ratio, kl_coeff)
                with torch.no_grad():
                    ratio = torch.exp(cur.detach() - old_all[o:o + n])
                    n_clip += int(((ratio < 1 - clip_ratio) | (ratio > 1 + clip_ratio)).sum())
                loss = terms.sum() / n_total
                (loss * scale).backward()
                total += float(loss.detach())
                o += n
        finally:
            m.train(was)
        self.last_backward_stats = {"clip_frac": n_clip / max(1, n_total)}
        return total
