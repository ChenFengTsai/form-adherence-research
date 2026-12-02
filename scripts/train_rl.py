#!/usr/bin/env python
"""RL mode: fine-tune YuE stage 1 toward form adherence with GRPO, using the
calibrated metric as reward. LoRA on the 7B stage-1 model; the KL reference is
the same model with the adapters off (no second copy).

Prerequisites:
  1. scripts/calibrate.py --mode rl_reward --out configs/rl_grpo.json
  2. scripts/yue_rl_smoke.py passes on your GPU (generation, log-probs, one update)

    CUDA_VISIBLE_DEVICES=1 python scripts/train_rl.py --config configs/rl_grpo.json \
        --prompts configs/prompts.json --yue_repo external/YuE \
        --stage1 m-a-p/YuE-s1-7B-anneal-en-cot --stage2 m-a-p/YuE-s2-1B-general \
        --group_size 4 --grad_accum_prompts 2 --max_new_tokens 1500 --save_every 10

Put everything on one GPU with CUDA_VISIBLE_DEVICES and keep --device cuda:0,
so YuE and the reward's CLAP/EnCodec share it.

Reward notes:
  * Relative score mode (default). The reward scores each section where YuE
    was asked to put it (boundaries_source = generator), no segmentation.
  * Start with forms that HAVE a repeat (ABA, ABAB).
  * COST: one rollout = one song (minutes on a shared A6000). group 4 x
    2 prompts = 8 songs per step. Use short sections (--max_new_tokens 1500
    = at most 30 s per section) for early experiments.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from formadherence.audio_io import add_extractor_args, spec_from_args, build_extractor


def load_prompts(path):
    """Prompt manifest: [{"target_form","lyrics","genre"}, ...]."""
    from formadherence.integration.rl_loop import PromptSpec
    with open(path) as f:
        raw = json.load(f)
    return [PromptSpec(target_form=p["target_form"], lyrics=p["lyrics"],
                       genre=p.get("genre", "")) for p in raw]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True,
                    help="RunConfig JSON with mode=rl_reward (calibrate.py --mode rl_reward)")
    ap.add_argument("--prompts", default="configs/prompts_train.json")
    ap.add_argument("--yue_repo", default="external/YuE")
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max_new_tokens", type=int, default=3000,
                    help="per section (50 frames/s x 2 tokens -> 3000 = 30 s)")
    ap.add_argument("--decode", default="final", choices=["final", "recon16k"])
    ap.add_argument("--stage2_batch_size", type=int, default=16,
                    help="6-s chunks per stage-2 batch; speed only, same result")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5,
                    help="LoRA learning rate (smoke test: 1e-4 moves one song +0.002 per step)")
    ap.add_argument("--kl_coeff", type=float, default=0.05)
    ap.add_argument("--axis_weights", default=None,
                    help="fixed reward axis weights, e.g. 1,1,1, instead of the curriculum "
                         "(which starts variation, the copy guard, at 0.2)")
    ap.add_argument("--ppo_epochs", type=int, default=1,
                    help="gradient steps per batch of songs (2-4 reuse the expensive rollouts)")
    ap.add_argument("--group_size", type=int, default=4)
    ap.add_argument("--grad_accum_prompts", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--audit_every", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--out_dir", default="runs/rl")
    ap.add_argument("--resume_adapter", default=None)
    ap.add_argument("--keep_audio_every", type=int, default=5,
                    help="keep the rollout audio of every Nth step (to listen); 0 = never")
    add_extractor_args(ap)
    args = ap.parse_args()

    import torch
    from formadherence import RunConfig
    from formadherence.integration import YuEGenerator, FormAdherenceReward
    from formadherence.integration.rl_loop import GRPOTrainer, GRPOConfig, audit_axis_growth

    cfg = RunConfig.from_json(args.config)
    if cfg.mode != "rl_reward":
        raise SystemExit("train_rl needs a mode=rl_reward config: "
                         "python scripts/calibrate.py --mode rl_reward ...")
    print(f"[cfg] metric score_mode={cfg.metric.score_mode} "
          f"generator boundaries={cfg.reward.use_generator_boundaries}")
    spec = spec_from_args(args)
    print(f"[extractor] {spec.describe()} -- must match what calibration used")
    reward_fn = FormAdherenceReward(build_extractor(spec), cfg.reward)

    os.makedirs(args.out_dir, exist_ok=True)
    policy = YuEGenerator(yue_repo_path=args.yue_repo, stage1_model=args.stage1,
                          stage2_model=args.stage2, device=args.device,
                          max_new_tokens=args.max_new_tokens, decode=args.decode,
                          stage2_batch_size=args.stage2_batch_size,
                          lora={"r": args.lora_r, "alpha": args.lora_alpha},
                          work_dir=os.path.join(args.out_dir, "rollouts"))
    if args.resume_adapter:
        policy.load_adapter(args.resume_adapter)
    params = policy.trainable_parameters()
    print(f"[lora] {sum(p.numel() for p in params) / 1e6:.1f}M trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    trainer = GRPOTrainer(policy=policy, reward_fn=reward_fn,
                          prompts=load_prompts(args.prompts),
                          config=GRPOConfig(group_size=args.group_size, lr=args.lr,
                                            kl_coeff=args.kl_coeff,
                                            grad_accum_prompts=args.grad_accum_prompts,
                                            ppo_epochs=args.ppo_epochs,
                                            **({"curriculum": [(0, tuple(float(x) for x in
                                                                         args.axis_weights.split(",")), {})]}
                                               if args.axis_weights else {}),
                                            max_steps=args.max_steps),
                          optimizer=optimizer, ref_model="reference")

    log_path = os.path.join(args.out_dir, "rl_log.jsonl")
    axis_history = []
    with open(log_path, "a") as logf:
        for step in range(args.max_steps):
            policy.keep_files = bool(args.keep_audio_every) and step % args.keep_audio_every == 0
            stats = trainer.train_step(step)
            axis_history.append(np.asarray(stats["axis_mean"], dtype=float))
            print(f"[step {step:4d}] reward_mean={stats['reward_mean']:.4f} "
                  f"reward_max={stats['reward_max']:.4f} axes={np.round(stats['axis_mean'], 3)} "
                  f"within-std={stats['reward_std_within']:.3f} "
                  f"zero_adv_groups={stats['zero_advantage_groups']} "
                  f"KL={stats['kl_ref_mean'] if stats['kl_ref_mean'] is None else round(stats['kl_ref_mean'], 4)} "
                  f"logp={stats['sample_logp_mean'] if stats['sample_logp_mean'] is None else round(stats['sample_logp_mean'], 3)} "
                  f"grad={stats['grad_norm'] if stats['grad_norm'] is None else round(stats['grad_norm'], 3)} "
                  f"clip={stats['clip_frac'] if stats['clip_frac'] is None else round(stats['clip_frac'], 3)} "
                  f"by_form={ {k: round(v, 3) for k, v in stats['reward_by_form'].items()} }")
            logf.write(json.dumps({"step": step, **{k: (v.tolist() if hasattr(v, "tolist") else v)
                                                    for k, v in stats.items()}}) + "\n")
            logf.flush()
            if step and step % args.audit_every == 0 and len(axis_history) > 1:
                print("[audit]", audit_axis_growth(axis_history))
            if args.save_every and (step + 1) % args.save_every == 0:
                path = os.path.join(args.out_dir, f"adapter_step{step + 1}")
                policy.save_adapter(path)
                print(f"[save] {path}")


if __name__ == "__main__":
    main()
