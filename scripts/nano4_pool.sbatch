#!/bin/bash
# Pool generation / evaluation on NCHC Nano4 (Slurm, H200).
#
# Nano4's p_8gpus QoS allows 1-8 GPUs per job but only 4 running jobs (and 9
# submitted) per user. So each job runs several shards at once, one per GPU:
#   NSHARDS = 8 shards in total; array task i runs shards i*G .. i*G+G-1 on
#   its G GPUs (default --array=0-3 with 2 GPUs each = shards 0-7).
# Shard s gets the s-th contiguous slice of the prompts file and writes to
# ${OUT}_s. The slices depend only on NSHARDS, so a partial submission
# (--array=0 for a test, --array=2 to redo one task) uses the same split.
# Re-submitting resumes (generate_eval.py skips finished songs).
#
#   mkdir -p logs
#   sbatch scripts/nano4_pool.sbatch                          # pool: seeds 6-11 (default)
#   SEED_FROM=0 N_SEEDS=6 sbatch scripts/nano4_pool.sbatch    # seeds 0-5 instead
#   sbatch --array=0 --partition=dev --time=00:55:00 scripts/nano4_pool.sbatch   # quick test
#
# Held-out evaluation (one submission per model; keep the same shard count):
#   PROMPTS=configs/prompts_heldout_v2.json OUT=outputs/eval_base_v2 SEED_FROM=0 N_SEEDS=4 \
#       sbatch --job-name=fa-eval-base scripts/nano4_pool.sbatch
#   PROMPTS=configs/prompts_heldout_v2.json OUT=outputs/eval_rft1_v2 SEED_FROM=0 N_SEEDS=4 \
#       ADAPTER=runs/rft_pool_r1/adapter_final sbatch --job-name=fa-eval-rft1 scripts/nano4_pool.sbatch
#
# Do NOT change NSHARDS for an OUT that already has songs: the prompt slices
# would move and songs would be made twice. For a different split, use a new
# OUT. (More GPUs per job: --gres=gpu:4 --array=0-1 keeps NSHARDS=8.)
#
# Default seeds 6-11: the old server makes seeds 0-5 for all 93 prompts, so
# this adds new songs with no overlap (same prompts file = same prompt_index).

#SBATCH --job-name=fa-pool
#SBATCH --account=acd110166
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
module load miniconda3/26.1.1
eval "$(conda shell.bash hook)"
conda activate fa

export HF_HOME=/work/$USER/hf_cache
export TORCH_HOME=/work/$USER/torch_cache     # EnCodec weights (scoring)
export HF_HUB_OFFLINE=1                       # compute nodes may lack internet: prefetch on the login node
CLAP_LOCAL=/work/$USER/models/clap-htsat-unfused
[[ -d "$CLAP_LOCAL" ]] && export FA_CLAP_MODEL="$CLAP_LOCAL"
export PYTHONUNBUFFERED=1
cd /work/$USER/form-adherence-research
mkdir -p logs results

PROMPTS=${PROMPTS:-configs/prompts_train_v2.json}
SEED_FROM=${SEED_FROM:-6}
N_SEEDS=${N_SEEDS:-12}                        # exclusive end: seeds SEED_FROM .. N_SEEDS-1
OUT=${OUT:-outputs/pool_r1_n4}
ADAPTER=${ADAPTER:-}                          # empty = base YuE

# GPUs Slurm gave this job (it sets CUDA_VISIBLE_DEVICES, e.g. "0,1")
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:?no GPU allocated}"
G=${#GPUS[@]}
I=${SLURM_ARRAY_TASK_ID:-0}
S=${NSHARDS:-8}                               # shards in total (fixed: defines the prompt slices)
N=$(python -c "import json; print(len(json.load(open('$PROMPTS'))))")

echo "array task $I on $(hostname): $G GPU(s) [${CUDA_VISIBLE_DEVICES}], $S shards in total"
echo "prompts $PROMPTS ($N), seeds $SEED_FROM-$((N_SEEDS - 1)), adapter ${ADAPTER:-none}, out ${OUT}_*"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

run_shard() {                                 # $1 = local GPU id, $2 = shard number
    local gpu=$1 s=$2
    local lo=$(( s * N / S )) hi=$(( (s + 1) * N / S - 1 ))
    local log="logs/${SLURM_JOB_NAME:-fa}_${SLURM_ARRAY_JOB_ID:-0}_shard${s}.out"
    if (( lo > hi )); then echo "shard $s: no prompts" > "$log"; return; fi
    {
        echo "shard $s: prompts $lo-$hi on GPU $gpu"
        CUDA_VISIBLE_DEVICES=$gpu python scripts/generate_eval.py --prompts "$PROMPTS" \
            --out_dir "${OUT}_${s}" --seed_from "$SEED_FROM" --n_seeds "$N_SEEDS" \
            --prompt_ids "$lo-$hi" --max_new_tokens 3000 --stage2_batch_size 16 \
            ${ADAPTER:+--adapter "$ADAPTER"}
        CUDA_VISIBLE_DEVICES=$gpu python scripts/score_corpus.py --corpus "${OUT}_${s}/corpus.json" \
            --config configs/eval_sfb.json --reward_config configs/rl_grpo.json \
            --cache_dir /work/$USER/cache/embeddings --out_csv "results/$(basename "$OUT")_${s}.csv"
        echo "shard $s: done"
    } > "$log" 2>&1
}

pids=()
for g in $(seq 0 $(( G - 1 ))); do
    s=$(( I * G + g ))
    if (( s >= S )); then echo "GPU ${GPUS[$g]}: no shard (shard $s >= NSHARDS=$S), idle"; continue; fi
    echo "starting shard $s on GPU ${GPUS[$g]} -> logs/${SLURM_JOB_NAME:-fa}_${SLURM_ARRAY_JOB_ID:-0}_shard${s}.out"
    run_shard "${GPUS[$g]}" "$s" &
    pids+=($!)
done

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "all shards of task $I finished (failures: $fail)"
exit $fail
