#!/usr/bin/env bash
# Form-adherence research: full environment setup, from nothing to RL training.
#
#   bash install.sh                       # everything except the optional extras
#   INSTALL_SONGFORMER=1 bash install.sh  # also SongFormer (segmentation experiments)
#   INSTALL_SALAMI=1 bash install.sh      # also the SALAMI download tools
#   INSTALL_YUE=0 INSTALL_RL=0 bash install.sh   # metric only (no generator)
#
# Safe to run again: finished steps are skipped. Every pip install that could
# touch the core stack is dry-run first; if it would replace torch, torchaudio,
# transformers or numpy, the script stops and says which (FORCE=1 overrides).
#
# Reproduces the setup that worked: Python 3.11, torch 2.4.0 + CUDA 12.1,
# transformers 4.51.1, flash-attn 2.6.3 (prebuilt wheel), peft 0.15.2.

set -euo pipefail

ENV_NAME="${ENV_NAME:-fa}"
PY_VERSION="${PY_VERSION:-3.11}"
INSTALL_YUE="${INSTALL_YUE:-1}"
INSTALL_RL="${INSTALL_RL:-1}"
INSTALL_SONGFORMER="${INSTALL_SONGFORMER:-0}"
INSTALL_SALAMI="${INSTALL_SALAMI:-0}"
FORCE="${FORCE:-0}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
YUE_DIR="$ROOT/external/YuE"
cd "$ROOT"

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
ok()   { printf '\033[1;32m    %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# pip install, but dry-run first and refuse to swap the core stack
guarded_pip() {
    local plan
    plan="$(pip install --dry-run "$@" 2>&1 | grep -i '^would install' || true)"
    if [[ -n "$plan" ]]; then
        echo "    $plan"
        local hit
        hit="$(echo "$plan" | grep -oiE '\b(torch|torchaudio|transformers|numpy)-[0-9][^ ]*' || true)"
        if [[ -n "$hit" && "$FORCE" != "1" ]]; then
            die "this would replace core packages: $(echo $hit). Not installing.
       Install the offending package with --no-deps, or rerun with FORCE=1 if you are sure."
        fi
    fi
    pip install "$@"
}

# ---------------------------------------------------------------- 1. conda env
step "1. conda environment '$ENV_NAME' (Python $PY_VERSION) + ffmpeg"
command -v conda >/dev/null || die "conda not found -- install Miniconda first"
eval "$(conda shell.bash hook)"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    ok "environment exists"
else
    conda create -n "$ENV_NAME" "python=$PY_VERSION" -y
fi
conda activate "$ENV_NAME"
command -v ffmpeg >/dev/null || conda install -c conda-forge ffmpeg -y
ok "python: $(python --version 2>&1), ffmpeg: $(command -v ffmpeg)"

# ---------------------------------------------------------------- 2. torch
step "2. PyTorch 2.4.0 + CUDA 12.1"
if python -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('2.4.0') else 1)" 2>/dev/null; then
    ok "torch already $(python -c 'import torch; print(torch.__version__)')"
else
    pip install torch==2.4.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
fi
python -c "import torch; print('    torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu available:', torch.cuda.is_available())"

# ---------------------------------------------------------------- 3. metric
step "3. metric packages"
pip install "numpy<2" scipy pytest soundfile librosa "transformers==4.51.1" encodec huggingface_hub safetensors

step "    tests (no GPU needed)"
python -m pytest -q tests | tail -2

# ---------------------------------------------------------------- 4. YuE
if [[ "$INSTALL_YUE" == "1" ]]; then
    step "4. YuE (generator)"
    command -v git >/dev/null || die "git not found"
    git lfs install >/dev/null 2>&1 || die "git-lfs not found -- conda install -c conda-forge git-lfs -y"
    if [[ -d "$YUE_DIR/.git" ]]; then ok "YuE repo exists"; else
        mkdir -p "$ROOT/external"
        git clone https://github.com/multimodal-art-projection/YuE.git "$YUE_DIR"
    fi
    if [[ -d "$YUE_DIR/inference/xcodec_mini_infer/final_ckpt" ]]; then ok "xcodec_mini_infer exists"; else
        (cd "$YUE_DIR/inference" && git clone https://huggingface.co/m-a-p/xcodec_mini_infer)
    fi

    step "    YuE requirements (dry run first)"
    guarded_pip -r "$YUE_DIR/requirements.txt"
    # descript-audiotools downgrades protobuf; put it back (its warning is harmless)
    pip install "protobuf==5.29.6"

    step "    flash-attn 2.6.3 (prebuilt wheel; never compiled)"
    if python -c "import flash_attn" 2>/dev/null; then
        ok "flash-attn $(python -c 'import flash_attn; print(flash_attn.__version__)')"
    else
        PY=$(python -c "import sys; print(f'cp{sys.version_info[0]}{sys.version_info[1]}')")
        ABI=$(python -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')")
        WHL="flash_attn-2.6.3+cu123torch2.4cxx11abi${ABI}-${PY}-${PY}-linux_x86_64.whl"
        if ! pip install --no-deps "https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/${WHL}"; then
            echo "    no prebuilt wheel for ${WHL}: using PyTorch attention (sdpa) instead."
            echo "    infer.py is switched here; the in-process scripts switch by themselves."
            echo "    Songs from this node must not be compared with flash-attn songs."
            sed -i 's/"flash_attention_2"/"sdpa"/g' "$YUE_DIR/inference/infer.py"
        fi
    fi

    step "    patch infer.py (section starts + last lyric section)"
    python scripts/patch_yue_infer.py --infer "$YUE_DIR/inference/infer.py" --fix_last_section

    step "    check the codec imports"
    (cd "$YUE_DIR/inference" && python -c "
import sys; sys.path += ['xcodec_mini_infer', 'xcodec_mini_infer/descriptaudiocodec']
from models.soundstream_hubert_new import SoundStream; print('    codec ok')")
fi

# ---------------------------------------------------------------- 5. RL
if [[ "$INSTALL_RL" == "1" ]]; then
    step "5. peft (LoRA for RL / RFT / DPO)"
    guarded_pip "peft==0.15.2"
fi

# ---------------------------------------------------------------- extras
if [[ "$INSTALL_SONGFORMER" == "1" ]]; then
    step "extra: SongFormer inference packages (NOT its requirements.txt)"
    guarded_pip muq x-transformers ema-pytorch loguru omegaconf einops
    python scripts/songformer_extract.py --check_env || true
fi
if [[ "$INSTALL_SALAMI" == "1" ]]; then
    step "extra: SALAMI download tools"
    guarded_pip mirdata internetarchive
fi

# ---------------------------------------------------------------- final check
step "final check: all tests (torch ones included now)"
python -m pytest -q tests | tail -2

cat <<EOF

Done. Activate with:  conda activate $ENV_NAME

Next (needs data and a GPU, so not run here):

  # 1. COPY the configs from your existing node -- do NOT recalibrate. A new
  #    calibration can give a slightly different reward and break every
  #    comparison so far. Copy the whole folder (eval_sfb.json, rl_grpo.json,
  #    the prompt files), e.g.:
  #      rsync -av OLD_NODE:~/CRL/form-adherence-research/configs/ configs/
  #    and, if you compare against existing results, results/ and the eval
  #    corpora too.
  # 2. check the embeddings match the old node (same CLAP/EnCodec numbers);
  #    needs the old embedding cache (shared storage, or copy it):
  python scripts/check_embedding_drift.py --manifest \$M --cache_dir \$DATA/cache/embeddings --n 3
  # 3. GPU smoke test: a 48 GB card with 30 GB+ free (24 GB card: add --stage2_batch_size 4)
  nvidia-smi --query-gpu=index,name,memory.free --format=csv
  CUDA_VISIBLE_DEVICES=1 python scripts/yue_rl_smoke.py --yue_repo external/YuE \\
      --prompts configs/prompts_train_short.json --prompt_index 1 --max_new_tokens 500 --config configs/rl_grpo.json

  Only on a brand-new project with no earlier results would you build configs
  from scratch (make_prompt_set.py, calibrate.py --mode rl_reward).
EOF
