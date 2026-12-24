#!/usr/bin/env bash
set -euo pipefail

export SKIM_STAGE="${SKIM_STAGE:-stage1_reconstruction}"
export ENV_FILE="${1:-${ENV_FILE:-configs/stage1_reconstruction.env.example}}"

if ! python -c "import deepspeed" >/dev/null 2>&1; then
  export USE_DEEPSPEED=false
fi

if [ -n "${NUM_GPUS:-}" ] && [ "${NUM_GPUS}" -gt 1 ]; then
  if python -c "import deepspeed" >/dev/null 2>&1; then
    DS_ARGS=(--num_gpus="${NUM_GPUS}")
    if [ -n "${MASTER_PORT:-}" ]; then
      DS_ARGS+=(--master_port="${MASTER_PORT}")
    fi
    python -m deepspeed.launcher.runner "${DS_ARGS[@]}" code/train.py
  else
    TR_ARGS=(--nproc_per_node="${NUM_GPUS}")
    if [ -n "${MASTER_PORT:-}" ]; then
      TR_ARGS+=(--master_port="${MASTER_PORT}")
    fi
    python -m torch.distributed.run "${TR_ARGS[@]}" code/train.py
  fi
elif [ "${LAUNCHER:-python}" = "deepspeed" ]; then
  python -m deepspeed.launcher.runner code/train.py
else
  python code/train.py
fi
