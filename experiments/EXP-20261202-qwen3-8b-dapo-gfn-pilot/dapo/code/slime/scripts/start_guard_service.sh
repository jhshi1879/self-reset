#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SLIME_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/runpod_util.sh"
runpod_ensure_environment
runpod_set_model_paths
runpod_ensure_guard_environment
export OMP_NUM_THREADS="${GUARD_CPU_THREADS:-8}" MKL_NUM_THREADS="${GUARD_CPU_THREADS:-8}"
export PYTHONNOUSERSITE=1
GUARD_ARGS=(--host 127.0.0.1 --port "${GUARD_PORT:-8110}")
case "${DAPO_GPU_JUDGE:-NO}" in
    YES)
        export PYTORCH_ALLOC_CONF=backend:cudaMallocAsync PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
        GUARD_ARGS+=(--dapo-gpu-judge --eval-device-map cuda:0)
        ;;
    NO) export CUDA_VISIBLE_DEVICES=""; GUARD_ARGS+=(--eval-device-map cpu) ;;
    *) echo "DAPO_GPU_JUDGE must be YES or NO." >&2; exit 1 ;;
esac
exec "${GUARD_PYTHON}" -m slime.services.guard_service \
    --safety-guard-model-path "${SAFETY_GUARD_MODEL_PATH}" \
    --eval-model-path "${EVAL_MODEL_PATH}" \
    --llama-guard-model-path "${LLAMA_GUARD_MODEL_PATH}" \
    "${GUARD_ARGS[@]}"
