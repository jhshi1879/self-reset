#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
session="${1:-dapo}"
mode="${2:-setup}"
if (( $# > 2 )); then
    shift 2
else
    set --
fi
source "${SCRIPT_DIR}/runpod_config.sh"
dapo_select_model "$@"
if ! [[ "${session}" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Invalid tmux session name." >&2; exit 1
fi
case "${mode}" in setup|smoke|resume-smoke|train|workflow) ;; *)
    echo "Mode must be setup, smoke, resume-smoke, train or workflow." >&2; exit 1 ;;
esac
command -v tmux >/dev/null || { echo "Install tmux on the pod first." >&2; exit 1; }
if tmux has-session -t "=${session}" 2>/dev/null; then
    echo "Session already exists; attach instead of launching again." >&2; exit 1
fi
if [[ "${mode}" == smoke || "${mode}" == resume-smoke || "${mode}" == train ]]; then
    dapo_config "${mode}"
fi
# Pass non-secret settings explicitly even if a tmux server was started earlier.
command_line="env"
for name in CONFIRM_RUN full_training_verified run_smoke run_full_training smoke_auto_stop \
    full_training_auto_stop WORKFLOW_DIR OUTPUT_DIR RUNPOD_AUTO_STOP RESUME_FROM \
    CUDA_VISIBLE_DEVICES RUNPOD_REUSE_RAY RAY_GCS_PORT RAY_DASHBOARD_PORT GUARD_PORT \
    GUARD_CPU_THREADS GUARD_REQUEST_TIMEOUT MIN_HOST_RAM_GIB RUNPOD_VENV RUNPOD_PYTHON \
    RUNPOD_RAY MEGATRON_PATH RUNPOD_MODEL_DIR HF_CHECKPOINT REF_LOAD GUARD_VENV HF_HOME RUNPOD_GPU_CLASS \
    HF_BASE_MODEL_REVISION QWEN3GUARD_GEN_MODEL_REVISION WILDGUARD_MODEL_REVISION LLAMA_GUARD_MODEL_REVISION \
    ROLLOUT_BATCH_SIZE N_SAMPLES_PER_PROMPT GLOBAL_BATCH_SIZE ROLLOUT_MAX_RESPONSE_LEN \
    ROLLOUT_MAX_PROMPT_LEN MAX_TOKENS_PER_GPU MAX_DYNAMIC_SAMPLING_BATCHES NUM_EPOCHS \
    DAPO_AUTO_PUBLISH RESOURCE_SAMPLE_INTERVAL DAPO_GPU_JUDGE CHECKPOINT_CACHE_ADVICE POST_TRAIN_MODEL \
    GFN_BETA GFN_REWARD_TEMPERATURE GFN_SUBTRAJECTORY_LAMBDA; do
    if declare -p "${name}" >/dev/null 2>&1; then
        printf -v assignment ' %q' "${name}=${!name}"
        command_line+="${assignment}"
    fi
done
if [[ "${mode}" == workflow ]]; then
    printf -v worker ' bash %q' "${SCRIPT_DIR}/runpod_workflow.sh"
else
    printf -v worker ' bash %q %q' "${SCRIPT_DIR}/runpod.sh" "${mode}"
fi
tmux new-session -d -s "${session}" "${command_line}${worker}"
echo "Started ${session}. Attach with: tmux attach -t ${session}"
echo "Use a saved Hugging Face login or pod-injected secrets; tokens are never put in the tmux command."
