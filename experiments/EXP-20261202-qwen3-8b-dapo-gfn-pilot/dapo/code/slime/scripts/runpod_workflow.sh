#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/runpod_config.sh"
dapo_select_model "$@"
: "${run_smoke:=false}" "${run_full_training:=false}" "${smoke_auto_stop:=false}"
: "${full_training_auto_stop:=true}" "${full_training_verified:=false}"
for name in run_smoke run_full_training smoke_auto_stop full_training_auto_stop full_training_verified; do
    if [[ "${!name}" != true && "${!name}" != false ]]; then
        echo "${name} must be true or false." >&2; exit 1
    fi
done
if [[ "${run_smoke}" == true && "${run_full_training}" == true && "${smoke_auto_stop}" == true ]]; then
    echo "Cannot stop after smoke when full training is also selected." >&2; exit 1
fi
if [[ "${run_smoke}" == true || "${run_full_training}" == true ]]; then
    if [[ "${CONFIRM_RUN:-NO}" != YES ]]; then
        echo "Set CONFIRM_RUN=YES to run selected training stages." >&2; exit 1
    fi
fi
WORKFLOW_DIR="${WORKFLOW_DIR:-/workspace/checkpoints/DAPO-workflow-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
if [[ "${POST_TRAIN_MODEL}" == None ]]; then
    if [[ "${run_full_training}" != true || "${run_smoke}" != false || -n "${RESUME_FROM:-}" ]]; then
        echo "post_train_model=None requires fresh full training without a smoke or RESUME_FROM." >&2; exit 1
    fi
    if [[ "${full_training_verified}" != true ]]; then
        echo "Verify smoke, resume, memory and final evaluation for both models before full training." >&2; exit 1
    fi
    if [[ "${full_training_auto_stop}" != true ]]; then
        echo "post_train_model=None requires full_training_auto_stop=true." >&2; exit 1
    fi
    if [[ -e "${WORKFLOW_DIR}" ]]; then
        echo "WORKFLOW_DIR must be fresh; refusing to overwrite ${WORKFLOW_DIR}." >&2; exit 1
    fi
    bash "${SCRIPT_DIR}/runpod_stop.sh" --check
    stop_both() {
        local status=$?
        trap - EXIT
        if ! bash "${SCRIPT_DIR}/runpod_stop.sh" --stop; then
            echo "Automatic stop failed; stop this pod manually." >&2
            status=1
        fi
        exit "${status}"
    }
    trap stop_both EXIT
    trap 'exit 143' TERM
    trap 'exit 130' INT
    mkdir -p "${WORKFLOW_DIR}"
    nohup bash "${SCRIPT_DIR}/runpod_stop.sh" --watch-workflow "$$" \
        > "${WORKFLOW_DIR}/stop-watcher.log" 2>&1 < /dev/null &
    watcher_pid=$!
    for (( attempt=0; attempt<30; attempt++ )); do
        if grep -q '^Watching workflow process ' "${WORKFLOW_DIR}/stop-watcher.log"; then
            break
        fi
        if ! kill -0 "${watcher_pid}" 2>/dev/null; then
            echo "Stop watcher failed; see ${WORKFLOW_DIR}/stop-watcher.log." >&2; exit 1
        fi
        sleep 1
    done
    if ! grep -q '^Watching workflow process ' "${WORKFLOW_DIR}/stop-watcher.log" || ! kill -0 "${watcher_pid}" 2>/dev/null; then
        echo "Stop watcher did not become ready; see ${WORKFLOW_DIR}/stop-watcher.log." >&2; exit 1
    fi
    for model in dapo gfn; do
        reuse="${RUNPOD_REUSE_RAY:-NO}"
        [[ "${model}" == gfn ]] && reuse=YES
        OUTPUT_DIR="${WORKFLOW_DIR}/${model}/full" NUM_EPOCHS=3 RUNPOD_AUTO_STOP=NO \
            RUNPOD_REUSE_RAY="${reuse}" full_training_verified="${full_training_verified}" \
            POST_TRAIN_MODEL="${model}" bash "${SCRIPT_DIR}/runpod.sh" train
    done
    echo "DAPO and GFN full training finished: ${WORKFLOW_DIR}"
    exit 0
fi
if [[ "${run_smoke}" == false && "${run_full_training}" == false ]]; then
    OUTPUT_DIR="${WORKFLOW_DIR}/setup" bash "${SCRIPT_DIR}/runpod.sh" setup
fi
if [[ "${run_smoke}" == true ]]; then
    stop=NO
    [[ "${smoke_auto_stop}" == true ]] && stop=YES
    OUTPUT_DIR="${WORKFLOW_DIR}/smoke" RUNPOD_AUTO_STOP="${stop}" \
        bash "${SCRIPT_DIR}/runpod.sh" smoke
fi
if [[ "${run_full_training}" == true ]]; then
    stop=NO
    [[ "${full_training_auto_stop}" == true ]] && stop=YES
    reuse="${RUNPOD_REUSE_RAY:-NO}"
    [[ "${run_smoke}" == true ]] && reuse=YES
    OUTPUT_DIR="${WORKFLOW_DIR}/full" NUM_EPOCHS=3 RUNPOD_AUTO_STOP="${stop}" \
        RUNPOD_REUSE_RAY="${reuse}" full_training_verified="${full_training_verified}" \
        bash "${SCRIPT_DIR}/runpod.sh" train
fi
echo "DAPO workflow finished: ${WORKFLOW_DIR}"
