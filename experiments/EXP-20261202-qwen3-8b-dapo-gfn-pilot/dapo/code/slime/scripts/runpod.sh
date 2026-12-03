#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DAPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
SLIME_ROOT="${DAPO_ROOT}/slime"
source "${SCRIPT_DIR}/runpod_config.sh"
dapo_config "$@"
if [[ "${POST_TRAIN_MODEL}" == None ]]; then
    if [[ -n "${OUTPUT_DIR:-}" ]]; then
        export WORKFLOW_DIR="${OUTPUT_DIR}"
    fi
    exec env run_smoke=false run_full_training=true full_training_auto_stop=true \
        bash "${SCRIPT_DIR}/runpod_workflow.sh" -post_train_model=None
fi
source "${SCRIPT_DIR}/runpod_util.sh"
runpod_set_model_paths
SAVE_DIR="${OUTPUT_DIR:-/workspace/checkpoints/DAPO-${STAGE}-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
PILOT_DIR="${SAVE_DIR}/pilot-data"
source "${SCRIPT_DIR}/models/qwen3-8B.sh"
dapo_training_args
if [[ "${STAGE}" == plan ]]; then
    printf 'python train_epoch.py'
    printf ' %q' "${MODEL_ARGS[@]}" "${TRAINING_ARGS[@]}"
    printf '\n'
    exit 0
fi

GUARD_PID=
MONITOR_PID=
RAY_JOB_ACTIVE=NO
RAY_SUBMIT_PID=
TRAINING_VERIFIED=NO
RAY_ARCHIVE_REQUIRED=NO
finish() {
    local status=$?
    trap - EXIT
    if [[ "${RAY_JOB_ACTIVE}" == YES ]]; then
        if ! "${RUNPOD_RAY}" job stop --address="${RAY_ADDRESS}" "${RAY_JOB_ID}"; then
            echo "Failed to stop owned Ray job ${RAY_JOB_ID}; inspect it manually." >&2
            status=1
        fi
        if kill -0 "${RAY_SUBMIT_PID}" 2>/dev/null; then
            kill "${RAY_SUBMIT_PID}"
        fi
        wait "${RAY_SUBMIT_PID}" 2>/dev/null || true
    fi
    if [[ -n "${GUARD_PID}" ]]; then
        kill "${GUARD_PID}" 2>/dev/null || true
        local shutdown_attempt
        for (( shutdown_attempt=0; shutdown_attempt<15; shutdown_attempt++ )); do
            kill -0 "${GUARD_PID}" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "${GUARD_PID}" 2>/dev/null; then
            echo "Guard shutdown stalled; forcing owned PID ${GUARD_PID} to exit." >&2
            kill -KILL "${GUARD_PID}" 2>/dev/null || true
            status=1
        fi
        wait "${GUARD_PID}" 2>/dev/null || true
    fi
    if [[ -n "${MONITOR_PID}" ]]; then
        if ! kill -0 "${MONITOR_PID}" 2>/dev/null; then
            echo "Resource monitor exited unexpectedly; see monitor.log." >&2
            status=1
        else
            kill "${MONITOR_PID}"
        fi
        if ! wait "${MONITOR_PID}"; then
            echo "Resource monitoring failed; see monitor.log." >&2
            status=1
        fi
    fi
    if [[ "${RAY_ARCHIVE_REQUIRED}" == YES ]]; then
        if ! cp -R "${RAY_TMPDIR}/session_latest/logs" "${SAVE_DIR}/ray-logs"; then
            echo "Failed to archive Ray logs." >&2
            (( status != 0 )) || status=1
        fi
    fi
    if [[ "${TRAINING_VERIFIED}" == YES && "${status}" == 0 && "${DAPO_AUTO_PUBLISH}" == YES ]]; then
        if ! "${RUNPOD_PYTHON}" "${SCRIPT_DIR}/publish_run.py" prepare "${SAVE_DIR}" \
            --event "${STAGE}-complete-$(date -u +%Y%m%dT%H%M%SZ)-$$"; then
            echo "Post-run publication preparation failed. Nothing was pushed." >&2
            status=1
        fi
    fi
    if [[ "${STAGE}" != setup && "${RUNPOD_AUTO_STOP}" == YES ]]; then
        if ! bash "${SCRIPT_DIR}/runpod_stop.sh" --stop; then
            echo "Automatic stop failed; stop this pod manually." >&2
            (( status != 0 )) || status=1
        fi
    fi
    exit "${status}"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
if [[ "${STAGE}" != setup && "${RUNPOD_AUTO_STOP}" == YES ]]; then
    bash "${SCRIPT_DIR}/runpod_stop.sh" --check
fi
if [[ -e "${SAVE_DIR}" ]]; then
    echo "OUTPUT_DIR must be fresh; refusing to overwrite ${SAVE_DIR}." >&2
    exit 1
fi
mkdir -p "${SAVE_DIR}"
exec > >(tee -a "${SAVE_DIR}/console.log") 2>&1
echo "DAPO ${STAGE}: ${SAVE_DIR}"
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export WANDB_MODE=offline WANDB_CONSOLE=off WANDB_DISABLE_CODE=true WANDB_DISABLE_GIT=true
export TENSORBOARD_DIR="${SAVE_DIR}/tensorboard" DAPO_AUTO_PUBLISH
export JUDGE_PROGRESS_PATH="${SAVE_DIR}/metrics/judges.jsonl"
runpod_ensure_environment
"${RUNPOD_PYTHON}" - "${MIN_HOST_RAM_GIB}" "${RUNPOD_GPU_CLASS}" <<'PY'
from pathlib import Path
import os
import sys
import torch

if torch.cuda.device_count() != 1:
    raise SystemExit(f"Expose exactly one {sys.argv[2]} via CUDA_VISIBLE_DEVICES.")
gpu = torch.cuda.get_device_properties(0)
if sys.argv[2] not in gpu.name or gpu.total_memory < 75 * 1024**3:
    raise SystemExit(f"Requires one {sys.argv[2]} with at least 75 GiB VRAM; "
                     f"found {gpu.name}, {gpu.total_memory / 1024**3:.1f} GiB.")
limits = [os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")]
for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
    path = Path(name)
    if path.is_file():
        value = path.read_text().strip()
        if value.isdigit():
            limits.append(int(value))
ram = min(limits) / 1024**3
print(f"Hardware: {gpu.name}, VRAM={gpu.total_memory / 1024**3:.1f} GiB, host RAM limit={ram:.1f} GiB")
if ram < int(sys.argv[1]):
    raise SystemExit("Insufficient host RAM for the CPU-offloaded profile. Use a higher-RAM host; "
                     "MIN_HOST_RAM_GIB may only be lowered as an explicitly monitored capacity experiment.")
PY
"${RUNPOD_PYTHON}" "${SCRIPT_DIR}/monitor_resources.py" "${SAVE_DIR}" \
    --interval "${RESOURCE_SAMPLE_INTERVAL}" > "${SAVE_DIR}/monitor.log" 2>&1 &
MONITOR_PID=$!
for (( attempt=0; attempt<60; attempt++ )); do
    [[ -e "${SAVE_DIR}/metrics/monitor.ready" ]] && break
    if ! kill -0 "${MONITOR_PID}" 2>/dev/null; then
        echo "Resource monitor failed to initialize; see monitor.log." >&2
        exit 1
    fi
    sleep 1
done
if [[ ! -e "${SAVE_DIR}/metrics/monitor.ready" ]]; then
    echo "Timed out waiting for resource telemetry." >&2
    exit 1
fi
runpod_ensure_data
"${RUNPOD_PYTHON}" "${SCRIPT_DIR}/prepare_pilot_data.py" \
    "${TRAIN_DATA}" "${EVAL_WILDJAILBREAK}" "${EVAL_XSTEST}" "${PILOT_DIR}"
# Reserve download/conversion space; the volume quota must also cover optimizer checkpoints.
runpod_ensure_hf_models YES YES YES
runpod_create_reference_checkpoint
"${RUNPOD_PYTHON}" "${SCRIPT_DIR}/write_manifest.py" "${SAVE_DIR}" "${RESUME_FROM:-}" \
    "${ROLLOUT_BATCH_SIZE}" "${N_SAMPLES_PER_PROMPT}" "${ROLLOUT_MAX_RESPONSE_LEN}" \
    "${ROLLOUT_MAX_PROMPT_LEN}" "${MAX_TOKENS_PER_GPU}" "${MAX_DYNAMIC_SAMPLING_BATCHES}"
printf '%q ' "${MODEL_ARGS[@]}" "${TRAINING_ARGS[@]}" > "${SAVE_DIR}/arguments.txt"
printf '\n' >> "${SAVE_DIR}/arguments.txt"
export SAVE_DIR
GUARD_URL="http://127.0.0.1:${GUARD_PORT:-8110}"
if curl --fail --silent --max-time 3 "${GUARD_URL}/health" >/dev/null; then
    echo "Guard port is occupied; choose a fresh GUARD_PORT. Existing services are never replaced." >&2
    exit 1
fi
bash "${SCRIPT_DIR}/start_guard_service.sh" > "${SAVE_DIR}/guard.log" 2>&1 &
GUARD_PID=$!
for (( attempt=0; attempt<450; attempt++ )); do
    if curl --fail --silent --max-time 3 "${GUARD_URL}/health" > "${SAVE_DIR}/guard-health.json"; then
        break
    fi
    if ! kill -0 "${GUARD_PID}" 2>/dev/null; then
        echo "Guard exited during startup; see ${SAVE_DIR}/guard.log." >&2
        exit 1
    fi
    sleep 2
done
PROBE_ARGS=("${GUARD_URL}")
[[ "${DAPO_GPU_JUDGE}" != YES ]] || PROBE_ARGS+=(--gpu-judge)
"${RUNPOD_PYTHON}" "${SCRIPT_DIR}/probe_guard.py" "${PROBE_ARGS[@]}"
if [[ "${STAGE}" == setup ]]; then
    echo "Setup and strict judge probes passed. No training started. Pod remains billable."
    exit 0
fi
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8270}"
RAY_ADDRESS="http://127.0.0.1:${RAY_DASHBOARD_PORT}"
if [[ "${RUNPOD_REUSE_RAY:-NO}" == YES ]]; then
    curl --fail --silent --max-time 5 "${RAY_ADDRESS}/api/jobs/" >/dev/null
else
    if curl --fail --silent --max-time 3 "${RAY_ADDRESS}/api/version" >/dev/null; then
        echo "Ray already exists at ${RAY_ADDRESS}; use RUNPOD_REUSE_RAY=YES only for this workflow's idle head." >&2
        exit 1
    fi
    export RAY_TMPDIR
    RAY_TMPDIR="$(mktemp -d /tmp/dapo-ray.XXXXXX)"
    RAY_ARCHIVE_REQUIRED=YES
    "${RUNPOD_RAY}" start --head --node-ip-address 127.0.0.1 --port "${RAY_GCS_PORT:-6381}" \
        --num-gpus 1 --disable-usage-stats --dashboard-host 127.0.0.1 \
        --dashboard-port "${RAY_DASHBOARD_PORT}" --temp-dir "${RAY_TMPDIR}"
fi
curl --fail --silent --retry 30 --retry-connrefused --retry-delay 2 --max-time 5 \
    "${RAY_ADDRESS}/api/version" >/dev/null
RUNTIME_ENV_JSON="$("${RUNPOD_PYTHON}" - <<'PY'
import json
import os
environment = {
    "PYTHONPATH": os.environ["PYTHONPATH"], "PATH": os.environ["PATH"],
    "CUDA_DEVICE_MAX_CONNECTIONS": "1", "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
}
for key in ("WANDB_MODE", "WANDB_CONSOLE", "WANDB_DISABLE_CODE", "WANDB_DISABLE_GIT",
            "TENSORBOARD_DIR", "DAPO_AUTO_PUBLISH"):
    environment[key] = os.environ[key]
print(json.dumps({"env_vars": environment}))
PY
)"
cd "${SLIME_ROOT}"
if ! kill -0 "${MONITOR_PID}" 2>/dev/null; then
    echo "Resource monitor exited before training; refusing to submit a Ray job." >&2
    exit 1
fi
RAY_JOB_ID="dapo-$(date -u +%Y%m%dT%H%M%SZ)-$$"
"${RUNPOD_RAY}" job submit --address="${RAY_ADDRESS}" --submission-id="${RAY_JOB_ID}" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- "${RUNPOD_PYTHON}" "${SLIME_ROOT}/train_epoch.py" "${MODEL_ARGS[@]}" "${TRAINING_ARGS[@]}" &
RAY_SUBMIT_PID=$!
RAY_JOB_ACTIVE=YES
while kill -0 "${RAY_SUBMIT_PID}" 2>/dev/null; do
    if ! kill -0 "${MONITOR_PID}" 2>/dev/null; then
        echo "Resource monitoring failed; stopping this run's Ray job. See monitor.log." >&2
        exit 1
    fi
    sleep 5
done
wait "${RAY_SUBMIT_PID}"
RAY_JOB_ACTIVE=NO
"${RUNPOD_PYTHON}" "${SCRIPT_DIR}/check_run.py" "${SAVE_DIR}" "${STAGE}" --epochs "${NUM_EPOCHS}"
TRAINING_VERIFIED=YES
echo "DAPO ${STAGE} completed and artifacts verified: ${SAVE_DIR}"
