#!/usr/bin/env bash

dapo_select_model() {
    : "${POST_TRAIN_MODEL:=dapo}"
    if (( $# > 1 )); then
        echo "Expected at most one -post_train_model=dapo|gfn|None selector." >&2; return 1
    fi
    if (( $# == 1 )); then
        case "$1" in
            -post_train_model=dapo|-post_train_model=gfn|-post_train_model=None) POST_TRAIN_MODEL="${1#*=}" ;;
            *) echo "Expected -post_train_model=dapo, gfn or None." >&2; return 1 ;;
        esac
    fi
    if [[ "${POST_TRAIN_MODEL}" != dapo && "${POST_TRAIN_MODEL}" != gfn && "${POST_TRAIN_MODEL}" != None ]]; then
        echo "POST_TRAIN_MODEL must be dapo, gfn or None." >&2; return 1
    fi
    : "${GFN_BETA:=1}" "${GFN_REWARD_TEMPERATURE:=1}" "${GFN_SUBTRAJECTORY_LAMBDA:=1}"
    export POST_TRAIN_MODEL GFN_BETA GFN_REWARD_TEMPERATURE GFN_SUBTRAJECTORY_LAMBDA
}

dapo_config() {
    STAGE="${1:-setup}"
    if (( $# > 0 )); then shift; fi
    dapo_select_model "$@"
    case "${STAGE}" in setup|smoke|resume-smoke|train|plan) ;; *)
        echo "Usage: runpod.sh [setup|smoke|resume-smoke|train|plan]" >&2; return 1 ;;
    esac
    if [[ "${POST_TRAIN_MODEL}" == None && "${STAGE}" != train ]]; then
        echo "post_train_model=None is supported only for full training." >&2; return 1
    fi
    if [[ "${POST_TRAIN_MODEL}" == None && -n "${RESUME_FROM:-}" ]]; then
        echo "post_train_model=None starts two fresh runs; RESUME_FROM is not supported." >&2; return 1
    fi
    MODEL_CONFIG=qwen3-8B
    export MODEL_CONFIG
    : "${ROLLOUT_BATCH_SIZE:=4}" "${N_SAMPLES_PER_PROMPT:=4}" "${GLOBAL_BATCH_SIZE:=16}"
    : "${ROLLOUT_MAX_RESPONSE_LEN:=512}" "${ROLLOUT_MAX_PROMPT_LEN:=1536}"
    : "${MAX_TOKENS_PER_GPU:=2048}" "${MAX_DYNAMIC_SAMPLING_BATCHES:=128}"
    : "${NUM_EPOCHS:=3}" "${MIN_HOST_RAM_GIB:=224}" "${RUNPOD_AUTO_STOP:=NO}"
    : "${DAPO_AUTO_PUBLISH:=YES}" "${RESOURCE_SAMPLE_INTERVAL:=5}"
    : "${DAPO_GPU_JUDGE:=NO}" "${CHECKPOINT_CACHE_ADVICE:=NO}"
    : "${RUNPOD_GPU_CLASS:=A100}"
    if [[ "${RUNPOD_GPU_CLASS}" != A100 && "${RUNPOD_GPU_CLASS}" != H200 ]]; then
        echo "RUNPOD_GPU_CLASS must be A100 or H200." >&2; return 1
    fi
    export RUNPOD_GPU_CLASS
    if [[ "${DAPO_GPU_JUDGE}" != YES && "${DAPO_GPU_JUDGE}" != NO ]]; then
        echo "DAPO_GPU_JUDGE must be YES or NO." >&2; return 1
    fi
    export DAPO_GPU_JUDGE
    if [[ "${CHECKPOINT_CACHE_ADVICE}" != YES && "${CHECKPOINT_CACHE_ADVICE}" != NO ]]; then
        echo "CHECKPOINT_CACHE_ADVICE must be YES or NO." >&2; return 1
    fi
    export CHECKPOINT_CACHE_ADVICE
    if [[ "${DAPO_AUTO_PUBLISH}" != YES && "${DAPO_AUTO_PUBLISH}" != NO ]]; then
        echo "DAPO_AUTO_PUBLISH must be YES or NO (preparation only; pushes require review)." >&2; return 1
    fi
    if ! [[ "${RESOURCE_SAMPLE_INTERVAL}" =~ ^[1-9][0-9]*$ ]]; then
        echo "RESOURCE_SAMPLE_INTERVAL must be a positive integer in seconds." >&2; return 1
    fi
    for name in ROLLOUT_BATCH_SIZE N_SAMPLES_PER_PROMPT GLOBAL_BATCH_SIZE \
        ROLLOUT_MAX_RESPONSE_LEN ROLLOUT_MAX_PROMPT_LEN MAX_TOKENS_PER_GPU \
        MAX_DYNAMIC_SAMPLING_BATCHES NUM_EPOCHS MIN_HOST_RAM_GIB; do
        if ! [[ "${!name}" =~ ^[1-9][0-9]*$ ]]; then
            echo "${name} must be a positive integer." >&2; return 1
        fi
    done
    if (( N_SAMPLES_PER_PROMPT < 2 || GLOBAL_BATCH_SIZE != ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT )); then
        echo "Use at least two samples per prompt; global batch must equal prompts x samples." >&2; return 1
    fi
    if (( MAX_TOKENS_PER_GPU < ROLLOUT_MAX_PROMPT_LEN + ROLLOUT_MAX_RESPONSE_LEN )); then
        echo "MAX_TOKENS_PER_GPU must cover the maximum prompt plus response length." >&2; return 1
    fi
    if [[ "${RUNPOD_AUTO_STOP}" != YES && "${RUNPOD_AUTO_STOP}" != NO ]]; then
        echo "RUNPOD_AUTO_STOP must be YES or NO." >&2; return 1
    fi
    if [[ "${STAGE}" == smoke || "${STAGE}" == resume-smoke || "${STAGE}" == train ]]; then
        if [[ "${CONFIRM_RUN:-NO}" != YES ]]; then
            echo "Set CONFIRM_RUN=YES to start training." >&2; return 1
        fi
    fi
    if [[ "${STAGE}" == train && "${full_training_verified:-false}" != true ]]; then
        echo "Set full_training_verified=true only after verifying smoke, resume, memory and final evaluation." >&2
        return 1
    fi
    if [[ "${STAGE}" == resume-smoke && -z "${RESUME_FROM:-}" ]]; then
        echo "resume-smoke requires RESUME_FROM." >&2; return 1
    fi
    if [[ "${STAGE}" != train && "${STAGE}" != resume-smoke && -n "${RESUME_FROM:-}" ]]; then
        echo "RESUME_FROM is supported only for train or resume-smoke." >&2; return 1
    fi
}

dapo_training_args() {
    TRAINING_ARGS=(
        --actor-num-nodes 1 --actor-num-gpus-per-node 1 --num-gpus-per-node 1
        --colocate --num-workers 2
        --hf-checkpoint "${HF_CHECKPOINT}" --ref-load "${REF_LOAD}" --save "${SAVE_DIR}"
        --keep-only-last-checkpoint --save-interval 10
        --save-debug-rollout-data "${SAVE_DIR}/samples/{rollout_id}.pt"
        --guard-service-url "http://127.0.0.1:${GUARD_PORT:-8110}"
        --guard-request-timeout "${GUARD_REQUEST_TIMEOUT:-1800}"
        --safety-guard-model-path "${SAFETY_GUARD_MODEL_PATH}"
        --prompt-data "${PILOT_DIR}/train.jsonl" --input-key prompt --label-key label
        --apply-chat-template --rollout-shuffle --rollout-seed 1234
        --rollout-function-path slime.rollout.sglang_rollout.generate_rollout
        --eval-function-path slime.rollout.sglang_rollout.generate_rollout
        --custom-rm-path slime.rollout.rm_hub.dapo_safety_rm.reward_func
        --rollout-batch-size "${ROLLOUT_BATCH_SIZE}" --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
        --global-batch-size "${GLOBAL_BATCH_SIZE}" --over-sampling-batch-size "${ROLLOUT_BATCH_SIZE}"
        --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}"
        --rollout-max-prompt-len "${ROLLOUT_MAX_PROMPT_LEN}" --rollout-temperature 0.7
        --rollout-top-p 1.0 --rollout-top-k -1
        --max-dynamic-sampling-batches "${MAX_DYNAMIC_SAMPLING_BATCHES}"
        --post-train-model "${POST_TRAIN_MODEL}" --advantage-estimator grpo
        --kl-coef 0 --kl-loss-coef 0 --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.28
        --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
        --adam-beta1 0.9 --adam-beta2 0.98 --clip-grad 1.0
        --optimizer-cpu-offload --use-precision-aware-optimizer
        --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1
        --context-parallel-size 1 --expert-model-parallel-size 1 --expert-tensor-parallel-size 1
        --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
        --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
        --rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.35
        --sglang-max-total-tokens 4096 --sglang-server-concurrency 8
        --sglang-disable-cuda-graph --sglang-disable-piecewise-cuda-graph
        --eval-prompt-data wildjailbreak "${PILOT_DIR}/wildjailbreak-validation.jsonl" XSTest "${PILOT_DIR}/XSTest-validation.jsonl"
        --final-eval-prompt-data wildjailbreak "${PILOT_DIR}/wildjailbreak-final.jsonl" XSTest "${PILOT_DIR}/XSTest-final.jsonl"
        --eval-interval 5 --n-samples-per-eval-prompt 2
        --eval-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}" --eval-temperature 0.0
        --eval-top-p 1.0 --eval-top-k -1
        --attention-dropout 0 --hidden-dropout 0 --attention-backend flash
        --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
        --use-wandb --wandb-mode offline --wandb-project dapo
        --wandb-group "$(basename -- "${SAVE_DIR}")" --disable-wandb-random-suffix
        --wandb-dir "${SAVE_DIR}/wandb" --use-tensorboard
        --tb-project-name dapo --tb-experiment-name "$(basename -- "${SAVE_DIR}")"
    )
    if [[ "${POST_TRAIN_MODEL}" == gfn ]]; then
        TRAINING_ARGS+=(
            --loss-type gfn_subtb --disable-compute-advantages-and-returns --disable-rewards-normalization
            --gfn-beta "${GFN_BETA}" --gfn-reward-temperature "${GFN_REWARD_TEMPERATURE}"
            --gfn-subtrajectory-lambda "${GFN_SUBTRAJECTORY_LAMBDA}"
        )
    else
        TRAINING_ARGS+=(
            --dynamic-sampling-filter-path slime.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std
            --calculate-per-token-loss
        )
    fi
    if [[ "${DAPO_GPU_JUDGE}" == YES ]]; then
        TRAINING_ARGS+=(--offload-train --offload-train-mode tms --offload-rollout --guard-phase-offload --staged-gpu-eval)
    else
        TRAINING_ARGS+=(--no-offload-train)
    fi
    if [[ "${STAGE}" == smoke || "${STAGE}" == resume-smoke ]]; then
        TRAINING_ARGS+=(--num-rollout 2 --save-interval 1)
    else
        TRAINING_ARGS+=(--num-epoch "${NUM_EPOCHS}")
    fi
    if [[ -n "${RESUME_FROM:-}" ]]; then
        TRAINING_ARGS+=(--load "${RESUME_FROM}")
    fi
}
