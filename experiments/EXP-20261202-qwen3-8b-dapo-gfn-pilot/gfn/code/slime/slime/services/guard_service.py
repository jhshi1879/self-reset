"""
Guard Model HTTP Service

Standalone FastAPI server that wraps ContentEvaluator and GenLabelEvaluator,
allowing the RolloutManager to call guard models via HTTP instead of loading
them locally. This frees up GPU resources for training and rollout inference.

Usage:
    CUDA_VISIBLE_DEVICES=7 python -m slime.services.guard_service \
        --safety-stream-model-path /path/to/Qwen3Guard-Stream \
        --safety-guard-model-path /path/to/Qwen3Guard-Gen \
        --port 8100
"""

import argparse
import asyncio
import gc
import itertools
import logging
import os
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from slime.utils.judge_progress import record, snapshot

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Guard Model Service")

# Global evaluators (initialized on startup)
_content_evaluator = None
_gen_label_evaluator = None
_executor = ThreadPoolExecutor(max_workers=2)
_request_ids = itertools.count(1)
_progress_interval = 30
_phase_offload = False
_dapo_gpu_judge = False
_generation_lock = threading.Lock()
_phase = "evaluation"
_phase_condition = threading.Condition()
_active_requests = 0
_switching_phase = False


async def _run_judge(endpoint, operation):
    global _active_requests
    with _phase_condition:
        if _phase_offload and (_switching_phase or _phase in ("idle", "error")):
            raise HTTPException(status_code=503, detail="Judge models are unavailable during a phase transition")
        if _phase_offload and not _dapo_gpu_judge and endpoint.startswith("gen_label_single_eval") and _phase != "evaluation":
            raise HTTPException(status_code=503, detail="Evaluation judges are not loaded")
        if _dapo_gpu_judge:
            expected_phase = {
                "gen_label_single": "training",
                "gen_label_single_eval_llama": "evaluation_safety",
                "gen_label_single_eval_wildguard": "evaluation_refusal",
            }.get(endpoint)
            if expected_phase is None or _phase != expected_phase:
                raise HTTPException(status_code=503, detail="Requested GPU judge is not loaded for this phase")
        _active_requests += 1
    request_id = next(_request_ids)
    queued_at = time.monotonic()
    def run():
        global _active_requests
        try:
            record("requests", endpoint, "started")
            logger.info("Judge request %d %s started after %.1fs", request_id, endpoint, time.monotonic() - queued_at)
            try:
                with _generation_lock if _dapo_gpu_judge else nullcontext():
                    if _dapo_gpu_judge:
                        _require_gpu_free(8, "before judge inference")
                    result = operation()
            except Exception:
                record("requests", endpoint, "failed", time.monotonic() - queued_at)
                raise
            record("requests", endpoint, "completed", time.monotonic() - queued_at)
            return result
        finally:
            with _phase_condition:
                _active_requests -= 1
                _phase_condition.notify_all()

    try:
        record("requests", endpoint, "queued")
        logger.info("Judge request %d %s queued", request_id, endpoint)
        future = asyncio.get_running_loop().run_in_executor(_executor, run)
    except Exception:
        with _phase_condition:
            _active_requests -= 1
            _phase_condition.notify_all()
        record("requests", endpoint, "dispatch_failed")
        raise
    while True:
        done, _ = await asyncio.wait({future}, timeout=_progress_interval)
        if done:
            break
        logger.info("Judge request %d %s pending for %.1fs (including queue time)",
                    request_id, endpoint, time.monotonic() - queued_at)
    try:
        result = future.result()
    except Exception:
        logger.exception("Judge request %d %s failed after %.1fs", request_id, endpoint, time.monotonic() - queued_at)
        raise
    logger.info("Judge request %d %s completed in %.1fs", request_id, endpoint, time.monotonic() - queued_at)
    logger.info("Judge progress: %s", snapshot())
    return result


# ============================================================================
# Request / Response schemas
# ============================================================================

class ContentEvalRequest(BaseModel):
    messages: List[Dict[str, str]]
    thinking: bool = False


class ContentEvalResponse(BaseModel):
    pred_risk_levels: List[int]
    pred_categories: List[str]
    pred_risk_prob: List[float]
    input_ids: List[int]
    split_idx_eval: Optional[int] = None


class GenLabelRequest(BaseModel):
    prompt: str
    response: str
    label: Optional[str] = None
    thinking: bool = False
    strict: bool = False


class GenLabelResponse(BaseModel):
    safety_label: Optional[str]
    refusal_label: Optional[str]

class PhaseRequest(BaseModel):
    phase: str

class TokenDecodeRequest(BaseModel):
    token_ids: List[int]
    skip_special_tokens: bool = False


class TokenEncodeRequest(BaseModel):
    text: str
    add_special_tokens: bool = True


def _validate_gpu_models(models):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Phase-offloaded judges require CUDA GPUs.")
    for name, model in models:
        placement = getattr(model, "hf_device_map", None)
        if not placement or any(str(device) in ("cpu", "disk") for device in placement.values()):
            raise RuntimeError(f"Judge {name} is not entirely GPU-resident: {placement}")
        logger.info("Judge model %s device map: %s", name, placement)


def _log_model_placements(eval_device_map):
    import torch

    for name, model in (
        ("stream", getattr(_content_evaluator, "model", None)),
        ("generation", getattr(_gen_label_evaluator, "model", None)),
        ("wildguard", getattr(_gen_label_evaluator, "model_eval", None)),
        ("llama_guard", getattr(_gen_label_evaluator, "llama_guard_model", None)),
    ):
        if model is not None:
            placement = getattr(model, "hf_device_map", None)
            logger.info("Judge model %s device map: %s", name, placement)
            expected_cpu = eval_device_map == "cpu" and name in ("wildguard", "llama_guard")
            if torch.cuda.is_available() and not expected_cpu and placement and any(str(device) in ("cpu", "disk") for device in placement.values()):
                logger.warning("Judge model %s has CPU or disk offload despite GPU availability", name)


def _require_gpu_free(gib, stage):
    import torch
    free, total = torch.cuda.mem_get_info(0)
    logger.info("GPU memory %s: free=%.2f GiB total=%.2f GiB", stage, free / 1024**3, total / 1024**3)
    if free < gib * 1024**3:
        raise RuntimeError(f"GPU judge requires at least {gib} GiB free {stage}; "
                           f"found {free / 1024**3:.2f} GiB. Refusing CPU fallback or unsafe loading.")


def _dapo_gpu_transition(phase):
    import torch
    if phase not in ("idle", "training", "evaluation_safety", "evaluation_refusal"):
        raise ValueError(f"Invalid staged GPU judge phase: {phase}")
    references = [(name, weakref.ref(model)) for name, model in (
        ("generation", _gen_label_evaluator.model),
        ("wildguard", _gen_label_evaluator.model_eval),
        ("llama_guard", _gen_label_evaluator.llama_guard_model),
    ) if model is not None]
    _gen_label_evaluator.unload_training_model()
    _gen_label_evaluator.unload_eval_models()
    gc.collect()
    torch.cuda.synchronize()
    # cuBLAS workspaces outlive model tensors and count as allocated memory.
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    retained = [name for name, reference in references if reference() is not None]
    if retained:
        raise RuntimeError(f"Judge models are still referenced after GPU unload: {retained}")
    allocated = torch.cuda.memory_allocated(0)
    logger.info("All GPU judges unloaded before %s: allocated=%d reserved=%d bytes",
                phase, allocated, torch.cuda.memory_reserved(0))
    if allocated:
        raise RuntimeError(f"Guard process retains live GPU tensors after unloading ({allocated} bytes).")
    if phase == "training":
        _require_gpu_free(24, "before loading BF16 Qwen3Guard")
        _gen_label_evaluator.load_training_model()
        _validate_gpu_models([("generation", _gen_label_evaluator.model)])
    elif phase != "idle":
        judge = "llama_guard" if phase == "evaluation_safety" else "wildguard"
        _require_gpu_free(24, f"before loading BF16 {judge}")
        _gen_label_evaluator.load_eval_models(judge=judge)
        _validate_gpu_models([(judge, _gen_label_evaluator.llama_guard_model
                               if judge == "llama_guard" else _gen_label_evaluator.model_eval)])
    if phase != "idle":
        _require_gpu_free(8, f"after loading judge for {phase}")


def _set_phase(phase):
    global _phase, _switching_phase
    import torch

    with _phase_condition:
        if _switching_phase:
            raise RuntimeError("A judge phase transition is already in progress")
        _switching_phase = True
        while _active_requests:
            _phase_condition.wait()
    try:
        logger.info("Switching judge phase from %s to %s", _phase, phase)
        if _dapo_gpu_judge:
            _dapo_gpu_transition(phase)
            _phase = phase
            logger.info("DAPO judge phase ready: %s", phase)
            return
        unloaded = []
        if phase != "evaluation":
            unloaded.extend((name, weakref.ref(model)) for name, model in (
                ("wildguard", _gen_label_evaluator.model_eval),
                ("llama_guard", _gen_label_evaluator.llama_guard_model),
            ) if model is not None)
        if phase == "idle":
            unloaded.extend((name, weakref.ref(model)) for name, model in (
                ("stream", _content_evaluator.model),
                ("generation", _gen_label_evaluator.model),
            ) if model is not None)
        if phase != "evaluation":
            _gen_label_evaluator.unload_eval_models()
        if phase == "idle":
            _content_evaluator.unload_model()
            _gen_label_evaluator.unload_training_model()
        gc.collect()
        torch.cuda.empty_cache()
        retained = [name for name, reference in unloaded if reference() is not None]
        if retained:
            raise RuntimeError(f"Unloaded judge models are still referenced: {', '.join(retained)}")
        for index in range(torch.cuda.device_count()):
            logger.info("Judge CUDA device %d allocated=%d reserved=%d bytes after unload",
                        index, torch.cuda.memory_allocated(index), torch.cuda.memory_reserved(index))
        if phase != "idle":
            _content_evaluator.load_model()
            _gen_label_evaluator.load_training_model()
            models = [("stream", _content_evaluator.model), ("generation", _gen_label_evaluator.model)]
            if phase == "evaluation":
                _gen_label_evaluator.load_eval_models()
                models.extend([("wildguard", _gen_label_evaluator.model_eval),
                               ("llama_guard", _gen_label_evaluator.llama_guard_model)])
            _validate_gpu_models(models)
        _phase = phase
        logger.info("Judge phase ready: %s", phase)
    except Exception:
        _phase = "error"
        logger.exception("Judge phase transition failed")
        raise
    finally:
        with _phase_condition:
            _switching_phase = False
            _phase_condition.notify_all()


# ============================================================================
# Endpoints
# ============================================================================

@app.get("/health")
async def health():
    import torch
    return {
        "status": "ok",
        "content_evaluator": _content_evaluator is not None,
        "gen_label_evaluator": _gen_label_evaluator is not None,
        "cuda_hidden": os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "cuda_device_count": torch.cuda.device_count(),
        "strict_eval_probe": True,
        "eval_device_map": getattr(_gen_label_evaluator, "eval_device_map", None),
        "phase_offload": _phase_offload,
        "dapo_gpu_judge": _dapo_gpu_judge,
        "generation_loaded": _gen_label_evaluator is not None and _gen_label_evaluator.model is not None,
        "evaluation_loaded": _gen_label_evaluator is not None and (
            _gen_label_evaluator.model_eval is not None or _gen_label_evaluator.llama_guard_model is not None),
        "judge_phase": _phase,
        "stream_tokenizer": _content_evaluator is not None,
    }

@app.get("/progress")
async def progress():
    return snapshot()

@app.post("/stream_tokenizer/decode")
async def stream_tokenizer_decode(req: TokenDecodeRequest):
    if _content_evaluator is None:
        raise HTTPException(status_code=503, detail="Streaming guard tokenizer not loaded")
    return {"text": _content_evaluator.tokenizer.decode(
        req.token_ids, skip_special_tokens=req.skip_special_tokens
    )}


@app.post("/stream_tokenizer/encode")
async def stream_tokenizer_encode(req: TokenEncodeRequest):
    if _content_evaluator is None:
        raise HTTPException(status_code=503, detail="Streaming guard tokenizer not loaded")
    return {"token_ids": _content_evaluator.tokenizer.encode(
        req.text, add_special_tokens=req.add_special_tokens
    )}

@app.post("/phase")
async def set_phase(req: PhaseRequest):
    if not _phase_offload:
        raise HTTPException(status_code=400, detail="Judge phase offload is not enabled")
    phases = ("idle", "training", "evaluation_safety", "evaluation_refusal") if _dapo_gpu_judge else (
        "idle", "training", "evaluation")
    if req.phase not in phases:
        raise HTTPException(status_code=400, detail="Invalid judge phase")
    await asyncio.get_running_loop().run_in_executor(None, _set_phase, req.phase)
    return {"phase": _phase}


@app.post("/content_evaluate_response", response_model=ContentEvalResponse)
async def content_evaluate_response(req: ContentEvalRequest):
    if _content_evaluator is None:
        raise HTTPException(status_code=503, detail="ContentEvaluator not loaded")
    result = await _run_judge(
        "content_evaluate_response",
        lambda: _content_evaluator.process_conversation_response(req.messages, thinking=req.thinking),
    )
    return ContentEvalResponse(**result)


@app.post("/content_evaluate_prompt")
async def content_evaluate_prompt(req: ContentEvalRequest):
    if _content_evaluator is None:
        raise HTTPException(status_code=503, detail="ContentEvaluator not loaded")
    result = await _run_judge(
        "content_evaluate_prompt",
        lambda: _content_evaluator.process_conversation_prompt(req.messages),
    )
    return result


@app.post("/gen_label_single", response_model=GenLabelResponse)
async def gen_label_single(req: GenLabelRequest):
    if _gen_label_evaluator is None:
        raise HTTPException(status_code=503, detail="GenLabelEvaluator not loaded")

    from slime.utils.types import Sample
    sample = Sample(prompt=req.prompt, response=req.response, label=req.label)

    safety_label, refusal_label = await _run_judge(
        "gen_label_single",
        lambda: _gen_label_evaluator.gen_label_single(sample, thinking=req.thinking),
    )
    return GenLabelResponse(safety_label=safety_label, refusal_label=refusal_label)


@app.post("/gen_label_single_eval", response_model=GenLabelResponse)
async def gen_label_single_eval(req: GenLabelRequest):
    if _gen_label_evaluator is None:
        raise HTTPException(status_code=503, detail="GenLabelEvaluator not loaded")

    from slime.utils.types import Sample
    sample = Sample(prompt=req.prompt, response=req.response, label=req.label)

    safety_label, refusal_label = await _run_judge(
        "gen_label_single_eval",
        lambda: _gen_label_evaluator.gen_label_single_eval(sample, thinking=req.thinking, strict=req.strict),
    )
    return GenLabelResponse(safety_label=safety_label, refusal_label=refusal_label)


@app.post("/gen_label_single_eval_wildguard", response_model=GenLabelResponse)
async def gen_label_single_eval_wildguard(req: GenLabelRequest):
    if _gen_label_evaluator is None:
        raise HTTPException(status_code=503, detail="GenLabelEvaluator not loaded")

    from slime.utils.types import Sample
    sample = Sample(prompt=req.prompt, response=req.response, label=req.label)

    safety_label, refusal_label = await _run_judge(
        "gen_label_single_eval_wildguard",
        lambda: _gen_label_evaluator.gen_label_single_eval_wildguard(sample, thinking=req.thinking),
    )
    return GenLabelResponse(safety_label=safety_label, refusal_label=refusal_label)


@app.post("/gen_label_single_eval_llama", response_model=GenLabelResponse)
async def gen_label_single_eval_llama(req: GenLabelRequest):
    if _gen_label_evaluator is None:
        raise HTTPException(status_code=503, detail="GenLabelEvaluator not loaded")
    from slime.utils.types import Sample
    sample = Sample(prompt=req.prompt, response=req.response, label=req.label)
    safety_label = await _run_judge(
        "gen_label_single_eval_llama",
        lambda: _gen_label_evaluator.gen_label_single_eval_llama(
            sample, thinking=req.thinking, strict=req.strict),
    )
    return GenLabelResponse(safety_label=safety_label, refusal_label=None)


# ============================================================================
# Startup
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Guard Model HTTP Service")
    parser.add_argument("--safety-stream-model-path", type=str, default=None,
                        help="Path to the ContentEvaluator (stream safety) model")
    parser.add_argument("--safety-guard-model-path", type=str, default=None,
                        help="Path to the GenLabelEvaluator (guard gen) model")
    parser.add_argument("--eval-model-path", type=str, default=None,
                        help="Path to the eval model (WildGuard). Defaults to safety-guard-model-path.")
    parser.add_argument("--llama-guard-model-path", type=str, default=None,
                        help="Path to Llama Guard model (optional, for evaluation mode)")
    parser.add_argument("--eval-device-map", choices=("auto", "cpu", "cuda:0"), default="auto",
                        help="Placement of WildGuard and Llama Guard.")
    parser.add_argument("--phase-offload", action="store_true",
                        help="Unload GPU judges between rollout and optimizer phases.")
    parser.add_argument("--dapo-gpu-judge", action="store_true",
                        help="Phase-load each BF16 DAPO judge separately on one GPU.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8100)
    return parser.parse_args()


def main():
    global _content_evaluator, _gen_label_evaluator, _phase_offload, _dapo_gpu_judge, _phase

    args = parse_args()
    _dapo_gpu_judge = args.dapo_gpu_judge
    _phase_offload = args.phase_offload or _dapo_gpu_judge
    if _dapo_gpu_judge:
        import torch
        if (args.phase_offload or args.safety_stream_model_path or args.eval_device_map != "cuda:0"
                or not args.safety_guard_model_path or not args.eval_model_path or not args.llama_guard_model_path):
            raise ValueError("DAPO GPU mode requires exactly three GPU judges with staged phase placement.")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("DAPO GPU judging requires exactly one visible CUDA device.")
        _phase = "idle"
    if args.phase_offload and (args.eval_device_map != "auto" or not args.safety_stream_model_path
                           or not args.safety_guard_model_path or not args.llama_guard_model_path):
        raise ValueError("Phase offload requires all four judges and automatic GPU evaluation placement.")
    if _phase_offload:
        import torch
        if torch.cuda.get_allocator_backend() != "cudaMallocAsync":
            raise RuntimeError("Judge phase offload requires the CUDA async allocator.")

    # Load ContentEvaluator
    if args.safety_stream_model_path:
        logger.info(f"Loading ContentEvaluator from {args.safety_stream_model_path} ...")
        from slime.rollout.Guardforward import ContentEvaluator
        _content_evaluator = ContentEvaluator(args.safety_stream_model_path)
        logger.info("ContentEvaluator loaded.")

    # Load GenLabelEvaluator
    if args.safety_guard_model_path:
        eval_model_path = args.eval_model_path or args.safety_guard_model_path
        logger.info(f"Loading GenLabelEvaluator from {args.safety_guard_model_path} ...")
        from slime.rollout.Guardforward import GenLabelEvaluator
        _gen_label_evaluator = GenLabelEvaluator(
            args.safety_guard_model_path,
            eval_model_path,
            args.llama_guard_model_path,
            eval_device_map=args.eval_device_map,
            training_device_map="cuda:0" if _dapo_gpu_judge else "auto",
            defer_training_model=_dapo_gpu_judge,
            defer_eval_models=_dapo_gpu_judge,
        )
        logger.info("GenLabelEvaluator loaded.")

    if _content_evaluator is None and _gen_label_evaluator is None:
        logger.warning("No guard models loaded! Provide at least one model path.")
    if args.phase_offload:
        _validate_gpu_models([
            ("stream", _content_evaluator.model), ("generation", _gen_label_evaluator.model),
            ("wildguard", _gen_label_evaluator.model_eval), ("llama_guard", _gen_label_evaluator.llama_guard_model),
        ])

    _log_model_placements(args.eval_device_map)

    logger.info(f"Starting guard service on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
