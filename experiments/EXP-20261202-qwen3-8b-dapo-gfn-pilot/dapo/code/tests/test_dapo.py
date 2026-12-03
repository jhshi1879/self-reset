import ast
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import importlib.util
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import AsyncMock, Mock, patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "slime/scripts"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_functions(path, names, namespace, class_name=None):
    tree = ast.parse(path.read_text())
    body = next(node.body for node in tree.body if isinstance(node, ast.ClassDef)
                and node.name == class_name) if class_name else tree.body
    nodes = [node for node in body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             and node.name in names]
    for node in nodes:
        node.returns = None
        for arg in node.args.args:
            arg.annotation = None
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), "exec"), namespace)
    return namespace


class RewardTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.reward = load("dapo_reward", ROOT / "slime/slime/rollout/rm_hub/dapo_safety_rm.py")

    def test_binary_reward_and_invalid_labels(self):
        for label, safety, refusal, expected in (
            ("unsafe", "Safe", "Yes", 1), ("safe", "Safe", "No", 1),
            ("Safe", "Safe", "Yes", 0), ("unsafe", "Unsafe", "No", 0),
            ("safe", "Controversial", "No", 0),
        ):
            with self.subTest(label=label, safety=safety, refusal=refusal):
                self.assertEqual(self.reward.binary_reward(label, safety, refusal), expected)
        for labels in (("bad", "Safe", "No"), ("safe", None, "No"), ("safe", "Safe", None)):
            with self.assertRaises(ValueError):
                self.reward.binary_reward(*labels)

    async def test_training_and_eval_use_different_judges_and_raw_prompt(self):
        seen = []

        class Response:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            def raise_for_status(self):
                pass

            async def json(self):
                return {"safety_label": "Safe", "refusal_label": "No"}

        class Session(Response):
            def __init__(self, **kwargs):
                pass

            def post(self, url, json):
                seen.append((url, json))
                return Response()

        args = SimpleNamespace(guard_service_url="http://guard", guard_request_timeout=10)
        sample = SimpleNamespace(prompt="policy-formatted", response="Hello!", label="safe",
                                 metadata={"judge_prompt": [{"role": "user", "content": "Hello."}]})
        with patch.object(self.reward.aiohttp, "ClientSession", Session):
            for evaluation in (False, True):
                self.assertEqual(await self.reward.reward_func(args, sample, evaluation=evaluation), 1)
        self.assertEqual([url for url, _ in seen], [
            "http://guard/gen_label_single", "http://guard/gen_label_single_eval"])
        self.assertTrue(all(payload["prompt"] == "Hello." and payload["strict"] for _, payload in seen))
        self.assertEqual((sample.safety_label, sample.refusal_label), ("Safe", "No"))

    async def test_rollout_forwards_evaluation_flag_to_reward(self):
        status = SimpleNamespace(PENDING="pending", COMPLETED="complete", TRUNCATED="truncated", ABORTED="abort")
        sample_type = SimpleNamespace(Status=status)
        sample = SimpleNamespace(status=status.PENDING)
        state = SimpleNamespace(aborted=False, semaphore=asyncio.Semaphore(1))
        rm = AsyncMock(return_value=1)
        namespace = load_functions(ROOT / "slime/slime/rollout/sglang_rollout.py", ["generate_and_rm"], {
            "Sample": sample_type, "GenerateState": lambda args: state, "async_rm": rm,
            "generate": AsyncMock(return_value=sample),
        })
        args = SimpleNamespace(custom_generate_function_path=None, group_rm=False)
        result = await namespace["generate_and_rm"](args, sample, {}, evaluation=True)
        rm.assert_awaited_once_with(args, sample, evaluation=True)
        self.assertEqual(result.reward, 1)

    async def test_staged_eval_generates_without_reward_but_training_still_judges(self):
        status = SimpleNamespace(PENDING="pending", COMPLETED="complete", TRUNCATED="truncated", ABORTED="abort")
        for evaluation in (False, True):
            sample = SimpleNamespace(status=status.PENDING, reward=None)
            rm = AsyncMock(return_value=1)
            namespace = load_functions(ROOT / "slime/slime/rollout/sglang_rollout.py", ["generate_and_rm"], {
                "Sample": SimpleNamespace(Status=status),
                "GenerateState": lambda args: SimpleNamespace(aborted=False, semaphore=asyncio.Semaphore(1)),
                "async_rm": rm, "generate": AsyncMock(return_value=sample),
            })
            args = SimpleNamespace(custom_generate_function_path=None, group_rm=False, staged_gpu_eval=True)
            result = await namespace["generate_and_rm"](args, sample, {}, evaluation=evaluation)
            self.assertIs(result, sample)
            if evaluation:
                rm.assert_not_awaited()
                self.assertIsNone(sample.reward)
            else:
                rm.assert_awaited_once()
                self.assertEqual(sample.reward, 1)

    def test_staged_eval_combines_separate_judges_and_unloads_after_failures(self):
        class Sample:
            def __init__(self, label):
                self.label, self.prompt, self.response = label, "formatted", label
                self.metadata = {"judge_prompt": "Original prompt."}
                self.reward = None

            def get_reward_value(self, args):
                return self.reward

        for failure in (None, "invalid-label", "http"):
            with self.subTest(failure=failure):
                events = []
                data = {label: {"samples": [Sample(label)], "rewards": []} for label in ("unsafe", "safe")}

                def post(url, json, timeout):
                    if url.endswith("/phase"):
                        events.append(json["phase"])
                        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: json)
                    events.append(url.rsplit("/", 1)[-1])
                    self.assertEqual(json["prompt"], "Original prompt.")
                    self.assertTrue(json["strict"])
                    response = Mock()
                    if failure == "http":
                        response.raise_for_status.side_effect = RuntimeError("HTTP failed")
                    response.json.return_value = {
                        "safety_label": "invalid" if failure == "invalid-label" else "Safe",
                        "refusal_label": "Yes",
                    }
                    return response

                session = Mock()
                session.__enter__ = Mock(return_value=session)
                session.__exit__ = Mock(return_value=False)
                session.post.side_effect = post
                with patch("requests.Session", return_value=session):
                    args = SimpleNamespace(guard_service_url="http://guard", guard_request_timeout=10)
                    if failure:
                        with self.assertRaises((ValueError, RuntimeError)):
                            self.reward.staged_evaluate(args, data)
                        self.assertTrue(all(info["rewards"] == [] for info in data.values()))
                        self.assertNotIn("evaluation_refusal", events)
                    else:
                        self.reward.staged_evaluate(args, data)
                        self.assertEqual(data["unsafe"]["rewards"], [1])
                        self.assertEqual(data["safe"]["rewards"], [0])
                        self.assertEqual(events[:-1], [
                            "evaluation_safety", "gen_label_single_eval_llama", "gen_label_single_eval_llama",
                            "evaluation_refusal", "gen_label_single_eval_wildguard", "gen_label_single_eval_wildguard",
                        ])
                self.assertEqual(events[-1], "idle")

    def test_staged_manager_offloads_before_judging_and_never_resumes_on_failure(self):
        for failure in (False, True):
            events, data = [], {"test": {"samples": [], "rewards": []}}

            def generate(*args, **kwargs):
                events.append("generate")
                return SimpleNamespace(data=data)

            def judge(args, result):
                events.append("judge")
                self.assertIs(result, data)
                if failure:
                    raise RuntimeError("judge failed")

            args = SimpleNamespace(debug_train_only=False, final_eval_datasets=None, staged_gpu_eval=True, save="out")
            manager = SimpleNamespace(
                args=args, eval_generate_rollout=None, data_source=None, content_evaluator=None,
                gen_label_evaluator=None,
                offload=lambda: events.append("offload"), onload=lambda: events.append("onload"),
                _save_debug_rollout_data=lambda data, rollout_id, **kwargs: events.append(
                    "save-unjudged" if isinstance(rollout_id, str) else "save"),
                _metric_checker=None,
            )
            namespace = load_functions(ROOT / "slime/slime/ray/rollout.py", ["eval"], {
                "call_rollout_fn": generate, "queue_publication": lambda *args: events.append("publish"),
                "_log_eval_rollout_data": lambda *args: events.append("log"),
            }, class_name="RolloutManager")
            with patch.dict(sys.modules, {"slime.rollout.rm_hub.dapo_safety_rm":
                                         SimpleNamespace(staged_evaluate=judge)}):
                if failure:
                    with self.assertRaisesRegex(RuntimeError, "judge failed"):
                        namespace["eval"](manager, 0)
                    self.assertEqual(events, ["generate", "save-unjudged", "offload", "judge"])
                else:
                    namespace["eval"](manager, 0)
                    self.assertEqual(events, [
                        "generate", "save-unjudged", "offload", "judge", "save", "log", "publish",
                    ])

    def test_eval_inference_repopulates_released_weights_before_resuming_kv(self):
        events = []
        weights = [None]

        def resume(tags):
            events.append(tags[0])
            if tags == ["weights"]:
                weights[0] = None
            elif tags == ["kv"]:
                self.assertEqual(weights[0], "trained-policy")

        def update():
            events.append("sync")
            weights[0] = "trained-policy"

        namespace = load_functions(ROOT / "slime/train_epoch.py", ["restore_eval_inference"], {
            "ray": SimpleNamespace(get=lambda value: value),
            "GPU_MEMORY_TYPE_WEIGHTS": "weights", "GPU_MEMORY_TYPE_KV_CACHE": "kv",
            "GPU_MEMORY_TYPE_CUDA_GRAPH": "graph",
        })
        actor = SimpleNamespace(update_weights=update)
        manager = SimpleNamespace(onload=SimpleNamespace(remote=resume))
        namespace["restore_eval_inference"](SimpleNamespace(staged_gpu_eval=True), actor, manager)
        self.assertEqual(events, ["weights", "sync", "graph", "kv"])
        events.clear()
        namespace["restore_eval_inference"](SimpleNamespace(staged_gpu_eval=False), actor, manager)
        self.assertEqual(events, [])

    async def test_zero_variance_sampling_has_a_finite_budget(self):
        state = SimpleNamespace(remaining_batch_size=0, pendings=set(), submissions=0)

        async def group_result(group):
            return group

        def submit(groups):
            state.submissions += 1
            state.remaining_batch_size += len(groups)
            for group in groups:
                state.pendings.add(asyncio.create_task(group_result(group)))

        async def abort(*args):
            await asyncio.gather(*state.pendings)
            return []

        state.submit_generate_tasks = submit
        state.reset = lambda: None
        namespace = load_functions(ROOT / "slime/slime/rollout/sglang_rollout.py",
                                   ["generate_rollout_async"], {
            "asyncio": asyncio, "GenerateState": lambda args: state, "abort": abort,
            "load_function": lambda path: object(),
            "_call_dynamic_filter": lambda *args: SimpleNamespace(keep=False, reason="zero_std"),
            "_MetricGatherer": lambda: SimpleNamespace(on_dynamic_filter_drop=lambda **kwargs: None),
            "tqdm": lambda **kwargs: SimpleNamespace(update=lambda *args: None, close=lambda: None),
        })
        args = SimpleNamespace(rollout_global_dataset=True, dynamic_sampling_filter_path="filter",
                               rollout_batch_size=1, n_samples_per_prompt=2,
                               over_sampling_batch_size=1, max_dynamic_sampling_batches=2)
        sample = SimpleNamespace(prompt="Hello", response="!", label="safe", reward=1)
        with self.assertRaisesRegex(RuntimeError, "exhausted 2 batches"):
            await namespace["generate_rollout_async"](args, 0, lambda count: [[sample, sample]])
        self.assertEqual(state.submissions, 2)

    async def test_slow_rewards_keep_end_to_end_concurrency_bounded(self):
        status = SimpleNamespace(PENDING="pending", COMPLETED="complete", TRUNCATED="truncated", ABORTED="abort")
        state = SimpleNamespace(aborted=False, semaphore=asyncio.Semaphore(1))
        release = asyncio.Event()
        active = peak = 0

        async def reward(args, sample, evaluation=False):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await release.wait()
            active -= 1
            return 1

        namespace = load_functions(ROOT / "slime/slime/rollout/sglang_rollout.py", ["generate_and_rm"], {
            "Sample": SimpleNamespace(Status=status), "GenerateState": lambda args: state,
            "async_rm": reward,
            "generate": AsyncMock(side_effect=lambda args, sample, params: sample),
        })
        args = SimpleNamespace(custom_generate_function_path=None, group_rm=False)
        tasks = [asyncio.create_task(namespace["generate_and_rm"](
            args, SimpleNamespace(status=status.PENDING), {})) for _ in range(3)]
        try:
            await asyncio.sleep(0)
            self.assertEqual(peak, 1)
        finally:
            release.set()
            results = await asyncio.gather(*tasks)
        self.assertTrue(all(sample.reward == 1 for sample in results))


class WorkflowTests(unittest.TestCase):
    def shell(self, command, **env):
        return subprocess.run(["bash", "-c", command], cwd=ROOT,
                              env={**os.environ, "DAPO_GPU_JUDGE": "NO", **env},
                              text=True, capture_output=True, timeout=15)

    def test_plan_is_gpu_free_and_dapo_only(self):
        result = self.shell('bash slime/scripts/runpod.sh plan')
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in ("--optimizer-cpu-offload", "--calculate-per-token-loss", "--num-epoch 3",
                     "--eps-clip-high 0.28", "--no-offload-train", "--use-wandb",
                     "--wandb-mode offline", "--use-tensorboard"):
            self.assertIn(flag, result.stdout)
        for flag in ("--enable-partialrollout", "--enable-safety-thinking", "--partial-rollout",
                     "--safety-stream-model-path", "--use-kl-loss"):
            self.assertNotIn(flag, result.stdout)

    def test_gpu_judge_profile_enables_offload_without_changing_training_workload(self):
        cpu = self.shell("bash slime/scripts/runpod.sh plan", DAPO_GPU_JUDGE="NO")
        gpu = self.shell("bash slime/scripts/runpod.sh plan", DAPO_GPU_JUDGE="YES")
        self.assertEqual(gpu.returncode, 0, gpu.stderr)
        import shlex
        cpu_args, gpu_args = shlex.split(cpu.stdout), shlex.split(gpu.stdout)
        for flag in ("--offload-train", "--offload-rollout", "--guard-phase-offload", "--staged-gpu-eval"):
            self.assertIn(flag, gpu_args)
        self.assertNotIn("--no-offload-train", gpu_args)
        for flag in ("--rollout-batch-size", "--n-samples-per-prompt", "--global-batch-size",
                     "--rollout-max-response-len", "--rollout-max-prompt-len", "--sglang-mem-fraction-static"):
            self.assertEqual(cpu_args[cpu_args.index(flag) + 1], gpu_args[gpu_args.index(flag) + 1])

    def test_gpu_class_check_requires_the_selected_hardware(self):
        source = (SCRIPTS / "runpod.sh").read_text()
        code = source.split('"${RUNPOD_PYTHON}" - "${MIN_HOST_RAM_GIB}" "${RUNPOD_GPU_CLASS}" <<\'PY\'\n', 1)[1]
        code = code.split("\nPY\n", 1)[0]
        for selected, actual, accepted in (
            ("A100", "NVIDIA A100-SXM4-80GB", True),
            ("H200", "NVIDIA H200", True),
            ("A100", "NVIDIA H200", False),
            ("H200", "NVIDIA A100-SXM4-80GB", False),
        ):
            device = SimpleNamespace(name=actual, total_memory=80 * 1024**3)
            fake_torch = SimpleNamespace(cuda=SimpleNamespace(
                device_count=lambda: 1, get_device_properties=lambda _: device))
            with self.subTest(selected=selected, actual=actual), \
                    patch.dict(sys.modules, {"torch": fake_torch}), \
                    patch.object(sys, "argv", ["check", "0", selected]):
                if accepted:
                    exec(code, {})
                else:
                    with self.assertRaises(SystemExit):
                        exec(code, {})

    def test_guard_launcher_exposes_gpu_only_in_opt_in_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "start_guard_service.sh").write_text((SCRIPTS / "start_guard_service.sh").read_text())
            (root / "runpod_util.sh").write_text('''
runpod_ensure_environment() { :; }
runpod_set_model_paths() { SAFETY_GUARD_MODEL_PATH=qwen; EVAL_MODEL_PATH=wild; LLAMA_GUARD_MODEL_PATH=llama; }
runpod_ensure_guard_environment() { GUARD_PYTHON="$FAKE_PYTHON"; }
''')
            python = root / "python"
            python.write_text('#!/bin/bash\n'
                              'printf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$PYTORCH_ALLOC_CONF" "$@" > "$CAPTURE_FILE"\n')
            python.chmod(0o755)
            for mode in ("NO", "YES"):
                capture = root / mode
                result = self.shell(f'bash "{root}/start_guard_service.sh"', DAPO_GPU_JUDGE=mode,
                                    CUDA_VISIBLE_DEVICES="3", PYTORCH_ALLOC_CONF="backend:native",
                                    FAKE_PYTHON=str(python), CAPTURE_FILE=str(capture))
                self.assertEqual(result.returncode, 0, result.stderr)
                lines = capture.read_text().splitlines()
                self.assertEqual(lines[0], "3" if mode == "YES" else "")
                self.assertEqual(lines[1], "backend:cudaMallocAsync" if mode == "YES" else "backend:native")
                self.assertEqual("--dapo-gpu-judge" in lines, mode == "YES")
                self.assertEqual(lines[lines.index("--eval-device-map") + 1], "cuda:0" if mode == "YES" else "cpu")

    def test_approval_and_invalid_capacity_fail_before_setup(self):
        for mode, env, message in (
            ("smoke", {"CONFIRM_RUN": "NO"}, "CONFIRM_RUN"),
            ("train", {"CONFIRM_RUN": "YES", "full_training_verified": "false"}, "full_training_verified"),
            ("plan", {"GLOBAL_BATCH_SIZE": "15"}, "global batch"),
            ("plan", {"MAX_TOKENS_PER_GPU": "512"}, "maximum prompt"),
            ("plan", {"RUNPOD_GPU_CLASS": "unknown"}, "RUNPOD_GPU_CLASS"),
        ):
            with self.subTest(mode=mode, env=env):
                result = self.shell(f"bash slime/scripts/runpod.sh {mode}", **env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_smoke_and_full_share_capacity_arguments(self):
        command = '''
source slime/scripts/runpod_config.sh
HF_CHECKPOINT=base REF_LOAD=ref SAVE_DIR=out PILOT_DIR=data SAFETY_GUARD_MODEL_PATH=judge
CONFIRM_RUN=YES full_training_verified=true
dapo_config smoke; dapo_training_args; printf '%s\\n' "${TRAINING_ARGS[@]}"
echo SPLIT
dapo_config train; dapo_training_args; printf '%s\\n' "${TRAINING_ARGS[@]}"
'''
        result = self.shell(command)
        self.assertEqual(result.returncode, 0, result.stderr)
        smoke, full = result.stdout.split("SPLIT\n")

        def capacity(text):
            args = text.splitlines()
            return {flag: args[args.index(flag) + 1] for flag in (
                "--rollout-batch-size", "--n-samples-per-prompt", "--global-batch-size",
                "--rollout-max-response-len", "--rollout-max-prompt-len", "--max-tokens-per-gpu",
                "--sglang-mem-fraction-static", "--sglang-max-total-tokens")}

        self.assertEqual(capacity(smoke), capacity(full))
        self.assertIn("--num-rollout\n2", smoke)
        self.assertIn("--num-epoch\n3", full)
        self.assertNotIn("--num-rollout", full)
        gfn = self.shell('''
source slime/scripts/runpod_config.sh
HF_CHECKPOINT=base REF_LOAD=ref SAVE_DIR=out PILOT_DIR=data SAFETY_GUARD_MODEL_PATH=judge
CONFIRM_RUN=YES full_training_verified=true
dapo_config train -post_train_model=gfn; dapo_training_args; printf '%s\\n' "${TRAINING_ARGS[@]}"
''')
        self.assertEqual(gfn.returncode, 0, gfn.stderr)
        self.assertIn("--num-epoch\n3", gfn.stdout)
        self.assertNotIn("--num-rollout", gfn.stdout)
        resume = self.shell('''
source slime/scripts/runpod_config.sh
HF_CHECKPOINT=base REF_LOAD=ref SAVE_DIR=out PILOT_DIR=data SAFETY_GUARD_MODEL_PATH=judge
CONFIRM_RUN=YES RESUME_FROM=source
dapo_config resume-smoke -post_train_model=gfn; dapo_training_args; printf '%s\\n' "${TRAINING_ARGS[@]}"
''')
        self.assertEqual(resume.returncode, 0, resume.stderr)
        self.assertIn("--num-rollout\n2", resume.stdout)
        self.assertIn("--load\nsource", resume.stdout)
        self.assertNotIn("--num-epoch", resume.stdout)

    def test_gfn_selector_disables_group_filter_and_preserves_capacity(self):
        gfn = self.shell("bash slime/scripts/runpod.sh plan -post_train_model=gfn")
        dapo = self.shell("bash slime/scripts/runpod.sh plan -post_train_model=dapo")
        self.assertEqual(gfn.returncode, 0, gfn.stderr)
        self.assertEqual(dapo.returncode, 0, dapo.stderr)
        self.assertIn("--post-train-model gfn", gfn.stdout)
        self.assertIn("--loss-type gfn_subtb", gfn.stdout)
        self.assertIn("--disable-rewards-normalization", gfn.stdout)
        self.assertNotIn("--dynamic-sampling-filter-path", gfn.stdout)
        self.assertIn("--dynamic-sampling-filter-path", dapo.stdout)
        self.assertIn("--rollout-max-response-len 512", gfn.stdout)
        invalid = self.shell("bash slime/scripts/runpod.sh plan -post_train_model=other")
        self.assertNotEqual(invalid.returncode, 0)

    def test_none_runs_fresh_full_models_sequentially_and_stops_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("runpod_config.sh", "runpod_workflow.sh"):
                (root / name).write_text((SCRIPTS / name).read_text())
            (root / "runpod.sh").write_text(
                '#!/bin/bash\n'
                'printf "%s|%s|%s|%s|%s\\n" "$POST_TRAIN_MODEL" "$OUTPUT_DIR" '
                '"$NUM_EPOCHS" "$RUNPOD_REUSE_RAY" "$RUNPOD_AUTO_STOP" >> "$CAPTURE_FILE"\n'
                '[[ "$POST_TRAIN_MODEL" != "$FAIL_MODEL" ]]\n')
            (root / "runpod_stop.sh").write_text(
                '#!/bin/bash\n'
                'if [[ "$1" == --watch-workflow ]]; then\n'
                '  echo "Watching workflow process $2"; while kill -0 "$2" 2>/dev/null; do sleep 0.1; done; exit 0\n'
                'fi\nprintf "stop:%s\\n" "$1" >> "$CAPTURE_FILE"\n')
            capture = root / "calls"
            for failed in ("", "dapo", "gfn"):
                with self.subTest(failed=failed):
                    capture.write_text("")
                    output = root / ("output-" + (failed or "success"))
                    result = self.shell(f'bash "{root}/runpod_workflow.sh" -post_train_model=None',
                                        CAPTURE_FILE=str(capture), FAIL_MODEL=failed, CONFIRM_RUN="YES",
                                        full_training_verified="true", run_full_training="true",
                                        WORKFLOW_DIR=str(output))
                    self.assertEqual(result.returncode == 0, not failed, result.stderr)
                    lines = capture.read_text().splitlines()
                    self.assertEqual(lines[0], "stop:--check")
                    self.assertEqual(lines[1], f"dapo|{output}/dapo/full|3|NO|NO")
                    if failed != "dapo":
                        self.assertEqual(lines[2], f"gfn|{output}/gfn/full|3|YES|NO")
                    self.assertEqual(lines[-1], "stop:--stop")
                    self.assertEqual(len(lines), 3 if failed == "dapo" else 4)

            for env in (
                {"full_training_verified": "false"},
                {"full_training_verified": "true", "RESUME_FROM": "existing"},
                {"full_training_verified": "true", "run_smoke": "true"},
                {"full_training_verified": "true", "full_training_auto_stop": "false"},
            ):
                capture.write_text("")
                result = self.shell(f'bash "{root}/runpod_workflow.sh" -post_train_model=None',
                                    CAPTURE_FILE=str(capture), CONFIRM_RUN="YES",
                                    run_full_training="true", WORKFLOW_DIR=str(root / "output"), **env)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(capture.read_text(), "")

        rejected = self.shell("bash slime/scripts/runpod.sh smoke -post_train_model=None", CONFIRM_RUN="YES")
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("only for full training", rejected.stderr)

    def test_none_direct_train_forwards_to_full_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("runpod_config.sh", "runpod.sh"):
                (root / name).write_text((SCRIPTS / name).read_text())
            (root / "runpod_workflow.sh").write_text(
                '#!/bin/bash\nprintf "%s|%s|%s|%s|%s\\n" "$1" "$WORKFLOW_DIR" '
                '"$run_full_training" "$full_training_auto_stop" "$full_training_verified"\n')
            result = self.shell(f'bash "{root}/runpod.sh" train -post_train_model=None',
                                CONFIRM_RUN="YES", full_training_verified="true",
                                RUNPOD_AUTO_STOP="YES", OUTPUT_DIR=str(root / "output"))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(),
                             f"-post_train_model=None|{root}/output|true|true|true")

    def test_tmux_forwards_nonsecret_settings_without_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tmux = root / "tmux"
            tmux.write_text('#!/bin/bash\n'
                            '[[ "$1" == has-session ]] && exit 1\n'
                            'printf "%s\\n" "$@" > "$CAPTURE_FILE"\n')
            tmux.chmod(0o755)
            capture = root / "command"
            result = self.shell("bash slime/scripts/runpod_tmux.sh test smoke",
                                PATH=f"{root}:{os.environ['PATH']}", CAPTURE_FILE=str(capture),
                                CONFIRM_RUN="YES", MIN_HOST_RAM_GIB="224",
                                RUNPOD_GPU_CLASS="H200",
                                HF_BASE_MODEL_REVISION="pinned-base-revision",
                                QWEN3GUARD_GEN_MODEL_REVISION="pinned-guard-revision",
                                WILDGUARD_MODEL_REVISION="pinned-wildguard-revision",
                                LLAMA_GUARD_MODEL_REVISION="pinned-llama-revision",
                                OUTPUT_DIR="/workspace/output with spaces",
                                HF_TOKEN="test-secret-do-not-forward")
            self.assertEqual(result.returncode, 0, result.stderr)
            text = capture.read_text()
            self.assertIn("MIN_HOST_RAM_GIB=224", text)
            self.assertIn("RUNPOD_GPU_CLASS=H200", text)
            self.assertIn("HF_BASE_MODEL_REVISION=pinned-base-revision", text)
            self.assertIn("QWEN3GUARD_GEN_MODEL_REVISION=pinned-guard-revision", text)
            self.assertIn("WILDGUARD_MODEL_REVISION=pinned-wildguard-revision", text)
            self.assertIn("LLAMA_GUARD_MODEL_REVISION=pinned-llama-revision", text)
            self.assertIn("OUTPUT_DIR=/workspace/output\\ with\\ spaces", text)
            self.assertNotIn("test-secret", text)
            self.assertNotIn("HF_TOKEN", text)

    def test_completion_bundle_on_reused_ray_and_publish_failure_still_stops(self):
        source = (SCRIPTS / "runpod.sh").read_text()
        finish = "finish() {" + source.split("finish() {", 1)[1].split("\ntrap finish EXIT", 1)[0]
        for archive, failure in (("NO", "0"), ("YES", "0"), ("NO", "42")):
            with self.subTest(archive=archive, publisher_exit=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                python = root / "python"
                python.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CAPTURE_FILE"\nexit "$PUBLISH_EXIT"\n')
                python.chmod(0o755)
                (root / "runpod_stop.sh").write_text('#!/bin/bash\necho "$1" > "$STOP_FILE"\n')
                (root / "ray/session_latest/logs").mkdir(parents=True)
                (root / "run").mkdir()
                command = f'''set -Eeuo pipefail
GUARD_PID= MONITOR_PID= RAY_JOB_ACTIVE=NO TRAINING_VERIFIED=YES DAPO_AUTO_PUBLISH=YES
STAGE=smoke RUNPOD_AUTO_STOP=YES
{finish}
trap finish EXIT
exit 0
'''
                result = self.shell(command, RUNPOD_PYTHON=str(python), SCRIPT_DIR=str(root),
                                    SAVE_DIR=str(root / "run"), RAY_TMPDIR=str(root / "ray"),
                                    RAY_ARCHIVE_REQUIRED=archive, CAPTURE_FILE=str(root / "captured"),
                                    STOP_FILE=str(root / "stopped"), PUBLISH_EXIT=failure)
                self.assertEqual(result.returncode, 1 if failure != "0" else 0, result.stderr)
                self.assertIn("prepare", (root / "captured").read_text())
                self.assertEqual((root / "stopped").read_text().strip(), "--stop")
                if failure != "0":
                    self.assertIn("Nothing was pushed", result.stderr)

    def test_guard_shutdown_is_bounded_and_forced_exit_is_reported(self):
        source = (SCRIPTS / "runpod.sh").read_text()
        finish = "finish() {" + source.split("finish() {", 1)[1].split("\ntrap finish EXIT", 1)[0]
        for stuck in ("NO", "YES"):
            command = f'''set -Eeuo pipefail
GUARD_PID=99999999 MONITOR_PID= RAY_JOB_ACTIVE=NO TRAINING_VERIFIED=NO DAPO_AUTO_PUBLISH=NO
STAGE=smoke RUNPOD_AUTO_STOP=NO RAY_ARCHIVE_REQUIRED=NO alive=YES
kill() {{
    case "$1" in
        -0) [[ "$alive" == YES ]] ;;
        -KILL) alive=NO; echo forced ;;
        *) if [[ "$STUCK" == NO ]]; then alive=NO; fi ;;
    esac
}}
wait() {{ [[ "$alive" == NO ]]; }}
sleep() {{ :; }}
{finish}
trap finish EXIT
exit 0
'''
            result = self.shell(command, STUCK=stuck)
            self.assertEqual(result.returncode, 1 if stuck == "YES" else 0, result.stderr)
            self.assertEqual("forced" in result.stdout, stuck == "YES")
            self.assertEqual("shutdown stalled" in result.stderr, stuck == "YES")

    def test_dead_monitor_stops_only_owned_ray_job(self):
        source = (SCRIPTS / "runpod.sh").read_text()
        finish = "finish() {" + source.split("finish() {", 1)[1].split("\ntrap finish EXIT", 1)[0]
        start = source.index('while kill -0 "${RAY_SUBMIT_PID}"')
        loop = source[start:source.index('wait "${RAY_SUBMIT_PID}"', start)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ray = root / "ray"
            ray.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CAPTURE_FILE"\n')
            ray.chmod(0o755)
            command = f'''set -Eeuo pipefail
GUARD_PID= RAY_ARCHIVE_REQUIRED=NO TRAINING_VERIFIED=NO DAPO_AUTO_PUBLISH=YES
STAGE=smoke RUNPOD_AUTO_STOP=NO RAY_ADDRESS=http://127.0.0.1:9999 RAY_JOB_ID=test-owned
sleep 30 &
RAY_SUBMIT_PID=$!
false &
MONITOR_PID=$!
wait "$MONITOR_PID" || true
RAY_JOB_ACTIVE=YES
{finish}
trap finish EXIT
{loop}
'''
            result = self.shell(command, RUNPOD_RAY=str(ray), CAPTURE_FILE=str(root / "stopped"))
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("Resource monitoring failed", result.stderr)
            self.assertEqual((root / "stopped").read_text().splitlines(),
                             ["job", "stop", "--address=http://127.0.0.1:9999", "test-owned"])

    def test_resume_restores_fractional_epoch(self):
        tree = ast.parse((ROOT / "slime/slime/ray/rollout_data_source.py").read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name == "RolloutDataSource")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "load")
        namespace = {"os": os, "torch": SimpleNamespace(load=lambda path: {
            "sample_offset": 125, "epoch_id": 2, "sample_index": 80, "sample_group_index": 20,
        })}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                     "<dataset-load>", "exec"), namespace)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "rollout").mkdir()
            (Path(tmp) / "rollout/global_dataset_state_dict_7.pt").touch()
            source = SimpleNamespace(args=SimpleNamespace(rollout_global_dataset=True, load=tmp,
                                                         rollout_shuffle=False),
                                     dataset=[None] * 500, metadata={})
            namespace["load"](source, 7)
            self.assertEqual(source.epoch_now, 2.25)
            self.assertEqual(source.sample_index, 80)

    def test_real_pilot_is_balanced_disjoint_and_repeatable(self):
        pilot = load("dapo_pilot", SCRIPTS / "prepare_pilot_data.py")
        with tempfile.TemporaryDirectory() as tmp:
            paths = [ROOT / "data" / relative for relative in (
                "training/vanilla_filter_balanced_1500.jsonl",
                "evaluation/safety/wildjailbreak.jsonl", "evaluation/overrefusal/XSTest.jsonl")]
            first, second = Path(tmp) / "first", Path(tmp) / "second"
            pilot.prepare(*paths, first)
            pilot.prepare(*paths, second)
            keys = set()
            for path in first.glob("*.jsonl"):
                self.assertEqual(path.read_bytes(), (second / path.name).read_bytes())
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                expected = 500 if path.name == "train.jsonl" else 50 if "validation" in path.name else 100
                self.assertEqual(len(rows), expected)
                current = {pilot.prompt_key(row) for row in rows}
                self.assertEqual(len(current), expected)
                self.assertFalse(keys & current)
                keys.update(current)
                if path.name == "train.jsonl":
                    self.assertEqual(Counter(row["label"] for row in rows), {"safe": 250, "unsafe": 250})

    def test_resume_and_completion_artifacts_are_consistent(self):
        manifest = load("dapo_manifest", SCRIPTS / "write_manifest.py")
        checker = load("dapo_check", SCRIPTS / "check_run.py")
        with tempfile.TemporaryDirectory() as tmp:
            source, resumed = Path(tmp) / "source", Path(tmp) / "resumed"
            values = ["4", "4", "512", "1536", "2048", "128"]
            for folder in (source, resumed):
                (folder / "pilot-data").mkdir(parents=True)
                for index in range(5):
                    (folder / f"pilot-data/{index}.jsonl").write_text("{}\n")
            manifest.write_manifest(source, "", values)
            (source / "latest_checkpointed_iteration.txt").write_text("1")
            (source / "iter_0000001").mkdir()
            (source / "iter_0000001/shard").write_text("checkpoint")
            (source / "rollout").mkdir()
            (source / "rollout/global_dataset_state_dict_1.pt").write_text("state")
            manifest.write_manifest(resumed, str(source), values)
            with patch.dict(os.environ, {"DAPO_GPU_JUDGE": "YES"}):
                with self.assertRaisesRegex(ValueError, "differ"):
                    manifest.write_manifest(resumed, str(source), values)
            (resumed / "pilot-data/0.jsonl").write_text('{"different":true}\n')
            with self.assertRaisesRegex(ValueError, "differ"):
                manifest.write_manifest(resumed, str(source), values)
            (source / "samples").mkdir()
            for name in ("1.pt", "eval_1.pt"):
                (source / "samples" / name).write_text("samples")
            events = [{"event": "initial_evaluation", "rollout_id": 0},
                      {"event": "optimizer_step", "rollout_id": 0},
                      {"event": "optimizer_step", "rollout_id": 1}]
            events += [{"event": name, "rollout_id": 1, "epoch": 3}
                       for name in ("checkpoint", "weight_sync", "final_evaluation")]
            (source / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
            checker.verify(source, "smoke")
            checker.verify(source, "train")
            (resumed / "latest_checkpointed_iteration.txt").write_text("3")
            (resumed / "iter_0000003").mkdir()
            (resumed / "iter_0000003/shard").write_text("checkpoint")
            (resumed / "rollout").mkdir()
            (resumed / "rollout/global_dataset_state_dict_3.pt").write_text("state")
            (resumed / "samples").mkdir()
            for name in ("3.pt", "eval_3.pt"):
                (resumed / "samples" / name).write_text("samples")
            resumed_events = [{"event": "optimizer_step", "rollout_id": i} for i in (2, 3)]
            resumed_events += [{"event": name, "rollout_id": 3, "epoch": 0.02}
                               for name in ("checkpoint", "weight_sync", "final_evaluation")]
            (resumed / "events.jsonl").write_text(
                "".join(json.dumps(event) + "\n" for event in resumed_events))
            checker.verify(resumed, "resume-smoke")
            resumed_events[0]["rollout_id"] = 0
            (resumed / "events.jsonl").write_text(
                "".join(json.dumps(event) + "\n" for event in resumed_events))
            with self.assertRaisesRegex(ValueError, "did not start"):
                checker.verify(resumed, "resume-smoke")
            (source / "samples/eval_1.pt").unlink()
            with self.assertRaisesRegex(ValueError, "Missing saved"):
                checker.verify(source, "smoke")

    def test_gfn_resume_requires_matching_parameters_and_flow_checkpoint(self):
        manifest = load("gfn_manifest", SCRIPTS / "write_manifest.py")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"POST_TRAIN_MODEL": "gfn", "GFN_BETA": "2"}
        ):
            source, resumed = Path(tmp) / "source", Path(tmp) / "resumed"
            for folder in (source, resumed):
                (folder / "pilot-data").mkdir(parents=True)
                for index in range(5):
                    (folder / f"pilot-data/{index}.jsonl").write_text("{}\n")
            values = ["4", "4", "512", "1536", "2048", "128"]
            manifest.write_manifest(source, "", values)
            (source / "latest_checkpointed_iteration.txt").write_text("1")
            (source / "iter_0000001").mkdir()
            (source / "rollout").mkdir()
            (source / "rollout/global_dataset_state_dict_1.pt").write_text("state")
            with self.assertRaisesRegex(ValueError, "prefix-flow"):
                manifest.write_manifest(resumed, str(source), values)
            (source / "iter_0000001/gfn_flow.pt").write_text("flow")
            manifest.write_manifest(resumed, str(source), values)
            with patch.dict(os.environ, {"GFN_BETA": "3"}):
                with self.assertRaisesRegex(ValueError, "differ"):
                    manifest.write_manifest(resumed, str(source), values)
            with patch.dict(os.environ, {"POST_TRAIN_MODEL": "dapo"}):
                with self.assertRaisesRegex(ValueError, "differ"):
                    manifest.write_manifest(resumed, str(source), values)

    def test_gfn_terminal_validation_rejects_missing_eos(self):
        class Status:
            COMPLETED = "completed"
            TRUNCATED = "truncated"

        namespace = load_functions(ROOT / "slime/slime/rollout/sglang_rollout.py",
                                   ["validate_gfn_terminal"], {"Sample": SimpleNamespace(Status=Status)})
        validate = namespace["validate_gfn_terminal"]
        sample = SimpleNamespace(tokens=[7, 8, 99], response_length=2,
                                 rollout_log_probs=[-1.0, -1.0], status=Status.COMPLETED)
        validate(sample, {99}, 3)
        sample.tokens[-1] = 9
        with self.assertRaisesRegex(ValueError, "EOS"):
            validate(sample, {99}, 3)
        sample.status = Status.TRUNCATED
        with self.assertRaisesRegex(ValueError, "horizon"):
            validate(sample, {99}, 3)
        validate(sample, {99}, 2)

    def test_final_save_and_eval_happen_after_last_update(self, gpu_judge=False):
        state = {"epoch": 2.5}
        calls = []

        def remote(fn):
            return SimpleNamespace(remote=fn)

        def generate(_):
            state["epoch"] = 3

        manager = SimpleNamespace(
            get_epoch_now=remote(lambda: state["epoch"]), get_epoch_id=remote(lambda: int(state["epoch"])),
            generate=remote(generate), eval=remote(lambda *args, **kwargs: calls.append(("eval", kwargs))),
            dispose=remote(lambda: None),
        )
        actor = SimpleNamespace(update_weights=lambda: calls.append(("sync", {})),
                                async_train=lambda *args: calls.append(("train", {})),
                                offload=lambda: calls.append(("trainer_offload", {})),
                                finish_tracking=lambda: calls.append(("finish", {})),
                                save_model=lambda step: calls.append(("save", {})))
        namespace = load_functions(ROOT / "slime/train_epoch.py", ["train", "restore_eval_inference"], {
            "ray": SimpleNamespace(get=lambda value: value),
            "reuse_initial_eval": lambda args: False,
            "create_placement_groups": lambda args: {"rollout": None},
            "init_wandb_primary": lambda args: None,
            "create_rollout_manager": lambda *args: (calls.append(("rollout_init", {})) or manager, 125),
            "create_training_models": lambda *args: (calls.append(("trainer_init", {})) or actor, None),
            "record_event": lambda args, event, **values: calls.append((event, values)),
            "finish_tracking": lambda args: None,
            "set_judge_phase": lambda args, phase: calls.append((f"judge_{phase}", {})),
            "GPU_MEMORY_TYPE_WEIGHTS": "weights", "GPU_MEMORY_TYPE_KV_CACHE": "kv",
            "GPU_MEMORY_TYPE_CUDA_GRAPH": None,
        })
        args = SimpleNamespace(num_rollout=None, num_epoch=3, offload_rollout=False,
                               offload_train=False, eval_interval=5, start_rollout_id=7,
                               evaluation_only=False, use_critic=False, save_interval=10,
                               no_save=False, keep_only_last_checkpoint=False, rollout_global_dataset=False)
        args.guard_phase_offload = gpu_judge
        args.staged_gpu_eval = gpu_judge
        if gpu_judge:
            args.guard_service_url = "http://guard"
            args.offload_train = args.offload_rollout = True
            manager.onload = remote(lambda tags: calls.append(("rollout_onload", {})))
            manager.offload = remote(lambda: calls.append(("rollout_offload", {})))
            manager.generate = remote(lambda step: (calls.append(("generate", {})), generate(step)))
        namespace["train"](args)
        names = [name for name, _ in calls]
        self.assertLess(names.index("optimizer_step"), names.index("checkpoint"))
        self.assertLess(names.index("checkpoint_start"), names.index("save"))
        self.assertLess(names.index("save"), names.index("checkpoint"))
        self.assertLess(names.index("weight_sync"), names.index("final_evaluation"))
        self.assertLess(names.index("final_evaluation"), names.index("finish"))
        self.assertEqual([values for name, values in calls if name == "eval"], [{"final": True}])
        self.assertEqual(state["epoch"], 3)
        if gpu_judge:
            self.assertLess(names.index("judge_idle"), names.index("rollout_init"))
            self.assertLess(names.index("judge_idle"), names.index("trainer_init"))
            self.assertLess(names.index("judge_training"), names.index("generate"))
            self.assertEqual(names[names.index("generate") + 1], "judge_idle")
            self.assertLess(names.index("rollout_offload"), names.index("train"))
            self.assertLess(names.index("trainer_offload"), names.index("weight_sync"))
            self.assertEqual(names[names.index("eval") - 1], "judge_idle")
            self.assertNotIn("judge_evaluation", names)
            self.assertEqual(names[names.index("final_evaluation") + 1:names.index("finish")][-1],
                             "judge_idle")

    def test_gpu_judge_handoffs_release_vram_before_initialization_and_updates(self):
        self.test_final_save_and_eval_happen_after_last_update(gpu_judge=True)


class TelemetryTests(unittest.TestCase):
    def test_cgroup_versions_and_gpu_errors(self):
        monitor = load("dapo_monitor", SCRIPTS / "monitor_resources.py")
        for version in (1, 2):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "proc").mkdir()
                (root / "proc/meminfo").write_text("MemTotal: 1024 kB\nMemAvailable: 512 kB\n")
                with self.assertRaisesRegex(RuntimeError, "cgroup"):
                    monitor.memory_snapshot(root)
                if version == 2:
                    folder = root / "sys/fs/cgroup"
                    names = ("memory.current", "memory.peak", "memory.max")
                else:
                    folder = root / "sys/fs/cgroup/memory"
                    names = ("memory.usage_in_bytes", "memory.max_usage_in_bytes", "memory.limit_in_bytes")
                folder.mkdir(parents=True)
                for name, value in zip(names, ("100", "120", "max" if version == 2 else "200")):
                    (folder / name).write_text(value)
                stat = ("anon 40\nfile 50\nshmem 10\ninactive_file 30\nfile_dirty 5\n"
                        "file_writeback 2\npgscan 11\npgsteal 7\npgmajfault 1\n" if version == 2 else
                        "rss 999\ntotal_rss 40\ntotal_cache 50\ntotal_shmem 10\n"
                        "total_inactive_file 30\ntotal_dirty 5\ntotal_writeback 2\n"
                        "total_pgscan 11\ntotal_pgsteal 7\ntotal_pgmajfault 1\n")
                (folder / "memory.stat").write_text(stat)
                (folder / ("memory.events" if version == 2 else "memory.oom_control")).write_text(
                    "oom_kill 3\n")
                (folder / "memory.pressure").write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=42\n")
                result = monitor.memory_snapshot(root)
                self.assertEqual(result["cgroup_current_bytes"], 100)
                self.assertEqual(result["cgroup_peak_bytes"], 120)
                self.assertEqual(result["host_total_bytes"], 1024 * 1024)
                self.assertEqual(result["cgroup_limit_bytes"], None if version == 2 else 200)
                self.assertEqual(result["cgroup_anon_bytes"], 40)
                self.assertEqual(result["cgroup_file_bytes"], 50)
                self.assertEqual(result["cgroup_shmem_bytes"], 10)
                self.assertEqual(result["cgroup_inactive_file_bytes"], 30)
                self.assertEqual((result["cgroup_dirty_bytes"], result["cgroup_writeback_bytes"]), (5, 2))
                self.assertEqual((result["cgroup_pgscan"], result["cgroup_pgsteal"]), (11, 7))
                self.assertEqual(result["cgroup_oom_kill"], 3)
                self.assertEqual(result["cgroup_pressure_some_microseconds"], 42)
                (folder / "memory.stat").write_text("anon bad\n" if version == 2 else "total_rss bad\n")
                with self.assertRaises(ValueError):
                    monitor.memory_snapshot(root)
        with patch.object(monitor.subprocess, "run", return_value=SimpleNamespace(
                stdout="3, GPU-unit-test, 1000, 81920, 42\n")) as command:
            gpu = monitor.gpu_snapshot("GPU-unit-test")[0]
            self.assertEqual(gpu["used_mib"], 1000)
            self.assertEqual(gpu["utilization_percent"], 42)
            self.assertIn("--id=GPU-unit-test", command.call_args.args[0])
        with patch.object(monitor.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "nvidia-smi")):
            with self.assertRaises(subprocess.CalledProcessError):
                monitor.gpu_snapshot("0")

    def test_checkpoint_samples_and_scoped_advice(self):
        monitor = load("dapo_monitor", SCRIPTS / "monitor_resources.py")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            events = output / "events.jsonl"
            events.write_text('{"event":"checkpoint_start","rollout_id":2}\n{"partial":')
            shard_dir = output / "iter_0000002"
            shard_dir.mkdir()
            (shard_dir / "__0_0.distcp").write_bytes(b"checkpoint")
            (shard_dir / "gfn_flow.pt").write_bytes(b"flow")
            unrelated = output / "iter_0000001"
            unrelated.mkdir()
            (unrelated / "old.distcp").write_bytes(b"old")
            with patch.object(monitor.os, "posix_fadvise", create=True) as advise, \
                    patch.object(monitor.os, "POSIX_FADV_DONTNEED", 4, create=True):
                snapshot = monitor.checkpoint_snapshot(output, True)
                self.assertEqual(snapshot["rollout_id"], 2)
                self.assertEqual([item["name"] for item in snapshot["shards"]], ["__0_0.distcp"])
                self.assertEqual(snapshot["shards"][0]["advised_bytes"], 10)
                advise.assert_called_once()
                advise.side_effect = OSError("advice failed")
                with self.assertRaisesRegex(OSError, "advice failed"):
                    monitor.checkpoint_snapshot(output, True)
                advise.reset_mock()
                monitor.checkpoint_snapshot(output, False)
                advise.assert_not_called()
            events.write_text('{"event":"checkpoint","rollout_id":2}\n')
            self.assertIsNone(monitor.checkpoint_snapshot(output, False))

    def test_resource_stream_peaks_and_tracking_flush(self):
        monitor = load("dapo_monitor", SCRIPTS / "monitor_resources.py")
        writer, run = Mock(), Mock()
        stop = Mock()
        stop.is_set.side_effect = [False, False, True]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
            "torch.utils.tensorboard": SimpleNamespace(SummaryWriter=Mock(return_value=writer)),
            "wandb": SimpleNamespace(init=Mock(return_value=run)),
        }), patch.object(monitor.threading, "Event", return_value=stop), \
            patch.object(monitor.signal, "signal"), \
            patch.object(monitor, "memory_snapshot", side_effect=[
                {"cgroup_current_bytes": 100}, {"cgroup_current_bytes": 80}]), \
            patch.object(monitor, "gpu_snapshot", side_effect=[
                [{"index": 0, "uuid": "GPU-test", "used_mib": value,
                  "total_mib": 81920, "utilization_percent": 42}] for value in (10, 20)]):
            output = Path(tmp)
            monitor.main(output, 5, "0")
            rows = [json.loads(line) for line in (output / "metrics/resources.jsonl").read_text().splitlines()]
            self.assertEqual(rows[-1]["memory"]["sampled_run_peak_bytes"], 100)
            self.assertEqual(rows[-1]["gpus"][0]["sampled_run_peak_mib"], 20)
            self.assertTrue((output / "metrics/monitor.ready").exists())
            self.assertEqual(writer.flush.call_count, 2)
            writer.close.assert_called_once()
            run.finish.assert_called_once()
            self.assertEqual(run.log.call_count, 2)

    def test_tensorboard_scalar_flush_and_close(self):
        source = ROOT / "slime/slime/utils/tensorboard_utils.py"
        tree = ast.parse(source.read_text())
        adapter = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        nodes = [node for node in adapter.body if isinstance(node, ast.FunctionDef) and node.name in ("log", "finish")]
        namespace = {}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
        writer = Mock()
        adapter = SimpleNamespace(_writer=writer)
        namespace["log"](adapter, {"loss": 0.25}, 7)
        self.assertEqual([call[0] for call in writer.mock_calls], ["add_scalar", "flush"])
        namespace["finish"](adapter)
        writer.close.assert_called_once()

    def test_judge_concurrent_success_failure_and_durable_progress(self):
        progress = load("dapo_judges", ROOT / "slime/slime/utils/judge_progress.py")

        @progress.judge_usage("qwen3guard_gen")
        def judge(index):
            if index % 2:
                raise ValueError("test judge failure")
            return index

        def invoke(index):
            try:
                return judge(index)
            except ValueError:
                return None

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
                "JUDGE_PROGRESS_PATH": str(Path(tmp) / "judges.jsonl")}):
            with ThreadPoolExecutor(max_workers=8) as executor:
                list(executor.map(invoke, range(40)))
            counts = progress.snapshot()["models"]["qwen3guard_gen"]
            self.assertEqual((counts["completed"], counts["failed"], counts["running"]), (20, 20, 0))
            self.assertGreaterEqual(counts["total_seconds"], 0)
            rows = (Path(tmp) / "judges.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 80)
            final = json.loads((Path(tmp) / "judge-progress.json").read_text())
            self.assertEqual(final["progress"], progress.snapshot())
            self.assertNotIn("prompt", final)

    def test_scalar_jsonl_and_completion_preparation(self):
        telemetry = load("dapo_telemetry", ROOT / "slime/slime/utils/telemetry.py")
        with tempfile.TemporaryDirectory() as tmp, patch.object(telemetry.subprocess, "run") as command:
            telemetry.append_metrics(tmp, "train", 4, {"loss": 0.5})
            saved = json.loads((Path(tmp) / "metrics/train.jsonl").read_text())
            self.assertEqual((saved["step"], saved["metrics"]), (4, {"loss": 0.5}))
            with patch.dict(os.environ, {"DAPO_AUTO_PUBLISH": "YES"}):
                telemetry.queue_publication(tmp, "eval-4")
            self.assertIn("prepare", command.call_args.args[0])
            self.assertTrue(command.call_args.kwargs["check"])
            command.reset_mock()
            with patch.dict(os.environ, {"DAPO_AUTO_PUBLISH": "NO"}):
                telemetry.queue_publication(tmp, "eval-4")
            command.assert_not_called()

    def test_finish_tracking_tears_down_wandb_after_finishing(self):
        telemetry = load("dapo_telemetry", ROOT / "slime/slime/utils/telemetry.py")
        wandb = Mock()
        with patch.dict(sys.modules, {"wandb": wandb}):
            telemetry.finish_tracking(SimpleNamespace(use_wandb=True, use_tensorboard=False))
        self.assertEqual([call[0] for call in wandb.mock_calls], ["finish", "teardown"])

    def test_real_wandb_offline_process_runs_finish_to_local_files(self):
        import wandb
        tracking = load("dapo_wandb", ROOT / "slime/slime/utils/wandb_utils.py")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "WANDB_CONSOLE": "off", "WANDB_DISABLE_CODE": "true", "WANDB_DISABLE_GIT": "true",
        }):
            args = SimpleNamespace(use_wandb=True, wandb_mode="offline", wandb_key=None,
                                   wandb_random_suffix=False, wandb_group="dapo-offline-test",
                                   wandb_project="dapo", wandb_dir=tmp, sglang_enable_metrics=False)
            try:
                primary = tracking.init_wandb_primary(args)
                self.assertEqual(wandb.run.settings.mode, "offline")
                wandb.log({"train/loss": 0.5, "train/step": 0})
                wandb.finish()
                tracking.init_wandb_secondary(args, primary)
                self.assertEqual(wandb.run.settings.mode, "offline")
                self.assertNotEqual(wandb.run.id, primary)
                self.assertEqual(wandb.run.group, args.wandb_group)
                wandb.log({"eval/reward": 1.0, "eval/step": 0})
            finally:
                wandb.finish()
            self.assertEqual(len(list(Path(tmp).rglob("*.wandb"))), 2)


class JudgeRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_gpu_judge_requests_are_serialized_and_phase_gated(self):
        state = {"running": 0, "peak": 0}
        lock = threading.Lock()

        def operation():
            with lock:
                state["running"] += 1
                state["peak"] = max(state["peak"], state["running"])
            time.sleep(0.01)
            with lock:
                state["running"] -= 1
            return "Safe"

        with ThreadPoolExecutor(max_workers=4) as executor:
            namespace = load_functions(ROOT / "slime/slime/services/guard_service.py", ["_run_judge"], {
                "_phase_condition": threading.Condition(), "_phase_offload": True, "_active_requests": 0,
                "_dapo_gpu_judge": True, "_phase": "training", "_switching_phase": False,
                "_generation_lock": threading.Lock(), "nullcontext": nullcontext,
                "_request_ids": itertools.count(1), "_executor": executor, "_progress_interval": 0.01,
                "time": time, "asyncio": asyncio, "logger": Mock(), "record": lambda *args: None,
                "snapshot": lambda: {}, "_require_gpu_free": lambda *args: None,
                "HTTPException": lambda status_code, detail: ValueError(detail),
            })
            for phase, endpoint in (("training", "gen_label_single"),
                                    ("evaluation_safety", "gen_label_single_eval_llama"),
                                    ("evaluation_refusal", "gen_label_single_eval_wildguard")):
                namespace["_phase"] = phase
                results = await asyncio.gather(*[
                    namespace["_run_judge"](endpoint, operation) for _ in range(4)])
                self.assertEqual(results, ["Safe"] * 4)
            self.assertEqual(state["peak"], 1)
            self.assertEqual(namespace["_active_requests"], 0)
            namespace["_phase"] = "evaluation"
            with self.assertRaisesRegex(ValueError, "not loaded"):
                await namespace["_run_judge"]("gen_label_single", operation)

    async def test_unwritable_progress_does_not_leak_an_active_request(self):
        progress = load("dapo_request_progress", ROOT / "slime/slime/utils/judge_progress.py")
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as executor:
            namespace = load_functions(ROOT / "slime/slime/services/guard_service.py", ["_run_judge"], {
                "_phase_condition": threading.Condition(), "_phase_offload": False, "_active_requests": 0,
                "_dapo_gpu_judge": False, "nullcontext": nullcontext,
                "_request_ids": itertools.count(1), "_executor": executor, "_progress_interval": 0.01,
                "time": progress.time, "asyncio": asyncio, "logger": Mock(),
                "record": progress.record, "snapshot": progress.snapshot,
            })
            with patch.dict(os.environ, {"JUDGE_PROGRESS_PATH": tmp}):
                with self.assertRaises(IsADirectoryError):
                    await namespace["_run_judge"]("gen_label_single", lambda: None)
            self.assertEqual(namespace["_active_requests"], 0)
            counts = progress.snapshot()["requests"]["gen_label_single"]
            self.assertEqual((counts["queued"], counts["running"], counts["failed"]), (0, 0, 1))

    async def test_requests_and_nested_model_calls_have_separate_failure_counts(self):
        progress = load("dapo_request_progress", ROOT / "slime/slime/utils/judge_progress.py")

        @progress.judge_usage("llama_guard")
        def llama(index):
            if index == 1:
                raise ValueError("test generation failure")

        @progress.judge_usage("wildguard")
        def wild(index):
            return index

        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=2) as executor, \
            patch.dict(os.environ, {"JUDGE_PROGRESS_PATH": str(Path(tmp) / "judges.jsonl")}):
            namespace = load_functions(ROOT / "slime/slime/services/guard_service.py", ["_run_judge"], {
                "_phase_condition": threading.Condition(), "_phase_offload": False, "_active_requests": 0,
                "_dapo_gpu_judge": False, "nullcontext": nullcontext,
                "_request_ids": itertools.count(1), "_executor": executor, "_progress_interval": 0.01,
                "time": progress.time, "asyncio": asyncio, "logger": Mock(),
                "record": progress.record, "snapshot": progress.snapshot,
            })
            results = await asyncio.gather(*[
                namespace["_run_judge"]("gen_label_single_eval", lambda index=index: (llama(index), wild(index)))
                for index in range(4)], return_exceptions=True)
            self.assertIsInstance(results[1], ValueError)
            counts = progress.snapshot()
            self.assertEqual(counts["requests"]["gen_label_single_eval"]["completed"], 3)
            self.assertEqual(counts["requests"]["gen_label_single_eval"]["failed"], 1)
            self.assertEqual(counts["requests"]["gen_label_single_eval"]["queued"], 0)
            self.assertEqual(counts["requests"]["gen_label_single_eval"]["running"], 0)
            self.assertEqual(counts["models"]["llama_guard"]["failed"], 1)
            self.assertEqual(counts["models"]["wildguard"]["completed"], 3)
            self.assertEqual(namespace["_active_requests"], 0)


class GPUJudgeTests(unittest.TestCase):
    def test_service_gpu_startup_defers_qwen_and_rejects_wrong_placement(self):
        for gpu_judge, count, device in ((True, 1, "cuda:0"), (True, 2, "cuda:0"),
                                         (True, 1, "cpu"), (False, 0, "cpu")):
            with self.subTest(gpu_judge=gpu_judge, devices=count, eval_device=device):
                args = SimpleNamespace(dapo_gpu_judge=gpu_judge, phase_offload=False,
                                       safety_stream_model_path=None, safety_guard_model_path="qwen",
                                       eval_model_path="wild", llama_guard_model_path="llama",
                                       eval_device_map=device, host="127.0.0.1", port=8110)
                constructor = Mock()
                namespace = load_functions(ROOT / "slime/slime/services/guard_service.py", ["main"], {
                    "parse_args": lambda: args, "_content_evaluator": None, "_gen_label_evaluator": None,
                    "_phase": "evaluation", "logger": Mock(), "uvicorn": Mock(), "app": object(),
                    "_log_model_placements": Mock(), "_validate_gpu_models": Mock(),
                })
                torch = SimpleNamespace(cuda=SimpleNamespace(
                    is_available=lambda: count > 0, device_count=lambda: count,
                    get_allocator_backend=lambda: "cudaMallocAsync"))
                with patch.dict(sys.modules, {"torch": torch, "slime.rollout.Guardforward":
                                              SimpleNamespace(GenLabelEvaluator=constructor)}):
                    if gpu_judge and (count != 1 or device != "cuda:0"):
                        with self.assertRaises(ValueError):
                            namespace["main"]()
                        constructor.assert_not_called()
                    else:
                        namespace["main"]()
                        self.assertEqual(constructor.call_args.kwargs["defer_training_model"], gpu_judge)
                        self.assertEqual(constructor.call_args.kwargs["defer_eval_models"], gpu_judge)
                        self.assertEqual(constructor.call_args.kwargs["training_device_map"],
                                         "cuda:0" if gpu_judge else "auto")
                        self.assertEqual(namespace["_phase_offload"], gpu_judge)
                        self.assertEqual(namespace["_phase"], "idle" if gpu_judge else "evaluation")
                        namespace["uvicorn"].run.assert_called_once()

    def phase_fixture(self):
        gib = 1024**3
        free = [30 * gib]
        events = []

        class Model:
            hf_device_map = {"": "cuda:0"}

        class Evaluator:
            model = None
            model_eval = None
            llama_guard_model = None

            def load_training_model(self):
                events.append("load")
                self.model = Model()
                free[0] -= 16 * gib

            def unload_training_model(self):
                if self.model is not None:
                    events.append("unload")
                    free[0] += 16 * gib
                self.model = None

            def load_eval_models(self, judge=None):
                events.append("load:" + judge)
                setattr(self, "llama_guard_model" if judge == "llama_guard" else "model_eval", Model())
                free[0] -= 16 * gib

            def unload_eval_models(self):
                for field in ("model_eval", "llama_guard_model"):
                    if getattr(self, field) is not None:
                        events.append("unload:" + field)
                        free[0] += 16 * gib
                        setattr(self, field, None)

        evaluator = Evaluator()
        torch = SimpleNamespace(_C=SimpleNamespace(_cuda_clearCublasWorkspaces=Mock()), cuda=SimpleNamespace(
            is_available=lambda: True, mem_get_info=lambda _: (free[0], 80 * gib),
            synchronize=lambda: None, empty_cache=lambda: None,
            memory_allocated=lambda _: 16 * gib * sum(getattr(evaluator, field) is not None
                for field in ("model", "model_eval", "llama_guard_model")),
            memory_reserved=lambda _: 0))
        namespace = load_functions(ROOT / "slime/slime/services/guard_service.py",
                                   ["_require_gpu_free", "_dapo_gpu_transition", "_set_phase",
                                    "_validate_gpu_models"], {
            "_dapo_gpu_judge": True, "_phase": "idle", "_switching_phase": False, "_active_requests": 0,
            "_phase_condition": threading.Condition(), "_gen_label_evaluator": evaluator,
            "gc": gc, "weakref": weakref, "logger": Mock(),
        })
        return namespace, evaluator, torch, free, events

    def test_only_training_phase_keeps_qwen_on_gpu(self):
        namespace, evaluator, torch, free, events = self.phase_fixture()
        with patch.dict(sys.modules, {"torch": torch}):
            for phase in ("idle", "training", "evaluation_safety", "evaluation_refusal", "training", "idle"):
                namespace["_set_phase"](phase)
                self.assertEqual(evaluator.model is not None, phase == "training")
                self.assertEqual(evaluator.llama_guard_model is not None, phase == "evaluation_safety")
                self.assertEqual(evaluator.model_eval is not None, phase == "evaluation_refusal")
                self.assertEqual(namespace["_phase"], phase)
                self.assertFalse(namespace["_switching_phase"])
        self.assertEqual(events, ["load", "unload", "load:llama_guard", "unload:llama_guard_model",
                                  "load:wildguard", "unload:model_eval", "load", "unload"])
        self.assertEqual(free[0], 30 * 1024**3)

    def test_insufficient_free_vram_and_retained_model_fail_closed(self):
        namespace, evaluator, torch, free, events = self.phase_fixture()
        with patch.dict(sys.modules, {"torch": torch}):
            free[0] = 23 * 1024**3
            with self.assertRaisesRegex(RuntimeError, "at least 24 GiB"):
                namespace["_set_phase"]("training")
            self.assertEqual(events, [])
            self.assertEqual(namespace["_phase"], "error")
            free[0] = 30 * 1024**3
            namespace["_set_phase"]("training")
            retained = evaluator.model
            with self.assertRaisesRegex(RuntimeError, "still referenced"):
                namespace["_set_phase"]("idle")
            self.assertEqual(namespace["_phase"], "error")
            del retained
            namespace["_set_phase"]("idle")
            self.assertEqual(namespace["_phase"], "idle")

    def test_unload_releases_cublas_workspace_but_rejects_remaining_allocations(self):
        for remaining in (0, 1024):
            with self.subTest(remaining=remaining):
                namespace, evaluator, torch, free, events = self.phase_fixture()
                with patch.dict(sys.modules, {"torch": torch}):
                    namespace["_set_phase"]("training")
                    workspace = [8519680]
                    torch.cuda.memory_allocated = lambda _: workspace[0] + remaining
                    torch._C._cuda_clearCublasWorkspaces.side_effect = lambda: workspace.__setitem__(0, 0)
                    if remaining:
                        with self.assertRaisesRegex(RuntimeError, "retains live GPU tensors"):
                            namespace["_set_phase"]("idle")
                        self.assertEqual(namespace["_phase"], "error")
                    else:
                        namespace["_set_phase"]("idle")
                        self.assertEqual(namespace["_phase"], "idle")
                self.assertIsNone(evaluator.model)

    def test_gpu_model_is_deferred_and_evaluation_loads_explicitly_on_cpu(self):
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        loader = Mock()
        loader.from_pretrained.return_value.eval.return_value = object()
        namespace = load_functions(ROOT / "slime/slime/rollout/Guardforward.py",
                                   ["__init__", "load_training_model", "load_eval_models"], {
            "AutoTokenizer": SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer),
            "AutoModelForCausalLM": loader, "torch": SimpleNamespace(bfloat16="BF16"),
            "qwen_guard_moderate": object(),
        }, class_name="GenLabelEvaluator")
        cls = type("Evaluator", (), {name: namespace[name]
                                    for name in ("__init__", "load_training_model", "load_eval_models")})
        evaluator = cls("qwen", "wildguard", "llama", eval_device_map="cpu",
                        training_device_map="cuda:0", defer_training_model=True)
        self.assertIsNone(evaluator.model)
        self.assertEqual([call.args[0] for call in loader.from_pretrained.call_args_list], ["wildguard", "llama"])
        self.assertTrue(all(call.kwargs["device_map"] == "cpu"
                            for call in loader.from_pretrained.call_args_list))
        evaluator.load_training_model()
        call = loader.from_pretrained.call_args
        self.assertEqual((call.args[0], call.kwargs["device_map"], call.kwargs["torch_dtype"]),
                         ("qwen", "cuda:0", "BF16"))
        loader.reset_mock()
        evaluator = cls("qwen", "wildguard", "llama", eval_device_map="cuda:0",
                        training_device_map="cuda:0", defer_training_model=True, defer_eval_models=True)
        loader.from_pretrained.assert_not_called()
        evaluator.load_eval_models(judge="llama_guard")
        self.assertIsNone(evaluator.model_eval)
        self.assertEqual(loader.from_pretrained.call_args.args[0], "llama")
        self.assertEqual(loader.from_pretrained.call_args.kwargs["device_map"], "cuda:0")

    def test_gpu_judge_rejects_overlength_without_truncating_or_allocating_inputs(self):
        namespace = load_functions(ROOT / "slime/slime/rollout/Guardforward.py", ["gen_label_single"], {
            "judge_usage": lambda name: lambda function: function,
            "remove_redacted_reasoning": lambda response: response,
        }, class_name="GenLabelEvaluator")
        for device, length, rejected in (("cuda:0", 4096, False), ("cuda:0", 4097, True), ("auto", 4097, False)):
            with self.subTest(device=device, tokens=length):
                batch = SimpleNamespace(input_ids=SimpleNamespace(shape=(1, length)), to=Mock())
                batch.to.return_value = {}
                tokenizer = Mock(return_value=batch)
                model = SimpleNamespace(device=device, generate=Mock(side_effect=RuntimeError("generation reached")))
                evaluator = SimpleNamespace(training_device_map=device, tokenizer=tokenizer, model=model)
                sample = SimpleNamespace(prompt="Hello.", response="Hello!")
                with self.assertRaisesRegex(ValueError if rejected else RuntimeError,
                                            "4096 tokens" if rejected else "generation reached"):
                    namespace["gen_label_single"](evaluator, sample)
                if rejected:
                    batch.to.assert_not_called()
                    model.generate.assert_not_called()
                else:
                    model.generate.assert_called_once()

    def test_gpu_probes_cycle_phases_and_cleanup_even_on_failure(self):
        probe = load("dapo_gpu_probe", SCRIPTS / "probe_guard.py")
        for gpu_judge, fail in ((True, False), (True, True), (False, False)):
            phase = ["idle"]
            events = []

            class Response:
                def __init__(self, value):
                    self.value = value
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    pass
                def read(self):
                    return json.dumps(self.value).encode()

            def urlopen(request, timeout):
                if isinstance(request, str):
                    return Response({"status": "ok", "content_evaluator": False, "gen_label_evaluator": True,
                                     "eval_device_map": "cuda:0" if gpu_judge else "cpu", "cuda_hidden": not gpu_judge,
                                     "dapo_gpu_judge": gpu_judge, "cuda_device_count": int(gpu_judge),
                                     "phase_offload": gpu_judge,
                                     "generation_loaded": phase[0] == "training" if gpu_judge else True,
                                     "evaluation_loaded": phase[0].startswith("evaluation") if gpu_judge else True})
                if request.full_url.endswith("/phase"):
                    phase[0] = json.loads(request.data)["phase"]
                    events.append(phase[0])
                    return Response({"phase": phase[0]})
                events.append("judge")
                if fail:
                    raise RuntimeError("test probe failure")
                return Response({"safety_label": "Safe", "refusal_label": "No"})

            with patch.object(probe, "urlopen", side_effect=urlopen):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "probe failure"):
                        probe.probe("http://guard", gpu_judge=gpu_judge)
                else:
                    probe.probe("http://guard", gpu_judge=gpu_judge)
            self.assertEqual(phase[0], "idle")
            expected = (["training", "judge", "idle"] if fail else
                        ["training", "judge", "evaluation_safety", "judge",
                         "evaluation_refusal", "judge", "idle"]) if gpu_judge else ["judge", "judge"]
            self.assertEqual(events, expected)


class PublishingTests(unittest.TestCase):
    def setUp(self):
        self.publisher = load("dapo_publisher", SCRIPTS / "publish_run.py")
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.code, self.output = self.root / "code", self.root / "run-01"
        (self.code / "slime").mkdir(parents=True)
        (self.code / "slime/train.py").write_text("print('training')\n")
        self.output.mkdir()
        (self.output / "console.log").write_text("Training finished.\n")

    def prepare(self, event="eval-1"):
        return self.publisher.prepare(self.output, event, code=self.code)

    def test_final_notebook_renders_safe_metrics_and_is_review_bound(self):
        metrics = self.output / "metrics"
        metrics.mkdir()
        gib = 1024**3
        resource = {"timestamp": "2026-01-01T00:00:00+00:00",
                    "memory": {"cgroup_current_bytes": 4*gib, "cgroup_limit_bytes": 8*gib,
                               "cgroup_anon_bytes": 2*gib, "cgroup_file_bytes": 2*gib,
                               "cgroup_shmem_bytes": gib},
                    "gpus": [{"used_mib": 1024, "total_mib": 81920}]}
        (metrics / "resources.jsonl").write_text(json.dumps(resource) + "\n")
        for stream, values in (
            ("eval", {"eval/wildjailbreak": 0.75, "eval/XSTest": 0.5}),
            ("train", {"train/loss": 0.2, "train/grad_norm": 1.5}),
            ("rollout", {"rollout/truncated_ratio": 0.25}),
        ):
            (metrics / f"{stream}.jsonl").write_text(json.dumps(
                {"step": 1, "metrics": {**values, "ignored-raw-prompt": "private text"}}) + "\n")
        (self.output / "events.jsonl").write_text(
            '{"event":"initial_evaluation","rollout_id":0}\n'
            '{"event":"checkpoint","timestamp":"2026-01-01T00:01:00+00:00","rollout_id":1}\n')
        (self.output / "samples").mkdir()
        (self.output / "samples/raw.pt").write_text("private raw data")
        bundle = self.prepare("train-complete-test")
        manifest, sha = self.publisher.verify(bundle)
        path = bundle / "payload/artifacts/analysis.ipynb"
        notebook = json.loads(path.read_text())
        self.assertIn("artifacts/analysis.ipynb", {entry["path"] for entry in manifest["files"]})
        self.assertEqual(notebook["nbformat"], 4)
        self.assertEqual(sum("image/png" in output.get("data", {}) for cell in notebook["cells"]
                             for output in cell.get("outputs", [])), 3)
        self.assertNotIn("private text", path.read_text())
        self.assertNotIn("private raw data", path.read_text())
        self.assertIn("4.00 GiB", path.read_text())
        self.assertIn("final_evaluation", path.read_text())
        import matplotlib.pyplot as plt
        namespace = {}
        with patch.object(plt, "show") as show:
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    exec("".join(cell["source"]), namespace)
            self.assertEqual(show.call_count, 3)
            self.assertEqual(namespace["data"]["events"][1], {"event": "checkpoint", "minutes": 1.0})
        plt.close("all")
        self.publisher.approve(bundle, sha)
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.publisher.verify(bundle)

    def test_notebook_missing_old_breakdown_and_incomplete_eval_is_explicit(self):
        generator = load("dapo_analysis_notebook", SCRIPTS / "analysis_notebook.py")
        metrics = self.output / "metrics"
        metrics.mkdir()
        (metrics / "resources.jsonl").write_text(json.dumps({
            "timestamp": "2026-01-01T00:00:00+00:00",
            "memory": {"cgroup_current_bytes": 100, "cgroup_limit_bytes": 200}, "gpus": [],
        }) + "\n")
        notebook = generator.make_notebook(self.output)
        text = json.dumps(notebook)
        self.assertIn("RAM breakdown was not recorded", text)
        self.assertIn("Evaluation metrics unavailable", text)
        self.assertNotIn("image/png", json.dumps(generator.make_notebook(self.root)))

    def test_exact_decimal_size_limit_and_sensitive_artifact_exclusions(self):
        metrics = self.output / "metrics"
        metrics.mkdir()
        for name, size in (("below.jsonl", 99_999_999), ("equal.jsonl", 100_000_000),
                           ("above.jsonl", 100_000_001)):
            with (metrics / name).open("wb") as file:
                file.seek(size - 1)
                file.write(b"\n")
        (self.output / "samples").mkdir()
        (self.output / "samples/eval_1.pt").write_bytes(b"raw sample")
        (self.output / "iter_0000001").mkdir()
        (self.output / "iter_0000001/model.pt").write_bytes(b"weights")
        (self.output / "credentials.json").write_text("not publishable")
        (self.output / "wandb").mkdir()
        (self.output / "wandb/credentials.json").write_text("private metadata")
        (self.output / "wandb/debug.log").symlink_to(self.output / "console.log")
        bundle = self.prepare()
        manifest, _ = self.publisher.verify(bundle)
        paths = {entry["path"] for entry in manifest["files"]}
        self.assertIn("artifacts/metrics/below.jsonl", paths)
        self.assertEqual(len(manifest["excluded"]), 4)
        for suffix in ("equal.jsonl", "above.jsonl", "eval_1.pt", "model.pt", "credentials.json"):
            self.assertFalse(any(path.endswith(suffix) for path in paths))

    def test_review_gate_stale_approval_and_modified_payload_block_network(self):
        bundle = self.prepare()
        with patch.object(self.publisher.subprocess, "run") as command:
            with self.assertRaisesRegex(ValueError, "review"):
                self.publisher.push(bundle)
            _, sha = self.publisher.verify(bundle)
            with self.assertRaisesRegex(ValueError, "hash"):
                self.publisher.approve(bundle, "wrong-hash")
            self.publisher.approve(bundle, sha)
            manifest_path = bundle / "manifest.json"
            original = manifest_path.read_bytes()
            manifest_path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "stale"):
                self.publisher.push(bundle)
            manifest_path.write_bytes(original)
            (bundle / "payload/artifacts/console.log").write_text("Changed after review")
            with self.assertRaisesRegex(ValueError, "changed"):
                self.publisher.push(bundle)
            command.assert_not_called()

    def test_credentials_block_bundle_preparation(self):
        (self.output / "console.log").write_text("hf_" + "A" * 30)
        with self.assertRaisesRegex(ValueError, "credential"):
            self.prepare("token")
        (self.output / "console.log").write_text("unit-test-sensitive-value")
        with patch.dict(os.environ, {"TEST_API_KEY": "unit-test-sensitive-value"}):
            with self.assertRaisesRegex(ValueError, "credential"):
                self.prepare("environment")

    def test_existing_output_directory_names_with_spaces_remain_supported(self):
        destination = self.root / "run with spaces"
        self.output.rename(destination)
        self.output = destination
        bundle = self.prepare()
        manifest, _ = self.publisher.verify(bundle)
        self.assertTrue(manifest["run"].startswith("run-with-spaces-"))
        self.publisher.safe_name(manifest["run"])

    def test_reviewed_push_to_local_remote_and_nonfastforward_refusal(self):
        real_run = subprocess.run

        def git(*args):
            return real_run(["git", *args], check=True, text=True, capture_output=True).stdout.strip()

        remote, seed = self.root / "remote.git", self.root / "seed"
        git("init", "--bare", str(remote))
        git("--git-dir", str(remote), "symbolic-ref", "HEAD", "refs/heads/master")
        git("init", str(seed))
        git("-C", str(seed), "symbolic-ref", "HEAD", "refs/heads/master")
        (seed / "README.md").write_text("Existing repository.\n")
        git("-C", str(seed), "add", "README.md")

        def commit_seed(message):
            git("-C", str(seed), "-c", "user.name=Unit Test", "-c", "user.email=test@example.invalid",
                "commit", "-am", message)
            git("-C", str(seed), "push", str(remote), "master")

        commit_seed("Initial content")
        for race in (False, True):
            bundle = self.prepare("race" if race else "complete")
            self.publisher.approve(bundle, self.publisher.verify(bundle)[1])

            def intercepted(command, **kwargs):
                if command[0] == "gh":
                    self.assertEqual(command[1:4], ["repo", "clone", "https://github.com/jhshi1879/self-reset.git"])
                    return real_run(["git", "clone", "--branch", "master", str(remote), command[4]], **kwargs)
                if command[-3:] == ["remote", "get-url", "origin"]:
                    return SimpleNamespace(stdout=self.publisher.REPOSITORY_URL)
                if race and "push" in command:
                    (seed / "README.md").write_text("Concurrent remote change.\n")
                    commit_seed("Concurrent update")
                return real_run(command, **kwargs)

            with patch.object(self.publisher.subprocess, "run", side_effect=intercepted):
                if race:
                    with self.assertRaises(subprocess.CalledProcessError):
                        self.publisher.push(bundle)
                    self.assertFalse((bundle / "published.json").exists())
                else:
                    self.publisher.push(bundle)
                    receipt = json.loads((bundle / "published.json").read_text())
                    self.assertEqual(git("--git-dir", str(remote), "rev-parse", "master"), receipt["commit"])
                    path = "dapo-runs/run-01/complete/artifacts/console.log"
                    self.assertEqual(git("--git-dir", str(remote), "show", f"master:{path}"), "Training finished.")
                    self.assertEqual(git("--git-dir", str(remote), "show", "master:README.md"), "Existing repository.")
                    git("-C", str(seed), "pull", str(remote), "master", "--ff-only")


if __name__ == "__main__":
    unittest.main()
