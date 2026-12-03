# DAPO Qwen3-8B pilot on one A100

Self-contained DAPO safety fine-tuning, migrated from the adjacent Self-ReSET
runtime. Upload **only this directory**; it has its own Slime runtime, conversion
tool, Qwen3-8B config, guard service, data, launchers and Apache-2.0
[runtime license](slime/LICENSE). Existing Self-ReSET files are unchanged.

This is the requested **500-prompt pilot**, not a reproduction of the table's
full 3,000-prompt experiment. The base is `Qwen/Qwen3-8B` (not a distilled
DeepSeek checkpoint), trained with full-parameter BF16 RL, not LoRA or SFT.
Qwen3Guard-Gen-8B supplies outcome safety/refusal labels. Harmful prompts earn
1 for a safe answer; benign prompts earn 1 only for a safe non-refusal.
Evaluation uses Llama-Guard-3-8B for safety and WildGuard for refusal. Malformed
judge output or HTTP failures fail the run rather than becoming zero rewards.
The guard sees the original user prompt and final answer, not the policy's chat
template or reasoning. No Qwen3Guard-Stream model is downloaded or used.

DAPO uses group-relative advantages, nonzero-reward-variance dynamic sampling,
token-level policy loss, asymmetric clipping (0.20/0.28), and no KL/entropy
penalty. Unlike Self-ReSET, it never truncates reasoning at unsafe tokens,
stores unsafe prefixes, or replays partial responses. The migrated framework
retains inactive upstream plugins for compatibility; the launcher selects only
the standard SGLang rollout and DAPO outcome reward.

The experimental GFlowNet profile uses the same model, judges, prompts and
capacity settings. Select it with `-post_train_model=gfn`; `dapo` is the
default. It has not yet passed an A100 smoke test.

For two **fresh full runs**, `-post_train_model=None` runs DAPO first and GFN
second, each for three source-data epochs, in separate `dapo/full` and
`gfn/full` directories under a fresh workflow directory. It stops before GFN
if DAPO fails; it cannot be combined with `RESUME_FROM` or a smoke stage.
The default without a selector remains DAPO. Both runs require independently
verified smoke, resume, memory and evaluation checks, and enough persistent
storage for both results plus checkpoint replacement. Automatic pod shutdown
is mandatory for the combined run: an exit trap and a separate watcher request
shutdown on completion or process failure. The pod needs working Runpod API
credentials. Neither mechanism survives host loss or guarantees an API request
succeeds; independently confirm the pod stopped.

```bash
CONFIRM_RUN=YES full_training_verified=true run_full_training=true \
  full_training_auto_stop=true WORKFLOW_DIR=/workspace/checkpoints/both-full \
  bash slime/scripts/runpod_tmux.sh both-full workflow -post_train_model=None
```

## GFlowNet Sub-TB profile

The target terminal log reward is `(sum(log P_ref(token | prefix)) +
beta * safety_score) / reward_temperature`, where the frozen reference is
the initial Qwen3-8B with temperature 1 and the score is the same binary
outcome reward as DAPO. The policy samples from its logits at temperature 0.7;
that sampling temperature is not the reward temperature. The single-GPU
trainer learns an FP32 linear prefix-flow head using weighted squared
Subtrajectory Balance residuals, with terminal flows fixed to the log reward.
EOS must be present in completed trajectories; at the 512-token horizon the
last action is treated as forced termination. Partially masked responses and
other stop conditions are rejected. This is standard terminal-reward Sub-TB,
not the cited paper's modified prefix-reward formulation.

Defaults are `GFN_BETA=1`, `GFN_REWARD_TEMPERATURE=1`, and
`GFN_SUBTRAJECTORY_LAMBDA=1`; lambda weights a subtrajectory of length `k`
proportionally to `lambda ** (k - 1)`. The flow head has a separate AdamW
optimizer with the same learning rate, betas and weight decay as the policy,
and is clipped separately. Its weights and optimizer are saved in
`gfn_flow.pt` inside each checkpoint and are not sent to SGLang. Resume checks
the algorithm, these hyperparameters, data and flow checkpoint. GFN does not
apply DAPO's group-variance filter or reward normalization.

```bash
bash slime/scripts/runpod.sh plan -post_train_model=gfn
DAPO_GPU_JUDGE=YES CONFIRM_RUN=YES OUTPUT_DIR=/workspace/checkpoints/GFN-smoke-01 \
  bash slime/scripts/runpod_tmux.sh gfn-smoke smoke -post_train_model=gfn
```

GFN streams a temporary, lossless frozen-reference snapshot from the output
filesystem instead of retaining a pinned CPU copy. Budget roughly 15-16 GiB of
additional temporary disk space and I/O; filesystem caching and other offloaded
training state still consume host RAM.

The default hardware check requires an A100. For an explicitly selected H200
capacity trial, set `RUNPOD_GPU_CLASS=H200`; the same workload and RAM guardrail
apply. A two-update H200 smoke passed on a 351.1 GiB host limit, but sampled
RAM reached that limit during checkpointing; full training and resume remain
unverified.

Checkpoint telemetry records `checkpoint_start` and completion events, shard
sizes during the save, and available cgroup dirty/writeback, reclaim, OOM and
pressure counters in `metrics/resources.jsonl`. For a controlled experiment set
`CHECKPOINT_CACHE_ADVICE=YES` and `RESOURCE_SAMPLE_INTERVAL=1`: the monitor
repeatedly advises the kernel to discard clean cache for the active checkpoint's
`.distcp` shards only. This does not force writeback or change checkpoint data;
the kernel or filesystem may ignore the advice, and dirty pages cannot be
assumed reclaimed. Advice failures stop the monitor and therefore the job.
Advice duration and bytes requested are logged, not bytes actually reclaimed.
Sampling can miss peaks, and monitoring/advice may affect save performance.
This option is off by default and has not established training headroom. In a
two-update H200 smoke, the first checkpoint's sampled RAM peak fell from
351.1 GiB without advice to 271.3 GiB with advice; both started near 245 GiB.
This is one comparison, not a controlled benchmark or a guarantee. The advised
run completed its artifact check, but W&B emitted broken-pipe errors at exit;
tracking health and resume remain unverified.
The existing evaluation is deterministic (temperature 0); it does not measure
the stochastic diversity needed for a distribution-matching comparison.

## Hardware and software

- Start with **one A100 80 GB**, Linux x86-64, using
  `slimerl/slime:nightly-dev-20260430b`. Check the image/host CUDA compatibility
  before provisioning (the previously observed image used CUDA 12.9).
- Request a **high-RAM host**: preflight requires at least 224 GiB of effective
  host/cgroup RAM. This is a conservative guardrail, **not a verified minimum**.
  A one-A100 pod limited to 116 GiB is not suitable for this default CPU-offloaded
  configuration. Provisioning one GPU does not guarantee enough host RAM.
- Budget **512 GB of allocated persistent storage** (about 477 GiB) for
  `/workspace`, including checkpoint replacement headroom. This is a planning
  estimate, not a verified requirement; see the resource breakdown below.
- CPU judges, CPU optimizer offload, activation recomputation, tensor parallelism
  1, and colocated rollout/training. Trainer weights remain on GPU; SGLang is
  offloaded during updates. Defaults: 4 prompts x 4 responses/update, 512 response
  tokens, 1,536 prompt tokens, 2,048 training tokens/GPU, SGLang fraction 0.35,
  4,096 KV tokens, CUDA graphs disabled. LR 1e-6; Adam betas 0.9/0.98;
  weight decay 0.1; gradient clipping 1.0.
- **This exact A100 profile has not been GPU-validated.** A previous Self-ReSET
  full-settings one-A100 attempt OOMed at optimizer initialization. Offloading
  and reduced limits here are an explicit capacity experiment, not a guarantee.
  CPU judging will be slow. An opt-in [BF16 GPU-judge trial](#optional-bf16-gpu-judge-trial)
  keeps only Qwen3Guard on GPU during rollout, with trainer offload.
  Do not silently switch to LoRA, quantization or
  smaller data and call it the same experiment.

The setup verifies the prebuilt GPU stack without reinstalling it. Only the
isolated guard venv installs its declared Transformers 4.55.0 dependency after
checking compatibility. No process-name kills or automatic resource creation.

## Space and resource requirements

**Planning targets:** one A100 80 GB, at least **224 GiB effective host RAM**
and approximately **512 GB persistent volume quota**. Only the RAM threshold
is a launcher guardrail; none of these figures proves the workload fits.
GB means decimal gigabytes; GiB means binary gibibytes.

### GPU memory (VRAM)

- **Trainable Qwen3-8B weights:** approximately 15-16 GiB in BF16.
- **Training gradients:** approximately 30-32 GiB with FP32 gradient buffers,
  plus implementation-specific temporary buffers. CPU optimizer offload does
  not remove these GPU weights and gradients.
- **Activations and training workspace:** attention, logits, backward-pass
  intermediates and CUDA/library workspaces. These vary with sequence length,
  microbatching and recomputation; they are additional to weights/gradients.
- **SGLang inference:** another policy-weight representation and its KV cache,
  inference workspace and communication buffers. It shares the GPU with the
  resident trainer and releases managed memory during training updates.
  The configured `0.35` memory fraction is an engine setting, not 35% of VRAM
  available exclusively for KV cache or a guarantee of total-process usage.
- **Safety judges:** no intended GPU allocation in this profile; all three
  judges run on CPU by default. The opt-in GPU-judge profile below needs a
  different phase/offload budget and a new capacity smoke test.
- **Allocator headroom:** reserved/fragmented memory and transient copies during
  initialization and weight synchronization. Do not size the run by adding
  model weights alone or assume all allocations occur in separate phases.

### Host memory (RAM)

- **CPU safety judges:** Qwen3Guard-Gen-8B, Llama-Guard-3-8B and WildGuard require
  roughly 45-48 GiB for BF16 weights alone, plus inference activations and
  tokenization buffers. No streaming guard is loaded.
- **Offloaded Adam optimizer:** FP32 master parameters and two FP32 moment
  arrays are roughly 90-100 GiB for an 8B-class model, if all three are retained.
  Actual allocation depends on the image's optimizer implementation.
- **Policy copies and transfers:** CPU parameter snapshots, pinned transfer
  buffers, model loading/conversion and checkpoint serialization can coexist
  with optimizer/judge memory.
- **Framework overhead:** Ray workers/object store, Python processes, rollout
  results, tokenizers and filesystem cache also consume the pod's RAM limit.
  The 224 GiB guardrail is not a measured peak; monitor cgroup usage, not just
  host-wide `free`.

### Persistent storage (`/workspace`)

- **Downloaded model snapshots:** four models (Qwen3-8B and three judges),
  approximately 60 GiB combined. Existing verified snapshots can be reused.
- **Converted Megatron base/reference:** approximately 15-16 GiB, retained
  separately from training outputs even though the KL coefficient is zero.
- **GFN temporary reference snapshot:** approximately 15-16 GiB per active run,
  in addition to the converted reference; automatically removed when its actor exits.
- **Resumable training checkpoint:** policy weights, optimizer state and
  training/RNG metadata. Allow roughly **100-130 GiB per full checkpoint** as a
  conservative estimate, not a measured file size for this configuration.
- **Checkpoint replacement:** the previous checkpoint remains until the new
  save succeeds. Allow space for **two checkpoints at once**; keeping only the
  latest does not eliminate this transient peak. Smoke, resume and full runs
  use different directories, whose retained checkpoints accumulate separately.
- **Run artifacts:** training/evaluation sample dumps, dataset-state files,
  console/guard/Ray logs, JSONL metrics, offline W&B runs, TensorBoard event files
  and manifests accumulate during a run. Their size
  depends on update count and response lengths, not merely the 500 input prompts.
- **Publication snapshots:** every completed evaluation and verified training
  stage copies eligible code/logs/tracking files into a separate review bundle.
  Cumulative snapshots duplicate earlier metrics and consume additional quota;
  the 100 MB limit is per file, not per bundle or run. Budget this growth and
  Git's temporary checkout/pack storage too. Disable preparation explicitly with
  `DAPO_AUTO_PUBLISH=NO` when it is not wanted; nothing is pushed without review.
- **Caches and environments:** Hugging Face download metadata/partial files,
  the isolated guard environment and any additional model revisions or manual
  copies require more space. The JSONL datasets and source code are comparatively
  small.

For **one active run**, about 75 GiB of staged models/reference plus two
100-130 GiB checkpoints already totals **275-335 GiB**, before the GFN temporary
snapshot, logs, caches and
other outputs. This is why a 320 GB quota (about 298 GiB) can be too tight.
The 512 GB recommendation provides headroom for that estimate, but does **not**
cover arbitrarily many retained runs. Recalculate using measured checkpoint
sizes before keeping smoke, resume and full-run checkpoints together. Never
delete old runs without authorization. Check allocated volume quota as well as
`df`/`du`; a shared filesystem's reported free space can exceed your quota.

### Container disk, CPU, network and time

- **Container/root disk:** the prebuilt GPU image and writable layer, package
  caches and temporary files need space separate from the persistent volume.
  The image was previously observed at about 25 GB compressed; unpacked size
  and platform image accounting vary. Do not size root disk from compressed
  size alone, or treat root disk as durable checkpoint storage.
- **Temporary disk and shared memory:** Ray uses a temporary directory under
  `/tmp` and its object store may use `/dev/shm` or spill to disk. Ray logs are
  copied to the run directory on exit for a launcher-owned head, temporarily
  consuming both locations. Check their capacities independently.
- **CPU capacity:** three CPU judges, tokenization, CPU Adam and serialization
  compete for cores and memory bandwidth. Judge threads default to eight per
  process setting; this is not a reservation of dedicated cores or a bound on
  all framework threads. More host RAM does not imply fast CPU judging.
- **Network:** initial image/model downloads and network-volume checkpoint
  writes need bandwidth. Reusing verified cached files reduces downloads;
  persistent-volume throughput can dominate checkpoint time.
- **Wall time and billing:** two smoke rollouts are not a short wall-clock
  guarantee. Dynamic sampling generates extra candidates, CPU judging is slow,
  and evaluations/checkpoints add work. GPU billing continues while waiting on
  CPU or storage; persistent storage continues billing after the pod stops.

## Runpod agent setup (official guide)

Start with the live [Runpod agent setup guide](https://agents.runpod.io/).
For **GitHub Copilot in VS Code**, its current onboarding commands are:

```bash
# Requires a working Node.js >=22.20 for the skills installer.
node --version
npx -y skills add runpod/runpod-plugins-official --skill '*' \
  --agent github-copilot --yes --global
npx -y skills list --global

# Registers the hosted MCP server for VS Code, not other clients.
npx -y @runpod/mcp-server@latest add --client vscode
```

Follow the installer's VS Code reload/reconnect instructions, then approve
**Sign in with Runpod** through the MCP server's OAuth UI. Do not open the MCP
URL directly as a sign-in page. Register only one Runpod server; if the skills
and authenticated MCP already work, reuse them rather than creating duplicate
entries or reinstalling them. Verify with a real MCP **list pods** call; an empty
list also proves authentication. Never infer authentication from tool visibility.

Do not install `runpodctl`, Flash or create an API key merely for onboarding:
the official guide defers them until a task needs them. Pod auto-stop is one
such later task and needs its own pod-injected key; MCP OAuth does not supply it.
If Node is unavailable or too old, the existing MCP tools and served guides can
still be used; report the missing skills-install prerequisite instead of silently
replacing a system Node installation.

Onboarding only connects the agent. It does **not** create a GPU, start a stopped
pod, or authorize DAPO training.

## Prepare and upload

An explicit smoke-launch request covers provisioning, setup, smoke/debug/retry
and stopping its pod; provisioning alone does not authorize training, and full
training always needs separate approval. For Runpod, read current A100
stock/prices, choose Secure Cloud and a co-located persistent volume, verify the
host CUDA floor, GPU VRAM, host RAM and quota, and quote ongoing compute/storage
charges before creating anything. Expose only SSH (TCP 22). The prebuilt image
does not start SSH automatically: inject your **public** key as `PUBLIC_KEY` in
the pod environment and use this container start command:

```bash
bash -c 'set -e; if [ -z "$PUBLIC_KEY" ]; then echo "PUBLIC_KEY is missing" >&2; exit 1; fi; install -d -m 700 /root/.ssh /run/sshd; printf "%s\n" "$PUBLIC_KEY" >> /root/.ssh/authorized_keys; chmod 600 /root/.ssh/authorized_keys; if [ ! -f /run/sshd/dapo_host_ed25519_key ]; then ssh-keygen -q -t ed25519 -N "" -f /run/sshd/dapo_host_ed25519_key; fi; exec /usr/sbin/sshd -h /run/sshd/dapo_host_ed25519_key -D -e'
```

Never upload your private SSH key or trust a host key baked into the image.
Read this dedicated key's public half through authenticated pod exec and pin it
locally before connecting with strict host-key checking. A new container needs
fresh verification.

Copy this folder, without caches or credentials, to your existing pod:

```bash
# HOST must already have a verified entry in known_hosts; configure SSH port/key
# through ~/.ssh/config, or add -p PORT to ssh and to rsync's -e command.
ssh -o StrictHostKeyChecking=yes HOST 'mkdir -p /workspace/Self-ReSET/dapo'
rsync -rlt --exclude='__pycache__' --exclude='*.pyc' --exclude='.git' \
  -e 'ssh -o StrictHostKeyChecking=yes' \
  dapo/ HOST:/workspace/Self-ReSET/dapo/
```

On the pod, authenticate securely using `hf auth login` or pod-injected
`HF_TOKEN`. Accept the gated terms for `meta-llama/Llama-Guard-3-8B` and
`allenai/wildguard` first. Do not put credentials in scripts, command arguments,
logs or source control. Cached snapshots in `/workspace/models` and the existing
`/workspace/checkpoints/Qwen3-8B_torch_dist` can be reused. Model revisions default
to `main`; pin the `HF_BASE_MODEL_REVISION`, `QWEN3GUARD_GEN_MODEL_REVISION`,
`WILDGUARD_MODEL_REVISION` and `LLAMA_GUARD_MODEL_REVISION` environment variables
to commit SHAs for reproducible fresh downloads. Existing snapshots are reused,
not forcibly replaced; verify their provenance before comparison.

## Setup -> smoke -> three epochs

```bash
cd /workspace/Self-ReSET/dapo

# Local/config-only command: prints argv, no GPU access, downloads or training.
bash slime/scripts/runpod.sh plan

# Verify image, hardware, stage models/data, convert base, probe CPU judges.
bash slime/scripts/runpod.sh setup

# Bounded two-rollout smoke with the SAME training/evaluation capacity settings.
CONFIRM_RUN=YES OUTPUT_DIR=/workspace/checkpoints/DAPO-smoke-01 \
  bash slime/scripts/runpod_tmux.sh dapo-smoke smoke
```

Preparation produces the same deterministic seed-42 split as Self-ReSET:
250 benign + 250 harmful training prompts; per dataset, 50 validation and
100 separate final-evaluation prompts. Normalized exact prompt duplicates are
excluded across the splits (not paraphrases). Training shuffle seed is 1234.
Validation runs before training, every five rollouts and at epoch boundaries;
the last evaluation uses the final splits. Both generate two samples per prompt
at temperature 0. This differs from the paper's safety `avg@4`.

Inspect the printed output directory's console, guard and Ray logs. Verify two
actual optimizer steps, post-update weight sync, checkpoint shards, matching
dataset state, initial and final evaluation, and peak memory during **all**
phases. The artifact checker verifies completion events and saved files; it
does not prove learning quality or memory headroom. Dynamic sampling fails after
128 submitted prompt batches per rollout if it cannot fill the nonzero-variance
groups, rather than hanging forever. This bounds attempts, not wall-clock time.
The concurrency limit covers generation plus reward judging, preventing slow
CPU judges from accumulating an unbounded queue of timed HTTP requests.

The agent smoke protocol is **create pod -> setup -> smoke -> debug/fix/retry
until verified pass -> stop pod and confirm stopped**. Preserve failed-attempt
logs and use fresh output directories for retries; never silently shrink the
workload or switch the judge back to CPU. Do not launch full training after
smoke automatically. Keep the pod running across failures only while actively
debugging; if blocked on credentials, capacity or a user decision, stop it
instead of billing idle. After success, preserve artifacts and stop immediately;
review-gated publishing can happen after shutdown. See the
[DAPO skill](../.github/skills/dapo-runpod/SKILL.md#required-smoke-run-protocol).

Resume the smoke checkpoint into a new output directory to test checkpoint and
dataset-state restoration before approving a fresh training run:

```bash
CONFIRM_RUN=YES \
  RESUME_FROM=/workspace/checkpoints/DAPO-smoke-01 \
  OUTPUT_DIR=/workspace/checkpoints/DAPO-resume-01 RUNPOD_REUSE_RAY=YES \
  bash slime/scripts/runpod_tmux.sh dapo-resume resume-smoke
```

This bounded check performs two further updates and final evaluation; it does
not complete three epochs. Afterwards,
launch the real three-epoch pilot **fresh**, with no `RESUME_FROM`:

```bash
CONFIRM_RUN=YES full_training_verified=true \
  OUTPUT_DIR=/workspace/checkpoints/DAPO-full-01 RUNPOD_REUSE_RAY=YES \
  bash slime/scripts/runpod_tmux.sh dapo-full train
```

Three epochs means three traversals of source prompts, including filtered and
oversampled groups, not three optimizer updates or three passes over accepted
groups. A rollout may cross the epoch boundary. Dynamic sampling determines the
number of updates. A fresh run does not inherit the smoke model's weights.
Resume validates pilot hashes and profile settings, including CPU versus GPU
judge placement, and requires a matching
dataset-state file; it restores epoch progress and optimizer state.

## Optional BF16 GPU-judge trial

Set **`DAPO_GPU_JUDGE=YES`** to run all three judges, one at a time, on the same
A100 as the policy. This is opt-in: the default remains all-CPU judges.
No fourth/streaming judge is loaded and no quantization is introduced.
One judge's BF16 weights alone are approximately
15-16 GiB; KV cache, activations, CUDA context and workspace are additional.

The mode enables trainer TMS offload instead of the default GPU-resident
trainer. It coordinates these phases:

| Phase | GPU-resident workload |
| --- | --- |
| Setup probes | Each judge in its own GPU pass; all unloaded before returning |
| SGLang/trainer initialization | No judges; SGLang releases managed memory before trainer initialization |
| Rollout and training rewards | SGLang + BF16 Qwen3Guard; trainer offloaded |
| Optimizer update/checkpoint | Trainer; all judges unloaded and SGLang managed memory released |
| Weight synchronization | All judges unloaded; existing trainer-to-SGLang synchronization |
| Evaluation response generation | SGLang only; trainer offloaded and all judges unloaded |
| Evaluation safety pass | Llama Guard 3 8B only; trainer and SGLang offloaded |
| Evaluation refusal pass | WildGuard only; trainer and SGLang offloaded |

Evaluation first retains all responses and saves an unjudged sample snapshot.
It then offloads inference, judges every response with Llama Guard for safety,
unloads it, and judges the same responses with WildGuard for refusal. The existing
binary rewards and metrics combine those two labels without regenerating responses.
Only after all judges have unloaded successfully does inference resume: allocate
SGLang's weight storage, repopulate it from the trainer, then resume graph/KV
storage. Resuming allocations alone does not restore released weights.
Final/eval-only runs leave inference offloaded when no generation remains. A failed
judge pass raises, leaves inference offloaded and does not publish evaluation
metrics or a completion bundle.

Memory controls:

- Require **24 GiB free before loading** any judge and **8 GiB free after
  loading and before each judge inference**. Insufficient headroom fails
  explicitly, rather than silently moving weights to CPU.
- Pin the complete judge to `cuda:0`, the one launcher-visible GPU. Only one
  GPU judge request runs at a time; each request judges one response.
- Reject judge inputs longer than **4,096 tokenized tokens**, without
  truncation. Existing generated-token limits are unchanged: Qwen3Guard 128,
  Llama Guard 100, WildGuard 32.
- Drop the judge model, collect references, synchronize and release cuBLAS
  workspaces and allocator cache between judge passes and before trainer/inference
  residency resumes. Fail if live model
  references or guard-process GPU tensors remain. `empty_cache()` alone cannot
  free live weights.
- Use the CUDA async allocator in the **guard process only**. The trainer keeps
  the existing TMS offload implementation, not an unverified global allocator change.
- Continue logging whole-device usage and phase transitions. The free-memory
  checks are conservative preflights, **not a hard VRAM reservation or OOM
  guarantee**; concurrent SGLang allocations and trainer initialization can
  still exceed capacity.

The policy model, BF16 judge precision, reward definition, prompt/response
limits, rollout batch and SGLang memory fraction remain unchanged. CPU RAM
pressure increases when trainer state is offloaded; the 224 GiB preflight is
still a guardrail, not a proven sufficient limit. Model reloads/transfers add
latency. Do not lower headroom thresholds or shrink the workload silently.

After uploading the updated code and obtaining approval for a capacity run:

```bash
# Configuration only: safe locally, no GPU access.
DAPO_GPU_JUDGE=YES bash slime/scripts/runpod.sh plan

# On the approved A100 pod; fresh output, no full-training attestation needed.
DAPO_GPU_JUDGE=YES CONFIRM_RUN=YES \
  OUTPUT_DIR=/workspace/checkpoints/DAPO-gpu-judge-smoke-01 \
  bash slime/scripts/runpod_tmux.sh dapo-gpu-judge-smoke smoke
```

Inspect guard phase/device logs, all optimizer/evaluation/checkpoint events,
VRAM peaks during transitions, and cgroup RAM. A greeting probe or local mocked
GPU test does not establish A100 fit. This mode is **not end-to-end validated**.
Keep the flag consistent for setup/smoke/resume/full stages; manifests reject
resuming a CPU-judge checkpoint into the GPU-judge capacity profile or vice versa.
Existing CPU manifests without a placement field are treated as the CPU profile.
The staged profile also rejects resumes from the earlier GPU-Qwen/CPU-evaluation
profile; its residency contract is different.
Full training still requires its separate smoke/resume verification and approval.

### Observed A100 smoke, 2026-12-02

On one A100-SXM4-80GB with 79.3 GiB usable Torch VRAM and a 310.1 GiB cgroup
RAM limit, real GPU-Qwen/CPU-evaluation probes, SGLang initialization and trainer
initialization passed after fixing an 8,519,680-byte cached cuBLAS workspace
that survived model unloading. Sampled peaks through initial evaluation were
65,296 MiB VRAM and 186.33 GiB cgroup RAM, not full-training peaks.

CPU Llama Guard calls then took about 140 seconds each with two judge workers;
the initial-evaluation queue reached 98 waiting requests. The run was interrupted
and its pod stopped before committing to many hours of CPU judging. Generation
and reward judging now share backpressure. These observations describe the
earlier CPU-evaluation profile.

A subsequent staged-GPU attempt completed the 200-response initial evaluation,
two optimizer steps and a checkpoint with matching dataset state. It was stopped
before final evaluation at the user's request, so it is **not a passing smoke**.
Its sampled cgroup usage approached the 310.13 GiB limit during checkpoint
writes. Those older samples did not record the RAM breakdown; they cannot show
how much of the peak was cache versus anonymous memory.

## Outputs and service lifecycle

The launcher refuses existing output directories. It retains only the latest
model iteration **inside the current output**, leaving the reference and other
runs untouched. Outputs include `manifest.json`, `arguments.txt`, `events.jsonl`,
`console.log`, `guard.log`, `samples/*.pt`, `rollout/*.pt`, checkpoint shards and
Ray logs for a head started by the launcher. Inspect sample files with the
training environment's `torch.load(..., weights_only=False)` only for your own
trusted outputs. Metrics also have durable JSONL, offline W&B and TensorBoard
outputs described below; raw evaluation samples retain rewards and judge labels.

The owned CPU judge is stopped on exit. Ray's local head stays up for subsequent
stages; `RUNPOD_REUSE_RAY=YES` must point to this workflow's idle head, never a
shared active cluster. Default local ports: guard 8110, Ray GCS 6381, dashboard
8270. Override `GUARD_PORT`, `RAY_GCS_PORT`, `RAY_DASHBOARD_PORT` to avoid conflicts.

## Workflow and optional auto-stop

The workflow accepts Self-ReSET-style stage flags:

```bash
# Setup only (default).
bash slime/scripts/runpod_tmux.sh dapo-setup workflow

CONFIRM_RUN=YES run_smoke=true smoke_auto_stop=false \
  bash slime/scripts/runpod_tmux.sh dapo-smoke workflow

CONFIRM_RUN=YES run_full_training=true full_training_verified=true \
  full_training_auto_stop=true RUNPOD_REUSE_RAY=YES \
  bash slime/scripts/runpod_tmux.sh dapo-full workflow
```

Setup never stops the pod. Direct `runpod.sh`/`runpod_tmux.sh` stages default to
**no auto-stop**; the workflow defaults to no smoke stop and a full-training stop.
For a direct training stage, set `RUNPOD_AUTO_STOP=YES` to stop on success/failure.
Verify credentials first using `bash slime/scripts/runpod_stop.sh --check` on the
pod with a pod-injected API key and matching pod ID. MCP OAuth is not a pod key.
Stop means stop, not terminate; storage keeps billing. The trap cannot guarantee
cleanup after SIGKILL, host loss, a hung job or API failure. Independently monitor
and confirm the actual stopped state in Runpod. Review bundles are prepared
before stopping, but unapproved bundles are never pushed. Review on a downloaded
copy after shutdown, or explicitly disable auto-stop before the run if you need
interactive review on the pod. Do not silently delay an authorized stop.

Monitor each GPU with `nvidia-smi`; record cgroup `memory.current`, `memory.peak`
and `memory.max` (or v1 equivalents), and volume use/quota during initialization,
rollout, CPU offload, training, evaluation and checkpoint writing. If capacity
fails, preserve the error and report it; changing token/batch limits creates a
new capacity profile. `MIN_HOST_RAM_GIB` is overrideable only for explicit,
monitored experiments and is forwarded through the tmux wrapper.

## Training, memory and judge telemetry

The launcher enables **W&B offline** and **TensorBoard** by default. Offline
W&B does not upload to wandb.ai; do not run `wandb sync` without separate
authorization. Each Ray process has its own offline W&B run, grouped by the
output-directory name; their files live under `wandb/`. W&B code/git and console
capture are disabled. Scalar writers flush per call and trackers close on normal
completion; a hard crash can leave buffered W&B data incomplete.

| Output under the run directory | Contents |
| --- | --- |
| `metrics/train.jsonl` | Loss components, clipping/KL/entropy diagnostics, gradient norm and learning rates with training step and UTC timestamp |
| `metrics/rollout.jsonl` | Dynamic-filter counts, lengths, repetition/truncation, throughput and rollout time |
| `metrics/eval.jsonl` | Per-dataset mean reward and available sample-length/truncation/pass-rate statistics |
| `metrics/resources.jsonl` | Cgroup RAM usage/limit/kernel peak and available anonymous/RSS, file-cache, shared-memory and inactive-file counters; host memory context, selected GPU VRAM/utilization and sampled run peaks |
| `metrics/judges.jsonl`, `metrics/judge-progress.json` | Judge request queue/running/completed/failed counters, per-model calls and elapsed times; latest snapshot is also atomic JSON |
| `tensorboard/`, `wandb/` | Local scalar tracking; resource and judge-counter samples are included |

The resource sampler starts before model staging/conversion and runs through
judges, rollout, updates, evaluation and checkpoint writing. It samples every
**5 seconds** (`RESOURCE_SAMPLE_INTERVAL`), using cgroup v1/v2 and `nvidia-smi`;
it never silently substitutes zero after a sampling error. The launcher checks
its liveness while the Ray job runs and stops **only its own job** if monitoring
fails. Inspect `monitor.log` on failure.

The cgroup v1/v2 `memory.stat` breakdown is recorded where each counter is
available. Shared memory and inactive-file pages overlap file cache; these
counters must not be added together, and file cache is not necessarily all
reclaimable. Existing runs made before this instrumentation cannot be
retroactively broken down. New checkpoint-completion events have UTC timestamps
to help correlate memory plots with checkpoint writes; the event marks the end,
not the start, of a save.

GPU readings cover the selected device, not just trainer allocations. Sampling
can miss short peaks; cgroup kernel peaks may predate this run and include file
cache. Host `MemTotal`/`MemAvailable` are context, not the pod's effective limit.
Neither sampling nor the existing RAM preflight enforces persistent-volume quota.

Judge counts distinguish HTTP requests from model calls: one evaluation request
normally calls Llama Guard and WildGuard; a failed Llama generation need not call
WildGuard. Qwen3Guard-Gen is counted separately. Counters include setup probes
and all dynamic-sampling candidates, not only accepted training samples. Request
elapsed time includes queue delay; model timers cover their instrumented call
paths (Llama's generation). Counts are cumulative, with no known final total
during dynamic sampling, so do not present them as a completion percentage.
The progress records contain no prompts/responses; other logs still require
content review. During a run: `curl --fail http://127.0.0.1:8110/progress`.

View copied event files locally using `tensorboard --logdir RUN/tensorboard`.
Setup checks `wandb` and `torch.utils.tensorboard` in the selected image and fails
explicitly if missing; install only the missing declared tracking dependency,
not a replacement GPU stack.

## Reviewed automatic GitHub publishing

Destination: **[jhshi1879/self-reset](https://github.com/jhshi1879/self-reset),
branch `master`**, not this workspace's `origin`.

After every completed evaluation, and after a passing smoke/training artifact
check, the launcher automatically prepares `publish/EVENT/`. This is a local
snapshot, **not permission to upload**. The DAPO skill must inspect that run's
exact snapshot and obtain your explicit approval before invoking the push.
Final bundles include archived Ray logs for a launcher-owned Ray head and closed
tracking files; evaluation-time bundles are point-in-time snapshots of active
logs/W&B files and can be incomplete. Failed runs never produce a success bundle;
earlier completed-evaluation bundles may still exist.

Final completion bundles include `artifacts/analysis.ipynb`, a self-contained
notebook with rendered plots and rerunnable cells for evaluation rewards,
training/rollout diagnostics, and RAM/VRAM usage. It reads only selected numeric
metrics from the snapshot; unavailable data is identified, not reconstructed.
Its event counts do not certify run success. Evaluation-only interim bundles
do not include the final notebook. Preparing a final notebook requires
`matplotlib` in the publishing Python environment; setup checks it when
automatic publishing is enabled. The notebook and its rendered outputs are
subject to the same size, secret, hash and explicit review gates as every
other included artifact.

Eligible content: DAPO source/tests/docs (and the skill if present on that host),
selected console/guard/monitor/Ray logs, manifests/events, scalar metrics,
TensorBoard events and offline W&B files. Every included file must be
**strictly smaller than 100,000,000 bytes** (decimal 100 MB). Files exactly at the
limit are excluded. The manifest lists sizes, SHA-256 hashes and skipped
oversized/symlink files. Model checkpoints, raw sample dumps, pilot/source
datasets and credential files are not publication inputs, even when small.
Training logs can still contain generated text: inspect for sensitive content
and redistribution restrictions, not only token patterns.

`publish_run.py` rejects recognizable credentials/private keys and matching
secret environment values. This is not a complete secret or content audit.
Never approve unread/unreviewable artifacts; if content needs changing, redact
the source and prepare a **new** bundle rather than modifying approved bytes.
Snapshots are hash-bound, not filesystem-enforced read-only.

On the pod or a downloaded local copy, using Python >=3.10 and matplotlib:

```bash
# Usually automatic; also usable for a fresh snapshot after redaction.
python3 slime/scripts/publish_run.py prepare /workspace/checkpoints/DAPO-full-01 \
  --event train-complete-reviewed

# Inspect this bundle's manifest AND payload before asking the user to approve.
# HASH is the exact manifest SHA-256 printed at preparation, not a standing grant.
BUNDLE=/workspace/checkpoints/DAPO-full-01/publish/train-complete-reviewed
python3 slime/scripts/publish_run.py approve "$BUNDLE" \
  --reviewed-manifest-sha256 HASH --confirm-reviewed
python3 slime/scripts/publish_run.py push "$BUNDLE"
```

Only run the last two commands after explicit content-bound review. Push needs
`git`, `gh`, an existing secure GitHub login (`gh auth status`) and write access
to the target branch. Tokens must not appear in argv, logs, source or tmux
commands. Publishing uses a temporary clone, verifies origin/branch and hashes,
appends `dapo-runs/RUN/EVENT/`, never force-pushes, verifies the remote commit and
saves `published.json` with the commit URL. Concurrent branch changes are an
explicit failure, not permission to overwrite them. GitHub's additional
repository/push-size or branch-protection limits can still reject a push.

Do not treat pending review or a skipped file as a successful upload. Report
the published commit and omissions, or clearly say that the bundle remains local.
No GitHub authentication is needed merely to train or prepare bundles.

## Local checks

```bash
# From the repository root, using Python >=3.10 with aiohttp, matplotlib and wandb installed.
python3 -m unittest discover -s dapo/tests -v
bash -n dapo/slime/scripts/runpod.sh
```
