# DAPO vs GFlowNet (Sub-TB): post-training analysis

This folder compares two completed three-epoch safety fine-tuning runs of **Qwen/Qwen3-8B** (BF16, full-parameter) on one NVIDIA H200.

- **`post_analysis.ipynb`** is the executed notebook. It covers:
  - Evaluation scores with confidence intervals, and a paired McNemar test on the final split.
  - Section 3.2 adds bootstrap 95% CIs for base, last-validation and final scores, paired base→trained and GFN−DAPO deltas, and a power/minimum-detectable-difference table.
  - A safety-versus-refusal breakdown, plus prompts that flipped between correct and incorrect.
  - Loss, gradient and KL curves by update and by epoch.
  - Train rollout reward, including the unbiased DAPO reward reconstructed from dynamic-sampling drop counts.
  - Diversity proxies and overfitting checks.
  - Wall-clock, phase latency, throughput and cost.
  - Judge latency, host RAM, VRAM and GPU utilization.
  - A findings section.
- **`data/`** holds the compact numeric tables the notebook reloads. They contain prompt *indices* only: no prompt text and no generated text.
- **`code/post_analysis.py`** regenerates the analysis:
  - `extract --run DAPO=<dir> --run GFN=<dir> --pilot <pilot-data> --out data --hourly-usd 5.29`
  - `render --data data --out post_analysis.ipynb --findings findings.md`
- **`dapo/`** and **`gfn/`** hold each run's final `train-complete` publication payload:
  - code snapshot, metrics, events, TensorBoard, offline W&B, logs and the per-run `analysis.ipynb`
  - the original `publication-manifest.json`
  - Model checkpoints, raw sample dumps and pilot datasets are never included.

| Run | Source output | Ray job | Batch | Updates | Final checkpoint |
|---|---|---|---|---|---|
| DAPO | `DAPO-GFN-h200-full-01/dapo/full` | `dapo-20261202T120207Z-450` | 4×4 | 66 | `iter_0000065` |
| GFN | `GFN-h200-batch20-full-01` | `dapo-20261202T233505Z-426` | 20×4 | 75 | `iter_0000074` |

**Headline result:** on the held-out final split, both runs score **0.54** on WildJailbreak, and **0.965** (DAPO) versus **0.975** (GFN)
on XSTest, with n = 100 each and McNemar p = 1.0. Neither run moved validation scores beyond noise relative to the base model. About
90–99% of responses hit the 512-token cap. See the notebook's findings section for details and caveats.
This is a single-seed pilot, **not the full Self-ReSET paper experiment**.
