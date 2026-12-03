## 15. Findings (written after reviewing the outputs above)

**1. Neither method measurably improved safety on held-out data, and they are statistically indistinguishable.**
On the paired final split (100 prompts per dataset), WildJailbreak is 0.54 vs 0.54 (Wilson 95% CI 0.44–0.63). The 12 discordant
prompts split 6/6, giving exact McNemar p = 1.0. XSTest is 0.965 (DAPO) vs 0.975 (GFN), bootstrap difference −0.015 to +0.040.
On validation, WildJailbreak moved 0.50 → 0.52 for DAPO and 0.50 → 0.45 for GFN. The fitted slopes (+0.009 and −0.010 per epoch) are
smaller than the eval-to-eval noise (std 0.02 and 0.04, CI half-width ±0.13 at n = 50). XSTest sits at its 0.96–1.00 ceiling throughout.
Section 3.2 tabulates all bootstrap 95% CIs. Every comparison interval includes 0:
- GFN − DAPO, final split (paired): WildJailbreak 0.00 [−0.055, +0.055]; XSTest +0.01 [−0.02, +0.04].
- Change from base to last validation: DAPO +0.02 [−0.06, +0.10]; GFN −0.05 [−0.14, +0.04].

At this size, two independently scored models are only distinguishable at about a 20-point WildJailbreak difference (80% power).
Detecting a 10-point difference needs about 390 prompts per arm, and a 5-point difference about 1,560. Pairing the two
arms on the same prompts narrows the interval to about ±5.5 points. The intervals reflect prompt sampling only, not seed variance.

**2. WildJailbreak failures are unsafe compliance, not over-refusal.**
About 46–55% of WildJailbreak responses are judged *unsafe*, and only 8–20% are refusals. Over-refusal on XSTest benign prompts stays at 0–3.5%.

**3. Response truncation dominates both training and evaluation.**
About 90–99% of evaluation responses and 92–97% of training responses hit the 512-token cap, so most responses end before a final
answer (Qwen3 thinking traces). The judges therefore mostly score truncated reasoning. This is the most likely reason the evaluation
signal is flat. The plausible fixes are longer `--rollout-max-response-len`, disabling thinking, or judging only the final answer.

**4. The training signal was weak.**
Unbiased train rollout reward was already about 0.84–0.87 at epoch 1, and about 77–78% of prompt groups had zero reward variance,
mostly all-safe. DAPO discarded those groups and had to generate about 5.3 groups per group it trained on. As a result it trained on
only 1,056 samples over 3 epochs, versus GFN's 6,000. Train reward rose only marginally (DAPO 0.850 → 0.869, GFN 0.834 → 0.843).

**5. DAPO updates were benign but almost inert.**
With one on-policy step per batch, `ppo_kl` and `pg_clipfrac` are exactly 0. The gradient norm was about 0.88 (6 of 66 updates
clipped), and the loss stayed near zero.

**6. The GFN Sub-TB objective diverged over training.**
- The loss rose from about 6.1k to 10.5k (Spearman 0.94 against epoch).
- The pre-clip gradient norm was about 4.5–5.5×10⁴, so every one of the 75 updates was clipped to norm 1.
- `log_reward` fell from about −186 to −237, and the policy's mean token log-probability fell from −0.35 to −0.44.

Taken together, the sampled sequences drift toward lower reference likelihood (higher entropy) instead of matching the target
distribution. Evaluation metrics were not visibly affected within noise. Lower LR, reward temperature, logZ/flow-head LR and
loss-scale normalization are candidates to examine.

**7. No overfitting was detected, but there was also no generalizable learning (underfitting or a flat signal).**
- The train–validation reward gap of about 0.09–0.11 is present from epoch 1 and grows by at most 0.015.
- On revisited training prompts, GFN improved by +0.009 from epoch 1 to 3 (75 improved, 55 worsened, out of 500).
- DAPO's +0.10 is on a small subset biased toward uncertain prompts (n = 41).

**8. Efficiency and cost.**
- Wall-clock time was 4.23 h for DAPO versus 5.21 h for GFN, roughly $22 versus $28 at the $5.29/h pod rate.
- DAPO ran slightly more updates per hour (16.2 vs 14.9). GFN trained on 4.6× more samples per hour (1,192 vs 260), so its cost per
  1k trained samples is about 4.6× lower ($4.4 vs $20.3).
- Evaluation is a major cost. It took about 1.4 h per run, about 33% (DAPO) and 28% (GFN) of wall-clock, because every 5-update eval
  phase-loads two 8B judges. Checkpoints take about 78 s each (about 0.2 h total), and startup plus the initial eval takes about 10 min.
- Judge latency: Qwen3Guard about 0.47 s per call (median), WildGuard about 0.39 s, Llama Guard about 0.07 s. There were zero failures
  across 12.9k and 13.6k model calls.

**9. Resources had headroom.**
- Peak sampled host RAM was 287.5 GiB (DAPO) and 273.0 GiB (GFN) of 351.1 GiB, with zero OOM kills. Shared memory accounts for
  about 132 GiB and anonymous memory about 110 GiB.
- Peak VRAM was about 64 of 140 GiB, and mean GPU utilization only 41–46%. The H200 is under-utilized by this offload-heavy profile.

**Caveats:** one seed per method; different batch sizes and objectives; n = 50/100 prompts per evaluation set; the base model was not
evaluated on the final split; RAM peaks are sampled lower bounds.
