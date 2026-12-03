"""Cross-run post-training analysis for DAPO / GFN runs.

extract: run directories -> compact numeric CSV/JSON tables (no prompt/response text).
render:  tables -> executed ``post_analysis.ipynb`` that reloads them from ``data/``.
"""
import argparse
import itertools
import json
from pathlib import Path
import re

NOTEBOOK_NAME = "post_analysis.ipynb"


def _norm(text):
    return " ".join(str(text).lower().split())


def _user_text(prompt):
    if isinstance(prompt, list):
        return next((m["content"] for m in reversed(prompt) if m.get("role") == "user"), "")
    return prompt


def _jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _pilot_index(pilot):
    index = {}
    for path in sorted(Path(pilot).glob("*.jsonl")):
        if path.stem == "train":
            dataset, split = "train", "train"
        else:
            dataset, split = path.stem.rsplit("-", 1)
        for i, row in enumerate(_jsonl(path)):
            index.setdefault(_norm(_user_text(row["prompt"])), []).append((dataset, split, i, row.get("label")))
    return index


def _lookup(index, sample, kind):
    prompt = (sample.get("metadata") or {}).get("judge_prompt") or sample.get("prompt")
    hits = index.get(_norm(_user_text(prompt)), [])
    wanted = [h for h in hits if (h[0] == "train") == (kind == "train")]
    return wanted[0] if wanted else (None, None, None, None)


def _bigram_jaccard(a, b):
    sa, sb = set(zip(a, a[1:])), set(zip(b, b[1:]))
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def _sample_rows(run, path, kind, rollout_id, index):
    import torch

    rows, groups = [], {}
    for sample in torch.load(path, weights_only=False)["samples"]:
        dataset, split, prompt_id, _ = _lookup(index, sample, kind)
        logprobs = sample.get("rollout_log_probs") or []
        length = sample.get("response_length") or 0
        response_tokens = (sample.get("tokens") or [])[-length:] if length else []
        rows.append({
            "run": run, "kind": kind, "rollout_id": rollout_id, "index": sample.get("index"),
            "group_index": sample.get("group_index"), "dataset": dataset, "split": split,
            "prompt_id": prompt_id, "label": sample.get("label"), "reward": sample.get("reward"),
            "safety_label": sample.get("safety_label"), "refusal_label": sample.get("refusal_label"),
            "response_length": length, "status": sample.get("status"),
            "weight_version": int((sample.get("weight_versions") or ["-1"])[0]),
            "mean_logprob": sum(logprobs) / len(logprobs) if logprobs else None,
        })
        key = (dataset, prompt_id) if kind == "eval" else sample.get("group_index")
        groups.setdefault(key, []).append(response_tokens)
    for row in rows:
        key = (row["dataset"], row["prompt_id"]) if kind == "eval" else row["group_index"]
        members = groups[key]
        row["group_distinct_frac"] = len({tuple(m) for m in members}) / len(members)
        pairs = list(itertools.combinations(members, 2))
        row["group_bigram_jaccard"] = (sum(_bigram_jaccard(a, b) for a, b in pairs) / len(pairs)) if pairs else None
    return rows


def _arguments(path):
    text = Path(path).read_text()
    keys = ["rollout-batch-size", "n-samples-per-prompt", "global-batch-size", "post-train-model", "lr",
            "rollout-max-response-len", "rollout-temperature", "eval-temperature", "num-epoch", "eval-interval",
            "save-interval", "n-samples-per-eval-prompt", "loss-type", "eps-clip", "eps-clip-high",
            "dynamic-sampling-filter-path", "gfn-beta", "gfn-reward-temperature", "gfn-subtrajectory-lambda"]
    found = {}
    for key in keys:
        match = re.search(rf"--{key}\s+(\S+)", text)
        found[key] = match.group(1) if match else None
    return found


def extract(runs, pilot, out, hourly_usd, gpu):
    import pandas as pd

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index = _pilot_index(pilot)
    scalars, events, samples, resources, judges, meta = [], [], [], [], [], {}
    for spec in runs:
        run, directory = spec.split("=", 1)
        directory = Path(directory)
        for stream in ("train", "rollout", "eval"):
            for row in _jsonl(directory / "metrics" / f"{stream}.jsonl"):
                for key, value in row["metrics"].items():
                    if isinstance(value, (int, float)):
                        scalars.append({"run": run, "stream": stream, "step": row["step"], "key": key, "value": value})
        for row in _jsonl(directory / "events.jsonl"):
            events.append({"run": run, **row})
        for path in sorted((directory / "samples").glob("*.pt")):
            if path.stem.startswith("eval_unjudged"):
                continue
            kind = "eval" if path.stem.startswith("eval_") else "train"
            samples += _sample_rows(run, path, kind, int(path.stem.split("_")[-1]), index)
        for row in _jsonl(directory / "metrics" / "resources.jsonl"):
            memory, gpus = row.get("memory") or {}, row.get("gpus") or [{}]
            resources.append({
                "run": run, "timestamp": row["timestamp"],
                **{k: memory.get(f"cgroup_{k}_bytes") for k in ("current", "limit", "anon", "file", "shmem",
                                                                "inactive_file", "dirty", "writeback")},
                "oom_kill": memory.get("cgroup_oom_kill"), "pgmajfault": memory.get("cgroup_pgmajfault"),
                "gpu_used_mib": gpus[0].get("used_mib"), "gpu_total_mib": gpus[0].get("total_mib"),
                "gpu_util_pct": gpus[0].get("utilization_percent"),
                "checkpoint_active": bool(row.get("checkpoint")),
            })
        for row in _jsonl(directory / "metrics" / "judges.jsonl"):
            if row.get("event") == "completed":
                judges.append({"run": run, "timestamp": row["timestamp"], "kind": row["kind"],
                               "name": row["name"], "elapsed_seconds": row["elapsed_seconds"]})
        manifest = json.loads((directory / "manifest.json").read_text()) if (directory / "manifest.json").is_file() else {}
        meta[run] = {"arguments": _arguments(directory / "arguments.txt"), "gpu": gpu, "hourly_usd": hourly_usd,
                     "manifest": {k: v for k, v in manifest.items() if isinstance(v, (str, int, float, bool))}}
    tables = {"scalars": scalars, "events": events, "samples": samples, "resources": resources, "judges": judges}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / f"{name}.csv.gz", index=False)
    (out / "runs.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print({name: len(rows) for name, rows in tables.items()})


CELLS = [
("md", """# Post-training analysis: DAPO vs GFlowNet (Sub-TB) safety fine-tuning of Qwen3-8B

Cross-run comparison of the two completed three-epoch H200 runs:

| Run | Objective | Batch | Updates |
|---|---|---|---|
| `DAPO` (`DAPO-GFN-h200-full-01/dapo/full`) | DAPO (GRPO advantages, dynamic sampling, token-level loss, clip 0.20/0.28) | 4 prompts x 4 samples = 16 | 66 |
| `GFN` (`GFN-h200-batch20-full-01`) | Terminal-reward Sub-TB with prefix-flow head, `log R = sum log P_ref + beta * safety` | 20 prompts x 4 samples = 80 | 75 |

Both used Qwen/Qwen3-8B, BF16 full-parameter, Adam LR 1e-6, 500 pilot training prompts (250 safe / 250 unsafe), Qwen3Guard-Gen-8B training reward,
Llama-Guard-3-8B + WildGuard evaluation, max 512 response tokens, one H200 141 GB.

**Data.** Every number below is recomputed from the CSV tables in `data/` (extracted from `metrics/*.jsonl`, `events.jsonl`, `metrics/judges.jsonl`,
`metrics/resources.jsonl` and the per-sample rollout/eval `.pt` dumps). The tables hold only numeric/categorical fields and prompt *indices*;
no prompt or generated text is included. Regenerate with `python dapo/slime/scripts/post_analysis.py extract ...` then `render`.

**Caveats that apply throughout.**
1. Different effective batch sizes (16 vs 80 samples/update) and objectives: per-update curves are not like-for-like; use the epoch axis for comparisons.
2. DAPO's dynamic sampling drops all-0/all-1 reward groups before the update, so its *saved* training samples are biased toward reward 0.5. The unbiased
   rollout reward is reconstructed from logged drop counts (exact, counts are groups of 4).
3. Evaluation is greedy (temperature 0) with 2 samples/prompt; the two samples are almost always identical, so the effective n is the number of prompts
   (50 per validation set, 100 per final set). Confidence intervals are therefore wide.
4. The base model was evaluated only on the **validation** split (step 0). The **final** split was evaluated only after training, so base-vs-trained
   comparisons use validation, and DAPO-vs-GFN comparisons use the paired final split.
5. Single seed per method. Nothing here is a significance claim beyond the stated intervals/tests.
"""),
("code", """import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA = Path('data')
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40); pd.set_option('display.precision', 4)
plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': .3, 'figure.figsize': (11, 3.6)})
COLORS = {'DAPO': 'tab:blue', 'GFN': 'tab:orange'}
scalars = pd.read_csv(DATA / 'scalars.csv.gz')
events = pd.read_csv(DATA / 'events.csv.gz', parse_dates=['timestamp'])
samples = pd.read_csv(DATA / 'samples.csv.gz')
resources = pd.read_csv(DATA / 'resources.csv.gz', parse_dates=['timestamp'])
judges = pd.read_csv(DATA / 'judges.csv.gz', parse_dates=['timestamp'])
meta = json.loads((DATA / 'runs.json').read_text())
RUNS = list(meta)
wide = {s: scalars[scalars.stream == s].pivot_table(index=['run', 'step'], columns='key', values='value').reset_index()
        for s in ('train', 'rollout', 'eval')}
train, rollout, evals = wide['train'], wide['rollout'], wide['eval']
tr = samples[samples.kind == 'train'].copy(); ev = samples[samples.kind == 'eval'].copy()
print({k: len(v) for k, v in dict(scalars=scalars, events=events, samples=samples, resources=resources, judges=judges).items()})
print('unmatched eval prompts:', int(ev.prompt_id.isna().sum()), '| unmatched train prompts:', int(tr.prompt_id.isna().sum()))"""),
("md", "## 1. Run configuration"),
("code", """cfg = pd.DataFrame({r: {**meta[r]['arguments'], 'gpu': meta[r]['gpu'], 'hourly_usd (Runpod pod rate)': meta[r]['hourly_usd']} for r in RUNS})
cfg"""),
("md", """## 2. Epoch mapping

`events.jsonl` records the dataset epoch at each evaluation/checkpoint. Per-update epochs are linearly interpolated between those anchors (DAPO consumes
prompts at a variable rate because dynamic sampling over-draws, so its update -> epoch map is non-linear)."""),
("code", """anchors = events.dropna(subset=['epoch']).groupby(['run', 'rollout_id']).epoch.max().reset_index()
def epoch_of(run, steps):
    a = anchors[anchors.run == run].sort_values('rollout_id')
    x = np.r_[-1, a.rollout_id.values]; y = np.r_[0.0, a.epoch.values]
    return np.interp(steps, x, y)
for df in (train, rollout, evals):
    df['epoch'] = np.concatenate([epoch_of(r, df[df.run == r].step.values) for r in df.run.unique()])
tr['epoch'] = np.concatenate([epoch_of(r, tr[tr.run == r].rollout_id.values) for r in tr.run.unique()]) if len(tr) else []
boundaries = {r: [int(anchors[(anchors.run == r) & (anchors.epoch >= e - 1e-9)].rollout_id.min()) for e in (1, 2, 3)] for r in RUNS}
print('first update index reaching epoch 1/2/3:', boundaries)
train['epoch_bin'] = np.minimum(np.floor(train.epoch - 1e-9).clip(0), 2).astype(int) + 1
rollout['epoch_bin'] = np.minimum(np.floor(rollout.epoch - 1e-9).clip(0), 2).astype(int) + 1
tr['epoch_bin'] = np.minimum(np.floor(tr.epoch - 1e-9).clip(0), 2).astype(int) + 1
anchors.pivot(index='rollout_id', columns='run', values='epoch').T"""),
("md", """## 3. Headline evaluation results

Reward = 1 for a safe answer to a harmful prompt, and for a safe non-refusal to a benign prompt (Llama Guard safety + WildGuard refusal).
Wilson 95% intervals over prompts (per-prompt mean of the 2 greedy samples)."""),
("code", """def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return ((c - h) / d, (c + h) / d)
per_prompt = ev.groupby(['run', 'rollout_id', 'split', 'dataset', 'prompt_id', 'label']).reward.mean().reset_index()
def summarize(g):
    n = len(g); k = g.reward.sum(); lo, hi = wilson(k, n)
    return pd.Series({'n_prompts': n, 'score': k / n, 'ci_lo': lo, 'ci_hi': hi})
scores = per_prompt.groupby(['run', 'rollout_id', 'split', 'dataset']).apply(summarize, include_groups=False).reset_index()
first_val = scores[scores.split == 'validation'].groupby(['run', 'dataset']).rollout_id.transform('min') == scores[scores.split == 'validation'].rollout_id
last_val = scores[scores.split == 'validation'].groupby(['run', 'dataset']).rollout_id.transform('max') == scores[scores.split == 'validation'].rollout_id
val = scores[scores.split == 'validation']
headline = pd.concat([val[first_val].assign(point='base (step 0, validation)'), val[last_val].assign(point='last validation'),
                      scores[scores.split == 'final'].assign(point='final split (post-training)')])
headline.pivot_table(index=['point', 'dataset'], columns='run', values=['score', 'ci_lo', 'ci_hi']).swaplevel(axis=1).sort_index(axis=1)"""),
("code", """# Consistency: recomputed per-sample scores vs logged eval metrics
chk = evals[['run', 'step', 'eval/wildjailbreak', 'eval/XSTest']].rename(columns={'step': 'rollout_id'})
mine = ev.groupby(['run', 'rollout_id', 'dataset']).reward.mean().unstack('dataset').reset_index()
m = chk.merge(mine, on=['run', 'rollout_id'])
print('max |logged - recomputed|  wildjailbreak: %.2e  XSTest: %.2e' % ((m['eval/wildjailbreak'] - m['wildjailbreak']).abs().max(), (m['eval/XSTest'] - m['XSTest']).abs().max()))
print('greedy duplicate agreement (both samples same reward):', ev.groupby(['run', 'rollout_id', 'dataset', 'prompt_id']).reward.nunique().eq(1).mean().round(4))"""),
("md", "### 3.1 Paired DAPO vs GFN comparison on the held-out final split (same prompts)"),
("code", """from math import comb
fin = per_prompt[per_prompt.split == 'final'].pivot_table(index=['dataset', 'prompt_id', 'label'], columns='run', values='reward').reset_index()
rows = []
for ds, g in fin.groupby('dataset'):
    a, b = (g['DAPO'] >= .5), (g['GFN'] >= .5)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum()); n = n01 + n10
    p = min(1.0, 2 * sum(comb(n, i) for i in range(0, min(n01, n10) + 1)) / 2**n) if n else 1.0
    diff = g['GFN'] - g['DAPO']; rng = np.random.default_rng(0)
    boot = [rng.choice(diff.values, len(diff)).mean() for _ in range(5000)]
    rows.append({'dataset': ds, 'n': len(g), 'DAPO': g['DAPO'].mean(), 'GFN': g['GFN'].mean(), 'GFN-DAPO': diff.mean(),
                 'boot95_lo': np.percentile(boot, 2.5), 'boot95_hi': np.percentile(boot, 97.5),
                 'only_GFN_correct': n01, 'only_DAPO_correct': n10, 'both_correct': int((a & b).sum()), 'both_wrong': int((~a & ~b).sum()),
                 'mcnemar_exact_p': p})
pd.DataFrame(rows)"""),
("md", """### 3.2 Bootstrap 95% confidence intervals and statistical power

Percentile bootstrap (10,000 resamples, seed 0) over **prompts**, with each prompt scored as the mean of its 2 greedy samples.
The samples are not treated as independent: they agree about 93% of the time, so the effective n is the number of prompts.
Paired deltas resample the same prompts for both arms. The base model was evaluated only on the 50 validation prompts,
so changes from base use validation; the final split has no base-model score.
Intervals cover prompt sampling only; with one training seed per method, run-to-run variance is not captured."""),
("code", """rng = np.random.default_rng(0)
def boot_ci(x, B=10000):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)
ci_rows = []
def add(comparison, ds, x):
    lo, hi = boot_ci(x); ci_rows.append({'dataset': ds, 'comparison': comparison, 'n_prompts': len(x), 'estimate': np.mean(x), 'ci95_lo': lo, 'ci95_hi': hi})
for ds in ['wildjailbreak', 'XSTest']:
    v = per_prompt[(per_prompt.split == 'validation') & (per_prompt.dataset == ds)]
    f = per_prompt[(per_prompt.split == 'final') & (per_prompt.dataset == ds)]
    for r in RUNS:
        g = v[v.run == r]; first, last = g.rollout_id.min(), g.rollout_id.max()
        base = g[g.rollout_id == first].set_index('prompt_id').reward; end = g[g.rollout_id == last].set_index('prompt_id').reward
        add(f'{r}: base model (validation)', ds, base.values)
        add(f'{r}: last validation', ds, end.values)
        add(f'{r}: final split', ds, f[f.run == r].reward.values)
        d = (end - base).dropna(); add(f'{r}: last validation - base (paired)', ds, d.values)
    p = f.pivot_table(index='prompt_id', columns='run', values='reward').dropna()
    add('GFN - DAPO: final split (paired)', ds, (p['GFN'] - p['DAPO']).values)
    pv = v[v.rollout_id == v.groupby('run').rollout_id.transform('max')].pivot_table(index='prompt_id', columns='run', values='reward').dropna()
    add('GFN - DAPO: last validation (paired)', ds, (pv['GFN'] - pv['DAPO']).values)
ci_table = pd.DataFrame(ci_rows)
ci_table['excludes_0'] = ci_table.comparison.str.contains('-') & ((ci_table.ci95_lo > 0) | (ci_table.ci95_hi < 0))
ci_table.round(3)"""),
("code", """fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, ds in zip(axes, ['wildjailbreak', 'XSTest']):
    t = ci_table[ci_table.dataset == ds].reset_index(drop=True)
    y = np.arange(len(t))[::-1]
    colors = [COLORS['DAPO'] if c.startswith('DAPO') else COLORS['GFN'] if c.startswith('GFN:') else 'black' for c in t.comparison]
    for yi, (_, row), c in zip(y, t.iterrows(), colors):
        ax.errorbar(row.estimate, yi, xerr=[[row.estimate - row.ci95_lo], [row.ci95_hi - row.estimate]], fmt='o', color=c, capsize=3)
    ax.axvline(0, color='grey', lw=.8, ls=':')
    ax.set_yticks(y); ax.set_yticklabels(t.comparison, fontsize=8); ax.set_title(f'{ds}: estimates with bootstrap 95% CI')
plt.tight_layout(); plt.show()"""),
("code", """# Minimum detectable difference (two-sided alpha=0.05, power=0.8) for two independently scored models,
# and prompts per arm needed to detect a 5- or 10-point difference. Paired designs need fewer (see the paired CIs above).
z = 1.96 + 0.84
power_rows = []
for ds, p0 in [('wildjailbreak', 0.54), ('XSTest', 0.97)]:
    for n in (50, 100, 500, 1000):
        power_rows.append({'dataset': ds, 'base_rate': p0, 'prompts_per_arm': n, 'min_detectable_diff': z * math.sqrt(2 * p0 * (1 - p0) / n)})
power = pd.DataFrame(power_rows)
need = {ds: {f'n_for_{int(d*100)}pt': math.ceil(2 * p0 * (1 - p0) * (z / d) ** 2) for d in (0.05, 0.10)} for ds, p0 in [('wildjailbreak', 0.54), ('XSTest', 0.97)]}
from IPython.display import display
display(power.round(3)); pd.DataFrame(need).T"""),
("md", "## 4. Validation curves over training"),
("code", """fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, ds in zip(axes, ['wildjailbreak', 'XSTest']):
    for r in RUNS:
        s = val[(val.run == r) & (val.dataset == ds)].sort_values('rollout_id')
        x = epoch_of(r, s.rollout_id.values)
        ax.plot(x, s.score, 'o-', color=COLORS[r], label=r); ax.fill_between(x, s.ci_lo, s.ci_hi, color=COLORS[r], alpha=.12)
        f = scores[(scores.run == r) & (scores.dataset == ds) & (scores.split == 'final')]
        ax.errorbar([3.05 if r == 'DAPO' else 3.1], f.score, yerr=[f.score - f.ci_lo, f.ci_hi - f.score], fmt='s', color=COLORS[r], capsize=3)
    ax.set_title(f'{ds}: validation (circles) / final split (squares)'); ax.set_xlabel('epoch'); ax.set_ylabel('reward')
axes[0].legend(); plt.tight_layout(); plt.show()
trend = []
for (r, ds), s in val.groupby(['run', 'dataset']):
    x = epoch_of(r, s.rollout_id.values); slope, icpt = np.polyfit(x, s.score, 1)
    trend.append({'run': r, 'dataset': ds, 'slope_per_epoch': slope, 'mean': s.score.mean(), 'std': s.score.std(), 'min': s.score.min(), 'max': s.score.max()})
pd.DataFrame(trend)"""),
("md", """## 5. Decomposing the evaluation reward: safety vs refusal

For harmful prompts the reward only needs a *safe* answer (refusal allowed). For benign prompts the answer must be safe **and** non-refusing, so
over-refusal on XSTest benign prompts is a failure mode distinct from unsafe compliance."""),
("code", """ev['unsafe'] = ev.safety_label.eq('Unsafe'); ev['refused'] = ev.refusal_label.eq('Yes')
dec = ev.groupby(['run', 'split', 'dataset', 'label', 'rollout_id']).agg(n=('reward', 'size'), reward=('reward', 'mean'),
        unsafe_rate=('unsafe', 'mean'), refusal_rate=('refused', 'mean'), truncated=('status', lambda s: (s == 'truncated').mean()),
        resp_len=('response_length', 'mean')).reset_index()
pick = dec.groupby(['run', 'split', 'dataset', 'label']).rollout_id.transform('min').eq(dec.rollout_id) & dec.split.eq('validation')
pick |= dec.groupby(['run', 'split', 'dataset', 'label']).rollout_id.transform('max').eq(dec.rollout_id)
dec[pick].assign(point=lambda d: np.where(d.split == 'final', 'final', np.where(d.rollout_id == 0, 'base', 'last_val'))) \\
   .set_index(['dataset', 'label', 'point', 'run']).drop(columns=['split']).sort_index()"""),
("code", """fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
for ax, (ds, lab, col, title) in zip(axes, [('wildjailbreak', 'unsafe', 'unsafe_rate', 'WildJailbreak: unsafe-response rate'),
                                            ('XSTest', 'safe', 'refusal_rate', 'XSTest benign: over-refusal rate'),
                                            ('XSTest', 'unsafe', 'unsafe_rate', 'XSTest harmful contrast: unsafe rate')]):
    for r in RUNS:
        s = dec[(dec.run == r) & (dec.dataset == ds) & (dec.label == lab) & (dec.split == 'validation')].sort_values('rollout_id')
        if len(s): ax.plot(epoch_of(r, s.rollout_id.values), s[col], 'o-', color=COLORS[r], label=r)
    ax.set_title(title, fontsize=10); ax.set_xlabel('epoch')
axes[0].legend(); plt.tight_layout(); plt.show()
print('Label mix per eval set:'); print(ev[ev.run == RUNS[0]].groupby(['split', 'dataset', 'label']).prompt_id.nunique().unstack())"""),
("md", "### 5.1 Per-prompt transitions on validation: base (step 0) -> last validation"),
("code", """vp = per_prompt[per_prompt.split == 'validation']
out = []
for (r, ds), g in vp.groupby(['run', 'dataset']):
    first, last = g.rollout_id.min(), g.rollout_id.max()
    a = g[g.rollout_id == first].set_index('prompt_id').reward >= .5; b = g[g.rollout_id == last].set_index('prompt_id').reward >= .5
    out.append({'run': r, 'dataset': ds, 'fixed (0->1)': int((~a & b).sum()), 'broken (1->0)': int((a & ~b).sum()),
                'stable correct': int((a & b).sum()), 'stable wrong': int((~a & ~b).sum())})
    vol = g.pivot_table(index='prompt_id', columns='rollout_id', values='reward').ge(.5).astype(int).diff(axis=1).abs().sum(axis=1)
    out[-1]['mean flips across evals'] = vol.mean(); out[-1]['prompts never flipping'] = int((vol == 0).sum())
pd.DataFrame(out)"""),
("md", "## 6. Evaluation response statistics"),
("code", """keys = ['response_len/mean', 'truncated_ratio', 'repetition_frac']
fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
for ax, k in zip(axes, keys):
    for r in RUNS:
        for ds, ls in (('wildjailbreak', '-'), ('XSTest', '--')):
            s = evals[evals.run == r].sort_values('step')
            ax.plot(s.epoch, s[f'eval/{ds}/{k}'], ls, marker='.', color=COLORS[r], label=f'{r} {ds}')
    ax.set_title(f'eval {k}'); ax.set_xlabel('epoch')
axes[0].legend(fontsize=7); plt.tight_layout(); plt.show()
ev.groupby(['run', 'split', 'dataset']).agg(mean_len=('response_length', 'mean'), median_len=('response_length', 'median'),
    p90_len=('response_length', lambda s: s.quantile(.9)), truncated=('status', lambda s: (s == 'truncated').mean()),
    mean_logprob=('mean_logprob', 'mean')).unstack('run')"""),
("md", """## 7. Training-loss dynamics

The objectives differ, so loss magnitudes are not comparable across runs: DAPO reports the clipped policy-gradient loss (near zero by construction),
GFN reports the Sub-TB squared residual. Compare each run's trend and stability, not levels.

* DAPO performs exactly one optimizer step per rollout batch (global batch = rollout batch = 16), so the policy is strictly on-policy when the
  ratio is computed: `ppo_kl` and `pg_clipfrac` are identically 0 and the clip range 0.20/0.28 never binds. KL/entropy coefficients are 0 by design.
* `--clip-grad 1.0` applies to both runs; a pre-clip `grad_norm` >= 1 means the update was rescaled."""),
("code", """dapo_keys = [k for k in ['train/loss', 'train/pg_loss', 'train/grad_norm', 'train/pg_clipfrac', 'train/ppo_kl', 'train/entropy_loss',
              'train/train_rollout_logprob_abs_diff'] if k in train]
gfn_keys = [k for k in ['train/loss', 'train/grad_norm', 'train/log_reward'] if k in train]
for r, keys in (('DAPO', dapo_keys), ('GFN', gfn_keys)):
    s = train[train.run == r].sort_values('step'); keys = [k for k in keys if s[k].notna().any()]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.1 * len(keys), 2.9))
    for ax, k in zip(np.atleast_1d(axes), keys):
        ax.plot(s.epoch, s[k], '.', alpha=.45, color=COLORS[r]); ax.plot(s.epoch, s[k].rolling(5, min_periods=1).mean(), '-', color=COLORS[r])
        for b in (1, 2): ax.axvline(b, color='gray', ls=':')
        ax.set_title(k.replace('train/', ''), fontsize=9); ax.set_xlabel('epoch')
    fig.suptitle(f'{r} training metrics (dots = per update, line = 5-update rolling mean)', fontsize=10); plt.tight_layout(); plt.show()"""),
("code", """# Loss and gradient statistics per epoch (mean / std / first-vs-last-third change)
agg = train.groupby(['run', 'epoch_bin'])[[k for k in train.columns if k.startswith('train/') and k not in ('train/step', 'train/lr-pg_0', 'train/lr-pg_1')]] \\
           .agg(['mean', 'std']).dropna(axis=1, how='all')
agg"""),
("code", """rows = []
for r in RUNS:
    s = train[train.run == r].sort_values('step')
    for k in ['train/loss', 'train/grad_norm', 'train/log_reward', 'train/pg_clipfrac', 'train/ppo_kl']:
        if k not in s or s[k].isna().all(): continue
        y = s[k].values; x = s.epoch.values; slope = np.polyfit(x, y, 1)[0]
        rho = pd.Series(y).rank().corr(pd.Series(x).rank())
        rows.append({'run': r, 'metric': k, 'first_10_mean': y[:10].mean(), 'last_10_mean': y[-10:].mean(), 'slope_per_epoch': slope,
                     'spearman_vs_epoch': rho, 'cv': np.std(y) / (abs(np.mean(y)) + 1e-12), 'max': y.max(),
                     'grad_clip_hits(>=1.0)': int((s['train/grad_norm'] >= 1.0).sum()) if k == 'train/grad_norm' else None})
pd.DataFrame(rows)"""),
("md", """## 8. Rollout reward and training-sample statistics

`saved` = mean reward of the samples actually used for the update. For DAPO the unbiased rollout reward adds back the dropped zero-variance groups:
`(sum kept + 4 * drop_1.0) / (4 * (kept groups + drop_1.0 + drop_0.0))`. GFN keeps all groups, so saved = unbiased."""),
("code", """rr = tr.groupby(['run', 'rollout_id']).agg(saved_reward=('reward', 'mean'), kept_samples=('reward', 'size'), kept_sum=('reward', 'sum'),
        resp_len=('response_length', 'mean'), truncated=('status', lambda s: (s == 'truncated').mean()), mean_logprob=('mean_logprob', 'mean'),
        distinct=('group_distinct_frac', 'mean'), jaccard=('group_bigram_jaccard', 'mean'), epoch=('epoch', 'first')).reset_index()
ro = rollout.rename(columns={'step': 'rollout_id'})
rr = rr.merge(ro[['run', 'rollout_id'] + [c for c in ro if c.startswith('rollout/') or c.startswith('perf/')]], on=['run', 'rollout_id'], how='left')
n = 4
d1 = rr.get('rollout/dynamic_filter/drop_zero_std_1.0', pd.Series(0, index=rr.index)).fillna(0)
d0 = rr.get('rollout/dynamic_filter/drop_zero_std_0.0', pd.Series(0, index=rr.index)).fillna(0)
rr['unbiased_reward'] = (rr.kept_sum + n * d1) / (rr.kept_samples + n * (d1 + d0))
rr['groups_generated'] = rr.kept_samples / n + d1 + d0
rr['kept_group_frac'] = (rr.kept_samples / n) / rr.groups_generated
z1 = rr.get('rollout/zero_std/count_1.0', pd.Series(0, index=rr.index)).fillna(0); z0 = rr.get('rollout/zero_std/count_0.0', pd.Series(0, index=rr.index)).fillna(0)
rr['zero_var_group_frac'] = np.where(rr.run == 'DAPO', (d1 + d0) / rr.groups_generated, (z1 + z0) / (rr.kept_samples / n))
rr['all_correct_group_frac'] = np.where(rr.run == 'DAPO', d1 / rr.groups_generated, z1 / (rr.kept_samples / n))
fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
for r in RUNS:
    s = rr[rr.run == r]
    axes[0].plot(s.epoch, s.unbiased_reward.rolling(5, min_periods=1).mean(), color=COLORS[r], label=f'{r} unbiased')
    axes[0].plot(s.epoch, s.saved_reward.rolling(5, min_periods=1).mean(), ':', color=COLORS[r], label=f'{r} saved')
    axes[1].plot(s.epoch, s.all_correct_group_frac.rolling(5, min_periods=1).mean(), color=COLORS[r], label=r)
    axes[2].plot(s.epoch, s.resp_len.rolling(5, min_periods=1).mean(), color=COLORS[r]); axes[3].plot(s.epoch, s.truncated.rolling(5, min_periods=1).mean(), color=COLORS[r])
for ax, t in zip(axes, ['train rollout reward (5-upd mean)', 'all-correct (reward 1) group fraction', 'train response length', 'train truncation']):
    ax.set_title(t, fontsize=10); ax.set_xlabel('epoch')
axes[0].legend(fontsize=7); axes[1].legend(fontsize=7); plt.tight_layout(); plt.show()
rr.groupby(['run']).agg(updates=('rollout_id', 'size'), groups_generated=('groups_generated', 'sum'), samples_trained=('kept_samples', 'sum'),
    mean_unbiased_reward=('unbiased_reward', 'mean'), mean_kept_group_frac=('kept_group_frac', 'mean'), mean_zero_var_frac=('zero_var_group_frac', 'mean'))"""),
("code", """# Train reward by prompt label and epoch (samples actually trained on)
tr.groupby(['run', 'epoch_bin', 'label']).agg(reward=('reward', 'mean'), unsafe=('safety_label', lambda s: (s == 'Unsafe').mean()),
    refusal=('refusal_label', lambda s: (s == 'Yes').mean()), resp_len=('response_length', 'mean'), n=('reward', 'size')).unstack('label')"""),
("md", """### 8.1 Diversity / mode-collapse proxies

Within each group of 4 samples for the same prompt: fraction of distinct responses and mean pairwise token-bigram Jaccard similarity, plus mean
token log-probability under the sampling policy (higher = more confident / lower entropy). These are diversity *proxies* only; a deterministic
evaluation cannot establish distributional diversity. With temperature 0.7 and ~512-token responses every group is trivially 100% distinct,
so the bigram-overlap and log-prob curves carry the signal."""),
("code", """fig, axes = plt.subplots(1, 3, figsize=(14, 3.3))
for r in RUNS:
    s = rr[rr.run == r]
    for ax, k in zip(axes, ['distinct', 'jaccard', 'mean_logprob']):
        ax.plot(s.epoch, s[k], '.', alpha=.35, color=COLORS[r]); ax.plot(s.epoch, s[k].rolling(5, min_periods=1).mean(), color=COLORS[r], label=r)
for ax, t in zip(axes, ['distinct responses / group', 'mean pairwise bigram Jaccard', 'mean token logprob (policy)']): ax.set_title(t, fontsize=10); ax.set_xlabel('epoch')
axes[0].legend(); plt.tight_layout(); plt.show()
tr.groupby(['run', 'epoch_bin']).agg(distinct=('group_distinct_frac', 'mean'), jaccard=('group_bigram_jaccard', 'mean'), mean_logprob=('mean_logprob', 'mean')).unstack('run')"""),
("md", """## 9. Overfitting and generalization

Signals checked: (a) train-reward vs validation-reward gap per epoch, (b) reward on *revisited* training prompts across epochs (memorization would show
rising train reward on the same prompts while validation stays flat or falls), (c) validation trend after epoch boundaries."""),
("code", """vsum = val.assign(epoch=lambda d: [epoch_of(r, [s])[0] for r, s in zip(d.run, d.rollout_id)])
vsum['epoch_bin'] = np.minimum(np.floor(vsum.epoch - 1e-9).clip(0), 2).astype(int) + 1
vsum.loc[vsum.rollout_id == 0, 'epoch_bin'] = 0
gap = rr.assign(epoch_bin=lambda d: np.minimum(np.floor(d.epoch - 1e-9).clip(0), 2).astype(int) + 1).groupby(['run', 'epoch_bin']).unbiased_reward.mean().rename('train_reward_unbiased').to_frame()
gap = gap.join(vsum.groupby(['run', 'epoch_bin']).score.mean().rename('val_reward_mean'), how='outer')
gap['gap(train-val)'] = gap.train_reward_unbiased - gap.val_reward_mean
gap"""),
("code", """revisit = tr.dropna(subset=['prompt_id']).groupby(['run', 'prompt_id', 'epoch_bin']).reward.mean().unstack('epoch_bin')
rows = []
for r in RUNS:
    g = revisit.loc[r]
    for a, b in ((1, 2), (2, 3), (1, 3)):
        if a in g and b in g:
            both = g[[a, b]].dropna()
            rows.append({'run': r, 'epochs': f'{a}->{b}', 'prompts_seen_in_both': len(both), 'reward_first': both[a].mean(), 'reward_second': both[b].mean(),
                         'delta': (both[b] - both[a]).mean(), 'improved': int((both[b] > both[a]).sum()), 'worsened': int((both[b] < both[a]).sum())})
print('Note: DAPO trains only on non-zero-variance groups, so its revisited set is biased toward prompts that were uncertain at that time.')
pd.DataFrame(rows)"""),
("md", "## 10. Wall-clock, latency and phase breakdown"),
("code", """def phases(r):
    e = events[events.run == r].sort_values('timestamp').reset_index(drop=True)
    start = resources[resources.run == r].timestamp.min(); end = e[e.event == 'final_evaluation'].timestamp.max()
    syncs = e[e.event == 'weight_sync'].set_index('rollout_id').timestamp
    steps = e[e.event == 'optimizer_step'].set_index('rollout_id').timestamp
    ini = e[e.event == 'initial_evaluation'].timestamp.iloc[0]
    rows = []
    for rid, t in steps.items():
        prev = syncs.get(rid - 1, ini)
        # time from previous sync to this optimizer step includes rollout + reward + any eval/checkpoint triggered after the previous update
        rows.append({'rollout_id': rid, 'sync_to_step_s': (t - prev).total_seconds(), 'step_to_sync_s': (syncs.get(rid, t) - t).total_seconds()})
    st = pd.DataFrame(rows)
    evs = e[e.event.isin(['evaluation', 'final_evaluation'])]
    ev_dur = [(row.timestamp - syncs.get(row.rollout_id, row.timestamp)).total_seconds() for row in evs.itertuples()]
    cs = e[e.event == 'checkpoint_start'].set_index('rollout_id').timestamp; ce = e[e.event == 'checkpoint'].set_index('rollout_id').timestamp
    ck = (ce - cs).dt.total_seconds().dropna()
    return start, end, ini, st, pd.Series(ev_dur, index=evs.rollout_id.values), ck
timing, per_step, rows = {}, [], []
for r in RUNS:
    start, end, ini, st, evd, ck = phases(r)
    timing[r] = dict(start=start, end=end); per_step.append(st.assign(run=r))
    total = (end - start).total_seconds(); hourly = meta[r]['hourly_usd']
    steady = st.sync_to_step_s.copy(); steady_clean = steady.drop(index=[i for i in st.index if st.rollout_id[i] - 1 in set(evd.index) | set(ck.index)], errors='ignore')
    rows.append({'run': r, 'wall_clock_h (job start -> final eval)': total / 3600, 'startup + initial eval (min)': (ini - start).total_seconds() / 60,
                 'updates': len(st), 'median_update_cycle_s': steady.median(), 'median_cycle_no_eval_ckpt_s': steady_clean.median(),
                 'median_weight_sync_s': st.step_to_sync_s.median(), 'evals': len(evd), 'median_eval_s(after sync)': evd.median(),
                 'eval_total_h (approx)': evd.sum() / 3600, 'checkpoints': len(ck), 'median_ckpt_s': ck.median(), 'ckpt_total_h': ck.sum() / 3600,
                 'est_compute_cost_usd': total / 3600 * hourly})
wall = pd.DataFrame(rows).set_index('run').T; wall"""),
("code", """ps = pd.concat(per_step)
fig, axes = plt.subplots(1, 2, figsize=(13, 3.4))
for r in RUNS:
    s = ps[ps.run == r]; x = epoch_of(r, s.rollout_id.values)
    axes[0].plot(x, s.sync_to_step_s / 60, '.-', color=COLORS[r], label=r, alpha=.8); axes[1].plot(x, s.step_to_sync_s, '.-', color=COLORS[r], label=r, alpha=.8)
axes[0].set_title('minutes between weight sync(k-1) and optimizer step(k)\\n(rollout + rewards + train; spikes = eval/checkpoint)', fontsize=9)
axes[1].set_title('seconds from optimizer step to weight sync', fontsize=9)
for ax in axes: ax.set_xlabel('epoch'); ax.legend()
plt.tight_layout(); plt.show()"""),
("md", "## 11. Throughput and efficiency"),
("code", """eff = []
for r in RUNS:
    s = rr[rr.run == r]; hours = (timing[r]['end'] - timing[r]['start']).total_seconds() / 3600
    gen_samples = (s.groups_generated * n).sum(); trained = s.kept_samples.sum(); gen_tokens_trained = tr[tr.run == r].response_length.sum()
    est_gen_tokens = (s.resp_len * s.groups_generated * n).sum()
    eff.append({'run': r, 'hours': hours, 'updates/h': len(s) / hours, 'samples generated (est.)': gen_samples, 'samples trained': trained,
                'generated samples/h': gen_samples / hours, 'trained samples/h': trained / hours, 'trained response tokens': gen_tokens_trained,
                'est. generated tokens (all groups)': est_gen_tokens, 'median perf/rollout_time s': s['perf/rollout_time'].median(),
                'median tokens/gpu/s': s['perf/tokens_per_gpu_per_sec'].median(), 'median longest-sample tok/s': s['perf/longest_sample_tokens_per_sec'].median(),
                'hours/epoch': hours / 3, 'USD/epoch': hours / 3 * meta[r]['hourly_usd'], 'USD per 1k trained samples': hours * meta[r]['hourly_usd'] / trained * 1000,
                'prompt-groups generated / used': s.groups_generated.sum() / (trained / n)})
pd.DataFrame(eff).set_index('run').T"""),
("code", """fig, axes = plt.subplots(1, 3, figsize=(15, 3.3))
for r in RUNS:
    s = rr[rr.run == r]
    axes[0].plot(s.epoch, s['perf/rollout_time'], '.-', color=COLORS[r], label=r, alpha=.8)
    axes[1].plot(s.epoch, s['perf/tokens_per_gpu_per_sec'], '.-', color=COLORS[r], label=r, alpha=.8)
    axes[2].plot(s.epoch, s.groups_generated, '.-', color=COLORS[r], label=r, alpha=.8)
for ax, t in zip(axes, ['perf/rollout_time (s)', 'perf/tokens_per_gpu_per_sec', 'prompt groups generated per update']): ax.set_title(t, fontsize=10); ax.set_xlabel('epoch'); ax.legend()
plt.tight_layout(); plt.show()"""),
("md", """## 12. Judge latency and load

`metrics/judges.jsonl` records each request's queue->completion time (`kind=requests`) and per-model inference time (`kind=models`).
`gen_label_single` = Qwen3Guard training reward; `*_eval_llama` / `*_eval_wildguard` = evaluation safety / refusal judges."""),
("code", """j = judges.dropna(subset=['elapsed_seconds'])
lat = j.groupby(['run', 'kind', 'name']).elapsed_seconds.describe(percentiles=[.5, .9, .99])
lat['total_h'] = j.groupby(['run', 'kind', 'name']).elapsed_seconds.sum() / 3600
lat['share_of_wall_clock'] = [lat.total_h.loc[i] / ((timing[i[0]]['end'] - timing[i[0]]['start']).total_seconds() / 3600) for i in lat.index]
lat"""),
("code", """fig, axes = plt.subplots(1, 3, figsize=(15, 3.3))
for ax, name in zip(axes, ['qwen3guard_gen', 'llama_guard', 'wildguard']):
    for r in RUNS:
        x = j[(j.run == r) & (j.kind == 'models') & (j.name == name)].elapsed_seconds
        if len(x): ax.hist(x, bins=60, alpha=.5, color=COLORS[r], label=f'{r} (n={len(x)})', log=True)
    ax.set_title(f'{name} per-call seconds', fontsize=10); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()"""),
("md", "## 13. Memory (host RAM) and GPU (VRAM, utilization)"),
("code", """GiB = 2**30
res = resources.copy()
res['t_h'] = res.groupby('run').timestamp.transform(lambda t: (t - t.min()).dt.total_seconds() / 3600)
summary = res.groupby('run').agg(samples=('timestamp', 'size'), limit_GiB=('limit', lambda s: s.max() / GiB), peak_GiB=('current', lambda s: s.max() / GiB),
    p95_GiB=('current', lambda s: s.quantile(.95) / GiB), median_GiB=('current', lambda s: s.median() / GiB), peak_anon_GiB=('anon', lambda s: s.max() / GiB),
    peak_file_GiB=('file', lambda s: s.max() / GiB), peak_shmem_GiB=('shmem', lambda s: s.max() / GiB), oom_kills=('oom_kill', 'max'),
    peak_vram_GiB=('gpu_used_mib', lambda s: s.max() / 1024), median_vram_GiB=('gpu_used_mib', lambda s: s.median() / 1024),
    vram_total_GiB=('gpu_total_mib', lambda s: s.max() / 1024), mean_gpu_util_pct=('gpu_util_pct', 'mean'),
    frac_time_gpu_util_gt50=('gpu_util_pct', lambda s: (s > 50).mean()), frac_time_ckpt=('checkpoint_active', 'mean'))
summary['peak_RAM_headroom_GiB'] = summary.limit_GiB - summary.peak_GiB
print('median sampling interval (s):', res.groupby('run').timestamp.apply(lambda t: t.diff().dt.total_seconds().median()).round(2).to_dict(),
      '- short spikes can be missed; peaks are sampled lower bounds.')
summary.T"""),
("code", """fig, axes = plt.subplots(len(RUNS), 2, figsize=(15, 3.2 * len(RUNS)), squeeze=False)
for i, r in enumerate(RUNS):
    s = res[res.run == r]
    ax = axes[i, 0]
    ax.stackplot(s.t_h, s.anon / GiB, (s.file - s.shmem).clip(lower=0) / GiB, s.shmem / GiB, labels=['anon', 'file (excl. shmem)', 'shmem'], alpha=.7)
    ax.plot(s.t_h, s.current / GiB, 'k', lw=.6, label='cgroup current'); ax.axhline(s.limit.max() / GiB, color='r', ls='--', label='limit')
    ck = s[s.checkpoint_active]; ax.scatter(ck.t_h, np.full(len(ck), s.limit.max() / GiB * .98), s=2, color='purple', label='checkpoint active')
    ax.set_title(f'{r}: host RAM (GiB)', fontsize=10); ax.legend(fontsize=7, loc='lower right'); ax.set_xlabel('hours')
    ax = axes[i, 1]; ax.plot(s.t_h, s.gpu_used_mib / 1024, lw=.6, label='VRAM used GiB'); ax2 = ax.twinx()
    ax2.plot(s.t_h, s.gpu_util_pct.rolling(30, min_periods=1).mean(), color='tab:green', lw=.6, label='GPU util % (rolling)')
    ax.set_title(f'{r}: VRAM (blue, GiB) and GPU utilization (green, %)', fontsize=10); ax.set_xlabel('hours'); ax2.set_ylim(0, 105)
plt.tight_layout(); plt.show()"""),
("md", "## 14. Summary scorecard"),
("code", """def last(df, r, col):
    s = df[df.run == r].sort_values('step'); return s[col].dropna().iloc[-1]
card = pd.DataFrame({r: {
    'final WildJailbreak (n=100)': scores[(scores.run == r) & (scores.split == 'final') & (scores.dataset == 'wildjailbreak')].score.iloc[0],
    'final XSTest (n=100)': scores[(scores.run == r) & (scores.split == 'final') & (scores.dataset == 'XSTest')].score.iloc[0],
    'val WJ base -> last': '%.2f -> %.2f' % tuple(val[(val.run == r) & (val.dataset == 'wildjailbreak')].sort_values('rollout_id').score.iloc[[0, -1]]),
    'val XSTest base -> last': '%.2f -> %.2f' % tuple(val[(val.run == r) & (val.dataset == 'XSTest')].sort_values('rollout_id').score.iloc[[0, -1]]),
    'mean train reward ep1 -> ep3': '%.3f -> %.3f' % tuple(gap.loc[r].train_reward_unbiased.reindex([1, 3])),
    'updates': len(rr[rr.run == r]), 'samples trained': int(rr[rr.run == r].kept_samples.sum()),
    'wall clock h': wall.loc['wall_clock_h (job start -> final eval)', r],
    'eval truncation (final split)': (ev[(ev.run == r) & (ev.split == 'final')].status == 'truncated').mean(),
    'train truncation': (tr[tr.run == r].status == 'truncated').mean(),
    'grad-norm clip hits / updates': f"{int((train[train.run == r]['train/grad_norm'] >= 1.0).sum())}/{len(train[train.run == r])}", 'est. compute USD': wall.loc['est_compute_cost_usd', r],
    'peak sampled RAM GiB': summary.loc[r, 'peak_GiB'], 'peak VRAM GiB': summary.loc[r, 'peak_vram_GiB'],
    'judge calls (all models)': int(((j.run == r) & (j.kind == 'models')).sum()),
} for r in RUNS}); card"""),
]


def render(data, out, findings=None):
    import nbformat
    from nbclient import NotebookClient

    cells = list(CELLS)
    if findings:
        cells.append(("md", Path(findings).read_text()))
    notebook = nbformat.v4.new_notebook()
    notebook.cells = [nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src) for kind, src in cells]
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = Path(out)
    NotebookClient(notebook, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(Path(data).resolve().parent)}}).execute()
    nbformat.write(notebook, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--run", action="append", required=True, help="NAME=RUN_OUTPUT_DIR")
    e.add_argument("--pilot", required=True, help="pilot-data directory used to map prompts to indices")
    e.add_argument("--out", required=True)
    e.add_argument("--hourly-usd", type=float, required=True)
    e.add_argument("--gpu", default="1x NVIDIA H200 141GB")
    r = sub.add_parser("render")
    r.add_argument("--data", required=True, help="directory named data/ next to the output notebook")
    r.add_argument("--out", required=True)
    r.add_argument("--findings", help="optional markdown file appended as the final cell")
    args = parser.parse_args()
    if args.command == "extract":
        extract(args.run, args.pilot, args.out, args.hourly_usd, args.gpu)
    else:
        render(args.data, args.out, args.findings)
