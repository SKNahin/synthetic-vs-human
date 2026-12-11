# Synthetic vs. Human Instruction Data — Results Audit

## Executive conclusion

The primary 4 × 4 comparison is complete and supports the project’s two
pre-registered directional claims **for the seed-42 main matrix**: at least one
synthetic dataset outperformed the human baseline for every target, and
same-family synthetic data outperformed cross-family synthetic data on average
for all four targets. The data, evaluation, and main training artifacts are
present and internally consistent enough to report those results as a
seed-42 finding.

However, the project is **not yet fully clean for final presentation**. A
training-duration inconsistency affects the 3B multi-seed, mixture, and cleaned
human runs: their logs record 126 optimizer steps, whereas the registered
design requires approximately 250 steps for two epochs on 2,000 examples.
Those affected results must be rerun after the trainer issue is fixed. Do not
use their current multi-seed standard deviations, mixture curves, or 3B human
contamination deltas as confirmatory evidence.

## What was completed and verified

- **78 evaluated conditions** are represented in the aggregate: 4 original
  model baselines, 20 main fine-tuning runs, 12 contamination conditions, 24
  seed-repeat conditions, and 18 mixture conditions.
- The 74 manifest entries are covered. Eight contamination entries deliberately
  reuse their corresponding main result because cleaning made no data change;
  the four untuned baselines are evaluated outside the training manifest.
- Every evaluation uses all **541 IFEval prompts**, greedy decoding, and the
  fetched `official(google-research)` checker. No evaluation result records an
  empty response.
- Each synthetic generator produced exactly **2,000 training examples plus 300
  spare examples**. Category counts exactly match the intended human training
  distribution. All accepted synthetic rows are tagged
  `two_stage_instruction_then_answer_v1`.
- The human source consists of 2,000 held-out Dolly examples, with 100 separate
  seed examples and a 300-example replacement pool.

## Main finding: synthetic data versus human data

The primary metric is IFEval prompt-level strict accuracy. Values below are
seed-42 results; changes are percentage points relative to the size-matched
human-data fine-tuning baseline.

| Target model | Human | Best synthetic source | Best synthetic | Change vs. human |
|---|---:|---|---:|---:|
| Qwen2.5-3B | 46.2% | Qwen2.5-3B | 57.7% | +11.5 |
| Llama-3.2-3B | 53.2% | Llama-3.2-3B | 64.3% | +11.1 |
| Qwen2.5-7B | 49.0% | Qwen2.5-7B | 62.1% | +13.1 |
| Llama-3.1-8B | 56.7% | Llama-3.1-8B | 63.8% | +7.0 |

Thus, synthetic data is not uniformly worse than human data in this experiment.
The repository’s pre-registered H1 rule is therefore **not rejected**: none of
the four targets was worse with every synthetic dataset.

The same-family pattern is also consistent across all targets:

| Target model | Same-family mean | Cross-family mean |
|---|---:|---:|
| Qwen2.5-3B | 56.7% | 51.4% |
| Llama-3.2-3B | 62.9% | 56.7% |
| Qwen2.5-7B | 56.8% | 56.3% |
| Llama-3.1-8B | 61.6% | 50.2% |

No target has cross-family performance equal to or above its same-family mean.
The pre-registered H2 rule is therefore **not rejected**. The effect is strong
for the Llama targets, modest for Qwen2.5-7B, and should be described as a
pattern rather than causal proof.

## Important contextual result

The original, untuned models outperform every fine-tuned human baseline on
IFEval strict prompt accuracy by 14.0 to 23.3 points. Fine-tuning on the
2,000-example datasets therefore reduces this particular instruction-following
metric, even though synthetic data usually reduces it less than the human data.

This is a major interpretation constraint: the project supports the relative
claim “synthetic data is often better than this human-data baseline,” not the
stronger claim “fine-tuning improves the original models.” Possible causes
include catastrophic forgetting, the small training budget, task-distribution
mismatch between Dolly and IFEval, and the learning-rate/epoch choice.

## Contamination check

- The human dataset had **2 flagged examples of 2,000 (0.1%)**, both due to
  13-gram overlap with IFEval prompts. Both were replaced with clean spares.
- None of the four synthetic training datasets had a flagged overlap under the
  exact-match, ROUGE-L, and 13-gram rules.
- The synthetic clean conditions correctly reuse their original results because
  their datasets are byte-for-byte equivalent after cleaning.

The Llama-8B and Qwen-7B human-clean comparisons are usable: cleaning changed
strict prompt accuracy by 0.0 and +0.4 points, respectively. The Qwen-3B and
Llama-3B human-clean comparisons are not usable because their clean runs have
the training-duration problem described below.

## Mixture results: descriptive only until rerun

The current figures show accuracy rising as a larger fraction of a target’s own
synthetic data is used. For example, Qwen-3B rises from 47.9% at 0% synthetic
to 59.2% at 100%, while Llama-3B rises from 55.2% to 66.4%.

These trends are plausible and consistent with the main matrix, but they are
not currently confirmatory: all 3B mixture runs record 126, not about 250,
optimizer steps, and their 0%/100% endpoints combine runs with different step
counts. Rerun the mixture group after correcting the training issue.

## Issues found

### Blocking for final claims: 3B training-duration mismatch

The configuration and `train_summary.json` report `epochs: 2.0`, global batch
size 16, and approximately 2,000 usable examples. This requires approximately
250 optimizer steps. The seed-42 main runs meet that expectation (250 steps),
as do all 7B/8B runs. But the following 3B runs report only 126 steps:

- Qwen-3B and Llama-3B seed-43 and seed-44 repeats;
- all Qwen-3B and Llama-3B mixture runs;
- Qwen-3B and Llama-3B human-clean contamination runs.

The mismatch is material because the central design requires identical training
budgets across conditions. The underlying trainer/Transformers runtime should
be investigated and a hard post-training check should reject a run whose actual
step count differs from the expected count. After fixing it, rerun the affected
groups and regenerate the aggregate tables and figures.

### Minor: tokenizer-dependent sample loss

Human and mixture data lose 2–4 examples per 3B target because the prompt alone
exceeds the 2,048-token limit; synthetic datasets lose none. Main runs retain
the same 250-step budget, so this is small, but it means effective sample count
is not exactly matched. Record the counts in the presentation or use a common
filter/max-length policy that equalizes them.

### Minor: synthetic-generation audit counter

The synthetic summaries show `rouge_full_computations: 0` despite thousands of
ROUGE-L rejections. The rejections are real and recorded in `stats.json`; the
zero is a bookkeeping defect introduced by the round-local deduper not being
reflected in that summary counter. It does not change the generated dataset,
but the summary field should be fixed before archival.

### Reproducibility improvement

The artifacts record model IDs but do not pin Hugging Face revision hashes or a
complete package-version/config hash per run. Add these before a public release
or a paper-quality reproduction claim.

## Recommended next steps

1. Diagnose and fix the 3B 126-step behavior; add an assertion that checks
   actual against expected optimizer steps.
2. Rerun the affected 3B seed, mixture, and human-clean runs without changing
   the completed main datasets or 7B/8B runs.
3. Regenerate `results/summary.md`, tables, and figures.
4. In the final presentation, lead with the seed-42 main-matrix conclusion,
   report the original-model degradation prominently, and label mixture/seed
   uncertainty as preliminary until the reruns complete.

## Artifact locations

- Automated aggregate: `results/summary.md`
- Main and ablation tables: `results/tables/`
- Per-run IFEval outputs and generated responses: `results/eval/`
- Data-contamination audit: `results/contamination/report.json`
- Per-run training metadata: `runs/*/train_summary.json`
