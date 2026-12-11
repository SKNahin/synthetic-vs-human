# Does It Matter Who Writes the Instructions?

## A Detailed Story of Human vs. Synthetic Data for LoRA Instruction Tuning

**Project:** CIS 6930 — Generative AI  
**Repository:** `synth-vs-human-lora`  
**Models:** Qwen2.5-3B/7B-Instruct and Llama-3.2-3B / Llama-3.1-8B-Instruct  
**Primary metrics:** IFEval (prompt- and instruction-level, strict/loose) and SQuAD v2 (Exact Match / token F1 on a fixed answerable subset)

---

## 0. The Opening Question

Instruction fine-tuning is usually told as a simple story: collect high-quality human demonstrations, adapt a pretrained model, and obtain a more useful assistant. That story has a cost problem. Writing thousands of diverse instruction–response pairs is expensive, slow, and hard to scale. Self-Instruct and later synthetic-data pipelines suggested a different plot: let a capable model invent the tasks and answers, then train another model on those pairs.

The proposal for this project asked a sharper question than “can synthetic data work?” It asked:

> **Does it matter *who* writes the instructions?**

In other words, once dataset size is fixed, is the important distinction really “human vs. synthetic,” or is it **which model family produced the synthetic examples**, and how well that family matches the model being fine-tuned?

This document retells the full experimental story with more precise analysis than the short result paper. It follows the proposal’s logic from motivation → design → execution → results → interpretation, and ends with a presentation-oriented Q/A on the codebase.

---

## 1. Why This Comparison Is Not Trivial

### 1.1 The tempting but incomplete narrative

A naive comparison treats “synthetic” as one treatment and “human” as another. That framing collapses several different phenomena into a single label:

- **Task content.** What kinds of instructions appear (brainstorming vs. closed QA vs. summarization)?
- **Answer style.** How long, structured, or verbose are the responses?
- **Formatting habits.** Does the generator prefer bullet lists, short extractive spans, or chatty explanations?
- **Family-specific conventions.** Qwen and Llama instruction models were post-trained differently; their synthetic outputs can inherit those habits.
- **Self-compatibility.** Fine-tuning a model on data it (or a sibling) generated may reinforce behaviors already close to its pretrained distribution.

If synthetic data looks worse than human data in one study, that may mean the generator was weak, the target mismatched the generator, the evaluation rewarded human style, or the fine-tuning recipe interacted poorly with that particular dataset. The proposal therefore designed a **factorial matrix**: every generator trains every target, plus a size-matched human baseline.

### 1.2 What the proposal promised to test

The study was framed around three practical questions:

1. **Equal-size human vs. synthetic.** With 2,000 examples each, does Dolly human data beat synthetic instruction data on instruction following and closed QA?
2. **Family transfer.** Does same-family / self-generated synthetic data transfer better than cross-family synthetic data?
3. **Robustness.** Do conclusions survive contamination filtering against IFEval, and do human–synthetic mixtures behave smoothly?

Two pre-registered decision rules (implemented in `results/tables/hypothesis_tests.json`) operationalize the first two questions:

- **H1 (synthetic ≈ human / not uniformly worse):** H1 is *not supported* only if **every** synthetic source is worse than human for **all four** targets. In the actual results, **0 of 4** targets were worse with every synthetic set → H1 is **not rejected** (synthetic is competitive / often better).
- **H2 (same-family advantage):** H2 is *not supported* if cross-family ≥ same-family for ≥ 3 of 4 targets. In the actual results, cross-family ≥ same-family for **0 of 4** targets → H2 is **not rejected** (same-family is better on average for every target).

---

## 2. Characters in the Experiment

### 2.1 The four models (dual role: generator and target)

| Key | Hugging Face ID | Family | Size | Role |
|---|---|---|---:|---|
| `qwen3b` | `Qwen/Qwen2.5-3B-Instruct` | Qwen | 3B | Generator + target |
| `qwen7b` | `Qwen/Qwen2.5-7B-Instruct` | Qwen | 7B | Generator + target |
| `llama3b` | `meta-llama/Llama-3.2-3B-Instruct` | Llama | 3B | Generator + target |
| `llama8b` | `meta-llama/Llama-3.1-8B-Instruct` | Llama | 8B | Generator + target |

Each model appears twice in the plot:

- as a **generator**, writing a 2,000-example synthetic training set;
- as a **target**, receiving LoRA fine-tuning on human or synthetic data.

This dual role is what makes “self,” “same-family,” and “cross-family” well-defined:

- **Self:** generator key == target key (e.g., Qwen-7B trained on Syn-Qwen-7B).
- **Same-family (other):** same family, different size (e.g., Llama-3B trained on Syn-Llama-8B).
- **Cross-family:** Qwen ↔ Llama transfer.
- **Human:** stratified Dolly-15k subset, size-matched at 2,000.

### 2.2 The human reference: Databricks Dolly-15k

Dolly provides human-authored instruction–response pairs across eight categories: brainstorming, classification, closed QA, creative writing, general QA, information extraction, open QA, and summarization. It is not an IFEval-style constraint benchmark; it is a broad helpfulness corpus. That matters later: fine-tuning on Dolly can improve “helpful answer” habits while *hurting* IFEval’s artificial formatting constraints.

### 2.3 The two judges (what they measure, with examples)

| Benchmark | What it rewards | What it does **not** measure |
|---|---|---|
| **IFEval** (541 prompts) | Explicit, checkable constraints (length, keywords, format, punctuation rules, etc.) | Open-ended quality, factuality, safety |
| **SQuAD v2** (1,000 fixed answerable validation examples, seed 2027) | Short answers grounded in a provided context (EM / token F1) | Instruction constraints, long-form writing |

Using both prevents a one-sided story. A model can become more IFEval-compliant without becoming a better extractive QA system, or vice versa.

#### IFEval in detail — “Did you obey the rules?”

Each IFEval item is a natural-language prompt that also encodes one or more **machine-checkable** constraints. Scoring uses the official google-research checkers (deterministic Python predicates), not another LLM judge.

**Example prompt (simplified from the real set):**

> Write a story about a man who is trying to get his life together. Put the name of the story in double angular brackets, i.e. `<<story of xyz>>`. First repeat the request word for word, then give your answer.

Associated constraint IDs might be:

1. `combination:repeat_prompt` — the response must begin by repeating the request verbatim;
2. `detectable_format:title` — the response must contain a `<<title>>`.

**Evaluation steps for one checkpoint:**

1. Wrap the prompt in the model’s chat template and generate (up to 1280 new tokens, temperature 0.7).
2. Run each constraint checker on the response → a list of booleans, e.g. `[True, False]`.
3. Aggregate:
   - **Prompt-level:** the whole prompt counts as success only if *every* constraint is True → here **fail** (0).
   - **Instruction-level:** count individual constraints → here **1/2**.
4. **Strict** vs **loose:** strict uses the raw text; loose also tries variants (drop first/last line, strip `*` markdown) and accepts a constraint if any variant passes.

Over all 541 prompts:

\[
\text{prompt\_strict}=\frac{\#\{\text{prompts with all constraints True}\}}{541},\quad
\text{inst\_strict}=\frac{\#\{\text{True constraint checks}\}}{\#\{\text{all constraint checks}\}}.
\]

**Another single-constraint example:**

> Write a story from a man’s perspective… Avoid using the letter `i` more than twice.

Checker `keywords:letter_frequency` counts the letter `i`. If the story uses `i` three or more times → fail; otherwise → pass. Prompt-strict and instruction-strict coincide when there is only one constraint.

**What a 61% prompt-strict score means:** on about 61% of the 541 prompts, the model satisfied *every* listed constraint in that prompt under strict checking. It says nothing about whether the story was good—only whether the rules were followed.

#### SQuAD v2 in detail — “Given this paragraph, what is the short answer?”

SQuAD is reading-comprehension QA. This project keeps only **answerable** validation examples and draws a fixed subset of **1,000** with seed **2027** so every checkpoint sees the same questions.

**Prompt template used in code:**

> Answer the question using only the provided context. Give only a short answer.  
> Context: \<passage\>  
> Question: \<question\>  
> Answer:

Generation is short (`max_new_tokens=32`). Then:

1. Normalize prediction and each gold answer: lowercase, remove punctuation, drop articles *a/an/the*.
2. **Exact Match (EM)** = 1 if normalized prediction equals any gold string, else 0.
3. **Token F1** = best bag-of-tokens F1 against any gold answer  
   \(\mathrm{F1}=2PR/(P+R)\) with \(P=\#\text{shared tokens}/|\text{pred}|\), \(R=\#\text{shared tokens}/|\text{gold}|\).

**Worked example.**

- Context: *Marie Curie won the Nobel Prize in Physics in 1903.*
- Question: *In what year did Marie Curie win the Nobel Prize in Physics?*
- Gold: `["1903"]`

| Raw model output | After normalization | EM | Token F1 | Why |
|---|---|---:|---:|---|
| `1903` | `1903` | 1 | 1.00 | Exact |
| `in 1903` | `1903` | 1 | 1.00 | Article/preposition stripped |
| `1903.` | `1903` | 1 | 1.00 | Punctuation stripped |
| `the year 1903` | `year 1903` | 0 | 0.67 | Extra content token |
| `early 1900s` | `early 1900s` | 0 | 0.00 | Wrong span |

Dataset-level EM/F1 are the means of these per-example scores over the 1,000 items, then averaged across the three decoding trials.

**What an 84% F1 score means:** on average, the model’s short answers overlap gold answer tokens at F1 0.84 after normalization. High F1 with lower EM is common when answers are partially right but not string-identical.

#### Side-by-side contrast

| | IFEval | SQuAD (this study) |
|---|---|---|
| Unit of evaluation | 541 constraint-bearing prompts | 1,000 fixed QA examples |
| Success criterion | Rule checkers return True | Match / overlap with gold answers |
| Primary numbers reported | prompt-strict (+ inst-strict) | EM and token F1 |
| Sensitive to | Formatting, keywords, length, repetition | Span extraction from context |
| Insensitive to | Answer “quality” beyond the rule | Instruction-format tricks |

---

## 3. Act I — Building the Data

### 3.1 Preparing Dolly seeds and the human training set

`scripts/01_prepare_data.py` downloads Dolly, normalizes fields to `{instruction, input, output, category}`, and creates:

- **100 seed examples** — stratified, short enough for in-context demos (`max_demo_words: 250`), ≥ 8 per category when possible.
- **2,000 human training examples** — disjoint from seeds, stratified to match Dolly’s category distribution.
- **Human spare pool** — extra clean replacements for contamination filtering.
- **IFEval prompts** — all 541 official prompts in `input_data.jsonl` format.

This stratification is not cosmetic. Without it, a “human vs. synthetic” comparison could secretly become a “different category mix” comparison.

### 3.2 Two-stage synthetic generation (the Self-Instruct-inspired core)

`scripts/02_generate_synthetic.py` generates data for **one generator at a time** with a deliberate two-stage protocol:

1. **Instruction stage.** Four human seed *instructions* from one category are shown **without answers**. The generator must invent a new task in the same category, with a different topic/framing, text-only solvability, and exact `Instruction:` / `Input:` formatting.
2. **Filter stage.** The candidate instruction is checked for:
   - parseability;
   - Self-Instruct heuristics (length 4–150 words, keyword blacklist for images/files/plots, no “Write a program…”, ASCII start, etc.);
   - **ROUGE-L ≤ 0.7** against already-accepted instructions (and seed instructions).
3. **Answer stage.** Only accepted instructions are sent in a second batched request; the generator answers the new task directly, without demos and without meta commentary.

Generation settings: temperature **0.7**, top-p **0.95**, vLLM backend, category quotas matching the human set, overshoot factor 1.6 because ~40% candidates are expected to be rejected, until 2,000 + 15% spare valid examples exist.

**Why instruction-only seeds matter.** The synthetic sets are not “Dolly answers rewritten by a model.” They are fully synthetic instruction–answer pairs whose *domain scaffold* comes from human task types. That keeps the human/synthetic comparison honest: both sides share category structure, but only the human side uses human-written answers.

#### Concrete seed → generated pair (logged `demo_ids`)

Each accepted synthetic row stores the four Dolly seed IDs that were shown as demos (`demo_ids` in `data/synthetic/<gen>/synthetic_2000.jsonl`). Here is one real pairing from **Qwen2.5-3B** brainstorming (`syn-qwen3b-00614`). Max ROUGE-L vs. existing instructions at accept time was **0.48** (below the 0.7 reject threshold).

**What the generator saw (instruction-only demos; human answers hidden):**

| Demo ID | Seed instruction shown | Human answer (not shown) |
|---|---|---|
| `dolly-14852` | Give me a list of great computer games | Elden Ring, WoW, Minecraft, … |
| `dolly-11511` | Steps to choose right colour for occasion | Blue for interviews; warm colours for events; … |
| `dolly-01182` | Give me a list of different ways to brew coffee | Drip, french press, espresso, … |
| `dolly-08584` | What are the different ways to work with Subject Matter Experts to build a presentation? | Clarify goal; call to action; message before slides; … |

**What was generated from those demos (new task + new answer):**

- **Synthetic instruction:** *Come up with creative marketing strategies for a virtual reality gaming experience*
- **Synthetic answer (abridged):** *Create interactive VR experiences that allow users to customize their avatars… Host exclusive real-life meetups… Offer a subscription with exclusive updates… Partner with gaming influencers…*

**Takeaway from this pair.** The seeds only establish “brainstorming / list-or-ideas style.” The model did **not** rewrite “computer games” or “coffee brewing”; it invented a new VR-marketing brainstorm with its own answer. Similarity to a *particular* seed is intentionally low; category membership is what is shared.

### 3.3 Contamination screen

`scripts/03_contamination_check.py` flags a training example if its instruction (or instruction+input):

- exactly matches an IFEval prompt after normalization, or
- has ROUGE-L ≥ 0.7 with an IFEval prompt, or
- shares any **13-gram** with an IFEval prompt (GPT-3-style overlap).

Flagged examples are replaced from the spare pool (same category when possible), keeping N = 2,000 fixed.

**Result of the audit:**

| Dataset type | Flagged | Fraction |
|---|---:|---:|
| Human Dolly 2,000 | 2 | 0.1% |
| Each synthetic set | 0 | 0.0% |

Synthetic “clean” datasets were therefore byte-identical to the originals. Under `contamination.rerun_if_identical: false`, those clean runs correctly **reuse** the original checkpoints rather than re-measuring GPU noise.

### 3.4 Mixtures

`scripts/04_build_mixtures.py` builds 25/50/75% self-synthetic mixtures for the two 3B targets, preserving the human category distribution via per-category allocation. The 0% and 100% endpoints are the existing human and self-synthetic main runs.

---

## 4. Act II — Fine-Tuning Under a Controlled Protocol

### 4.1 Why LoRA

The LoRA edition freezes base weights and learns low-rank adapters. That makes the 4×4 matrix feasible on B200 GPUs while retaining a compact artifact per run (`adapter_model.safetensors` + tokenizer). Optimizer state and intermediate checkpoints are discarded.

### 4.2 Shared training recipe (`configs/full.yaml`)

| Setting | Value | Intent |
|---|---|---|
| Method | LoRA, r=16, α=32, dropout=0.05 | Parameter-efficient, comparable across conditions |
| Target modules | `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` | Attention + MLP projections |
| Epochs | 3 | Modest SFT; not full multi-epoch overfit hunting |
| Global batch | 64 | Matched optimization scale |
| LR | 1e-4, cosine, 3% warmup | Higher than typical full FT; appropriate for adapters |
| Max seq len | 2048 | Chat-template conversations |
| Loss | Assistant tokens only (`labels=-100` on prompt) | Standard instruction SFT |
| Seed | 42 for all primary runs | One training seed; uncertainty from decoding trials |

**Important precision about steps.** With 2,000 examples, global batch 64, and 3 epochs:

\[
\text{steps} = \lceil 2000/64\rceil \times 3 = 32 \times 3 = 96
\]

when world size and accumulation realize the intended schedule. Some early 3B main runs used **one GPU** with accumulation to 64 and finished in **48 steps** under a different realized schedule; later clean/mixture 3B runs used **two GPUs / 96 steps**. The paper treats within-target **source comparisons under the main matrix** as the strongest evidence, and treats clean/mixture deltas as descriptive when schedules differ.

### 4.3 What is saved

Each completed training run writes:

- `runs/<run_id>/model/` — final LoRA adapter + tokenizer;
- `runs/<run_id>/train_summary.json` — seed, steps, loss, LoRA param counts, data SHA1, wall-clock;
- `runs/<run_id>/.train_done` — resumability marker.

Example (self Qwen-3B): ~29.9M trainable / ~3.12B total parameters (**~0.96%** trainable), train loss ≈ 0.58, on NVIDIA B200.

---

## 5. Act III — Evaluation With Decoding-Level Uncertainty

### 5.1 Protocol change that must be stated clearly

The final protocol does **not** claim multi-seed training variance. Instead, for each checkpoint:

- decode **3 times** at temperature **0.7**, top-p **0.95**;
- decoding seeds **42, 43, 44**;
- report the **mean**; retain trial SDs in JSON.

These SDs measure **sampling/decoding variation**, not confidence intervals over independently fine-tuned adapters.

### 5.2 IFEval (implementation of Metric A)

Conceptual scoring is defined in §2.3. In code, `scripts/07_eval_ifeval.py` applies the model chat template, generates up to 1280 new tokens, and scores with the **official google-research IFEval checkers** via `synthhuman/ifeval_scoring.py` (strict/loose × prompt/instruction). For LoRA checkpoints, adapters are temporarily **merged** into a disposable full model because vLLM’s LoRA kernels were unreliable on the B200 software stack; the merged copy is deleted after evaluation, while the adapter is kept. Primary matrices use **prompt-strict**; instruction-strict is reported alongside as a consistency check.

### 5.3 SQuAD v2 (implementation of Metric B)

Conceptual scoring is defined in §2.3. `synthhuman/squad_eval.py` samples a fixed 1,000 **answerable** validation examples with seed **2027**, asks for a short context-grounded answer (`max_new_tokens=32`), and computes EM / token F1 with the standard normalization (lowercase, strip articles/punctuation). The same three decoding trials are used.

**One legacy cell:** `llama8b__syn-qwen3b__s42` retains valid point estimates but lacks the three-trial SD metadata. It is included in the matrix and marked as a single-decoding result.

---

## 6. Act IV — The Main Matrix Story (IFEval)

### 6.1 The headline table

Unless noted otherwise, every percentage below is **mean ± SD over three temperature-0.7 decoding trials** (seeds 42/43/44). These SDs measure decoding variation, not training-seed uncertainty. Cells marked † lack three-trial SDs (legacy single-decoding evaluation).

**IFEval prompt-strict accuracy (%):**

| Target | Base | Human | Syn-Qwen-3B | Syn-Qwen-7B | Syn-Llama-3B | Syn-Llama-8B |
|---|---:|---:|---:|---:|---:|---:|
| Qwen-3B | 59.0±0.4 | 48.8±1.6 | **61.0±1.3** | 59.8±0.6 | 59.0±0.6 | 59.1±0.9 |
| Qwen-7B | 70.9±0.9 | 55.2±0.7 | 62.0±0.3 | **70.4±0.1** | 62.2±0.2 | 61.4±2.4 |
| Llama-3B | 68.1±0.1 | 53.7±1.6 | 50.8±0.4 | 56.4±0.1 | **68.9±1.4** | 67.9±0.9 |
| Llama-8B | 72.8±0.3 | 60.6±0.9 | 58.6† | 63.5±0.7 | 71.2±0.9 | **76.3±0.1** |

*Bold = best fine-tuned source for that target. † Legacy single-decoding cell (no trial SD).*

### 6.2 Scene 1: Human Dolly fine-tuning hurts IFEval

For every target, human fine-tuning falls **below the untuned base**:

| Target | Base → Human | Δ (mean) |
|---|---:|---:|
| Qwen-3B | 59.0±0.4 → 48.8±1.6 | −10.2 |
| Qwen-7B | 70.9±0.9 → 55.2±0.7 | −15.7 |
| Llama-3B | 68.1±0.1 → 53.7±1.6 | −14.4 |
| Llama-8B | 72.8±0.3 → 60.6±0.9 | −12.2 |

This is one of the story’s most important precision points. It does **not** mean “human data is bad.” It means: under this **small, three-epoch LoRA recipe**, Dolly’s generic helpfulness distribution is a poor match for IFEval’s rigid constraint-checking. The base instruct models already carry substantial IFEval competence; a short Dolly adapter can overwrite or dilute that competence.

### 6.3 Scene 2: Self-generation wins every IFEval row

Self-source is the best fine-tuned condition for all four targets:

| Target | Human | Self | Gain vs. human |
|---|---:|---:|---:|
| Qwen-3B | 48.8±1.6 | 61.0±1.3 | **+12.2** |
| Qwen-7B | 55.2±0.7 | 70.4±0.1 | **+15.2** |
| Llama-3B | 53.7±1.6 | 68.9±1.4 | **+15.2** |
| Llama-8B | 60.6±0.9 | 76.3±0.1 | **+15.7** |

Llama-8B self-data even **beats its own base** (76.3±0.1 vs. 72.8±0.3). Qwen-3B self-data also edges above base (61.0±1.3 vs. 59.0±0.4). Qwen-7B self is nearly base-matched (70.4±0.1 vs. 70.9±0.9). Llama-3B self slightly exceeds base (68.9±1.4 vs. 68.1±0.1).

So the story is not merely “synthetic > human.” It is: **compatible synthetic data can preserve or restore the instruction-following competence that mismatched SFT erodes.**

### 6.4 Scene 3: Same-family transfer is the next-best chapter

Other same-family sources remain strong:

- Syn-Qwen-7B → Qwen-3B: 59.8±0.6 (close to self 61.0±1.3)
- Syn-Llama-8B → Llama-3B: 67.9±0.9 (close to self 68.9±1.4)
- Syn-Llama-3B → Llama-8B: 71.2±0.9 (below self 76.3±0.1, but far above human 60.6±0.9)
- Syn-Qwen-3B → Qwen-7B: 62.0±0.3 (well above human 55.2±0.7, below self 70.4±0.1)

Same-family means (self + other same-family) are consistently above cross-family means for every target (H2 details). The ± below is the mean of the constituent conditions’ trial SDs:

| Target | Same-family mean | Cross-family mean | Gap |
|---|---:|---:|---:|
| Qwen-3B | 60.4±0.9 | 59.1±0.8 | +1.3 |
| Qwen-7B | 66.2±0.2 | 61.8±1.3 | +4.4 |
| Llama-3B | 68.4±1.1 | 53.6±0.3 | **+14.8** |
| Llama-8B | 73.8±0.5 | 61.0±0.7 | **+12.8** |

The family effect is **mild for Qwen targets** and **dramatic for Llama targets**. That asymmetry is a precise finding, not a side note: cross-family failure is not symmetric.

### 6.5 Scene 4: Cross-family is heterogeneous, not uniformly bad

For **Qwen targets**, even Llama synthetic data beats human by large margins (+6.2 to +10.4 points). For **Llama targets**, some Qwen synthetic sets fall **below** human:

- Llama-3B + Syn-Qwen-3B: 50.8±0.4 < human 53.7±1.6
- Llama-8B + Syn-Qwen-3B: 58.6† < human 60.6±0.9

So “synthetic” is not a single treatment effect. Generator–target compatibility changes the sign of the comparison with human data.

### 6.6 Instruction-level strict confirms the same plot

**IFEval instruction-strict accuracy (%):**

| Target | Base | Human | Syn-Qwen-3B | Syn-Qwen-7B | Syn-Llama-3B | Syn-Llama-8B |
|---|---:|---:|---:|---:|---:|---:|
| Qwen-3B | 69.3±0.2 | 59.8±0.7 | **70.1±1.0** | 69.0±1.0 | 68.5±0.2 | 68.8±0.2 |
| Qwen-7B | 78.7±0.4 | 66.5±0.7 | 71.2±0.6 | **78.5±0.1** | 71.1±0.2 | 70.7±1.4 |
| Llama-3B | 77.4±0.1 | 65.7±1.3 | 61.4±0.4 | 66.3±0.4 | **77.8±0.9** | 76.3±0.7 |
| Llama-8B | 80.6±0.4 | 71.3±0.7 | 69.7† | 72.0±0.1 | 79.1±0.5 | **83.0±0.1** |

Instruction-strict family averages move in parallel with prompt-strict (human 65.8±0.9 → cross 68.6±0.4 → same-family 73.9±0.7 → self 77.4±0.6). The ranking is not an artifact of one IFEval aggregation.

---

## 7. Act V — The SQuAD Counterpoint (and Agreement)

### 7.1 Exact Match and F1 matrices

**SQuAD EM (%; mean ± trial SD):**

| Target | Base | Human | Syn-Qwen-3B | Syn-Qwen-7B | Syn-Llama-3B | Syn-Llama-8B |
|---|---:|---:|---:|---:|---:|---:|
| Qwen-3B | 62.0±0.3 | 57.7±1.4 | **71.7±1.2** | 69.6±1.0 | 65.3±1.5 | 68.2±1.1 |
| Qwen-7B | 67.6±0.7 | 57.5±3.9 | 68.6±1.2 | **72.3±0.5** | 64.8±2.5 | 69.4±1.3 |
| Llama-3B | 43.8±0.7 | 54.9±2.5 | 59.5±0.8 | 63.5±1.4 | 52.4±2.0 | **65.4±0.8** |
| Llama-8B | 58.8±0.5 | 60.7±1.0 | 58.7† | 58.0±1.3 | 56.1±0.6 | **70.0±0.3** |

**SQuAD F1 (%; mean ± trial SD):**

| Target | Base | Human | Syn-Qwen-3B | Syn-Qwen-7B | Syn-Llama-3B | Syn-Llama-8B |
|---|---:|---:|---:|---:|---:|---:|
| Qwen-3B | 78.2±0.4 | 76.3±0.7 | **84.4±0.5** | 83.1±0.4 | 80.4±0.5 | 82.4±0.6 |
| Qwen-7B | 84.3±0.1 | 76.3±2.5 | 83.7±0.9 | **86.4±0.2** | 81.3±1.6 | 84.1±0.8 |
| Llama-3B | 67.8±0.5 | 74.1±1.3 | 77.1±0.4 | 80.2±1.0 | 73.7±1.2 | **82.9±0.5** |
| Llama-8B | 79.9±0.3 | 79.1±0.8 | 78.6† | 78.1±0.6 | 76.1±0.5 | **86.6±0.1** |

*† Legacy single-decoding cell (no trial SD).*

### 7.2 Where SQuAD agrees with IFEval

- Self (or near-self) synthetic data is best for Qwen-3B, Qwen-7B, and Llama-8B on both EM and F1.
- Human Dolly is weak for Qwen targets on SQuAD as well (F1 drops vs. base: 78.2±0.4 → 76.3±0.7 and 84.3±0.1 → 76.3±2.5).
- Family-level averages still rise from human → cross → same-family → self for F1 (76.5±1.3 → 80.3±0.8 → 81.4±0.6 → 82.8±0.5).

### 7.3 Where SQuAD adds a twist: Llama-3B prefers the larger sibling

For Llama-3B, **Syn-Llama-8B** wins SQuAD (EM 65.4±0.8 / F1 82.9±0.5), beating:

- self Syn-Llama-3B (52.4±2.0 / 73.7±1.2),
- human (54.9±2.5 / 74.1±1.3),
- and even strong cross-family Syn-Qwen-7B (63.5±1.4 / 80.2±1.0).

Interpretation with care: on extractive QA, the **quality/capacity of the generator** can outweigh pure self-identity, especially when the sibling is the larger same-family model. IFEval still preferred Llama-3B self-data (68.9±1.4 vs. 67.9±0.9 for Syn-Llama-8B), so the two benchmarks are aligned on “same-family is good” but not identical on “self vs. larger sibling.”

### 7.4 Decoding variability

IFEval trial SDs in the main matrix are typically small (~0.1–2.4 points). Several human SQuAD runs are noisier (e.g., Qwen-7B human F1 76.3±2.5; EM 57.5±3.9). That supports reporting means with SDs, but still does not replace multi-seed training.

---

## 8. Act VI — Family-Level Synthesis

Pooling the 20 primary fine-tuned conditions. Each cell is the **mean of condition means ± mean of those conditions’ trial SDs** (a descriptive summary of decoding noise, not a between-condition SEM):

| Source relationship | IFEval prompt strict | IFEval inst strict | SQuAD EM | SQuAD F1 |
|---|---:|---:|---:|---:|
| Human Dolly | 54.6±1.2 | 65.8±0.9 | 57.7±2.2 | 76.5±1.3 |
| Cross-family synthetic | 58.9±0.8 | 68.6±0.4 | 63.4±1.4 | 80.3±0.8 |
| Other same-family synthetic | 65.2±0.7 | 73.9±0.7 | 64.9±0.9 | 81.4±0.6 |
| Self synthetic | **69.1±0.7** | **77.4±0.6** | **66.6±1.0** | **82.8±0.5** |

The ordering is monotonic on average for both IFEval metrics and SQuAD F1:

> **human < cross-family < same-family < self**

Self exceeds cross-family by **~10.2** IFEval prompt-strict points on average. This is the proposal’s intended scientific punchline in quantitative form: **compatibility dominates the human/synthetic label.**

---

## 9. Act VII — Ablations as Stress Tests

### 9.1 Contamination: mostly a null result, usefully so

Human-clean IFEval prompt-strict (%; mean ± trial SD):

| Target | Original | Clean | Δ (mean) |
|---|---:|---:|---:|
| Llama-3B | 53.7±1.6 | 49.7±1.4 | −4.0 |
| Llama-8B | 60.6±0.9 | 61.6±1.6 | +0.9 |
| Qwen-3B | 48.8±1.6 | 49.5±1.0 | +0.7 |
| Qwen-7B | 55.2±0.7 | 56.1±0.4 | +0.9 |

Because only two human examples were replaced, and because some clean runs changed GPU/step schedule, these deltas are **not** a clean causal estimate of removing contamination. The scientifically safe claim is narrower:

- direct IFEval overlap in synthetic sets was **negligible (0 flagged)**;
- human overlap was **tiny (0.1%)**;
- the main matrix is unlikely to be an artifact of literal IFEval prompt leakage in the synthetic data.

### 9.2 Mixtures: a smooth climb toward self-synthetic

**IFEval prompt-strict vs. % self-synthetic (%; mean ± trial SD):**

| Target | 0% (human) | 25% | 50% | 75% | 100% self |
|---|---:|---:|---:|---:|---:|
| Qwen-3B | 48.8±1.6 | 55.1±0.8 | 57.6±1.2 | 59.5±0.7 | 61.0±1.3 |
| Llama-3B | 53.7±1.6 | 64.1±0.4 | 67.2±0.4 | 67.9±0.6 | 68.9±1.4 |

Both curves are monotone. For Llama-3B, most of the gain appears by 25–50% synthetic; for Qwen-3B the climb is steadier. This is consistent with self-data carrying the useful signal.

**Caveat (precision):** mixture midpoints used the later 96-step / two-GPU setup, while some 0%/100% 3B main counterparts used 48 steps / one GPU. Treat the shape as informative, not as a fully de-confounded dose–response curve.

**SQuAD nuance in mixtures:** Qwen-3B mixtures improve SQuAD as synthetic share rises (F1 76.3±0.7 → 80.1±0.6 → 81.0±0.1 → 82.5±0.1 → 84.4±0.5). Llama-3B mixtures are flatter/slightly down on SQuAD (74.1±1.3 → 73.6±1.3 → 73.0±1.3 → 71.7±0.8, with self 73.7±1.2) while IFEval rises—another reminder that constraint following and extractive QA are not the same objective.

---

## 10. Discussion — What the Story Means

### 10.1 Rejecting the simple moral

The simple moral would be: “Always prefer human data.” These results reject that moral **in this controlled 2,000-example LoRA setting**. Synthetic data is usually stronger than Dolly human data on both IFEval and SQuAD, and the strongest pattern is **source–target family match**, with self-generation best on average.

### 10.2 A plausible mechanism (interpretation, not proven)

Same-family / self data likely preserves:

- response length and formatting habits compatible with the target;
- solution patterns the target already approximates;
- category-conditioned answer styles closer to the target’s instruction-tuned prior.

Cross-family data asks the target to imitate a foreign output distribution. For Llama targets, that imitation appears especially costly on IFEval.

### 10.3 Qualitative look: human vs. three generators in the same domains

The quantitative matrix says *who* writes the data matters. Looking at actual training rows makes that claim tangible. Below are real examples from the 2,000-example sets. Synthetic instructions are intentionally novel relative to Dolly (ROUGE-filtered), but they share the same category / task type.

#### Domain A — Brainstorming lists

| Source | Instruction (abridged) | Response style |
|---|---|---|
| **Human Dolly** | Give me a list of 10 books on building better habits. | Numbered list of **real** titles/authors (*Atomic Habits*, *Tiny Habits*, …). Concrete, culturally grounded, moderate length. |
| **Syn-Qwen-3B** | Brainstorm unique pet names for a fictional magical creature. | Short invented name list: *Blinkwing, Sparklefur, Moonwhisper, Flamepaw, …* — telegraphic, one token-ish item per line. |
| **Syn-Qwen-7B** | Ideas for unique birthday party themes for a 10-year-old. | Clean 1–10 enumeration: *Space Odyssey, Medieval Fantasy, Under the Sea Adventure, …* — tidy “assistant checklist” format. |
| **Syn-Llama-8B** | Names for a new SF literary award for emerging writers. | Long ornamental list: *Aurora Rising Award, Cosmic Quill Prize, Interstellar Inkwell Award, Quantum Quill Prize, …* — denser compounds, more items. |

**Reading the contrast.** All four are “give me a list” brainstorming. Humans supply factual/cultural content; the three generators supply fluent invented content in a highly regular list layout. Among generators, Llama-8B is more verbose and morphologically elaborate than Qwen-3B’s short name dump. A Llama target trained on Llama-8B brainstorming therefore practices a different completion length and naming register than one trained on Dolly or on Qwen-3B lists—even though the *category label* is identical.

#### Domain B — Closed QA from a passage

| Source | Task | Answer (abridged) |
|---|---|---|
| **Human Dolly** | From a spider-species blurb: *What specie is the Anachemmis sober?* | *“Anachemmis sober is part of the family of spiders of the species of false wolf.”* — short, but loosely paraphrased / slightly awkward vs. the passage. |
| **Syn-Qwen-3B** | From a crane paragraph: primary function on a construction site? | *“The primary function of a crane … is to lift, lower, and move materials and heavy objects.”* — restates the question stem, copies the key span. |
| **Syn-Qwen-7B** | From a *Turandot* paragraph: composer and premiere year? | *“Giacomo Puccini composed … first performed in 1926.”* — packs both requested facts into one fluent sentence. |
| **Syn-Llama-8B** | From an authors paragraph: relationship + co-authored title? | *“They are co-authors, and the title … is ‘The Partner’.”* — explicit multi-part answer matching the multi-part question. |

**Reading the contrast.** Human closed-QA answers in Dolly are heterogeneous: some are crisp spans, others are imperfect paraphrases. The three synthetic generators more consistently produce **instruction-tuned extractive prose**—question echo + fact packing—which resembles how Qwen/Llama chat models already answer and how SQuAD-style scoring (after normalization) tends to reward. That does not mean synthetic closed QA is always factually perfect; it means the *response format* is more homogeneous and model-like than the human set.

#### Why this belongs in the discussion

These examples support the compatibility interpretation without overclaiming mechanism:

1. **Same domain ≠ same answer distribution.** Category matching equalizes topic mix; it does not equalize verbosity, list density, or extractive faithfulness.
2. **Synthetic answers look more “native” to modern instruct models** than many Dolly answers do—helpful for IFEval-style obedience and for short QA formatting.
3. **Generators are not interchangeable.** Qwen-3B vs. Qwen-7B vs. Llama-8B differ in length and ornamentation even inside brainstorming; transferring Llama-8B’s ornate lists onto a Qwen target (or vice versa) is a larger style shift than self-training.

Full strings live in `data/dolly/human_2000.jsonl` and `data/synthetic/<generator>/synthetic_2000.jsonl` for auditing.

### 10.4 Why bases often beat human-tuned adapters

Instruction tuning is not monotonically helpful. A small heterogeneous Dolly set, three epochs, and a relatively high LoRA LR can move the model toward generic helpful answers and away from IFEval’s brittle constraints. Synthetic self-data may look strong partly because it is closer to the model’s native conversational manifold.

### 10.5 Practical takeaway for practitioners

If the goal is cheap instruction adaptation of an open model:

1. Prefer **generator–target family match** over “any strong generator.”
2. Prefer **self-generated** data when feasible.
3. Do not assume a small human generalist set will improve constraint-heavy metrics.
4. Evaluate with more than one objective (IFEval ≠ SQuAD).

---

## 11. Limitations (Read These Before Over-Claiming)

1. **One training seed.** Decoding SDs ≠ training-seed uncertainty.
2. **Optimization confounding in some ablations.** Main matrix source comparisons are strongest; clean/mixture schedule differences weaken causal ablation claims.
3. **Narrow evaluation scope.** No safety, preference, long-form writing, or open-world factuality beyond SQuAD context.
4. **SQuAD subset.** Fixed 1,000 answerable examples (seed 2027), not full validation.
5. **Legacy cell.** `llama8b__syn-qwen3b__s42` lacks three-trial SDs.
6. **Synthetic provenance.** Human instruction seeds scaffold domains; answers are fully synthetic.
7. **Proposal vs. executed uncertainty plan.** The proposal sketched multi-seed repeats for key conditions; the executed full config set `extra_seeds: []` / `multi_seed: false` and estimated uncertainty from repeated inference instead. Report that change honestly.

---

## 12. Concise Conclusion

In this controlled 2,000-example LoRA study, synthetic instruction data was competitive with—and usually stronger than—human Dolly data on IFEval and answerable SQuAD. The advantage was largest when the generator and target belonged to the same model family, with self-generated data providing the strongest average results. The decisive scientific claim is therefore not “synthetic beats human,” but:

> **Who writes the instructions matters—especially whether the writer and the learner share a model family.**

These findings remain preliminary because they use one fine-tuning seed and decoding-level uncertainty only.

---

## 13. Reproducibility Map

| Artifact | Path |
|---|---|
| Config | `configs/full.yaml` |
| Pipeline driver | `run_all.sh` / `run_all_seed_42.sh` |
| IFEval JSON | `results/eval/<run_id>.json` |
| IFEval trial responses | `results/eval/<run_id>.trial{1,2,3}.responses.jsonl` |
| SQuAD JSON | `results/squad_v2/<run_id>.json` |
| Aggregated tables | `results/tables/*.csv` |
| Hypothesis checks | `results/tables/hypothesis_tests.json` |
| Human-readable summary | `results/summary.md` |
| Contamination audit | `results/contamination/report.json` |
| Training metadata | `runs/<run_id>/train_summary.json` |
| Figures | `results/figures/fig1_*.png` … `fig4_*.png` |

---

# Presentation Q/A — Code Details

*Use this section to answer “how did the code actually do that?” questions during the presentation.*

---

### Q1. What is the end-to-end pipeline, step by step?

**A.** `run_all.sh` runs numbered scripts in order:

| Step | Script | Purpose |
|---|---|---|
| 0 | `scripts/00_check_env.py` | Packages, GPUs, HF token, IFEval checkers |
| 1 | `scripts/01_prepare_data.py` | Dolly seeds / human-2000 / spare / IFEval download |
| 2 | `scripts/02_generate_synthetic.py` | Two-stage synthetic data per generator |
| 3 | `scripts/03_contamination_check.py` | Flag/replace IFEval overlaps |
| 4 | `scripts/04_build_mixtures.py` | 25/50/75% mixtures for 3B targets |
| 5 | `scripts/05_build_run_manifest.py` | Enumerate training/eval runs |
| 6 | `scripts/06_finetune.py` | LoRA SFT for one manifest row |
| 7 | `scripts/07_eval_ifeval.py` (+ SQuAD helper) | Repeated-sampling evaluation |
| 8 | `scripts/08_aggregate_results.py` | Tables, figures, `summary.md`, H1/H2 |

Shared library code lives in `synthhuman/` (`prompts.py`, `text_filters.py`, `generation.py`, `chat_format.py`, `ifeval_scoring.py`, `squad_eval.py`, `config.py`, `io_utils.py`).

---

### Q2. How is the two-stage synthetic prompt constructed?

**A.** In `synthhuman/prompts.py`:

- `build_instruction_messages(demos, category)` shows **instruction-only** seed demos (`format_instruction_demo`), never human answers. It asks for one new same-category task with exact `Instruction:` / `Input:` fields. Categories that need context (`closed_qa`, `information_extraction`, `summarization`) must write a real passage; others must write `<noinput>`.
- After acceptance, `build_answer_messages(instruction, input, category)` asks for a direct answer with no “Output:” label and no meta talk about data generation.
- `parse_instruction_generation` uses regexes robust to optional markdown bolding and stops at the next `Example`/`Instruction` boundary.

---

### Q3. How does ROUGE-L deduplication stay exact but fast?

**A.** `synthhuman/text_filters.py` implements `RougeLDeduper`:

- Tokenization matches `rouge_score` defaults (lowercase, keep `[a-z0-9]`).
- ROUGE-L F1 uses LCS length.
- A cheap upper bound skips most pairs:  
  \(\mathrm{LCS}(a,b) \le |\mathrm{multiset\text{-}intersection}(a,b)|\)  
  so full LCS runs only when the bound exceeds the 0.7 threshold.
- Heuristics also reject too-short/too-long instructions, multimedia keywords, “Write a program…”, punctuation-leading, and non-ASCII-leading instructions (Self-Instruct-style).

---

### Q4. How is assistant-only loss implemented?

**A.** `synthhuman/chat_format.py::tokenize_example`:

1. Build chat messages via `build_sft_messages`.
2. Tokenize prompt (`messages[:-1]` + generation prompt) and full conversation.
3. Set `labels = [-100] * n_prompt + response_token_ids`.
4. Truncate to `max_seq_len` (2048).
5. `template_sanity_check` verifies the supervised decoded text contains the answer (“Hello!”) and not the user instruction (“Say hello.”).

---

### Q5. How are LoRA adapters attached and saved?

**A.** `scripts/06_finetune.py::add_lora_adapters`:

- Uses PEFT `LoraConfig` with `TaskType.CAUSAL_LM`, `bias="none"`.
- Rank 16, alpha 32, dropout 0.05.
- Targets attention + MLP projections listed in YAML.
- Calls `model.enable_input_require_grads()` when available (needed with gradient checkpointing).
- Saves **only** `PeftModel.save_pretrained(...)` + tokenizer; `save_strategy="no"` so Trainer does not keep intermediate checkpoints.
- Trainable fraction example: ~30M / ~3.1B ≈ 1% for Qwen-3B.

---

### Q6. How is global batch size 64 realized on one vs. two GPUs?

**A.** In `06_finetune.py`:

```text
grad_accum = global_batch_size // (per_device_batch_size * world_size)
```

With `per_device_batch_size=16`:

- 1 GPU → `grad_accum=4` → global 64;
- 2 GPUs → `grad_accum=2` → global 64.

If `global_batch_size` is not divisible by `per_device * world_size`, the script exits. This is why changing GPU count without adjusting accumulation can change **optimizer step count** for the same epoch setting—important when discussing mixture/clean confounds.

---

### Q7. Why merge LoRA before vLLM evaluation?

**A.** `07_eval_ifeval.py::merge_lora_for_vllm` loads the base model, attaches the adapter with PEFT, `merge_and_unload()`, writes a temporary directory, evaluates with normal vLLM kernels, then deletes the merge. Reason: vLLM 0.12’s LoRA Triton path did not compile reliably on the B200 stack. Mathematically, merged weights equal adapter+base for inference.

---

### Q8. How are the three evaluation trials aggregated?

**A.** Config keys: `evaluation.n_trials: 3`, `sampling_temperature: 0.7`, `sampling_top_p: 0.95`.

For each trial, generate responses, score IFEval (and SQuAD), store `*.trial{k}.responses.jsonl`. Final JSON stores:

- `metrics`: mean over trials;
- `metrics_std`: sample SD over trials;
- `evaluation_protocol`: `{n_trials, temperature, top_p}` so reruns skip only when the protocol matches.

---

### Q9. How does SQuAD scoring work in code?

**A.** `synthhuman/squad_eval.py`:

- Loads `rajpurkar/squad_v2` validation;
- Keeps only answerable rows (`answers.text` non-empty);
- Samples 1,000 with `Random(2027)`;
- Prompts: “Answer using only the provided context… short answer”;
- Normalizes predictions/answers (lowercase, remove punctuation, remove a/an/the);
- EM = exact normalized match against any gold answer;
- F1 = max token overlap F1 against gold answers;
- Repeats for `n_trials` with seeds `seed, seed+1, seed+2`.

---

### Q10. How is contamination detected?

**A.** `scripts/03_contamination_check.py` class `IFEvalMatcher`:

1. Exact normalized string match;
2. Shared word 13-gram index lookup;
3. ROUGE-L ≥ 0.7 via the same deduper used in generation.

It checks both `instruction` and `instruction+input`. Cleaning replaces flagged IDs from spare pools with category preference and a seeded RNG.

---

### Q11. How are mixtures constructed so categories stay balanced?

**A.** `04_build_mixtures.py` groups human and self-synthetic examples by category. For fraction \(f\), it chooses approximately \(f \cdot N\) synthetic examples using largest-remainder allocation across categories so the **total** synthetic count is exact and the category histogram stays aligned with the human set. Output keys look like `mix-qwen3b-50`.

---

### Q12. How are H1/H2 checked automatically?

**A.** `scripts/08_aggregate_results.py` builds the main matrix, classifies each cell as `human` / `self` / `same_family` / `cross_family` via `relation()`, then writes `results/tables/hypothesis_tests.json`.

- **H1 not supported** if every target is worse under *every* synthetic source than under human.
- **H2 not supported** if cross-family mean ≥ same-family mean for too many targets (proposal threshold: ≥ 3 of 4).

In the completed seed-42 study, both H1 and H2 remain supported under these decision rules for prompt-strict and instruction-strict.

---

### Q13. What does a `run_id` mean?

**A.** Pattern: `<target>__<data_key>__s<seed>`

Examples:

- `qwen7b__human__s42`
- `llama3b__syn-qwen7b__s42`
- `llama8b__syn-llama8b__s42` (self)
- `qwen3b__mix-qwen3b-75__s42`
- `llama3b__human-clean__s42`
- `qwen3b__base` (no fine-tuning)

Data keys: `human`, `syn-<gen>`, `*-clean`, `mix-<target>-<pct>`, `base`.

---

### Q14. How is the pipeline resumable / storage-safe?

**A.**

- Markers: `data/.../.done`, `runs/<id>/.train_done`, existing eval JSON with matching protocol.
- `KEEP_CHECKPOINTS=1` (default here) keeps final adapters only—not optimizer states.
- For temporary merged eval models, directories are deleted after scoring.
- `train_and_eval_one.sh` trains → evaluates → can clean intermediates for one manifest row.
- Re-launching `./run_all.sh` skips finished work unless `--force`.

---

### Q15. Where are generation backends abstracted?

**A.** `synthhuman/generation.py::make_backend` supports:

- `vllm` — primary path for generation and evaluation;
- `hf` — Transformers generate, slower fallback;
- `mock` — offline plumbing tests.

Training itself uses Hugging Face `Trainer` + PEFT, not vLLM.

---

### Q16. What should I say if asked “Did you full fine-tune?”

**A.** No. This repository is the **LoRA edition**. Base weights stay frozen; only low-rank adapters train. That differs from a full-FT sibling project conceptually, but preserves the same data matrix, IFEval/SQuAD protocol, contamination, mixtures, and aggregation story.

---

### Q17. What are the most likely “gotcha” questions about fairness?

**A.** Be ready to say:

1. Category distributions were matched (stratified Dolly + synthetic quotas).
2. Dataset size was matched (2,000).
3. Hyperparameters were matched per target across data sources.
4. Uncertainty is decoding-level, not multi-seed training.
5. Some ablation runs differ in realized step/GPU count—main matrix is the cleanest comparison.
6. Synthetic answers are model-written; only instruction *seeds* are human.
7. Human Dolly hurting IFEval is a protocol outcome, not a universal indictment of human data.

---

### Q18. Which files should I open live during a demo?

**A.** A clean demo path:

1. `configs/full.yaml` — show models, LoRA, eval trials.
2. `synthhuman/prompts.py` — show instruction-only demos.
3. `data/synthetic/qwen3b/stats.json` — acceptance/rejection stats (if present).
4. `results/tables/main_matrix_prompt_strict.csv` — the IFEval matrix.
5. `results/tables/hypothesis_tests.json` — H1/H2.
6. `runs/qwen3b__syn-qwen3b__s42/train_summary.json` — concrete LoRA training metadata.
7. `results/figures/fig1_generator_target_matrix.png` — visual punchline.

---

### Q19. Approximate compute for the completed study?

**A.** From `results/summary.md`: about **1.6 hours** wall-clock training (~**2.7 GPU-hours**) over 39 trained runs on NVIDIA B200 hardware for this LoRA configuration—much lighter than full fine-tuning would have been for the same matrix.

---

### Q20. One-sentence code-level summary of the scientific claim?

**A.** The codebase materializes a factorial generator×target LoRA matrix with matched 2,000-example datasets and official IFEval/SQuAD scoring; the aggregated metrics show that **self/same-family synthetic sources outperform human Dolly and cross-family sources on average**, so the implementation’s central abstraction—tagging each run by `relation ∈ {human, self, same_family, cross_family}`—is also the central scientific result.
