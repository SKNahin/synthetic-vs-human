# Does It Matter Who Writes the Instructions? — LoRA Edition
### Synthetic vs. Human Instruction Data Across Model Families (Qwen2.5 / Llama 3) — CIS 6930

This is a storage-efficient, separate version of the experiment. It preserves
the same data, matrix, IFEval, contamination, mixture, and aggregation workflow
as the main project, but uses **LoRA adapter fine-tuning** instead of full
fine-tuning. Base-model weights are frozen. Each completed run retains only its
final LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`) and the
tokenizer; optimizer states, scheduler state, and intermediate checkpoints are
never saved. `KEEP_CHECKPOINTS` defaults to `1` in this repository.

A complete, runnable implementation of the project proposal:

* **Two-stage synthetic data generation** with **vLLM** for all four generators
  (Qwen2.5-3B/7B-Instruct, Llama-3.2-3B / 3.1-8B-Instruct): compact instruction-only human seed
  demonstrations generate a novel task first; an answer is generated only after that task passes
  category, heuristic, and ROUGE-L > 0.7 de-duplication checks. This produces 2,000 valid examples per generator.
* A **size-matched human-written set** (2,000 Dolly-15K examples) + 100 seed examples.
* **LoRA adapter fine-tuning** (HF Transformers, DeepSpeed ZeRO-2 for 7B/8B) of every target on every
  dataset → the **4 × 4 generator–target matrix + 4 human baselines = 20 runs**, identical
  hyper-parameters per target (2 epochs, batch 16, ≈ 250 steps).
* **IFEval** evaluation (Zhou et al., 2023) with **vLLM** generation and the **official
  google-research checkers** (strict + loose, prompt- and instruction-level accuracy).
* **Ablation 1 – contamination check** (exact / ROUGE-L / 13-gram overlap with IFEval prompts,
  contaminated examples replaced from a spare pool, 12 re-runs on key conditions).
* **Ablation 2 – human/synthetic mixtures** (25/50/75 % for the two 3B targets, 3 seeds = 18 runs).
* **Multi-seed repeats** of the 12 key conditions (seeds 42/43/44) with mean ± std.
* Automatic **tables, figures, and a `summary.md`** that applies the two pre-registered decision
  rules from Section 5 of the proposal.
* The proposal's **single-GPU fallback** (`configs/fallback.yaml`, < 2 h) and a **smoke test**.

---

## 1. Repository layout

```
synth-vs-human/
├── run_all.sh                     # ← runs everything, step by step, resumable
├── README.md
├── requirements.txt
├── configs/
│   ├── full.yaml                  # the full 4x4 study (≈ 75 GPU-h budget)
│   ├── fallback.yaml              # single-GPU < 2 h fallback from the proposal
│   ├── smoke.yaml                 # tiny end-to-end test (Qwen2.5-0.5B)
│   └── deepspeed/{zero3,zero3_offload,zero2_offload}.json
├── scripts/                       # one script per pipeline step
│   ├── 00_check_env.py            # packages, GPUs, HF token, IFEval checker
│   ├── 01_prepare_data.py         # Dolly seeds / human-2000 / spare pool, IFEval download
│   ├── 02_generate_synthetic.py   # two-stage instruction/answer generation with vLLM
│   ├── 03_contamination_check.py  # Ablation 1 data: flag + replace IFEval overlaps
│   ├── 04_build_mixtures.py       # Ablation 2 data: 25/50/75 % mixtures
│   ├── 05_build_run_manifest.py   # enumerates the 74 training runs
│   ├── 06_finetune.py             # LoRA adapter fine-tuning (HF Trainer / DeepSpeed)
│   ├── 07_eval_ifeval.py          # vLLM generation + official IFEval scoring
│   ├── 08_aggregate_results.py    # tables, figures, summary.md, hypothesis checks
│   ├── train_and_eval_one.sh      # train → eval → delete weights, for one manifest row
│   ├── fetch_official_ifeval.sh   # downloads google-research/instruction_following_eval
│   └── make_tiny_model.py         # random 0.15M-param chat model for CPU tests
├── synthhuman/                    # shared library
│   ├── config.py                  # YAML config + path helpers
│   ├── prompts.py                 # two-stage prompt builders / parsers, SFT format
│   ├── text_filters.py            # heuristics + fast exact ROUGE-L de-dup + n-grams
│   ├── generation.py              # vLLM / HF / mock generation backends
│   ├── chat_format.py             # chat-template tokenisation, assistant-only loss mask
│   ├── ifeval_scoring.py          # strict/loose scoring with the official checkers
│   └── io_utils.py
├── tests/                         # pytest unit tests, offline fixtures, tests/offline_smoke.sh
└── third_party/                   # official IFEval code is fetched here (not committed)
```

Produced at run time (all git-ignored): `data/` (datasets), `runs/` (checkpoints + training
logs), `results/` (every IFEval result, tables, figures, `summary.md`, logs).

---

## 2. Installation

```bash
git clone <this repo> synth-vs-human && cd synth-vs-human
python -m venv .venv && source .venv/bin/activate        # or: conda create -n svh python=3.11

# 1) vLLM first - it pins the matching torch / transformers versions
pip install vllm                                         # CUDA 12.x wheels; see https://docs.vllm.ai

# 2) everything else
pip install -r requirements.txt

# 3) official IFEval evaluator (google-research, Apache-2.0) + nltk punkt data
bash scripts/fetch_official_ifeval.sh

# 4) Hugging Face access (Llama checkpoints are gated - accept the licence on the Hub first)
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxx           # or: huggingface-cli login
# `run_all.sh` defaults this to ./hf_cache, so downloads stay in the project.
# Override it only if you prefer another high-capacity location.
export HF_HOME=/path/with/space/hf_cache              # optional: models are 6-16 GB each

# 5) check everything
python scripts/00_check_env.py --config configs/full.yaml --check_models
```

Optional: `pip install flash-attn --no-build-isolation` (faster training; auto-detected),
`pip install bitsandbytes` (8-bit AdamW for smaller GPUs), `pip install deepspeed` is already in
`requirements.txt` and is needed only for the 7B/8B targets.

### Hardware

| Config | GPUs | Memory | Wall-clock (approx.) |
|---|---|---|---|
| `full.yaml` | 1 × 80 GB for 3B targets, **2 × 80 GB** for 7B/8B targets | A100/H100 80 GB | ≈ 75 GPU-hours total (proposal budget) |
| `fallback.yaml` | 1 × 24–40 GB | | < 2 hours |
| `smoke.yaml` | 1 × 16 GB (or CPU with `--backend hf`) | | 5–15 min |

Full fine-tuning keeps fp32 master weights + AdamW states (≈ 16 bytes/param). 3B → ≈ 48 GB +
activations (fits an 80 GB card; see §7 for 40 GB cards). 7B/8B → ZeRO-3 over 2 GPUs
(`configs/deepspeed/zero3.json`; use `zero3_offload.json` if you hit OOM).

---

## 3. Run everything with one command

```bash
./run_all.sh                                   # full study, configs/full.yaml
./run_all.sh --config configs/fallback.yaml    # single-GPU fallback from the proposal
./run_all.sh --config configs/smoke.yaml       # smoke test first! (a few minutes)
```

`run_all.sh` executes steps 0–8 below in order, writes a log to `results/logs/`, and stores
**all final results** in `results/`:

```
results/
├── summary.md                       # ← headline tables + the two hypothesis checks
├── tables/
│   ├── all_runs.csv                 # every evaluated run with all 4 IFEval metrics
│   ├── main_matrix_prompt_strict.csv (+ inst_strict, prompt_loose, inst_loose)
│   ├── main_matrix_delta_vs_human_*.csv
│   ├── key_conditions_seed_summary.csv   # mean/std over seeds
│   ├── contamination_ablation.csv
│   ├── mixture_ablation.csv
│   ├── compute_summary.csv          # sec/step and runtime per run
│   └── hypothesis_tests.json
├── figures/fig1_generator_target_matrix.png, fig2_bars_by_target.png,
│           fig3_mixture_curves.png, fig4_all_metrics.png
├── eval/<run_id>.json               # per-run IFEval metrics (+ per-prompt results)
├── eval/<run_id>.responses.jsonl    # the generated responses
├── contamination/report.json        # flagged examples per dataset
└── run_manifest.jsonl               # the list of runs that was executed
```

Everything is **idempotent / resumable**: each step and each training run leaves a marker
(`.done`, `.train_done`, `results/eval/<run_id>.json`) and is skipped on re-launch, so after a
crash or a SLURM time-out just run the same command again. Use `--force` to redo steps.

Useful flags / environment variables:

| | |
|---|---|
| `--groups main,seeds` | run only some run groups (`main`, `contam`, `seeds`, `mixture`) |
| `--backend hf` | no vLLM (slow; for CPU smoke tests) |
| `KEEP_CHECKPOINTS=1` | keep final LoRA adapters (the default); no optimizer or intermediate state is retained |
| `HF_HOME=/path/to/cache` | optional override; by default `run_all.sh` uses `./hf_cache/` |
| `CUDA_VISIBLE_DEVICES=0,1` | GPUs to use |
| `TORCHRUN_ARGS="--master_port 29600"` | extra `torchrun` args for the multi-GPU runs |

### SLURM example (HiPerGator / GAIVI)

```bash
#!/bin/bash
#SBATCH --job-name=synth-vs-human --gpus=2 --mem=160G --cpus-per-task=16 --time=48:00:00
module load conda cuda/12.4; conda activate svh
export HF_TOKEN=...; export HF_HOME=/blue/<group>/<user>/hf_cache
cd /blue/<group>/<user>/synth-vs-human
./run_all.sh --config configs/full.yaml      # re-submit the same job if it times out: it resumes
```

---

## 4. Step-by-step (what `run_all.sh` does, and how to run each piece yourself)

All scripts take `--config <yaml>` and `--force`. Replace `configs/full.yaml` with
`configs/fallback.yaml` or `configs/smoke.yaml` as needed.

**Step 0 – environment**
```bash
bash scripts/fetch_official_ifeval.sh
python scripts/00_check_env.py --config configs/full.yaml --check_models
```

**Step 1 – data** (Dolly-15K → 100 seeds, 2,000 human examples, spare pool; IFEval 541 prompts)
```bash
python scripts/01_prepare_data.py --config configs/full.yaml
# -> data/dolly/{seeds.jsonl, human_2000.jsonl, human_spare.jsonl, category_distribution.json}
# -> data/ifeval/input_data.jsonl
```
Seeds are stratified over Dolly's 8 categories (≥ 8 per category, short enough to serve as
demonstrations); the human set is a disjoint stratified sample so its category distribution
matches Dolly. Everything is seeded (`seed: 42`).

**Step 2 – synthetic data, one generator at a time (vLLM)**
```bash
for G in qwen3b qwen7b llama3b llama8b; do
  python scripts/02_generate_synthetic.py --config configs/full.yaml --generator $G
done
# -> data/synthetic/<gen>/{synthetic_2000.jsonl, spare.jsonl, raw_generations.jsonl, stats.json, summary.json}
```
Each instruction-generation prompt shows four human-written seed instructions from one category;
their answers are never shown. It asks for a substantially different task and topic, then applies
the format, heuristic, and ROUGE-L > 0.7 checks to that task. Only accepted tasks are sent in a
second batched request to generate an answer. Per-category quotas follow the human set's
distribution, and generation continues until 2,000 + 15 % spare valid examples exist.
`stats.json` records every rejection reason; `raw_generations.jsonl` retains both the instruction
and answer generations for auditing. The script is resumable (`accepted_all.jsonl`). A previous
one-stage partial run must be restarted with `--force` so its data are not mixed with this protocol.

**Step 3 – contamination check (Ablation 1 data)**
```bash
python scripts/03_contamination_check.py --config configs/full.yaml
# -> data/clean/{human-clean, syn-<gen>-clean}.jsonl ; results/contamination/report.json
```
Flags training examples that exactly match an IFEval prompt, have ROUGE-L ≥ 0.7 with one, or share a
13-gram with one; replaces them with clean spare examples of the same category.

**Step 4 – mixtures (Ablation 2 data)**
```bash
python scripts/04_build_mixtures.py --config configs/full.yaml
# -> data/mixtures/mix-{qwen3b,llama3b}-{25,50,75}.jsonl
```

**Step 5 – run manifest**
```bash
python scripts/05_build_run_manifest.py --config configs/full.yaml
# -> results/run_manifest.jsonl : 20 main + 12 contam + 24 seeds + 18 mixture = 74 runs
```

**Step 6 – baselines (original models, no fine-tuning)**
```bash
python scripts/07_eval_ifeval.py --config configs/full.yaml --model Qwen/Qwen2.5-3B-Instruct --run_id qwen3b__base
```

**Step 7 – LoRA fine-tune + evaluate one run** (what `run_all.sh` loops over)
```bash
# 3B target, single GPU
python scripts/06_finetune.py --config configs/full.yaml --model Qwen/Qwen2.5-3B-Instruct \
       --data data/dolly/human_2000.jsonl --run_id qwen3b__human__s42 --seed 42
python scripts/07_eval_ifeval.py --config configs/full.yaml --model Qwen/Qwen2.5-3B-Instruct \
       --lora_adapter runs/qwen3b__human__s42/model --run_id qwen3b__human__s42

# 8B target, 2 GPUs with DeepSpeed ZeRO-3
torchrun --nproc_per_node 2 scripts/06_finetune.py --config configs/full.yaml \
       --model meta-llama/Llama-3.1-8B-Instruct --data data/synthetic/qwen7b/synthetic_2000.jsonl \
       --run_id llama8b__syn-qwen7b__s42 --seed 42 --deepspeed configs/deepspeed/zero3.json

# or simply (train → eval → delete weights, skips finished work):
bash scripts/train_and_eval_one.sh configs/full.yaml llama8b__syn-qwen7b__s42 meta-llama/Llama-3.1-8B-Instruct \
       data/synthetic/qwen7b/synthetic_2000.jsonl 42 2 2 configs/deepspeed/zero3.json ""
```
Run ids are `<target>__<data>__s<seed>`; data keys are `human`, `syn-<gen>`, `human-clean`,
`syn-<gen>-clean`, `mix-<target>-<pct>`.

**Step 8 – aggregate** (safe to run at any time, also on partial results)
```bash
python scripts/08_aggregate_results.py --config configs/full.yaml
cat results/summary.md
```

---

## 5. Experimental design → configuration

| Proposal | Config key (`configs/full.yaml`) |
|---|---|
| 4 generators × 4 targets, same model list | `generators`, `targets`, `models` |
| 100 seeds, 2,000 human, 2,000 synthetic per generator | `data.n_seed`, `data.n_human`, `data.n_synthetic` |
| 4 instruction-only demonstrations per prompt, ROUGE-L 0.7, length limits | `generation.demos_per_prompt`, `rouge_threshold`, `min_words`, `max_words` |
| 2 epochs, batch 16 (≈ 250 steps), identical settings per target | `training.*` |
| IFEval strict prompt/instruction accuracy | `evaluation.*` (loose is reported too) |
| Contamination ablation, 12 runs | `experiments.contamination_ablation`, `contamination.*` |
| 3 seeds for 12 key conditions | `seed`, `extra_seeds`, `experiments.multi_seed` |
| Mixtures 25/50/75 % on the 3B targets, 18 runs | `experiments.mixtures` |
| Single-GPU fallback | `configs/fallback.yaml` |

**Key conditions** (used for the contamination ablation and the seed repeats) are, for each target,
the human set plus the synthetic sets of all *same-family* generators (incl. the target itself):
4 targets × 3 = 12 conditions, which reproduces the run counts in the proposal's compute plan
(12 contamination runs, 24 extra-seed runs). Change `experiments.key_conditions` to `all` or
`self_plus_human` for other choices.

**Hypothesis checks** (`results/summary.md`, `tables/hypothesis_tests.json`) implement Section 5
literally: H1 is "not supported" if all four targets are worse with *every* synthetic set; H2 is
"not supported" if cross-family data performs ≥ same-family data for ≥ 3 of 4 targets.

**Contamination ablation when nothing is flagged.** If cleaning a dataset removes zero examples,
the "clean" dataset is byte-identical to the original; re-training would only measure GPU
non-determinism. By default (`contamination.rerun_if_identical: false`) such runs reuse the main
run's result and are marked `reused_original_run = True` in the tables. Set it to `true` to
re-train anyway.

---

## 6. Smoke test and offline tests

```bash
# tiny GPU smoke test of the whole pipeline (Qwen2.5-0.5B, 24 examples, 8 IFEval prompts)
./run_all.sh --config configs/smoke.yaml

# no vLLM available? use plain transformers
./run_all.sh --config configs/smoke.yaml --backend hf

# no GPU / no network at all: a tiny random model + fixture data + a mock generator
# exercise every script AND the real training loop through run_all.sh (~2-5 min on CPU)
bash tests/offline_smoke.sh          # -> results_offline/summary.md
pytest -q tests/                     # unit tests (filters, parser, ROUGE-L, manifest counts, IFEval scoring)
```

`--backend mock` needs no model at all and is only meant for testing the plumbing; `--backend hf`
runs real models with plain transformers; `vllm` (default) is what the experiments use.

---

## 7. Troubleshooting

* **OOM on a 3B target (40 GB GPU)** – use 8-bit AdamW (`pip install bitsandbytes`, then
  `training.optim: adamw_bnb_8bit`), or CPU-offload the optimizer with
  `training.deepspeed_small: configs/deepspeed/zero2_offload.json` (still single GPU), or
  lower `training.per_device_batch_size` (the global batch stays 16 via gradient accumulation).
* **OOM on 7B/8B** – `training.deepspeed_large: configs/deepspeed/zero3_offload.json` or
  `training.num_gpus_large: 4`.
* **vLLM OOM / "KV cache too small"** – lower `generation.gpu_memory_utilization` or
  `generation.max_model_len`; lower `generation.batch_size`.
* **Gated Llama models** – accept the licence on the model page, `export HF_TOKEN=...`.
* **`punkt_tab not found`** – `bash scripts/fetch_official_ifeval.sh` installs the NLTK data
  (falls back to a direct GitHub download if the NLTK downloader is blocked by a proxy).
* **GitHub unreachable from the cluster** – `pip install "lm_eval[ifeval]"`; the scorer then uses the
  identical IFEval checker code shipped inside lm-evaluation-harness.
* **Different vLLM / transformers versions** – the code uses only stable APIs
  (`LLM.generate` with `prompt_token_ids`, `SamplingParams`, `apply_chat_template`, `Trainer`).
  If `vllm` fails to import, `--backend hf` runs the same pipeline with plain transformers.
* **Disk** – 74 fine-tuned models would need ≈ 700 GB; weights are deleted after evaluation unless
  `KEEP_CHECKPOINTS=1`. Responses, metrics, and training logs are always kept.
* **Cross-check the IFEval numbers** with lm-evaluation-harness:
  `lm_eval --model vllm --model_args pretrained=<path> --tasks ifeval --apply_chat_template`
  (same checker code, same greedy decoding, 1280 max tokens).

---

## 8. References

1. Y. Wang et al. *Self-Instruct: Aligning Language Models with Self-Generated Instructions.* ACL 2023.
2. C. Zhou et al. *LIMA: Less Is More for Alignment.* NeurIPS 2023.
3. J. Zhou et al. *Instruction-Following Evaluation for Large Language Models.* arXiv:2311.07911, 2023 —
   evaluator: https://github.com/google-research/google-research/tree/master/instruction_following_eval
4. Databricks. *databricks-dolly-15k.* https://huggingface.co/datasets/databricks/databricks-dolly-15k
