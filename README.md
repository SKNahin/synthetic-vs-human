# Does It Matter Who Writes the Instructions?

LoRA fine-tuning study comparing Self-Instruct synthetic data against human-written instruction data (Dolly-15k) across Qwen2.5 (3B/7B) and Llama 3 (3.2-3B / 3.1-8B).

- **Data**: 100 Dolly-15k seed examples, 2,000 human examples, and 2,000 two-stage vLLM synthetic examples per generator.
- **Training**: LoRA adapters (`HF Transformers` + `DeepSpeed` ZeRO-2 for 7B/8B) across the 4x4 generator-target matrix, human baselines, contamination ablation, and 25/50/75% human-synthetic mixtures.
- **Evaluation**: Official `google-research` IFEval (strict & loose) and SQuAD v2.

## Repository Layout

```text
.
├── run_all.sh                  # End-to-end runner (idempotent; resumes from last completed step)
├── smoke_test.sh               # Fast end-to-end smoke test (< 10 min on 1 GPU)
├── requirements.txt
├── sitecustomize.py            # B200 vLLM-LoRA compatibility patch
├── configs/
│   ├── full.yaml               # Full 4x4 experiment + ablations
│   ├── fallback.yaml           # Single-GPU fallback
│   ├── smoke.yaml              # Quick pipeline smoke test
│   └── deepspeed/              # ZeRO configs
├── scripts/                    # Pipeline steps (00_check_env.py .. 09_save_progress_summary.py)
├── synthhuman/                 # Core library (config, prompts, filters, generation, scoring)
└── tests/                      # Unit tests and offline smoke test
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install vllm
pip install -r requirements.txt
bash scripts/fetch_official_ifeval.sh

export HF_TOKEN=hf_...          # required for gated Llama models
```

Check your environment before running:

```bash
python scripts/00_check_env.py --config configs/full.yaml --check_models
```

## Usage

```bash
./run_all.sh                              # run full study (configs/full.yaml)
./run_all.sh --seeds 42                   # run only seed-42 matrix
./run_all.sh --config configs/fallback.yaml
./run_all.sh --config configs/smoke.yaml
./run_all.sh --groups main,seeds          # subset of run groups
./run_all.sh --force                      # re-run completed steps
```

See `./run_all.sh --help` for all flags and environment variables (`HF_HOME`, `KEEP_CHECKPOINTS`, `CUDA_VISIBLE_DEVICES`, `TORCHRUN_ARGS`).

## Smoke Test (< 10 min) & Unit Tests

```bash
./smoke_test.sh                     # < 10 min single-GPU end-to-end test (writes results_smoke/summary.md)
./smoke_test.sh --offline           # offline smoke test with tiny random model and mock backend
pytest tests/test_pipeline_units.py
```

## Outputs

Runtime artifacts are git-ignored and written to `data/`, `runs/` (saved LoRA adapters), and `results/` (`summary.md`, `tables/`, `figures/`, `eval/`, `logs/`).
