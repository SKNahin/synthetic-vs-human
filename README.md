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
├── slurm/                      # HiPerGator Slurm job scripts (run_full.slurm, run_smoke.slurm)
├── synthhuman/                 # Core library (config, prompts, filters, generation, scoring)
└── tests/                      # Unit tests and offline smoke test
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.10-3.12
pip install vllm==0.12.0          # install vLLM first; it pins the matching torch build
pip install -r requirements.txt   # all versions pinned
bash scripts/fetch_official_ifeval.sh   # official IFEval checkers, pinned upstream commit

export HF_TOKEN=hf_...          # required for gated Llama models
```

Check your environment before running:

```bash
python scripts/00_check_env.py --config configs/full.yaml --check_models
```

## Reproducing the headline result

```bash
./run_all.sh --config configs/full.yaml
```

This trains the 4×4 generator-target matrix, the human baselines and both ablations, then writes
`results/summary.md` and `results/tables/` (committed in this repository). The headline numbers in the report
(IFEval prompt-level strict accuracy, %, mean ± std over 3 sampling trials, training seed 42):

| Target | Base | Dolly-15K (human) | Self-generated |
| --- | --- | --- | --- |
| Qwen2.5-3B-Instruct | 59.0 ± 0.4 | 48.8 ± 1.6 | 61.0 ± 1.3 |
| Qwen2.5-7B-Instruct | 70.9 ± 0.9 | 55.2 ± 0.7 | 70.4 ± 0.1 |
| Llama-3.2-3B-Instruct | 68.1 ± 0.1 | 53.7 ± 1.6 | 68.9 ± 1.4 |
| Llama-3.1-8B-Instruct | 72.8 ± 0.3 | 60.6 ± 0.9 | 76.3 ± 0.1 |

The full study ran on NVIDIA B200 GPUs; `configs/fallback.yaml` is the single-GPU variant.

## Usage

```bash
./run_all.sh                              # run full study (configs/full.yaml)
./run_all.sh --seeds 42                   # run only seed-42 matrix
./run_all.sh --config configs/fallback.yaml
./run_all.sh --config configs/smoke.yaml
./run_all.sh --groups main,seeds          # subset of run groups
./run_all.sh --force                      # re-run completed steps
sbatch slurm/run_full.slurm               # submit full study on HiPerGator (2x B200)
sbatch slurm/run_smoke.slurm              # submit < 10 min smoke test on HiPerGator (1x B200)
```

See `./run_all.sh --help` for all flags and environment variables (`HF_HOME`, `KEEP_CHECKPOINTS`, `CUDA_VISIBLE_DEVICES`, `TORCHRUN_ARGS`).

## Smoke Test (< 10 min) & Unit Tests

```bash
./smoke_test.sh                     # single-GPU end-to-end test, ~6 min on one RTX 3090 (writes results_smoke/summary.md)
./smoke_test.sh --offline           # tiny random model + mock backend, CPU only, no downloads (~2 min)
pytest tests/test_pipeline_units.py
```

## Outputs

Runtime artifacts are git-ignored and written to `data/`, `runs/` (saved LoRA adapters), and `results/` (`summary.md`, `tables/`, `figures/`, `eval/`, `logs/`).

## Provenance

See [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md) for the origin of every component (the official IFEval checkers are
fetched unmodified from google-research at a pinned commit; everything else was written for this project).
