# Synthetic vs. Human Instruction-Tuning Study

This repository contains the full-parameter SFT and LoRA studies comparing synthetic Self-Instruct data against human-written instruction-tuning data across multiple generator and target model families.

## Repository Structure

```text
.
├── run_all.sh                  # Single entry point to run SFT and/or LoRA studies
├── synth-vs-human/             # Full-parameter SFT study
│   ├── configs/
│   ├── scripts/
│   ├── synthhuman/
│   ├── tests/
│   ├── README.md
│   ├── report.md
│   └── requirements.txt
└── synth-vs-human-lora/        # LoRA fine-tuning study
    ├── configs/
    ├── scripts/
    ├── synthhuman/
    ├── tests/
    ├── README.md
    ├── paper.md
    ├── paper_in_details.md
    ├── requirements.txt
    └── sitecustomize.py
```

## Setup

Install dependencies from the corresponding subproject's `requirements.txt`:

```bash
pip install -r synth-vs-human/requirements.txt
# or for LoRA:
pip install -r synth-vs-human-lora/requirements.txt
```

Set `HF_TOKEN` if using gated Hugging Face checkpoints (e.g., Llama).

## Usage

All experiments are launched from the repository root via `./run_all.sh`:

```bash
# Run both SFT and LoRA studies end to end (configs/full.yaml)
./run_all.sh

# Run only the full-parameter SFT study
./run_all.sh --study sft

# Run only the LoRA study
./run_all.sh --study lora

# Run only LoRA seed 42
./run_all.sh --study lora --seeds 42

# Single-GPU fallback or smoke test
./run_all.sh --config configs/fallback.yaml
./run_all.sh --config configs/smoke.yaml

# Filter run groups or force re-execution
./run_all.sh --groups main,seeds
./run_all.sh --force
```

See `./run_all.sh --help` for all options and environment variables.

## Documentation

- **Full-Parameter SFT**: [synth-vs-human/README.md](synth-vs-human/README.md), [synth-vs-human/report.md](synth-vs-human/report.md)
- **LoRA Study**: [synth-vs-human-lora/README.md](synth-vs-human-lora/README.md), [synth-vs-human-lora/paper.md](synth-vs-human-lora/paper.md), [synth-vs-human-lora/paper_in_details.md](synth-vs-human-lora/paper_in_details.md)
