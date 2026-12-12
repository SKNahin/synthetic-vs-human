#!/usr/bin/env bash
#SBATCH --job-name=synth-vs-human-full
#SBATCH --output=results/logs/slurm_full_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128gb
#SBATCH --time=24:00:00
#SBATCH --partition=hpg-b200
#SBATCH --gpus=2

set -euo pipefail
mkdir -p results/logs

module load python 2>/dev/null || true
module load conda 2>/dev/null || true

# Activate your environment before submitting or pass CONDA_ENV=/path/to/env
if [[ -n "${CONDA_ENV:-}" ]]; then
  conda activate "$CONDA_ENV"
elif [[ -f ".venv/bin/activate" ]]; then
  source .venv/bin/activate
fi

bash run_all.sh --config configs/full.yaml --seeds 42
