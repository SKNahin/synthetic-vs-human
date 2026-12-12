#!/usr/bin/env bash
#SBATCH --job-name=synth-vs-human-smoke
#SBATCH --output=results_smoke/slurm_smoke_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=00:30:00
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1

set -euo pipefail
mkdir -p results_smoke

module load python 2>/dev/null || true
module load conda 2>/dev/null || true

# Activate your environment before submitting or pass CONDA_ENV=/path/to/env
if [[ -n "${CONDA_ENV:-}" ]]; then
  conda activate "$CONDA_ENV"
elif [[ -f ".venv/bin/activate" ]]; then
  source .venv/bin/activate
fi

bash smoke_test.sh
