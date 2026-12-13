#!/bin/bash -l
#SBATCH --job-name=bear-eval
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

echo "host=$(hostname) job=$SLURM_JOB_ID"
.venv/bin/python -m src.visualization.plot_spectra
.venv/bin/python -m src.training.evaluate
