#!/bin/bash -l
#SBATCH --job-name=bear-train-1gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

echo "host=$(hostname) job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv
# O tempo total e o pico de VRAM sao medidos dentro do proprio script Python.
.venv/bin/python -m src.training.train_cnn
