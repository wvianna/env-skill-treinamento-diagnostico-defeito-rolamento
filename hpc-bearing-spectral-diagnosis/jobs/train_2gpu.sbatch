#!/bin/bash -l
#SBATCH --job-name=bear-train-2gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

echo "host=$(hostname) job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv
# Um processo por GPU; checkpoints e logs apenas no rank 0
.venv/bin/torchrun --standalone --nproc_per_node=2 \
    -m src.training.train_cnn
