#!/bin/bash -l
#SBATCH --job-name=bear-test-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

echo "host=$(hostname) job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

.venv/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "cuda_build", torch.version.cuda,
      "available", torch.cuda.is_available(), "count", torch.cuda.device_count())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(i, torch.cuda.get_device_name(i),
              round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1), "GB")
    a = torch.randn(4096, 4096, device="cuda")
    print("matmul ok:", float((a @ a).sum()) == float((a @ a).sum()))
PY

echo "NCCL:"
.venv/bin/python -c "import torch;print('nccl', torch.cuda.nccl.version() if torch.cuda.is_available() else 'n/a')"
