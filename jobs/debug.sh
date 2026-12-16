#!/bin/bash
# Debug slice, under 30 min. Overfits one batch for each model, then kills and resumes a short run.
# Usage: sbatch jobs/debug.sh
#SBATCH --job-name=cryon-debug
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
# Use only the CPUs Slurm gave this job; torch would otherwise start one thread per host core (28).
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

nvidia-smi -L
for m in cnn lstm; do
  python -m cryon.train --exp e1 --model "$m" --seed 0 --overfit
done
python - <<'PY'
# kill-and-resume on the real data: stop after epoch 1, then resume to epoch 2 from last.pt
from cryon.config import get_paths, run_cfg
from cryon.train import train
paths = get_paths()
cfg = run_cfg("e1", "cnn", 0, {"train": {"max_epochs": 2, "patience": 99}})
cfg["name"] = "debug_resume"
print("killed at", train(cfg, paths, "cuda", stop_after_epoch=1)["epoch"])
print("resumed to", train(cfg, paths, "cuda")["epoch"])
PY
