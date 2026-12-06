#!/bin/bash
# Training runs for one experiment, one after another in a single job. From the repo root:
#   sbatch jobs/train.sh E1                  # cnn + lstm, seeds 0 1 2 (6 runs)
#   sbatch jobs/train.sh E1 cnn 0            # one run
# Finished runs return at once and unfinished ones resume from checkpoints/<run>/last.pt,
# so after a TIMEOUT just submit the same command again.
#SBATCH --job-name=cryon-train
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
# Use only the CPUs Slurm gave this job; torch would otherwise start one thread per host core (28).
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

EXP=${1:?usage: sbatch jobs/train.sh <E1|E2|E4|E5> [models] [seeds]}
MODELS=${2:-cnn lstm}
SEEDS=${3:-0 1 2}

nvidia-smi -L
echo "run: ${CRYON_RUN:-v1 (repo root)}"  # CRYON_RUN=v2 writes to runs/v2/
for model in $MODELS; do
  for seed in $SEEDS; do
    echo "$(date -Is) $EXP $model seed $seed"
    python -m cryon.train --exp "$EXP" --model "$model" --seed "$seed"
  done
done
echo "$(date -Is) done"
