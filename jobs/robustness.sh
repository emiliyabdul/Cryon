#!/bin/bash
# Post-hoc robustness of the locked test claims (src/cryon/robustness.py), v1 then v2. From the repo root:
#   sbatch jobs/robustness.sh
# Reloads the locked checkpoints; nothing is trained. Writes robustness.json/.md next to claims.json.
#SBATCH --job-name=cryon-robust
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

echo "$(date -Is) v1"
env -u CRYON_RUN python -m cryon.robustness --final
echo "$(date -Is) v2"
CRYON_RUN=v2 python -m cryon.robustness --final
echo "$(date -Is) done"
