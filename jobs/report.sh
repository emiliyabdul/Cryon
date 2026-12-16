#!/bin/bash
# Results report (extended test metrics + figures) after `cryon.evaluate --split test --final`.
# From the repo root:
#   sbatch jobs/report.sh                         # v1 (repo root)
#   CRYON_RUN=v2 sbatch jobs/report.sh --compare .  # v2, compared with v1 (run v1 first)
#SBATCH --job-name=cryon-report
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
echo "run: ${CRYON_RUN:-v1 (repo root)}"
python -m cryon.report "$@"
