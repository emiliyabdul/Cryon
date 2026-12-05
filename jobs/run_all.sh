#!/bin/bash
# Submit all 24 runs as 4 chained jobs (one per experiment, 6 runs each).
# The team may have 8 jobs submitted and 1 fast slice running, so 4 chained jobs fit.
# E4 fine-tunes from E1, so E1 goes first. Rerunning this script resumes: finished runs are skipped.
# Usage (repo root): bash jobs/run_all.sh [--dry-run]
# Extra experiment (residual on the mean baseline; needs the baselines first):
#   MODELS="cnn_res lstm_res" bash jobs/run_all.sh
set -euo pipefail
mkdir -p logs
DRY=${1:-}
MODELS=${MODELS:-cnn lstm}
prev=""
for exp in E1 E2 E4 E5; do
  cmd=(sbatch --parsable)
  [ -n "$prev" ] && cmd+=(--dependency=afterany:"$prev")
  cmd+=(jobs/train.sh "$exp" "$MODELS")
  if [ "$DRY" = "--dry-run" ]; then echo "${cmd[*]}"; else prev=$("${cmd[@]}"); echo "$exp ($MODELS, seeds 0-2) -> job $prev"; fi
done
echo "4 jobs, 24 runs"
