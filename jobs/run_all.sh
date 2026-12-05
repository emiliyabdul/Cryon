#!/bin/bash
# Submit all 24 runs as 4 chained jobs (one per experiment, 6 runs each).
# The team may have 8 jobs submitted and 1 fast slice running, so 4 chained jobs fit.
# E4 fine-tunes from E1, so E1 goes first. Rerunning this script resumes: finished runs are skipped.
# Usage (repo root): bash jobs/run_all.sh [--dry-run]
set -euo pipefail
mkdir -p logs
DRY=${1:-}
prev=""
for exp in E1 E2 E4 E5; do
  dep=${prev:+--dependency=afterany:$prev}
  cmd="sbatch --parsable $dep jobs/train.sh $exp"
  if [ "$DRY" = "--dry-run" ]; then echo "$cmd"; else prev=$($cmd); echo "$exp (cnn+lstm, seeds 0-2) -> job $prev"; fi
done
echo "4 jobs, 24 runs"
