#!/bin/bash
# Foundation-model stages (plan docs/plans/foundation-models.md, sections 5-9 and 16). From the repo root,
# in this order (CRYON_RUN=v2 first; omit CRYON_RUN for v1):
#   CRYON_RUN=v2 sbatch --time=01:00:00 jobs/fm.sh smoke   # first: small run of every stage (fm_smoke folders)
#   CRYON_RUN=v2 sbatch jobs/fm.sh zs      # Chronos-2 zero-shot: context 30/60/120 + covariate variants (val)
#   CRYON_RUN=v2 sbatch jobs/fm.sh grid    # lr grid on both areas (E1/E2 seed 0, val), then freezes lr_A, lr_B, covariates
#   CRYON_RUN=v2 sbatch jobs/fm.sh ft1     # fine-tune E1 + E2, seeds 0-2
#   CRYON_RUN=v2 sbatch jobs/fm.sh ft2     # fine-tune E4 + E5, seeds 0-2, + LoRA
#   CRYON_RUN=v2 sbatch jobs/fm.sh ft3     # fine-tune with covariates, E1 + E2, seeds 0-2
#   CRYON_RUN=v2 sbatch jobs/fm.sh score   # validation scoring of every fine-tuned checkpoint
#   CRYON_RUN=v2 sbatch jobs/fm.sh embed   # MOMENT (256, 30 steps) + Chronos-2 (30, 120 steps) embeddings
#   CRYON_RUN=v2 sbatch jobs/fm.sh heads   # MLP + ridge heads on every embedding (val)
#   CRYON_RUN=v2 sbatch jobs/fm.sh eval    # ensemble, table, claims preview, figures (val)
#   CRYON_RUN=v2 sbatch jobs/fm.sh test    # ONCE, after the frozen config is committed: all test scoring (--final)
# The slice allows 8 h per job and every stage is sized to fit. A stage stopped at the limit is submitted again
# unchanged: finished runs and cached embeddings are skipped, only the interrupted run restarts.
#SBATCH --job-name=cryon-fm
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export HF_HOME=/data/teams/team20/kanan-test/.hf HF_HUB_OFFLINE=1   # weights were downloaded on the login node
CH=.venv-chronos/bin/python
MO=.venv-moment/bin/python
EXTRACTORS="moment256 moment30 chronos2emb30 chronos2emb120"

STAGE=${1:?usage: sbatch jobs/fm.sh <smoke|zs|grid|ft1|ft2|ft3|score|embed|heads|eval|test>}
nvidia-smi -L
echo "run: ${CRYON_RUN:-v1 (repo root)}  stage: $STAGE"
echo "$(date -Is) start"
case "$STAGE" in
  smoke) S="--limit 2000"
         $CH -m cryon.fm.chronos2 zeroshot --split val --context 30 60 --cov none neigh neighfill $S
         $CH -m cryon.fm.chronos2 grid --lr 1e-5 $S --max-steps 40 --eval-every 20
         $CH -m cryon.fm.chronos2 finetune --exp E1 --seed 0 --lr 1e-5 --cov neighfill $S --max-steps 40 --eval-every 20
         $CH -m cryon.fm.chronos2 embed --context 30 $S
         $MO -m cryon.fm.moment embed --context 256 $S
         $CH -m cryon.fm.heads --extractor moment256 chronos2emb30 --split val $S
         ls -R runs/${CRYON_RUN:-.}/checkpoints/fm_smoke 2>/dev/null | head -30 || true ;;
  zs)    $CH -m cryon.fm.chronos2 zeroshot --split val --context 30 60 120 --cov none neigh neighfill ;;
  grid)  for lr in 1e-5 5e-5; do $CH -m cryon.fm.chronos2 grid --lr $lr; done
         $CH -m cryon.fm.chronos2 select ;;
  ft1)   $CH -m cryon.fm.chronos2 finetune-all --only E1 E2 ;;
  ft2)   $CH -m cryon.fm.chronos2 finetune-all --only E4 E5 LORA ;;
  ft3)   $CH -m cryon.fm.chronos2 finetune-all --only COV ;;
  score) $CH -m cryon.fm.chronos2 score --split val ;;
  embed) $MO -m cryon.fm.moment embed --context 256 30
         $CH -m cryon.fm.chronos2 embed --context 30 120 ;;
  heads) $CH -m cryon.fm.heads --extractor $EXTRACTORS --split val ;;
  eval)  $CH -m cryon.fm.evaluate_fm --split val --device cuda ;;
  test)  $CH -m cryon.fm.chronos2 zeroshot --split test --final --context 30 60 120 --cov none neigh neighfill
         $CH -m cryon.fm.chronos2 score --split test --final
         $CH -m cryon.fm.heads --extractor $EXTRACTORS --split test --final
         $CH -m cryon.fm.evaluate_fm --split test --final --device cuda ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
echo "$(date -Is) done"
