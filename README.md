# Cryon

Ground-deformation forecasting from InSAR (COMET-LiCSAR now, CNES FLATSIM Caucasus when access arrives) and transfer between
areas of Azerbaijan. Area A: Ganja / Mingachevir / western Kura lowland. Area B: Nakhchivan.

Screening and prioritisation only. Not a substitute for GNSS, field inspection, engineering
assessment or official hazard monitoring. Cryon does not predict earthquakes, eruptions or
infrastructure failure.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[app,dev]"
pip install torch --index-url https://download.pytorch.org/whl/cpu      # laptop
# server (CUDA 12.8):  pip install torch --index-url https://download.pytorch.org/whl/cu128
pytest -q
```

## Run on synthetic data (no download needed)

```bash
python -m cryon.pipeline --synthetic               # data -> train E1-E5 -> val + test scores (~3 min on CPU)
python -m cryon.audit --synthetic                  # audit stats; add --gate for Gate 1
python -m cryon.predict --synthetic                # writes app/backend/data/
```
Everything goes to `work/synthetic/`. Scores there only test the plumbing.

## Real data (COMET-LiCSAR, on the team server)

FLATSIM access is still pending, so the real run uses open COMET-LiCSAR interferograms.
Frame `174A_05018_131313` (ascending, track 174, same track as FLATSIM A174) covers Ganja,
Mingachevir and Nakhchivan. `cryon.licsar` turns its interferograms into the same
`data/raw/{A,B}.npz` the pipeline reads, so everything after that is unchanged.

Run in the JupyterLab terminal, from the repo root (`/data/teams/team20/<repo>`):

```bash
# 0. every new terminal: the notebook has 1 CPU but sees 28, so cap the thread pools
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# 1. install (once; the team venv is shared)
pip install -e ".[geo,dev]"
pip install torch --index-url https://download.pytorch.org/whl/cu128
pytest -q

# 2. download, ~25 GB (670 JASMIN pairs, 64 workers ~2 h), resumable (rerun the same line after any stop)
python3 jobs/licsar_download.py --speedtest
nohup python3 jobs/licsar_download.py 174A_05018_131313 > logs/dl.log 2>&1 &
tail -f logs/dl.log
# older pairs are archived at CEDA; get them too when CEDA answers (failures are listed, not fatal)
nohup python3 jobs/licsar_download.py 174A_05018_131313 --ceda > logs/dl-ceda.log 2>&1 &

# 3. interferograms -> time series for A and B (configs/licsar.yaml), ~10-30 min, <1 GB RAM
nohup python -m cryon.licsar > logs/licsar.log 2>&1 &

# 4. audit, clean, split, windows, Gate 1
python -m cryon.audit
python -m cryon.pipeline --stage data
python -m cryon.audit --gate

# 5. GPU (one fast slice per team, max 8 jobs submitted)
sbatch jobs/debug.sh                       # overfit one batch, kill and resume (<30 min)
bash jobs/run_all.sh                       # 4 chained jobs = 24 runs; rerun to resume
squeue --me

# 6. scores and demo export
python -m cryon.pipeline --stage eval      # validation scores, baselines
python -m cryon.pipeline --stage eval --final   # test split, once, settings locked
python -m cryon.predict                    # app/backend/data/, attribution switches to LiCSAR
```

Sign: LOS mm relative to the first date, positive = towards the satellite (LiCSBAS
convention). Time series method: per-area clip, coherence mask (cc >= 0.3), ~500 m multilook,
per-interferogram median reference, small-baseline least squares with a weak linear-trend
constraint across network gaps (`src/cryon/licsar.py`).

v1 also removes a plane and a phase-vs-height term per interferogram (`remove_ramp`,
`tropo_height`). The extra models (`*_res`: residual on the mean baseline, `*_sp`: plus
the neighbour-annulus input) are trained with `MODELS="cnn_res lstm_res cnn_sp lstm_sp" bash jobs/run_all.sh`.

### v2: more noise reduction, as a separate run

v1 stays as scored. v2 adds steps to `configs/licsar_v2.yaml`: loop-closure checks for
unwrapping errors, GACOS troposphere per epoch (kept only if it lowers the noise), and a
coherence-weighted inversion. With `CRYON_RUN=v2`, every module reads and writes `runs/v2/`
(data, splits, checkpoints, results). The frame download is shared.

```bash
python3 jobs/licsar_download.py 174A_05018_131313 --out data/raw/licsar --gacos --workers 32   # rerun until CEDA answers
export CRYON_RUN=v2                                    # every new terminal, before each step below
python -m cryon.licsar --config configs/licsar_v2.yaml # prints the noise after each step
python -m cryon.audit && python -m cryon.pipeline --stage data && python -m cryon.audit --gate
bash jobs/run_all.sh                                   # sbatch passes CRYON_RUN on; wait for the 4 jobs
python -m cryon.evaluate --split val                   # baselines (the *_res models need them) + cnn/lstm
MODELS="cnn_res lstm_res cnn_sp lstm_sp" bash jobs/run_all.sh   # wait again
python -m cryon.evaluate --split val --models cnn lstm cnn_res lstm_res cnn_sp lstm_sp
python -m cryon.evaluate --split test --final --models cnn lstm cnn_res lstm_res cnn_sp lstm_sp   # once
```

### Results report

`python -m cryon.report` re-scores the locked checkpoints and baselines on the test split
with more metrics: MAE, RMSE, median error, R², share within 5 and 10 mm, and direction
accuracy. It writes figures and `summary.md` to `results/report/` of the run. Run it for
v1 first (no `CRYON_RUN`), then `CRYON_RUN=v2 python -m cryon.report --compare .` (or
`sbatch jobs/report.sh`).

When FLATSIM arrives: write `cryon.io.load_flatsim`, save `data/raw/{A,B}.npz`, delete
`data/raw/licsar_manifest.json`, and rerun from step 4.

| Step | Module | Output |
|---|---|---|
| Download | `jobs/licsar_download.py` | `data/raw/licsar/<frame>/GEOC/` |
| Time series | `cryon.licsar` | `data/raw/{A,B}.npz`, `licsar_manifest.json` |
| Audit | `cryon.audit` | `results/metrics/audit.json`, `gate1.json`, figures |
| Clean + resample | `cryon.preprocess` | `data/processed/cube_<area>.npz`, `keep_counts.json` |
| Split | `cryon.split` | `configs/splits/<area>.json` |
| Windows | `cryon.windows` | `data/processed/<area>_<train/val/test>.npz` |
| Baselines | `cryon.baselines` | `results/metrics/baselines_<area>.json` |
| Train | `cryon.train` | `checkpoints/<run>/{best,last}.pt`, `<run>_train.json` |
| Evaluate | `cryon.evaluate` | `<run>_<split>.json`, `results_<split>.json`, `claims.json` |
| Export | `cryon.predict` | `app/backend/data/` |

Settings live in `configs/` (fixed decisions from the implementation plan). Run names are
`<EXP>_<model>_s<seed>`, for example `E4_cnn_s1`.

## Demo app (Docker)

```bash
python -m cryon.predict --synthetic
docker compose -f app/docker-compose.yml up --build     # http://localhost:8000
```
Dev: `uvicorn app.backend.main:app --port 8000` and `cd app/frontend && npm run dev`.
FastAPI serves `/api/*` and the built React app. Data files are read, no model runs in the app.

Deploy: Render builds `render.yaml` from git. `app/backend/data/` is git-ignored, so commit
the exported files for the deploy (check the FLATSIM CC BY-NC 4.0 terms before publishing real
data) or mount them as a disk.

## Pretrained foundation models (Chronos-2, MOMENT)

Plan: `docs/plans/foundation-models.md` (sections 15-16). Separate venvs on the server (`.venv-chronos`,
`.venv-moment`, pins in `requirements-fm-*.txt`); results go to `results/metrics/fm/` (v2: `runs/v2/results/metrics/fm/`).
Each stage is one 8-hour-or-less Slurm job; resubmit a stage unchanged if it hits the limit.

```bash
CRYON_RUN=v2 sbatch jobs/fm.sh zs      # Chronos-2 zero-shot: context 30/60/120 + neighbour/flag covariates
CRYON_RUN=v2 sbatch jobs/fm.sh grid    # lr grid on both areas, freezes configs/fm/chronos2_ft_selected_v2.yaml
CRYON_RUN=v2 sbatch jobs/fm.sh ft1     # fine-tune E1, E2 (3 seeds)
CRYON_RUN=v2 sbatch jobs/fm.sh ft2     # fine-tune E4, E5 (3 seeds) + LoRA
CRYON_RUN=v2 sbatch jobs/fm.sh ft3     # fine-tune with covariates, E1, E2 (3 seeds)
CRYON_RUN=v2 sbatch jobs/fm.sh score   # validation scoring of the fine-tuned checkpoints
CRYON_RUN=v2 sbatch jobs/fm.sh embed   # MOMENT + Chronos-2 embeddings
CRYON_RUN=v2 sbatch jobs/fm.sh heads   # MLP + ridge heads on the embeddings
CRYON_RUN=v2 sbatch jobs/fm.sh eval    # ensemble, table, claims preview, figures (validation)
CRYON_RUN=v2 sbatch jobs/fm.sh test    # once, after the frozen config is committed
```
