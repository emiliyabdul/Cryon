# Cryon

Ground-deformation forecasting from InSAR (COMET-LiCSAR now, CNES FLATSIM Caucasus when access arrives) and transfer between
areas of Azerbaijan. Area A: Ganja / Mingachevir / western Kura lowland. Area B: Nakhchivan.

Screening and prioritisation only. Not a substitute for GNSS, field inspection, engineering
assessment or official hazard monitoring. Cryon does not predict earthquakes, eruptions or
infrastructure failure.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[geo,dev]"
pytest -q
```

The `geo` extra brings in rasterio, which `cryon.licsar` needs to read the GeoTIFFs.

## Data (COMET-LiCSAR)

FLATSIM access is still pending, so the real run uses open COMET-LiCSAR interferograms.
Frame `174A_05018_131313` (ascending, track 174, same track as FLATSIM A174) covers Ganja,
Mingachevir and Nakhchivan. `cryon.licsar` turns its interferograms into `data/raw/{A,B}.npz`,
the input every later stage reads.

Run in the JupyterLab terminal, from the repo root (`/data/teams/team20/<repo>`):

```bash
# 0. every new terminal: the notebook has 1 CPU but sees 28, so cap the thread pools
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# 1. download, ~25 GB (670 JASMIN pairs, 64 workers ~2 h), resumable (rerun the same line after any stop)
python3 jobs/licsar_download.py --speedtest
nohup python3 jobs/licsar_download.py 174A_05018_131313 > logs/dl.log 2>&1 &
tail -f logs/dl.log
# older pairs are archived at CEDA; get them too when CEDA answers (failures are listed, not fatal)
nohup python3 jobs/licsar_download.py 174A_05018_131313 --ceda > logs/dl-ceda.log 2>&1 &

# 2. interferograms -> time series for A and B (configs/licsar.yaml), ~10-30 min, <1 GB RAM
nohup python -m cryon.licsar > logs/licsar.log 2>&1 &

# 3. audit: dates, valid pixels, noise, variogram range, block size
python -m cryon.audit
```

Sign: LOS mm relative to the first date, positive = towards the satellite (LiCSBAS
convention). Time series method: per-area clip, coherence mask (cc >= 0.3), ~500 m multilook,
per-interferogram median reference, small-baseline least squares with a weak linear-trend
constraint across network gaps (`src/cryon/licsar.py`). v1 also removes a plane and a
phase-vs-height term per interferogram (`remove_ramp`, `tropo_height`).

`cryon.audit --gate` checks Gate 1 (training windows and blocks per area) and exits non-zero
if it fails. It needs the windows from `cryon.pipeline --stage data`, so run it after that
stage exists.

### v2: more noise reduction, as a separate run

v1 stays as scored. v2 adds steps in `configs/licsar_v2.yaml`: loop-closure checks for
unwrapping errors, a coherence-weighted inversion, and a per-date spatial high-pass over
10 km in place of GACOS (the CEDA server served only 21 of 178 epochs). The high-pass also
removes motion wider than ~10 km, so the v2 target is motion relative to its surroundings.
With `CRYON_RUN=v2`, every module reads and writes `runs/v2/`. The frame download is shared.

```bash
export CRYON_RUN=v2                                    # every new terminal, before each step below
python -m cryon.licsar --config configs/licsar_v2.yaml # prints the noise after each step
python -m cryon.audit
```

When FLATSIM arrives: write `cryon.io.load_flatsim`, save `data/raw/{A,B}.npz`, delete
`data/raw/licsar_manifest.json`, and rerun from the audit.

| Step | Module | Output |
|---|---|---|
| Download | `jobs/licsar_download.py` | `data/raw/licsar/<frame>/GEOC/` |
| Time series | `cryon.licsar` | `data/raw/{A,B}.npz`, `licsar_manifest.json` |
| Audit | `cryon.audit` | `results/metrics/audit.json`, `gate1.json`, figures |
| Clean + resample | `cryon.preprocess` | `data/processed/cube_<area>.npz`, `keep_counts.json` |
| Split | `cryon.split` | `configs/splits/<area>.json` |

Settings live in `configs/` (fixed decisions from the implementation plan).

## CNN / LSTM training (E1-E5)

Torch is installed separately: `pip install torch --index-url https://download.pytorch.org/whl/cpu`
on a laptop, `.../whl/cu128` on the server.

Synthetic run, no download needed (everything goes to `work/synthetic/`; scores there only test the plumbing):

```bash
python -m cryon.pipeline --synthetic               # data -> train E1-E5 -> val + test scores (~3 min on CPU)
python -m cryon.predict --synthetic                # writes app/backend/data/
```

Real data, after the audit above:

```bash
python -m cryon.pipeline --stage data              # clean, split, windows
python -m cryon.audit --gate                       # Gate 1

# GPU (one fast slice per team, max 8 jobs submitted)
sbatch jobs/debug.sh                               # overfit one batch, kill and resume (<30 min)
bash jobs/run_all.sh                               # 4 chained jobs (E1 E2 E4 E5) = 24 runs; rerun to resume
squeue --me

python -m cryon.pipeline --stage eval              # validation scores, baselines
python -m cryon.pipeline --stage eval --final      # test split, once, settings locked
python -m cryon.predict                            # demo export to app/backend/data/
```

Models (`src/cryon/models.py`): causal dilated 1D CNN and LSTM; `*_res` predicts a residual on the
mean baseline, `*_sp` adds the neighbour-annulus input. Train the extra models with
`MODELS="cnn_res lstm_res cnn_sp lstm_sp" bash jobs/run_all.sh`. Training (`src/cryon/train.py`):
masked Huber loss, AdamW, early stopping on validation. A job killed at the 8 h limit resumes from
`checkpoints/<run>/last.pt` when the same command is submitted again. E3 (A model applied to B) needs
no training. Run names are `<EXP>_<model>_s<seed>`, for example `E4_cnn_s1`.

| Step | Module | Output |
|---|---|---|
| Windows | `cryon.windows` | `data/processed/<area>_<train/val/test>.npz` |
| Baselines | `cryon.baselines` | `results/metrics/baselines_<area>.json` |
| Train | `cryon.train` | `checkpoints/<run>/{best,last}.pt`, `<run>_train.json` |
| Evaluate | `cryon.evaluate` | `<run>_<split>.json`, `results_<split>.json`, `claims.json` |
| Export | `cryon.predict` | `app/backend/data/` |

MOMENT frozen embeddings with ridge / MLP heads (`src/cryon/fm/moment.py`, `fm/heads.py`) run in
their own venv: `python -m venv .venv-moment && .venv-moment/bin/pip install -r requirements-fm-moment.txt`.

## Demo app

Live: https://cryon-bcvk.onrender.com/

```bash
pip install -e ".[app]"
docker compose -f app/docker-compose.yml up --build     # http://localhost:8000
```
Dev: `uvicorn app.backend.main:app --port 8000` and `cd app/frontend && npm install && npm run dev`.
FastAPI serves `/api/*` (docs at `/docs`) and the built React app. Data files are read; no model runs
in the app. Render builds `render.yaml` from git. The demo export in `app/backend/data/`
(`meta.json`, `*.parquet`, `series_*.npz`, about 26 MB, v2 data) is committed for the deploy.

## Limitations of the test claims

Found in review after the single test scoring. The locked results stay as scored; these notes say how
far they carry.

- **Few test dates.** The test period is about one year. Every horizon up to 15 steps must fall inside
  it, which leaves 13 forecast origins. The locked intervals in `claims.json` resample test blocks only
  (23-26 blocks), not dates. Errors on one date are shared across blocks (the atmosphere varies over
  33-43 km, more than the 10 km blocks), so those intervals are too narrow.
- **Baseline choice.** In v1, validation chose the mean of the last 12 values, but ridge was better on
  test (5.97 vs 6.07 mm in A, 6.60 vs 6.77 mm in B). Against ridge, the v1 LSTM gain is about 2 %,
  not 4 %. In every family the chosen setting was the largest one tried (mean 12, linear 30, ridge 10).
  v2 uses ridge as its baseline; there the LSTM gain is +1.0 % (A) and +0.9 % (B), the main claim.

`python -m cryon.robustness --final` (or `sbatch jobs/robustness.sh` for v1 and v2) checks both
points post-hoc. It reloads the locked checkpoints and baselines, stops if it does not reproduce the
locked test MAEs, then reports:

- the skill with intervals that resample dates (moving blocks of 3 origins) as well as blocks;
- the skill against every baseline family;
- the skill against a wider baseline grid (means up to 30, ridge up to 10^4, exponential smoothing),
  still chosen on validation.

It writes `robustness.json` and `robustness.md` next to `claims.json`. Nothing is retrained.

Results (job 191, 2026-12-16). The locked MAEs were reproduced, and the blocks-only intervals match
`claims.json`. Skill is LSTM vs baseline, MAE h1-3, mean of 3 seeds. Intervals are 95 %; the second one
resamples dates and blocks.

| run, area | baseline | skill | CI blocks only | CI dates + blocks |
|---|---|---|---|---|
| v1 A | mean-12 (claimed) | +3.9 % | +0.6 to +6.8 % | -1.9 to +8.8 % |
| v1 A | ridge-10 | +2.4 % | -1.7 to +8.2 % | -3.8 to +12.1 % |
| v1 B | mean-12 (claimed) | +4.2 % | +2.4 to +6.7 % | +0.3 to +10.0 % |
| v1 B | ridge-10 | +1.8 % | +0.6 to +3.0 % | -0.9 to +4.0 % |
| v1 B | wide grid: mean-30 | -0.3 % | -1.7 to +1.5 % | -3.1 to +3.8 % |
| v2 A | ridge-10 (claimed) | +1.0 % | +0.5 to +1.4 % | +0.1 to +1.8 % |
| v2 A | wide grid: SES 0.1 | +1.0 % | +0.2 to +1.9 % | -0.4 to +4.1 % |
| v2 B | ridge-10 (claimed) | +0.9 % | +0.1 to +1.8 % | -0.4 to +2.5 % |
| v2 B | wide grid: SES 0.1 | +1.3 % | +0.1 to +2.2 % | -0.6 to +2.7 % |

The wide grid is chosen on validation. In v1 A it keeps mean-12, so the claimed row applies there.

Reading:
- With dates resampled, the gain still excludes zero in two cases: v1 B against mean-12 and v2 A
  against ridge. Every other comparison includes zero.
- Against the best wide-grid baseline, the LSTM gain is never shown in any run or area.
- The CNN shows no gain against the claimed baseline or the wide-grid baseline in any setting.

What we can claim: the LSTM matches or slightly beats strong simple baselines (by at most a few
per cent), and the gain is not robust. It is not a clear win.
