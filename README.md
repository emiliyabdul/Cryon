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
