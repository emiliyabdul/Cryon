# Plan: pretrained time-series foundation models in Cryon

Status: approved by the team on 2026-12-09. Code freeze is Fri 2026-12-18 23:59 (Baku).
Implementer: Claude Sonnet, task by task in the order of section 13. Reviewer: Kanan.

## 1. Goal

Add one new family of models, pretrained time-series foundation models, and compare it
fairly with what Cryon already has (5 baselines, CNN, LSTM, residual and spatial models).

Research questions:

| ID | Question | Experiment |
|---|---|---|
| RQ1 | Does a pretrained model forecast InSAR displacement well with no training at all? | Chronos-2 zero-shot vs best baseline vs LSTM |
| RQ2 | Does fine-tuning the same pretrained model on our data help, and by how much? | Chronos-2 fine-tuned vs Chronos-2 zero-shot (same model, only the fine-tuning differs) |
| RQ3 | Do frozen pretrained features plus a small trained head beat training from scratch? | MOMENT embeddings + MLP head vs LSTM |
| RQ4 | Does the A-to-B transfer result still hold for these models? | Same E1/E2/E3 logic as the original study |
| RQ5 | Does pretraining help more on noisy (v1) or cleaned (v2) data? | Run everything on both v1 and v2 |

Models chosen (see the team discussion of 2026-12-09):

- **Chronos-2** (Amazon, 120 M parameters, Apache 2.0, `amazon/chronos-2` on Hugging Face). Top public
  zero-shot model on GIFT-Eval in 2026 and one of the few top models that can be fine-tuned.
  Used for steps 1 and 2.
- **MOMENT** (AutonLab/CMU, `AutonLab/MOMENT-1-large`, MIT licence; `-base` or `-small` if memory or time
  is tight). Used as a frozen feature extractor for step 3.

## 2. Rules (non-negotiable)

1. **The original study is locked.** Do not change or retrain any existing model, config, split, window
   file or metrics JSON under `results/` or `runs/v2/results/`. New outputs go to new files only (section 9).
2. **Choices on validation only.** Every hyperparameter (learning rate, steps, head size, context length
   used for the headline) is chosen on the validation split.
3. **Test once.** Each new model's test split is scored once, with a `--final` flag, after its settings
   are frozen in its config file. Commit the config before the final scoring.
4. **Same data as the other models.** Use the existing window files and split; never rebuild them.
   v1 = repo root, v2 = `CRYON_RUN=v2` (`runs/v2/`).
5. **Shared server etiquette.** Never `pip install` or `pip uninstall` in the shared venv
   (`/data/teams/team20/venv`). Use the separate venvs of section 3. GPU work only through `sbatch` on the
   team's slice. Never read `team20/` or any `.conf` file.
6. **Git:** Kanan commits and pushes. The implementer prepares changes and runs tests locally.
7. **Honest reporting.** A foundation model that loses to the LSTM or to a baseline is a valid result.
   Report it as it is.

## 3. Environment

Server Python is 3.12; the shared venv has torch built for CUDA 12.8.

Done on 2026-12-09. The server Python has no `ensurepip`, and `--system-site-packages` would not see the
shared venv (it is not the base Python), so each venv is made without pip and linked to the shared venv by
`.pth` files; pip is borrowed from the shared venv but installs into the new venv:

```bash
cd /data/teams/team20/kanan-test
python -m venv --without-pip --clear .venv-chronos
echo /data/teams/team20/venv/lib/python3.12/site-packages > .venv-chronos/lib/python3.12/site-packages/shared.pth
echo /data/teams/team20/kanan-test/src > .venv-chronos/lib/python3.12/site-packages/cryon.pth
.venv-chronos/bin/python -m pip install "chronos-forecasting==3.0.0"   # dry run: torch not reinstalled
export HF_HOME=/data/teams/team20/kanan-test/.hf          # model weights cache inside our folder
```

Installed and checked: chronos-forecasting 3.0.0, transformers 5.27.0, `amazon/chronos-2` loads
(119.5 M parameters, 456 MB). `Chronos2Pipeline.predict_quantiles(inputs, prediction_length, quantile_levels,
batch_size=256, context_length=None)` returns lists of (n_variates, steps, n_quantiles) tensors;
`Chronos2Pipeline.fit(inputs, prediction_length, validation_inputs, finetune_mode="full"|"lora",
learning_rate, num_steps, batch_size, output_dir, min_past, ...)` exists, so step 2 uses it.

MOMENT gets its own venv (`.venv-moment`), because `momentfm` pins old versions
(`transformers`, `numpy`) that may not install on Python 3.12:

1. Try `pip install --dry-run momentfm`.
2. If it conflicts, `pip install momentfm --no-deps`, then install its runtime needs one by one with
   versions that work on 3.12 (`transformers`, `huggingface_hub`, `einops`), and check that
   `MOMENTPipeline.from_pretrained(...)` loads.
3. If that fails after 2 hours, use the fallback in section 7.4.

Pin what worked: `requirements-fm-chronos.txt` and `requirements-fm-moment.txt` (`pip freeze` of each venv,
only the packages not in the shared venv). The course requires pinned environments.

Add `.venv-*/` and `.hf/` to `.gitignore`.

**Verify every external API before using it.** The calls named in this plan (`Chronos2Pipeline`,
`predict_quantiles`, `fit`, `MOMENTPipeline`) come from the projects' READMEs and may differ in the
installed version. Before writing an adapter, print `inspect.signature(...)` of each call in the installed
package and read its docstring. Write the adapter against what is installed, and note the package version
in the module docstring.

## 4. Data adapter (shared by all three steps)

New module `src/cryon/fm/data.py`.

Window files (`data/processed/<area>_<split>.npz`, loaded with `windows.load_windows`) hold:

- `X` (n, 30, 2): channel 0 = displacement relative to the last input value, **divided by `scale`**;
  channel 1 = filled flag.
- `y` (n, 5): change from the last value at horizons 1, 2, 3, 8, 15 steps, **in mm**. `y_mask` (n, 5):
  which targets are scored.
- `scale` (scalar), `t0`, `pixel_id`, `block_id`, `d_last`, `quality`, `lon`, `lat`.

Functions:

- `context_mm(d) -> (n, 30) float32`: `d["X"][:, :, 0] * d["scale"]`. Last value is 0 by construction.
  Filled steps keep their filled values (the LSTM sees the same values), the flag is not passed.
- `HORIZON_IDX = np.array([1, 2, 3, 8, 15]) - 1`: positions in a 15-step forecast.
- `to_change(path_mm) -> (n, 5)`: a forecast path relative to the last value is already a change; pick
  `HORIZON_IDX`.
- `future_paths(cube, d, steps=15) -> (n, 15)`: the full future path for fine-tuning (section 6), built
  from `data/processed/cube_<area>.npz` (`io.Cube.load`). Map `d["pixel_id"]` to cube rows through
  `cube.pixel_id`, take `cube.disp[row, t0+1 : t0+16] - d_last`, set steps where `cube.filled` is true to
  NaN (not a real observation). Training windows guarantee that all 15 future steps fall inside the
  training time period (`windows.build_set` checks the last horizon), so no leakage.
- `long_context_mm(cube, d, length)` for the context-length ablation (section 8): the last `length`
  steps up to t0 from the cube, relative to `d_last`, NaN-padded on the left where the series is shorter.
  It reads only steps at or before t0.

Unit tests (`tests/test_fm.py`, CPU, no model weights): shapes; `context_mm` last column is 0;
`future_paths` equals `y` at `HORIZON_IDX` wherever `y_mask` is true; `long_context_mm` never reads past
t0 (build a cube where future values are huge and check they never appear).

## 5. Step 1: Chronos-2 zero-shot

Module `src/cryon/fm/chronos2.py`, entry point `python -m cryon.fm.chronos2 zeroshot`.

- Load `Chronos2Pipeline` from `amazon/chronos-2` (bf16 on the GPU).
- Input: `context_mm` per window (one univariate series of 30 values). Prediction length 15.
- Output: quantiles [0.1, 0.5, 0.9]. Point forecast = median. Keep 0.1 and 0.9 for a coverage check.
- Batch over windows (start with 1 024 per batch; lower if memory errors). Expect minutes per split.
- Scoring:
  - **E1**: A test windows. **E2 and E3**: B test windows (identical for zero-shot: nothing is trained,
    so E2 = E3 by definition; report it once and say so).
  - Validation first (`--split val`), test only with `--final`.
- Write `results/metrics/fm/<EXP>_chronos2_zs_s0_<split>.json` in exactly the format of
  `evaluate.evaluate_run` (use `evaluate.block_stats` and `evaluate.summarize`; add `mae_by_quality`).
  Zero-shot is deterministic: one "seed" (s0).
- Also record the 80 % interval coverage (share of targets between q0.1 and q0.9) per horizon in the
  same JSON under `coverage_80`.

## 6. Step 2: Chronos-2 fine-tuned

Same module, entry point `python -m cryon.fm.chronos2 finetune --train-area A|B --seed S`.

Data:
- Training examples: train windows of the area, context = `context_mm`, target = `future_paths`
  (15 steps, NaN where filled). Subsample to at most 200 000 windows per area (seeded per seed) to keep
  each run under about 2 hours on the 2g.20gb slice.
- Validation: the area's validation windows, scored with the project metric (MAE h1–3 on the median).

Training:
- Prefer the package's own fine-tuning call (`Chronos2Pipeline.fit` in chronos-forecasting 2.x) if it
  exists in the installed version. Otherwise write a minimal loop on `pipeline.model` with its own
  quantile loss, AdamW, bf16, gradient accumulation to an effective batch of 256.
- Selection on validation, small grid only: learning rate {1e-5, 5e-5}, full fine-tuning; evaluate every
  250 steps up to 3 000 steps and keep the best checkpoint (early stopping, patience 4 evaluations). If the
  package offers LoRA, a LoRA run at the best learning rate is an optional ablation.
- Freeze the chosen settings in `configs/fm/chronos2_ft.yaml`, then train seeds 0, 1, 2.
- Checkpoint to `checkpoints/fm/chronos2_ft_<area>_s<seed>/` (gitignored) every evaluation; a resumed job
  continues from the last checkpoint, like `cryon.train`.

Experiments (same meaning as the original study):

| Exp | Fine-tuned on | Scored on | Compared with |
|---|---|---|---|
| E1 | A | A | best baseline A, LSTM E1, Chronos-2 zero-shot |
| E2 | B | B | best baseline B, LSTM E2, Chronos-2 zero-shot |
| E3 | A (E1 model) | B | E2 (transfer ratio E3/E2 <= 1.10) |
| E4 (stretch) | A model, then 10 % of B | B | E3 |
| E5 (stretch) | pretrained, 10 % of B | B | E4 |

For E4 and E5, reuse `train.pixel_fraction_mask` with the same fraction (0.10) and seed (42) as the
original E4/E5, so the same B pixels are used.

Metrics JSON: `results/metrics/fm/<EXP>_chronos2_ft_s<seed>_<split>.json`, same format as step 1.

## 7. Step 3: MOMENT features + small head

Module `src/cryon/fm/moment.py`.

### 7.1 Embeddings
- `MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-large", model_kwargs={"task_name": "embedding"})`,
  frozen, eval mode, bf16.
- MOMENT expects 512 input steps: left-pad `context_mm` with zeros and pass `input_mask` with 0 on the
  padding and 1 on the 30 real steps. Check the exact argument names in the installed package.
- Normalisation: MOMENT applies its own instance normalisation (RevIN). Also store the window's own
  standard deviation in mm as one extra feature, because normalisation removes the amplitude.
- Embed once and cache to `data/processed/fm/moment_<area>_<split>.npz` (float16; gitignored). Subsample
  train to at most 200 000 windows per area (seed 42). Expect roughly 1 GB per area.

### 7.2 Head
- Two-layer MLP (embedding dim + 1 → 256 → 5), dropout 0.1, Huber loss on targets divided by the area's
  `scale` (same as `cryon.train`), AdamW lr 1e-3, early stopping on validation MAE h1–3 (patience 5).
  Seeds 0, 1, 2. CPU or GPU, minutes per run.
- Also fit a ridge regression on the same embeddings (alpha chosen on validation from {0.1, 1, 10}) as a
  cheap check that any gain comes from the features, not the head.

### 7.3 Experiments
E1 (head trained on A, scored on A), E2 (trained on B), E3 (the A head on B embeddings). Metrics JSON:
`results/metrics/fm/<EXP>_moment_mlp_s<seed>_<split>.json` and `<EXP>_moment_ridge_s0_<split>.json`.

### 7.4 Fallback
If MOMENT cannot be installed by 2026-12-12, drop step 3 and say so in the report, or, if the installed
Chronos package exposes encoder embeddings, use Chronos-2 embeddings with the same head and name it
`chronos2_emb_mlp`. Do not spend more than one day on installation problems.

## 8. Ablation (cheap, recommended)

Context length for Chronos-2 zero-shot: 30 steps (the headline, same as the LSTM) vs 60 and 120 steps
from `long_context_mm`. Validation split only, then test once for the three lengths together. Answers
"would a longer history help a pretrained model?", which the course counts as an ablation.

## 9. Evaluation and claims

New module `src/cryon/fm/evaluate_fm.py`, CLI `python -m cryon.fm.evaluate_fm --split val|test [--final]`.

- Reuse `evaluate.block_stats`, `evaluate.summarize`, `evaluate._boot_weights`, `evaluate._mae_draws`,
  `evaluate._ci` (import, do not copy). Best baseline per area from the existing
  `results/metrics/baselines_<area>.json` (read only).
- Output `results/metrics/fm/fm_results_<split>.json` (MAE and RMSE per horizon, mean and std over seeds)
  and, for the test split only, `results/metrics/fm/fm_claims.json`:

| Claim | Rule |
|---|---|
| `zs_beats_baseline_<A/B>` | Chronos-2 zero-shot skill > 0 with the 95 % interval above 0 |
| `ft_beats_baseline_<A/B>` | same for fine-tuned |
| `ft_beats_zs_<A/B>` | paired block bootstrap of MAE(zs) − MAE(ft), interval above 0 |
| `ft_vs_lstm_<A/B>` | paired difference with the original LSTM (`E1_lstm_s*` / `E2_lstm_s*` JSONs), interval reported, no direction assumed |
| `moment_beats_lstm_<A/B>` | paired difference MOMENT head vs LSTM |
| `ft_transfers` | E3/E2 <= 1.10, with interval |

- Pairing: all models are scored on the same windows and blocks, so differences are computed per block,
  then resampled together (same weights for both models in each bootstrap draw).
- Run for v1 and for v2 (`CRYON_RUN=v2`); v2 outputs go to `runs/v2/results/metrics/fm/`.

## 10. Report, figures and deployment note

Extend `cryon.report` (new function, existing figures untouched), only when `results/metrics/fm/` exists:

1. `fig_fm_mae.png`: MAE h1–3 per area, bars for best baseline, LSTM, Chronos-2 zero-shot, Chronos-2
   fine-tuned, MOMENT head; v1 and v2 side by side.
2. `fig_fm_skill.png`: skill vs best baseline with 95 % intervals, same models.
3. `fig_fm_context.png`: the context-length ablation (section 8).
4. A table in `summary.md`: model, parameters, trainable parameters, training time, inference time per
   1 000 windows on the slice, peak GPU memory. Measure them, do not estimate (`torch.cuda.max_memory_allocated`,
   wall clock).

The Cryon Docs report (claude.ai) gets a new section "Pretrained foundation models" after the
v1 vs v2 comparison; Kanan asks Claude to write it once the numbers exist.

The demo app stays on the v2 LSTM unless the fine-tuned Chronos-2 is clearly better on validation and
fits Render's 512 MB (it does not: 120 M parameters in torch will not fit). So the demo does not change.

## 11. Compute plan (20 GB slice, 2g.20gb)

| Job | GPU memory | Time (estimate, verify on the first run) |
|---|---|---|
| Chronos-2 zero-shot, val + test, one version | < 4 GB | < 30 min |
| Context ablation (3 lengths, val + test) | < 6 GB | < 1 h |
| Chronos-2 fine-tune grid (2 lr, area A, seed 0) | 8–12 GB | 2 × 2 h |
| Chronos-2 fine-tune, 3 seeds × A and B | 8–12 GB | 6 × 2 h |
| MOMENT-large embeddings, both areas, all splits | < 8 GB | 1–2 h |
| MOMENT heads (3 seeds × 2 areas + ridge) | < 2 GB | < 1 h |

About 20 GPU hours per version. If the slice is busy, do v2 in full first (it is the demo's data) and v1
with fine-tuning on area A only. New Slurm scripts: `jobs/fm_chronos.sh`, `jobs/fm_moment.sh`, same
header as `jobs/train.sh` (`--gres=gpu:2g.20gb:1`, thread caps, `logs/%x-%j.out`), activating the right
venv and exporting `HF_HOME`.

## 12. Tests and acceptance

- `tests/test_fm.py` (CPU, fake pipelines injected, no downloads): adapter shapes and no-leakage tests of
  section 4; the metrics JSON of a fake zero-shot run has the same keys as an `evaluate_run` JSON;
  `fm_claims` on synthetic numbers gives the expected sign; MOMENT padding and mask are correct.
- The whole existing test suite still passes (`pytest -q`, 59 tests at the time of writing).
- Smoke run on the synthetic data (`work/synthetic`) end to end with the tiny models
  (`amazon/chronos-bolt-tiny` or a stub) before any GPU job.
- Done when: v2 (and v1 where time allows) has validation and test metrics for every model of the
  section 9 table, `fm_claims.json` exists, the report figures render, and the README has one command per
  step.

## 13. Implementation order (one Sonnet task each, review before the next)

| # | Task | Output | Owner (suggested) | Target date |
|---|---|---|---|---|
| 1 | Environments, pins, `.gitignore`, API signatures printed and noted | 2 venvs, 2 requirements files | Murad | Dec 10 |
| 2 | `fm/data.py` + its tests | adapter, tests green | Emiliya | Dec 10 |
| 3 | Chronos-2 zero-shot + Slurm script; val on v1 and v2 | val metrics | Kanan | Dec 11 |
| 4 | Context-length ablation (val) | val metrics | Kanan | Dec 11 |
| 5 | Chronos-2 fine-tuning: grid on A val, freeze config, seeds × A, B; E3 scoring | checkpoints, val metrics | Kanan + Aygun | Dec 12–14 |
| 6 | MOMENT embeddings, heads, ridge | val metrics | Emiliya | Dec 12–13 |
| 7 | `evaluate_fm.py` + claims; final test scoring (once) for all new models | `fm_claims.json` | Aygun | Dec 15 |
| 8 | Report figures and table; README commands | figures, summary | Murad | Dec 16 |
| 9 | Stretch: E4/E5 fine-tuning, LoRA ablation | metrics | whoever is free | Dec 16–17 |
| 10 | Paper section, slides, contribution report | IEEE paper parts | all | Dec 17–18 |

Each member owns a module for the contribution report, and every member must be able to explain all of it
at the defence.

## 14. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Package conflicts on Python 3.12 (especially MOMENT) | Step 3 blocked | Separate venvs, `--no-deps`, one-day limit, fallback 7.4 |
| Installed API differs from this plan | Wasted time | Print signatures first (section 3) |
| Slice busy near the deadline | Runs unfinished | v2 first; resumable checkpoints; fine-tune A before B |
| Chronos-2 zero-shot is worse than the baselines | None for the grade | Report it; it motivates RQ2 |
| 30-step context too short for a pretrained model | Unfair to Chronos-2 | Section 8 ablation shows the effect |
| Test split touched twice by accident | Results invalid | `--final` guard copied from `evaluate._guard`; scoring only from the frozen config |
| Hugging Face download blocked on the server | No weights | Download once into `HF_HOME` on the server; never on laptops |

## 15. Execution plan (laptop writes code, server runs it)

Loop for every round: Claude writes code and tests on the laptop (CPU, synthetic data, fake pipelines, no
model downloads) -> `pytest -q` green -> Kanan commits and pushes from the laptop -> `git pull` on the server
-> Kanan runs the exact commands Claude gives (a short smoke run first, then `sbatch`) -> Kanan pastes the
output -> next round. Server outputs that belong in the repo (metrics JSON, figures, requirements files)
are committed from the server, then pulled on the laptop before the next round.

| Round | Laptop (Claude) | Server (Kanan) | Gate to continue |
|---|---|---|---|
| R0 | Plan, `fm/data.py` + tests (done) | Chronos venv (done); push + pull; `cryon.pth`; MOMENT `--no-deps` install and load test; print the full `fit` docstring and its windowing source | `import cryon.fm.data` works in both venvs; MOMENT loads or fallback 7.4 decided |
| R1 | `fm/common.py` (paths `results/metrics/fm/`, metrics JSON writer reusing `evaluate.block_stats/summarize/mae_by_quality`, `--final` guard, timing and peak memory); `fm/chronos2.py zeroshot [--context 30\|60\|120] [--limit N]`; `jobs/fm_chronos.sh`; tests with a fake pipeline (JSON keys equal `evaluate_run`'s, coverage, horizon picking, context ablation input) | Smoke: `zeroshot --split val --limit 2000` on the login node (CPU), then `sbatch` zero-shot + ablation on val for v2 and v1 | Val JSONs for `chronos2_zs` (30/60/120) on v1 and v2 |
| R2 | `chronos2.py finetune --train-area A\|B --seed S --lr L` using `Chronos2Pipeline.fit` (train series = 30 context + 15 future steps, `min_past=30`, validation = val windows, checkpoint every 250 steps, keep best by our val MAE h1-3); scoring of E1/E2/E3; tests with a fake `fit` | Grid: lr 1e-5 and 5e-5 on A seed 0 (v2); then Claude writes `configs/fm/chronos2_ft.yaml`; then seeds 0-2 on A and B | Frozen config committed; val JSONs for E1/E2/E3 `chronos2_ft` |
| R3 | `fm/moment.py` (embed + cache, MLP head, ridge) and `jobs/fm_moment.sh`, against the API printed in R0; tests (padding to 512 and mask, fake embedder) | Embedding job (v2, then v1), then heads | Val JSONs for `moment_mlp` and `moment_ridge` |
| R4 | `fm/evaluate_fm.py` (results table + paired-bootstrap claims of section 9) and tests on synthetic numbers | `--split val` first; then, once all configs are committed, **one** `--split test --final` per version (v2, v1) | `fm_claims.json` for v1 and v2 |
| R5 | Report figures and table (section 10) in `cryon.report`, README commands, stretch E4/E5 if time | Report job; commit results | Figures render |
| R6 | "Pretrained foundation models" section in the Docs report; material for paper, slides, contribution report | - | Team review |

Design choices fixed now:

- **Fine-tuning API:** `Chronos2Pipeline.fit` from the package, not a hand-written loop. Model selection
  uses our own metric (val MAE h1-3 on the median) by scoring saved checkpoints, not the package's loss.
  If `fit` cannot save intermediate checkpoints, train with `num_steps` from {500, 1500, 3000} and select
  among those three on validation.
- **Resume:** a fine-tune run is kept under 2 hours, so a killed job reruns that run from scratch; finished
  runs are skipped (their metrics JSON exists).
- **Missing values:** filled steps in the context are kept (same input as the LSTM); NaN only in the
  ablation's left padding and in fine-tuning targets. Checked in the R1 smoke run that Chronos-2 accepts NaN.
- **Seeds:** zero-shot is deterministic (s0 only); fine-tuning and heads use seeds 0, 1, 2.
- **Order on the server:** v2 first (demo data), then v1.
- **Deadline check:** R1 by Dec 11, R2 by Dec 14, R3 by Dec 13 (in parallel with R2's GPU time), R4 by Dec 15,
  R5 by Dec 16, R6 by Dec 18.

## 16. Revision 2 (2026-12-09): fixes for the weak points of sections 5-9

Status: approved by the team on 2026-12-09 and implemented on the laptop (tests green); waiting for the server smoke run. Sections 5-15 stay valid; this section adds to them or
replaces the named parts. Nothing from sections 5-15 is cut.

### 16.1 Weak points and fixes

| # | Weak point | Fix | Where |
|---|---|---|---|
| W1 | Chronos-2 sees only the pixel's own 30 steps; the spatial neighbour channel (which helped our `*_sp` models) and the filled flag are not used | Pass them as **past covariates**: `neigh` (neighbour-annulus series, `Xn`) and `filled` (flag). Three input variants, same model: `uni` (current), `uni+neigh`, `uni+neigh+filled`. Run zero-shot on all three, fine-tune on `uni` and on the best covariate variant | 16.2 |
| W2 | MOMENT gets 30 real steps in 512 (94 % padding) | Feed MOMENT a **real long history** (256 steps from the cube, `input_mask` marks missing steps) as the headline variant; keep the 30-step padded variant as the comparison | 16.3 |
| W3 | If MOMENT is weak we have one feature extractor only | Add **Chronos-2 encoder embeddings + the same MLP/ridge head** (`chronos2_emb_*`) as a second extractor | 16.3 |
| W4 | Learning rate chosen on E1 (area A) only | Grid on **both areas** (A for E1/E3/E4's base, B for E2/E5/E4's fine-tune), each on its own validation split | 16.4 |
| W5 | Results may sit near the baselines, so a plain MAE table shows little | Report what pretrained models add beyond MAE: **calibrated 80 % intervals** (coverage), MAE by motion tertile and by quality tertile, and a cheap **ensemble** (mean of LSTM and Chronos-2 fine-tuned). Save predictions (`.npz`) so ensembles and slices need no GPU | 16.5 |
| W6 | Fine-tuning input has no covariates | Covariate fine-tuning needs neighbour values over 45 steps: build `future_neigh` from the cube and the existing `neighbour_series` | 16.2 |

### 16.2 Chronos-2 with covariates

- Inputs become dicts `{"target": (L,), "past_covariates": {"neigh": (L,), "filled": (L,)}}` (format to be
  confirmed against `Chronos2Pipeline.predict` / `fit` docs on the server before coding; if past covariates
  are not accepted by `fit`, fine-tune with covariates is dropped and only zero-shot variants run).
- `neigh` = `Xn` channel of the window file (mm, relative to its own last value, same as the LSTM-sp input);
  for fine-tuning series of 45 steps, `fm.data.future_neigh(cube, d)` adds the 15 later neighbour values
  (reads only training windows, same no-leakage argument as `future_paths`).
- Model names: `chronos2_zs`, `chronos2_zs_neigh`, `chronos2_zs_neigh_filled`, `chronos2_ft`,
  `chronos2_ft_neigh` (and `chronos2_ft_neigh_filled` only if it wins on validation).
- Test: neighbour covariate never contains steps after t0 (same poisoning test as `long_context_mm`).

### 16.3 Feature extractors

- `moment_mlp` / `moment_ridge`: variant `ctx256` (256 real steps, headline) and `ctx30` (padded, the old
  plan). Early windows with fewer than 256 steps of history use `input_mask` = 0 on the missing part.
- `chronos2_emb_mlp` / `chronos2_emb_ridge`: embeddings from the Chronos-2 encoder (API to be checked:
  `Chronos2Pipeline.embed`), 30-step and 120-step context, same head, same seeds, same selection rule.
- Cache embeddings per variant under `data/processed/fm/`.

### 16.4 Learning-rate grid on both areas

`select` writes `lr_A` and `lr_B`. E1, E3 and the base of E4 use `lr_A`; E2, E5 and the fine-tune step of E4
use `lr_B`. Grid size: 2 lr x 2 areas = 4 runs per variant instead of 2.

### 16.5 Extra reporting (CPU only, no extra GPU)

- Every scored run also saves `<run>_<split>_pred.npz` (float16 predictions, window ids).
- `mae_by_motion`: MAE h1-3 in three bins of the context's absolute trend; written next to `mae_by_quality`.
- Claims added: `ensemble_beats_lstm_<A/B>` (mean of LSTM and Chronos-2 fine-tuned predictions, paired
  bootstrap vs LSTM), `<model>_coverage_ok` (80 % band covers 70-90 % of targets).
- Figures added: coverage by horizon, MAE by motion tertile.

### 16.6 Compute (honest estimate, per data version, 2g.20gb slice)

| Block | Old plan | Revision 2 |
|---|---|---|
| Chronos-2 zero-shot + context ablation | 0.5 h | 1.0 h (3 input variants x 3 contexts) |
| Learning-rate grid | 1.0 h | 2.0 h (both areas) |
| Fine-tuning: E1, E2 (3 seeds) | 3.0 h | 3.0 h |
| Fine-tuning with covariates: E1, E2 (3 seeds) | - | 3.0 h |
| Fine-tuning: E4, E5 (3 seeds) + LoRA | 3.5 h | 3.5 h |
| Scoring fine-tuned models | 0.5 h | 1.0 h |
| MOMENT embeddings (ctx256 + ctx30) | 1.0 h | 2.0 h |
| Chronos-2 embeddings | - | 0.5 h |
| Heads (MOMENT + Chronos-2) | 0.5 h | 0.5 h |
| **Total** | **9.5 h** | **16.5 h** |

Two versions with a 20 % margin: about **40 GPU hours**, up from 23: roughly 1.7 days of the slot instead of
one. Every job stays under the 8 h job limit (stages are split, finished runs are skipped on resubmit). If the
team does not want the larger budget, the cut order is: covariate fine-tuning on v1, Chronos-2 embeddings on v1,
`ctx30` MOMENT variant, LoRA. Nothing else changes.

### 16.7 Implementation order (laptop first, as in section 15)

| Round | Work | Needs from the server |
|---|---|---|
| R1b | `fm.data.future_neigh` + test; covariate inputs in `chronos2.py` (`--covariates none|neigh|neigh+filled`); per-area lr in `select`; prediction `.npz`; `mae_by_motion`; tests with fake pipelines | Output of the API check below; smoke run |
| R2b | `moment.py` ctx256 variant; `chronos2_emb` extractor; tests | MOMENT load output |
| R3b | `evaluate_fm.py`: ensemble and coverage claims, new figures | - |
| R4b | `jobs/fm.sh` stages for the new blocks; sbatch chain v2 then v1 | - |

API check on the server before R1b (paste the output):

```bash
cd /data/teams/team20/kanan-test
.venv-chronos/bin/python - <<'PY'
import inspect, chronos
P = chronos.Chronos2Pipeline
print("embed" in dir(P), [n for n in dir(P) if "emb" in n.lower()])
if hasattr(P, "embed"): print(inspect.signature(P.embed)); print((P.embed.__doc__ or "")[:1200])
src = inspect.getsource(P.fit)
print("past_covariates" in src, "future_covariates" in src, "callbacks" in src)
print((P.predict.__doc__ or "")[1400:3200])
PY
```
