# Cryon results [v2]

Test split, scored once with locked settings. Errors in mm of line-of-sight change from the last observed value. Horizons: 12 d, 24 d, 36 d, 96 d, 180 d. 'h1-3' pools the first three horizons.

## Noise

| area | noise sigma (audit, mm) |
|---|---|
| A | 3.14 |
| B | 3.04 |

## Area A (E1 A on A)

| forecaster | MAE 12d | MAE 24d | MAE 36d | MAE 96d | MAE 180d | MAE h1-3 | RMSE 12d | R2 12d | R2 36d | within 5 mm (h1-3) | direction acc 12d | skill vs best baseline (95 % CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline persistence (None) | 3.64 | 4.17 | 4.24 | 4.66 | 3.69 | 4.02 | 5.32 | -0.000 | -0.001 | 72.8 % | 0.0 % | - |
| baseline linear trend (30) | 3.00 | 3.27 | 3.42 | 4.24 | 3.59 | 3.23 | 4.28 | 0.354 | 0.351 | 79.8 % | 83.1 % | - |
| baseline mean of last k (12) | 2.86 | 3.09 | 3.21 | 3.67 | 2.39 | 3.05 | 4.10 | 0.407 | 0.423 | 82.2 % | 85.9 % | - |
| baseline ridge (10.0) **best** | 2.82 | 3.11 | 3.19 | 3.61 | 2.29 | 3.04 | 4.07 | 0.414 | 0.425 | 82.1 % | 86.3 % | - |
| baseline trend + seasonal (None) | 3.65 | 4.42 | 5.03 | 6.93 | 5.30 | 4.36 | 5.05 | 0.099 | -0.284 | 67.8 % | 71.3 % | - |
| **CNN** | 2.82 | 3.10 | 3.17 | 3.59 | 2.30 | 3.03 | 4.07 | 0.415 | 0.432 | 82.6 % | 86.2 % | +0.3 % (-0.1 to +0.8) no |
| **LSTM** | 2.81 | 3.08 | 3.14 | 3.58 | 2.30 | 3.01 | 4.06 | 0.419 | 0.437 | 82.7 % | 86.3 % | +1.0 % (+0.4 to +1.4) yes |
| **CNN residual** | 2.81 | 3.08 | 3.15 | 3.60 | 2.29 | 3.02 | 4.07 | 0.416 | 0.436 | 82.7 % | 86.3 % | +0.8 % (+0.3 to +1.2) yes |
| **LSTM residual** | 2.81 | 3.08 | 3.16 | 3.58 | 2.28 | 3.02 | 4.05 | 0.420 | 0.437 | 82.7 % | 86.1 % | +0.8 % (+0.3 to +1.3) yes |
| **CNN spatial** | 2.82 | 3.07 | 3.16 | 3.59 | 2.28 | 3.01 | 4.06 | 0.419 | 0.436 | 82.7 % | 86.3 % | +0.9 % (+0.3 to +1.4) yes |
| **LSTM spatial** | 2.82 | 3.08 | 3.16 | 3.58 | 2.27 | 3.02 | 4.05 | 0.421 | 0.435 | 82.6 % | 86.2 % | +0.6 % (-0.2 to +1.3) no |

## Area B (E2 B on B)

| forecaster | MAE 12d | MAE 24d | MAE 36d | MAE 96d | MAE 180d | MAE h1-3 | RMSE 12d | R2 12d | R2 36d | within 5 mm (h1-3) | direction acc 12d | skill vs best baseline (95 % CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline persistence (None) | 3.49 | 4.03 | 3.95 | 4.26 | 3.46 | 3.83 | 5.19 | -0.000 | -0.000 | 73.5 % | 0.0 % | - |
| baseline linear trend (30) | 2.85 | 3.13 | 3.15 | 3.47 | 2.80 | 3.04 | 4.21 | 0.341 | 0.333 | 81.7 % | 80.0 % | - |
| baseline mean of last k (12) | 2.70 | 2.92 | 2.92 | 3.08 | 2.04 | 2.84 | 4.02 | 0.400 | 0.419 | 83.8 % | 82.7 % | - |
| baseline ridge (10.0) **best** | 2.65 | 2.87 | 2.84 | 2.97 | 1.99 | 2.79 | 3.93 | 0.426 | 0.452 | 84.5 % | 82.4 % | - |
| baseline trend + seasonal (None) | 3.73 | 4.49 | 4.87 | 5.95 | 4.79 | 4.36 | 5.11 | 0.030 | -0.359 | 67.4 % | 67.8 % | - |
| **CNN** | 2.63 | 2.87 | 2.85 | 2.97 | 1.96 | 2.79 | 3.94 | 0.424 | 0.446 | 84.3 % | 82.2 % | +0.0 % (-0.9 to +1.0) no |
| **LSTM** | 2.61 | 2.85 | 2.83 | 2.95 | 1.94 | 2.76 | 3.92 | 0.430 | 0.456 | 84.5 % | 82.4 % | +0.9 % (+0.1 to +1.8) yes |
| **CNN residual** | 2.62 | 2.85 | 2.84 | 2.96 | 1.93 | 2.77 | 3.92 | 0.429 | 0.451 | 84.5 % | 82.7 % | +0.6 % (-0.1 to +1.5) no |
| **LSTM residual** | 2.63 | 2.86 | 2.85 | 2.96 | 1.95 | 2.78 | 3.93 | 0.427 | 0.449 | 84.4 % | 82.5 % | +0.2 % (-0.5 to +1.1) no |
| **CNN spatial** | 2.61 | 2.84 | 2.83 | 2.96 | 1.94 | 2.76 | 3.91 | 0.433 | 0.458 | 84.6 % | 82.8 % | +1.0 % (+0.4 to +1.7) yes |
| **LSTM spatial** | 2.63 | 2.86 | 2.84 | 2.96 | 1.96 | 2.78 | 3.92 | 0.430 | 0.456 | 84.4 % | 82.9 % | +0.4 % (-0.3 to +1.2) no |

## Transfer A to B

| model | E1 A on A | E2 B on B | E3 A model on B | E4 A fine-tuned on 10 % B | E5 10 % B from scratch | E3/E2 (95 % CI) | fine-tune helps | start from A helps |
|---|---|---|---|---|---|---|---|---|
| CNN | 3.03 | 2.79 | 2.82 | 2.78 | 2.79 | 1.011 (1.002-1.018) | +0.035 mm | +0.010 mm |
| LSTM | 3.01 | 2.76 | 2.81 | 2.79 | 2.80 | 1.017 (1.009-1.027) | +0.021 mm | +0.014 mm |
| CNN residual | 3.02 | 2.77 | 2.81 | 2.78 | 2.78 | 1.015 (1.011-1.018) | +0.034 mm | +0.003 mm |
| LSTM residual | 3.02 | 2.78 | 2.82 | 2.80 | 2.80 | 1.013 (1.009-1.017) | +0.015 mm | -0.005 mm |
| CNN spatial | 3.01 | 2.76 | 2.81 | 2.77 | 2.78 | 1.017 (1.010-1.025) | +0.038 mm | +0.007 mm |
| LSTM spatial | 3.02 | 2.78 | 2.82 | 2.79 | 2.80 | 1.015 (1.008-1.024) | +0.029 mm | +0.007 mm |

MAE h1-3 in mm, mean of seeds. Transfer is accepted if E3/E2 <= 1.10. 'helps' columns: MAE reduction of E4 vs E3 and vs E5 (positive = E4 better).

## Compared with v1

| | v1 | v2 |
|---|---|---|
| noise sigma A (mm) | 7.54 | 3.14 |
| noise sigma B (mm) | 6.66 | 3.04 |
| A best baseline, MAE h1-3 (mm) | 6.06 | 3.04 |
| A CNN, MAE h1-3 (mm) | 6.44 | 3.03 |
| A LSTM, MAE h1-3 (mm) | 5.83 | 3.01 |
| A CNN residual, MAE h1-3 (mm) | 6.06 | 3.02 |
| A LSTM residual, MAE h1-3 (mm) | 6.06 | 3.02 |
| A CNN spatial, MAE h1-3 (mm) | 6.06 | 3.01 |
| A LSTM spatial, MAE h1-3 (mm) | 6.06 | 3.02 |
| A CNN, skill | -6.2 % | +0.3 % |
| A LSTM, skill | +3.9 % | +1.0 % |
| A CNN residual, skill | -0.0 % | +0.8 % |
| A LSTM residual, skill | -0.0 % | +0.8 % |
| A CNN spatial, skill | -0.0 % | +0.9 % |
| A LSTM spatial, skill | -0.0 % | +0.6 % |
| B best baseline, MAE h1-3 (mm) | 6.76 | 2.79 |
| B CNN, MAE h1-3 (mm) | 6.70 | 2.79 |
| B LSTM, MAE h1-3 (mm) | 6.48 | 2.76 |
| B CNN residual, MAE h1-3 (mm) | 6.51 | 2.77 |
| B LSTM residual, MAE h1-3 (mm) | 6.52 | 2.78 |
| B CNN spatial, MAE h1-3 (mm) | 6.51 | 2.76 |
| B LSTM spatial, MAE h1-3 (mm) | 6.55 | 2.78 |
| B CNN, skill | +0.9 % | +0.0 % |
| B LSTM, skill | +4.2 % | +0.9 % |
| B CNN residual, skill | +3.8 % | +0.6 % |
| B LSTM residual, skill | +3.6 % | +0.2 % |
| B CNN spatial, skill | +3.8 % | +1.0 % |
| B LSTM spatial, skill | +3.2 % | +0.4 % |

MAE is lower when the targets are less noisy, so compare skill (each run against its own best baseline) to judge the models.

## Metric definitions

- MAE / RMSE / R2: on the change from the last observed value, masked (filled or missing targets never scored).
- within 5 mm: share of forecasts with absolute error <= 5 mm (tolerance accuracy).
- direction acc: among true changes of at least 5 mm, share where the forecast has the same sign.
- skill and its 95 % CI: from claims.json (block bootstrap, 1000 draws, horizons 1-3).
