# Cryon results [v1]

Test split, scored once with locked settings. Errors in mm of line-of-sight change from the last observed value. Horizons: 12 d, 24 d, 36 d, 96 d, 180 d. 'h1-3' pools the first three horizons.

## Noise

| area | noise sigma (audit, mm) |
|---|---|
| A | 7.54 |
| B | 6.66 |

## Area A (E1 A on A)

| forecaster | MAE 12d | MAE 24d | MAE 36d | MAE 96d | MAE 180d | MAE h1-3 | RMSE 12d | R2 12d | R2 36d | within 5 mm (h1-3) | direction acc 12d | skill vs best baseline (95 % CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline persistence (None) | 6.40 | 7.46 | 7.66 | 10.76 | 8.79 | 7.17 | 9.20 | -0.000 | -0.000 | 50.6 % | 0.0 % | - |
| baseline linear trend (30) | 5.61 | 6.75 | 7.61 | 11.11 | 9.07 | 6.66 | 8.04 | 0.236 | -0.006 | 55.8 % | 72.8 % | - |
| baseline mean of last k (12) **best** | 5.19 | 6.15 | 6.85 | 9.63 | 7.18 | 6.06 | 7.49 | 0.336 | 0.163 | 59.4 % | 79.4 % | - |
| baseline ridge (10.0) | 5.31 | 6.07 | 6.53 | 9.08 | 7.12 | 5.97 | 7.49 | 0.337 | 0.250 | 57.8 % | 78.5 % | - |
| baseline trend + seasonal (None) | 6.12 | 7.45 | 8.69 | 12.13 | 10.36 | 7.42 | 8.43 | 0.160 | -0.151 | 47.6 % | 69.7 % | - |
| **CNN** | 5.72 | 6.52 | 7.09 | 9.73 | 7.50 | 6.44 | 7.80 | 0.280 | 0.155 | 53.5 % | 77.0 % | -6.2 % (-16.8 to +2.9) no |
| **LSTM** | 5.07 | 5.98 | 6.44 | 8.99 | 6.82 | 5.83 | 7.33 | 0.364 | 0.246 | 60.2 % | 81.1 % | +3.9 % (+0.7 to +6.7) yes |
| **CNN residual** | 5.19 | 6.15 | 6.85 | 9.63 | 7.18 | 6.06 | 7.49 | 0.336 | 0.163 | 59.4 % | 79.4 % | -0.0 % (-0.0 to +0.0) no |
| **LSTM residual** | 5.19 | 6.15 | 6.85 | 9.63 | 7.18 | 6.06 | 7.49 | 0.336 | 0.163 | 59.4 % | 79.4 % | -0.0 % (-0.0 to +0.0) no |
| **CNN spatial** | 5.19 | 6.15 | 6.85 | 9.63 | 7.18 | 6.06 | 7.49 | 0.336 | 0.163 | 59.4 % | 79.4 % | -0.0 % (-0.0 to +0.0) no |
| **LSTM spatial** | 5.19 | 6.15 | 6.85 | 9.63 | 7.18 | 6.06 | 7.49 | 0.336 | 0.163 | 59.4 % | 79.4 % | -0.0 % (-0.0 to +0.0) no |

## Area B (E2 B on B)

| forecaster | MAE 12d | MAE 24d | MAE 36d | MAE 96d | MAE 180d | MAE h1-3 | RMSE 12d | R2 12d | R2 36d | within 5 mm (h1-3) | direction acc 12d | skill vs best baseline (95 % CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline persistence (None) | 7.71 | 8.92 | 9.39 | 9.83 | 7.99 | 8.67 | 11.51 | -0.000 | -0.000 | 45.0 % | 0.0 % | - |
| baseline linear trend (30) | 6.54 | 7.01 | 7.62 | 8.00 | 5.82 | 7.06 | 9.55 | 0.311 | 0.338 | 51.0 % | 73.5 % | - |
| baseline mean of last k (12) **best** | 6.36 | 6.73 | 7.20 | 7.03 | 4.53 | 6.76 | 9.30 | 0.347 | 0.399 | 53.2 % | 75.3 % | - |
| baseline ridge (10.0) | 6.20 | 6.66 | 6.93 | 6.89 | 4.23 | 6.60 | 9.14 | 0.370 | 0.435 | 54.5 % | 76.7 % | - |
| baseline trend + seasonal (None) | 7.99 | 9.63 | 11.53 | 13.49 | 9.79 | 9.71 | 11.25 | 0.046 | -0.394 | 38.3 % | 63.9 % | - |
| **CNN** | 6.16 | 6.80 | 7.15 | 7.33 | 4.60 | 6.70 | 9.09 | 0.376 | 0.405 | 53.2 % | 76.5 % | +0.9 % (-1.3 to +3.2) no |
| **LSTM** | 6.05 | 6.55 | 6.85 | 6.86 | 4.28 | 6.48 | 8.96 | 0.394 | 0.450 | 55.6 % | 77.1 % | +4.2 % (+2.3 to +6.6) yes |
| **CNN residual** | 6.11 | 6.55 | 6.87 | 6.86 | 4.24 | 6.51 | 9.02 | 0.386 | 0.442 | 55.4 % | 76.8 % | +3.8 % (+1.9 to +6.1) yes |
| **LSTM residual** | 6.06 | 6.55 | 6.95 | 6.96 | 4.34 | 6.52 | 8.97 | 0.394 | 0.438 | 55.0 % | 77.8 % | +3.6 % (+1.2 to +6.6) yes |
| **CNN spatial** | 6.12 | 6.55 | 6.85 | 6.83 | 4.25 | 6.51 | 9.02 | 0.386 | 0.448 | 55.4 % | 76.7 % | +3.8 % (+2.0 to +6.3) yes |
| **LSTM spatial** | 6.12 | 6.59 | 6.93 | 7.01 | 4.35 | 6.55 | 9.02 | 0.387 | 0.439 | 55.2 % | 77.1 % | +3.2 % (+1.1 to +6.1) yes |

## Transfer A to B

| model | E1 A on A | E2 B on B | E3 A model on B | E4 A fine-tuned on 10 % B | E5 10 % B from scratch | E3/E2 (95 % CI) | fine-tune helps | start from A helps |
|---|---|---|---|---|---|---|---|---|
| CNN | 6.44 | 6.70 | 6.67 | 6.54 | 6.54 | 0.995 (0.962-1.024) | +0.128 mm | -0.006 mm |
| LSTM | 5.83 | 6.48 | 6.57 | 6.57 | 6.44 | 1.014 (1.007-1.025) | +0.001 mm | -0.129 mm |
| CNN residual | 6.06 | 6.51 | 6.76 | 6.62 | 6.61 | 1.039 (1.020-1.067) | +0.147 mm | -0.010 mm |
| LSTM residual | 6.06 | 6.52 | 6.76 | 6.62 | 6.61 | 1.037 (1.013-1.072) | +0.149 mm | -0.001 mm |
| CNN spatial | 6.06 | 6.51 | 6.76 | 6.60 | 6.60 | 1.040 (1.020-1.069) | +0.162 mm | +0.001 mm |
| LSTM spatial | 6.06 | 6.55 | 6.76 | 6.57 | 6.56 | 1.033 (1.012-1.068) | +0.194 mm | -0.007 mm |

MAE h1-3 in mm, mean of seeds. Transfer is accepted if E3/E2 <= 1.10. 'helps' columns: MAE reduction of E4 vs E3 and vs E5 (positive = E4 better).

## Metric definitions

- MAE / RMSE / R2: on the change from the last observed value, masked (filled or missing targets never scored).
- within 5 mm: share of forecasts with absolute error <= 5 mm (tolerance accuracy).
- direction acc: among true changes of at least 5 mm, share where the forecast has the same sign.
- skill and its 95 % CI: from claims.json (block bootstrap, 1000 draws, horizons 1-3).
