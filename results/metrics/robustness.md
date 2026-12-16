# Post-hoc robustness of the test claims

Post-hoc, computed after the single test scoring. Same locked checkpoints, baselines and test windows; nothing retrained or retuned. claims.json stays the record. Bootstrap 2000x: blocks with replacement, origins by moving blocks of 3. Wide-grid baselines are chosen on validation, as the locked ones were.

## Area A (E1): 13 origins, 26 test blocks

Baselines, test MAE h1-3 (mm), setting chosen on validation:

| family | locked grid | wide grid |
|---|---|---|
| persistence | 7.174 (None) | 7.174 (None) |
| linear | 6.658 (30) | 6.658 (30) |
| mean | 6.065 (12) | 6.065 (12) |
| ridge | 5.973 (10.0) | 5.973 (10000.0) |
| ses | - | 5.896 (0.1) |
| trend_seasonal | 7.419 (None) | 7.419 (None) |

Locked best: mean; wide-grid best on validation: mean.

**lstm** (test MAE 5.827 mm)

| against | skill | CI blocks only | CI dates only | CI dates + blocks |
|---|---|---|---|---|
| locked_mean (claimed) | +3.9 % | +0.6 to +6.8 % | +2.5 to +4.7 % | -1.9 to +8.8 % |
| locked_persistence | +18.8 % | +15.2 to +22.1 % | +12.6 to +25.6 % | +10.5 to +27.4 % |
| locked_linear | +12.5 % | +7.0 to +17.5 % | +9.8 to +15.4 % | +4.4 to +21.1 % |
| locked_ridge | +2.4 % | -1.7 to +8.2 % | -1.1 to +8.7 % | -3.8 to +12.1 % |
| locked_trend_seasonal | +21.5 % | +15.3 to +27.3 % | +17.7 to +29.8 % | +14.3 to +34.8 % |
| wide_mean (val choice) | +3.9 % | +0.6 to +6.8 % | +2.5 to +4.7 % | -1.9 to +8.8 % |

**cnn** (test MAE 6.444 mm)

| against | skill | CI blocks only | CI dates only | CI dates + blocks |
|---|---|---|---|---|
| locked_mean (claimed) | -6.2 % | -17.6 to +2.6 % | -17.8 to +0.2 % | -27.4 to +4.1 % |
| locked_persistence | +10.2 % | -3.0 to +19.6 % | -1.7 to +15.7 % | -10.7 to +21.9 % |
| locked_linear | +3.2 % | -3.6 to +9.7 % | -5.6 to +8.7 % | -12.6 to +11.5 % |
| locked_ridge | -7.9 % | -14.6 to -1.4 % | -15.0 to -4.3 % | -20.7 to -1.1 % |
| locked_trend_seasonal | +13.2 % | +8.5 to +18.4 % | +9.6 to +18.3 % | +5.7 to +22.3 % |
| wide_mean (val choice) | -6.2 % | -17.6 to +2.6 % | -17.8 to +0.2 % | -27.4 to +4.1 % |

## Area B (E2): 13 origins, 25 test blocks

Baselines, test MAE h1-3 (mm), setting chosen on validation:

| family | locked grid | wide grid |
|---|---|---|
| persistence | 8.673 (None) | 8.673 (None) |
| linear | 7.057 (30) | 7.057 (30) |
| mean | 6.765 (12) | 6.461 (30) |
| ridge | 6.598 (10.0) | 6.598 (10000.0) |
| ses | - | 6.575 (0.1) |
| trend_seasonal | 9.715 (None) | 9.715 (None) |

Locked best: mean; wide-grid best on validation: mean.

**lstm** (test MAE 6.482 mm)

| against | skill | CI blocks only | CI dates only | CI dates + blocks |
|---|---|---|---|---|
| locked_mean (claimed) | +4.2 % | +2.4 to +6.7 % | +1.4 to +8.7 % | +0.3 to +10.0 % |
| locked_persistence | +25.3 % | +23.0 to +27.5 % | +10.4 to +33.0 % | +8.8 to +32.9 % |
| locked_linear | +8.1 % | +5.4 to +11.8 % | +6.1 to +9.9 % | +2.7 to +13.3 % |
| locked_ridge | +1.8 % | +0.6 to +3.0 % | +0.6 to +2.4 % | -0.9 to +4.0 % |
| locked_trend_seasonal | +33.3 % | +31.0 to +35.8 % | +21.0 to +38.5 % | +19.9 to +38.9 % |
| wide_mean (val choice) | -0.3 % | -1.7 to +1.5 % | -2.3 to +2.6 % | -3.1 to +3.8 % |

**cnn** (test MAE 6.703 mm)

| against | skill | CI blocks only | CI dates only | CI dates + blocks |
|---|---|---|---|---|
| locked_mean (claimed) | +0.9 % | -1.1 to +3.2 % | -4.0 to +5.6 % | -5.9 to +7.2 % |
| locked_persistence | +22.7 % | +18.9 to +25.7 % | +7.7 to +31.2 % | +5.4 to +31.0 % |
| locked_linear | +5.0 % | +1.7 to +8.7 % | +1.3 to +6.8 % | -2.5 to +10.3 % |
| locked_ridge | -1.6 % | -3.9 to +0.1 % | -6.0 to +0.5 % | -6.9 to +1.4 % |
| locked_trend_seasonal | +31.0 % | +28.0 to +33.9 % | +19.0 to +36.3 % | +17.8 to +37.2 % |
| wide_mean (val choice) | -3.7 % | -6.8 to -1.2 % | -8.8 to +0.0 % | -10.7 to +1.4 % |
