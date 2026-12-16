# Post-hoc robustness of the test claims

Post-hoc, computed after the single test scoring. Same locked checkpoints, baselines and test windows; nothing retrained or retuned. claims.json stays the record. Bootstrap 2000x: blocks with replacement, origins by moving blocks of 3. Wide-grid baselines are chosen on validation, as the locked ones were.

## Area A (E1): 13 origins, 23 test blocks

Baselines, test MAE h1-3 (mm), setting chosen on validation:

| family | locked grid | wide grid |
|---|---|---|
| persistence | 4.017 (None) | 4.017 (None) |
| linear | 3.227 (30) | 3.227 (30) |
| mean | 3.054 (12) | 3.054 (12) |
| ridge | 3.041 (10.0) | 3.041 (10000.0) |
| ses | - | 3.040 (0.1) |
| trend_seasonal | 4.363 (None) | 4.363 (None) |

Locked best: ridge; wide-grid best on validation: ses.

**lstm** (test MAE 3.009 mm)

| against | skill | CI blocks only | CI dates only | CI dates + blocks |
|---|---|---|---|---|
| locked_ridge (claimed) | +1.0 % | +0.5 to +1.4 % | +0.5 to +1.4 % | +0.1 to +1.8 % |
| locked_persistence | +25.1 % | +23.3 to +26.8 % | +14.4 to +30.4 % | +13.8 to +30.7 % |
| locked_linear | +6.7 % | +4.7 to +9.0 % | +5.5 to +7.5 % | +3.4 to +9.9 % |
| locked_mean | +1.4 % | +0.7 to +2.1 % | -0.0 to +4.0 % | -0.6 to +4.2 % |
| locked_trend_seasonal | +31.0 % | +25.6 to +37.3 % | +25.1 to +38.3 % | +21.3 to +41.3 % |
| wide_ses (val choice) | +1.0 % | +0.2 to +1.9 % | -0.2 to +3.5 % | -0.4 to +4.1 % |

**cnn** (test MAE 3.031 mm)

| against | skill | CI blocks only | CI dates only | CI dates + blocks |
|---|---|---|---|---|
| locked_ridge (claimed) | +0.3 % | -0.1 to +0.8 % | -0.6 to +0.8 % | -0.9 to +1.1 % |
| locked_persistence | +24.5 % | +22.7 to +26.4 % | +13.6 to +29.9 % | +13.0 to +30.3 % |
| locked_linear | +6.1 % | +4.0 to +8.4 % | +4.8 to +6.8 % | +2.6 to +9.1 % |
| locked_mean | +0.7 % | -0.1 to +1.5 % | -0.6 to +2.5 % | -1.3 to +2.9 % |
| locked_trend_seasonal | +30.5 % | +25.0 to +36.9 % | +24.7 to +37.2 % | +20.9 to +40.2 % |
| wide_ses (val choice) | +0.3 % | -0.5 to +1.2 % | -0.6 to +2.0 % | -1.0 to +2.6 % |

## Area B (E2): 13 origins, 24 test blocks

Baselines, test MAE h1-3 (mm), setting chosen on validation:

| family | locked grid | wide grid |
|---|---|---|
| persistence | 3.826 (None) | 3.826 (None) |
| linear | 3.042 (30) | 3.042 (30) |
| mean | 2.845 (12) | 2.774 (30) |
| ridge | 2.786 (10.0) | 2.786 (10000.0) |
| ses | - | 2.797 (0.1) |
| trend_seasonal | 4.362 (None) | 4.362 (None) |

Locked best: ridge; wide-grid best on validation: ses.

**lstm** (test MAE 2.762 mm)

| against | skill | CI blocks only | CI dates only | CI dates + blocks |
|---|---|---|---|---|
| locked_ridge (claimed) | +0.9 % | +0.1 to +1.8 % | +0.0 to +1.8 % | -0.4 to +2.5 % |
| locked_persistence | +27.8 % | +26.1 to +29.0 % | +16.0 to +35.1 % | +15.8 to +35.7 % |
| locked_linear | +9.2 % | +6.3 to +12.7 % | +7.0 to +10.9 % | +4.8 to +13.1 % |
| locked_mean | +2.9 % | +1.3 to +4.7 % | +1.3 to +3.6 % | +0.3 to +4.7 % |
| locked_trend_seasonal | +36.7 % | +33.8 to +39.3 % | +27.4 to +45.5 % | +26.6 to +46.3 % |
| wide_ses (val choice) | +1.3 % | +0.1 to +2.2 % | +0.3 to +1.8 % | -0.6 to +2.7 % |

**cnn** (test MAE 2.786 mm)

| against | skill | CI blocks only | CI dates only | CI dates + blocks |
|---|---|---|---|---|
| locked_ridge (claimed) | +0.0 % | -0.9 to +1.0 % | -0.6 to +0.4 % | -1.4 to +1.2 % |
| locked_persistence | +27.2 % | +25.6 to +28.3 % | +15.4 to +34.3 % | +15.1 to +34.8 % |
| locked_linear | +8.4 % | +5.6 to +11.6 % | +6.4 to +9.9 % | +4.0 to +12.0 % |
| locked_mean | +2.1 % | +0.4 to +3.6 % | -0.1 to +2.7 % | -0.9 to +3.8 % |
| locked_trend_seasonal | +36.1 % | +33.5 to +38.5 % | +27.0 to +44.6 % | +26.2 to +45.4 % |
| wide_ses (val choice) | +0.4 % | -0.7 to +1.3 % | -1.1 to +1.0 % | -1.9 to +1.7 % |
