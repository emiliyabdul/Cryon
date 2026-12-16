# Foundation models, v2, val split

MAE in mm, horizons 1-3 pooled, mean ± std over seeds. Coverage = share of targets inside the 0.1-0.9 quantile band (ideal 0.80).

| Exp | Model | MAE h1-3 | Coverage h1 | Params (M) | Trainable (M) | Training | Inference / 1000 | Peak GPU |
|---|---|---|---|---|---|---|---|---|
| E1 | best baseline | 3.554 ± 0.000 | - | - | - | - | - | - |
| E1 | Chronos-2 fine-tuned | 3.551 ± 0.001 | 0.74 | 119.5 | 119.48 | 2.2 min | 0.354 s | 3.0 GB |
| E1 | chronos2_ft_lr1e-05 | 3.550 ± 0.000 | 0.74 | - | - | - | 0.165 s | 1.6 GB |
| E1 | chronos2_ft_lr5e-05 | 3.562 ± 0.000 | 0.74 | - | - | - | 0.160 s | 1.6 GB |
| E1 | Chronos-2 fine-tuned + neighbours + flag | 3.538 ± 0.002 | 0.75 | 119.5 | 119.48 | 2.5 min | 0.943 s | 3.0 GB |
| E1 | Chronos-2 LoRA | 3.538 ± 0.000 | 0.74 | 119.5 | 1.21 | 4.7 min | 0.339 s | 1.9 GB |
| E1 | Chronos-2 LoRA, lr 1e-4 | 3.539 ± 0.000 | 0.74 | 119.5 | 1.21 | 2.9 min | 0.341 s | 1.9 GB |
| E1 | Chronos-2 zero-shot | 3.648 ± 0.000 | 0.70 | 119.5 | 0.00 | - | 0.352 s | 0.7 GB |
| E1 | Chronos-2 zero-shot, 120 steps | 3.595 ± 0.000 | 0.69 | 119.5 | 0.00 | - | 0.709 s | 0.9 GB |
| E1 | Chronos-2 zero-shot, 60 steps | 3.606 ± 0.000 | 0.67 | 119.5 | 0.00 | - | 0.462 s | 0.8 GB |
| E1 | Chronos-2 zero-shot + neighbours | 3.643 ± 0.000 | 0.71 | 119.5 | 0.00 | - | 0.637 s | 0.7 GB |
| E1 | Chronos-2 zero-shot + neighbours + flag | 3.620 ± 0.000 | 0.67 | 119.5 | 0.00 | - | 0.939 s | 0.7 GB |
| E1 | Chronos-2 embeddings 120 steps + MLP | 3.721 ± 0.002 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E1 | Chronos-2 embeddings 120 steps + ridge | 3.773 ± 0.000 | - | 119.5 | - | - | 0.783 s | 1.0 GB |
| E1 | Chronos-2 embeddings + MLP | 3.654 ± 0.003 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E1 | Chronos-2 embeddings + ridge | 3.701 ± 0.000 | - | 119.5 | - | - | 0.416 s | 0.7 GB |
| E1 | Ensemble LSTM + Chronos-2 fine-tuned | 3.529 ± 0.001 | - | - | - | - | - | - |
| E1 | LSTM (original) | 3.527 ± 0.004 | - | - | - | - | - | - |
| E1 | MOMENT 256 steps + MLP | 4.164 ± 0.003 | - | 341.2 | 0.26 | 0.1 min | 0.000 s | 0.9 GB |
| E1 | MOMENT 256 steps + ridge | 4.297 ± 0.000 | - | 341.2 | - | - | 2.266 s | 3.3 GB |
| E1 | MOMENT 30 steps + MLP | 3.698 ± 0.003 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E1 | MOMENT 30 steps + ridge | 3.800 ± 0.000 | - | 341.2 | - | - | 2.263 s | 3.3 GB |
| E2 | best baseline | 3.346 ± 0.000 | - | - | - | - | - | - |
| E2 | Chronos-2 fine-tuned | 3.313 ± 0.001 | 0.74 | 119.5 | 119.48 | 2.8 min | 0.339 s | 3.0 GB |
| E2 | chronos2_ft_lr1e-05 | 3.314 ± 0.000 | 0.74 | - | - | - | 0.171 s | 1.6 GB |
| E2 | chronos2_ft_lr5e-05 | 3.323 ± 0.000 | 0.74 | - | - | - | 0.164 s | 1.6 GB |
| E2 | Chronos-2 fine-tuned + neighbours + flag | 3.295 ± 0.002 | 0.73 | 119.5 | 119.48 | 2.8 min | 0.942 s | 3.0 GB |
| E2 | Chronos-2 zero-shot | 3.486 ± 0.000 | 0.68 | 119.5 | 0.00 | - | 0.343 s | 0.7 GB |
| E2 | Chronos-2 zero-shot, 120 steps | 3.315 ± 0.000 | 0.70 | 119.5 | 0.00 | - | 0.706 s | 0.9 GB |
| E2 | Chronos-2 zero-shot, 60 steps | 3.420 ± 0.000 | 0.65 | 119.5 | 0.00 | - | 0.458 s | 0.8 GB |
| E2 | Chronos-2 zero-shot + neighbours | 3.470 ± 0.000 | 0.69 | 119.5 | 0.00 | - | 0.624 s | 0.7 GB |
| E2 | Chronos-2 zero-shot + neighbours + flag | 3.433 ± 0.000 | 0.66 | 119.5 | 0.00 | - | 0.943 s | 0.7 GB |
| E2 | Chronos-2 embeddings 120 steps + MLP | 3.409 ± 0.008 | - | 119.5 | 0.40 | 0.1 min | 0.001 s | 1.3 GB |
| E2 | Chronos-2 embeddings 120 steps + ridge | 3.484 ± 0.000 | - | 119.5 | - | - | 0.785 s | 1.0 GB |
| E2 | Chronos-2 embeddings + MLP | 3.368 ± 0.005 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E2 | Chronos-2 embeddings + ridge | 3.415 ± 0.000 | - | 119.5 | - | - | 0.401 s | 0.7 GB |
| E2 | Ensemble LSTM + Chronos-2 fine-tuned | 3.307 ± 0.001 | - | - | - | - | - | - |
| E2 | LSTM (original) | 3.312 ± 0.003 | - | - | - | - | - | - |
| E2 | MOMENT 256 steps + MLP | 3.964 ± 0.004 | - | 341.2 | 0.26 | 0.1 min | 0.000 s | 0.9 GB |
| E2 | MOMENT 256 steps + ridge | 4.144 ± 0.000 | - | 341.2 | - | - | 2.264 s | 3.3 GB |
| E2 | MOMENT 30 steps + MLP | 3.422 ± 0.005 | - | 341.2 | 0.26 | 0.1 min | 0.000 s | 0.9 GB |
| E2 | MOMENT 30 steps + ridge | 3.560 ± 0.000 | - | 341.2 | - | - | 2.263 s | 3.3 GB |
| E3 | best baseline | 3.346 ± 0.000 | - | - | - | - | - | - |
| E3 | Chronos-2 fine-tuned | 3.321 ± 0.007 | 0.72 | 119.5 | 119.48 | 2.2 min | 0.340 s | 3.0 GB |
| E3 | Chronos-2 fine-tuned + neighbours + flag | 3.303 ± 0.005 | 0.73 | 119.5 | 119.48 | 2.5 min | 0.949 s | 3.0 GB |
| E3 | Chronos-2 embeddings 120 steps + MLP | 3.479 ± 0.005 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E3 | Chronos-2 embeddings 120 steps + ridge | 3.511 ± 0.000 | - | 119.5 | - | - | 0.783 s | 1.0 GB |
| E3 | Chronos-2 embeddings + MLP | 3.408 ± 0.007 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E3 | Chronos-2 embeddings + ridge | 3.440 ± 0.000 | - | 119.5 | - | - | 0.416 s | 0.7 GB |
| E3 | Ensemble LSTM + Chronos-2 fine-tuned | 3.325 ± 0.007 | - | - | - | - | - | - |
| E3 | LSTM (original) | 3.343 ± 0.007 | - | - | - | - | - | - |
| E3 | MOMENT 256 steps + MLP | 4.024 ± 0.000 | - | 341.2 | 0.26 | 0.1 min | 0.000 s | 0.9 GB |
| E3 | MOMENT 256 steps + ridge | 4.136 ± 0.000 | - | 341.2 | - | - | 2.266 s | 3.3 GB |
| E3 | MOMENT 30 steps + MLP | 3.501 ± 0.010 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E3 | MOMENT 30 steps + ridge | 3.567 ± 0.000 | - | 341.2 | - | - | 2.263 s | 3.3 GB |
| E4 | best baseline | 3.346 ± 0.000 | - | - | - | - | - | - |
| E4 | Chronos-2 fine-tuned | 3.320 ± 0.001 | 0.74 | 119.5 | 119.48 | 2.1 min | 0.342 s | 3.0 GB |
| E4 | LSTM (original) | 3.322 ± 0.004 | - | - | - | - | - | - |
| E5 | best baseline | 3.346 ± 0.000 | - | - | - | - | - | - |
| E5 | Chronos-2 fine-tuned | 3.318 ± 0.000 | 0.74 | 119.5 | 119.48 | 2.1 min | 0.338 s | 3.0 GB |
| E5 | LSTM (original) | 3.341 ± 0.010 | - | - | - | - | - | - |

## Claims

| Claim | Allowed | Estimate | 95 % interval |
|---|---|---|---|
| chronos2_ft_beats_baseline_A | no | 0.0006 (skill) | [-0.0116, 0.0134] |
| chronos2_ft_beats_lstm_A | no | -0.0239 mm | [-0.0574, 0.0046] |
| chronos2_ft_coverage_ok_A | yes | 0.721 (coverage) | 0.70-0.90 |
| chronos2_ft_lr1e-05_beats_baseline_A | no | 0.0010 (skill) | [-0.0132, 0.0137] |
| chronos2_ft_lr1e-05_beats_lstm_A | no | -0.0227 mm | [-0.0573, 0.0058] |
| chronos2_ft_lr1e-05_coverage_ok_A | yes | 0.722 (coverage) | 0.70-0.90 |
| chronos2_ft_lr5e-05_beats_baseline_A | no | -0.0025 (skill) | [-0.0116, 0.0078] |
| chronos2_ft_lr5e-05_beats_lstm_A | no | -0.0349 mm | [-0.0674, -0.0021] |
| chronos2_ft_lr5e-05_coverage_ok_A | yes | 0.720 (coverage) | 0.70-0.90 |
| chronos2_ft_neighfill_beats_baseline_A | no | 0.0044 (skill) | [-0.0068, 0.0160] |
| chronos2_ft_neighfill_beats_lstm_A | no | -0.0105 mm | [-0.0347, 0.0130] |
| chronos2_ft_neighfill_coverage_ok_A | yes | 0.741 (coverage) | 0.70-0.90 |
| chronos2_lora_beats_baseline_A | no | 0.0043 (skill) | [-0.0081, 0.0168] |
| chronos2_lora_beats_lstm_A | no | -0.0110 mm | [-0.0392, 0.0184] |
| chronos2_lora_coverage_ok_A | yes | 0.728 (coverage) | 0.70-0.90 |
| chronos2_lora_lr0.0001_beats_baseline_A | no | 0.0040 (skill) | [-0.0090, 0.0168] |
| chronos2_lora_lr0.0001_beats_lstm_A | no | -0.0118 mm | [-0.0433, 0.0162] |
| chronos2_lora_lr0.0001_coverage_ok_A | yes | 0.729 (coverage) | 0.70-0.90 |
| chronos2_zs_beats_baseline_A | no | -0.0265 (skill) | [-0.0426, -0.0105] |
| chronos2_zs_beats_lstm_A | no | -0.1203 mm | [-0.1726, -0.0711] |
| chronos2_zs_coverage_ok_A | yes | 0.710 (coverage) | 0.70-0.90 |
| chronos2_zs_c120_beats_baseline_A | no | -0.0117 (skill) | [-0.0281, 0.0059] |
| chronos2_zs_c120_beats_lstm_A | no | -0.0677 mm | [-0.1208, -0.0169] |
| chronos2_zs_c120_coverage_ok_A | no | 0.687 (coverage) | 0.70-0.90 |
| chronos2_zs_c60_beats_baseline_A | no | -0.0147 (skill) | [-0.0335, 0.0030] |
| chronos2_zs_c60_beats_lstm_A | no | -0.0784 mm | [-0.1317, -0.0332] |
| chronos2_zs_c60_coverage_ok_A | no | 0.663 (coverage) | 0.70-0.90 |
| chronos2_zs_neigh_beats_baseline_A | no | -0.0252 (skill) | [-0.0428, -0.0087] |
| chronos2_zs_neigh_beats_lstm_A | no | -0.1157 mm | [-0.1745, -0.0652] |
| chronos2_zs_neigh_coverage_ok_A | yes | 0.711 (coverage) | 0.70-0.90 |
| chronos2_zs_neighfill_beats_baseline_A | no | -0.0186 (skill) | [-0.0340, -0.0032] |
| chronos2_zs_neighfill_beats_lstm_A | no | -0.0922 mm | [-0.1388, -0.0518] |
| chronos2_zs_neighfill_coverage_ok_A | no | 0.670 (coverage) | 0.70-0.90 |
| chronos2emb120_mlp_beats_baseline_A | no | -0.0472 (skill) | [-0.0626, -0.0290] |
| chronos2emb120_mlp_beats_lstm_A | no | -0.1939 mm | [-0.2548, -0.1277] |
| chronos2emb120_ridge_beats_baseline_A | no | -0.0619 (skill) | [-0.0765, -0.0441] |
| chronos2emb120_ridge_beats_lstm_A | no | -0.2459 mm | [-0.3068, -0.1688] |
| chronos2emb30_mlp_beats_baseline_A | no | -0.0282 (skill) | [-0.0363, -0.0197] |
| chronos2emb30_mlp_beats_lstm_A | no | -0.1265 mm | [-0.1513, -0.1057] |
| chronos2emb30_ridge_beats_baseline_A | no | -0.0415 (skill) | [-0.0501, -0.0327] |
| chronos2emb30_ridge_beats_lstm_A | no | -0.1736 mm | [-0.2174, -0.1425] |
| ens_lstm_chronos2_beats_baseline_A | no | 0.0069 (skill) | [-0.0030, 0.0169] |
| ens_lstm_chronos2_beats_lstm_A | no | -0.0016 mm | [-0.0174, 0.0128] |
| moment256_mlp_beats_baseline_A | no | -0.1719 (skill) | [-0.2042, -0.1426] |
| moment256_mlp_beats_lstm_A | no | -0.6369 mm | [-0.7648, -0.5199] |
| moment256_ridge_beats_baseline_A | no | -0.2093 (skill) | [-0.2435, -0.1757] |
| moment256_ridge_beats_lstm_A | no | -0.7698 mm | [-0.9051, -0.6361] |
| moment30_mlp_beats_baseline_A | no | -0.0406 (skill) | [-0.0509, -0.0289] |
| moment30_mlp_beats_lstm_A | no | -0.1705 mm | [-0.2069, -0.1377] |
| moment30_ridge_beats_baseline_A | no | -0.0692 (skill) | [-0.0826, -0.0564] |
| moment30_ridge_beats_lstm_A | no | -0.2721 mm | [-0.3258, -0.2282] |
| ft_beats_zs_A | yes | 0.0964 mm | [0.0552, 0.1397] |
| chronos2_ft_lr1e-05_beats_chronos2_ft_A | no | 0.0012 mm | [-0.0036, 0.0063] |
| chronos2_ft_lr5e-05_beats_chronos2_ft_A | no | -0.0110 mm | [-0.0327, 0.0140] |
| chronos2_ft_neighfill_beats_chronos2_ft_A | no | 0.0135 mm | [-0.0166, 0.0512] |
| chronos2_zs_c120_beats_chronos2_zs_A | yes | 0.0526 mm | [0.0203, 0.0933] |
| chronos2_zs_c60_beats_chronos2_zs_A | yes | 0.0418 mm | [0.0173, 0.0749] |
| chronos2_zs_neigh_beats_chronos2_zs_A | no | 0.0046 mm | [-0.0047, 0.0126] |
| chronos2_zs_neighfill_beats_chronos2_zs_A | yes | 0.0281 mm | [0.0053, 0.0497] |
| chronos2_ft_beats_baseline_B | yes | 0.0099 (skill) | [0.0044, 0.0160] |
| chronos2_ft_beats_lstm_B | no | -0.0010 mm | [-0.0122, 0.0111] |
| chronos2_ft_coverage_ok_B | yes | 0.741 (coverage) | 0.70-0.90 |
| chronos2_ft_lr1e-05_beats_baseline_B | yes | 0.0096 (skill) | [0.0050, 0.0153] |
| chronos2_ft_lr1e-05_beats_lstm_B | no | -0.0021 mm | [-0.0122, 0.0094] |
| chronos2_ft_lr1e-05_coverage_ok_B | yes | 0.739 (coverage) | 0.70-0.90 |
| chronos2_ft_lr5e-05_beats_baseline_B | yes | 0.0070 (skill) | [0.0011, 0.0137] |
| chronos2_ft_lr5e-05_beats_lstm_B | no | -0.0106 mm | [-0.0302, 0.0067] |
| chronos2_ft_lr5e-05_coverage_ok_B | yes | 0.748 (coverage) | 0.70-0.90 |
| chronos2_ft_neighfill_beats_baseline_B | yes | 0.0153 (skill) | [0.0094, 0.0224] |
| chronos2_ft_neighfill_beats_lstm_B | yes | 0.0172 mm | [0.0040, 0.0318] |
| chronos2_ft_neighfill_coverage_ok_B | yes | 0.743 (coverage) | 0.70-0.90 |
| chronos2_zs_beats_baseline_B | no | -0.0418 (skill) | [-0.0560, -0.0274] |
| chronos2_zs_beats_lstm_B | no | -0.1740 mm | [-0.2286, -0.1322] |
| chronos2_zs_coverage_ok_B | no | 0.698 (coverage) | 0.70-0.90 |
| chronos2_zs_c120_beats_baseline_B | no | 0.0095 (skill) | [-0.0041, 0.0238] |
| chronos2_zs_c120_beats_lstm_B | no | -0.0024 mm | [-0.0550, 0.0558] |
| chronos2_zs_c120_coverage_ok_B | yes | 0.702 (coverage) | 0.70-0.90 |
| chronos2_zs_c60_beats_baseline_B | no | -0.0220 (skill) | [-0.0372, -0.0081] |
| chronos2_zs_c60_beats_lstm_B | no | -0.1077 mm | [-0.1591, -0.0648] |
| chronos2_zs_c60_coverage_ok_B | no | 0.658 (coverage) | 0.70-0.90 |
| chronos2_zs_neigh_beats_baseline_B | no | -0.0368 (skill) | [-0.0513, -0.0235] |
| chronos2_zs_neigh_beats_lstm_B | no | -0.1572 mm | [-0.2094, -0.1136] |
| chronos2_zs_neigh_coverage_ok_B | no | 0.699 (coverage) | 0.70-0.90 |
| chronos2_zs_neighfill_beats_baseline_B | no | -0.0259 (skill) | [-0.0424, -0.0098] |
| chronos2_zs_neighfill_beats_lstm_B | no | -0.1208 mm | [-0.1772, -0.0730] |
| chronos2_zs_neighfill_coverage_ok_B | no | 0.668 (coverage) | 0.70-0.90 |
| chronos2emb120_mlp_beats_baseline_B | no | -0.0187 (skill) | [-0.0299, -0.0059] |
| chronos2emb120_mlp_beats_lstm_B | no | -0.0966 mm | [-0.1265, -0.0640] |
| chronos2emb120_ridge_beats_baseline_B | no | -0.0412 (skill) | [-0.0532, -0.0271] |
| chronos2emb120_ridge_beats_lstm_B | no | -0.1720 mm | [-0.2114, -0.1267] |
| chronos2emb30_mlp_beats_baseline_B | no | -0.0063 (skill) | [-0.0112, -0.0023] |
| chronos2emb30_mlp_beats_lstm_B | no | -0.0554 mm | [-0.0693, -0.0446] |
| chronos2emb30_ridge_beats_baseline_B | no | -0.0205 (skill) | [-0.0292, -0.0127] |
| chronos2emb30_ridge_beats_lstm_B | no | -0.1026 mm | [-0.1312, -0.0773] |
| ens_lstm_chronos2_beats_baseline_B | yes | 0.0117 (skill) | [0.0061, 0.0180] |
| ens_lstm_chronos2_beats_lstm_B | no | 0.0049 mm | [-0.0015, 0.0117] |
| moment256_mlp_beats_baseline_B | no | -0.1846 (skill) | [-0.2006, -0.1677] |
| moment256_mlp_beats_lstm_B | no | -0.6519 mm | [-0.6948, -0.6018] |
| moment256_ridge_beats_baseline_B | no | -0.2385 (skill) | [-0.2576, -0.2160] |
| moment256_ridge_beats_lstm_B | no | -0.8321 mm | [-0.9012, -0.7565] |
| moment30_mlp_beats_baseline_B | no | -0.0224 (skill) | [-0.0314, -0.0125] |
| moment30_mlp_beats_lstm_B | no | -0.1092 mm | [-0.1319, -0.0858] |
| moment30_ridge_beats_baseline_B | no | -0.0638 (skill) | [-0.0721, -0.0532] |
| moment30_ridge_beats_lstm_B | no | -0.2475 mm | [-0.2796, -0.2198] |
| ft_beats_zs_B | yes | 0.1730 mm | [0.1245, 0.2328] |
| chronos2_ft_lr1e-05_beats_chronos2_ft_B | no | -0.0011 mm | [-0.0092, 0.0073] |
| chronos2_ft_lr5e-05_beats_chronos2_ft_B | no | -0.0096 mm | [-0.0218, 0.0041] |
| chronos2_ft_neighfill_beats_chronos2_ft_B | yes | 0.0182 mm | [0.0108, 0.0279] |
| chronos2_zs_c120_beats_chronos2_zs_B | yes | 0.1716 mm | [0.0890, 0.2805] |
| chronos2_zs_c60_beats_chronos2_zs_B | yes | 0.0664 mm | [0.0336, 0.1054] |
| chronos2_zs_neigh_beats_chronos2_zs_B | yes | 0.0168 mm | [0.0093, 0.0253] |
| chronos2_zs_neighfill_beats_chronos2_zs_B | yes | 0.0532 mm | [0.0299, 0.0763] |
| chronos2_ft_transfers | yes | 1.0024 (ratio) | [0.9990, 1.0064] |
| chronos2_ft_neighfill_transfers | yes | 1.0024 (ratio) | [0.9982, 1.0064] |
| chronos2emb120_mlp_transfers | yes | 1.0205 (ratio) | [1.0155, 1.0261] |
| chronos2emb120_ridge_transfers | yes | 1.0076 (ratio) | [1.0006, 1.0143] |
| chronos2emb30_mlp_transfers | yes | 1.0120 (ratio) | [1.0017, 1.0223] |
| chronos2emb30_ridge_transfers | yes | 1.0073 (ratio) | [1.0009, 1.0128] |
| ens_lstm_chronos2_transfers | yes | 1.0053 (ratio) | [1.0012, 1.0099] |
| moment256_mlp_transfers | yes | 1.0151 (ratio) | [1.0105, 1.0201] |
| moment256_ridge_transfers | yes | 0.9981 (ratio) | [0.9943, 1.0023] |
| moment30_mlp_transfers | yes | 1.0232 (ratio) | [1.0168, 1.0296] |
| moment30_ridge_transfers | yes | 1.0020 (ratio) | [0.9987, 1.0049] |
| ft_finetune_on_B_helps | no | 0.0016 mm | [-0.0142, 0.0192] |
| ft_starting_from_A_helps | no | -0.0015 mm | [-0.0055, 0.0011] |

Horizons 1-3 pooled. Intervals: 1000 block-bootstrap draws, paired (same draws for both models). 'allowed' = point estimate in the claimed direction and 95 % interval excluding 0 (transfer: E3/E2 <= 1.10; coverage: 80 % band covers 70-90 % of targets, h1-3).
