# Foundation models, v1, test split

MAE in mm, horizons 1-3 pooled, mean ± std over seeds. Coverage = share of targets inside the 0.1-0.9 quantile band (ideal 0.80).

| Exp | Model | MAE h1-3 | Coverage h1 | Params (M) | Trainable (M) | Training | Inference / 1000 | Peak GPU |
|---|---|---|---|---|---|---|---|---|
| E1 | best baseline | 6.065 ± 0.000 | - | - | - | - | - | - |
| E1 | Chronos-2 fine-tuned | 6.710 ± 0.323 | 0.81 | 119.5 | 119.48 | 2.1 min | 0.365 s | 3.0 GB |
| E1 | Chronos-2 fine-tuned + neighbours + flag | 6.235 ± 0.045 | 0.84 | 119.5 | 119.48 | 2.4 min | 0.943 s | 3.0 GB |
| E1 | Chronos-2 LoRA | 5.901 ± 0.000 | 0.86 | 119.5 | 1.21 | 3.0 min | 0.339 s | 1.9 GB |
| E1 | Chronos-2 LoRA, lr 1e-4 | 5.754 ± 0.000 | 0.87 | 119.5 | 1.21 | 3.0 min | 0.337 s | 1.9 GB |
| E1 | Chronos-2 zero-shot | 6.013 ± 0.000 | 0.82 | 119.5 | 0.00 | - | 0.372 s | 0.7 GB |
| E1 | Chronos-2 zero-shot, 120 steps | 5.865 ± 0.000 | 0.83 | 119.5 | 0.00 | - | 0.706 s | 0.9 GB |
| E1 | Chronos-2 zero-shot, 60 steps | 6.047 ± 0.000 | 0.81 | 119.5 | 0.00 | - | 0.461 s | 0.8 GB |
| E1 | Chronos-2 zero-shot + neighbours | 6.003 ± 0.000 | 0.82 | 119.5 | 0.00 | - | 0.639 s | 0.7 GB |
| E1 | Chronos-2 zero-shot + neighbours + flag | 5.990 ± 0.000 | 0.81 | 119.5 | 0.00 | - | 0.944 s | 0.7 GB |
| E1 | Chronos-2 embeddings 120 steps + MLP | 7.040 ± 0.252 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E1 | Chronos-2 embeddings 120 steps + ridge | 7.530 ± 0.000 | - | 119.5 | - | - | 0.782 s | 1.0 GB |
| E1 | Chronos-2 embeddings + MLP | 6.939 ± 0.047 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E1 | Chronos-2 embeddings + ridge | 6.690 ± 0.000 | - | 119.5 | - | - | 0.412 s | 0.7 GB |
| E1 | Ensemble LSTM + Chronos-2 fine-tuned | 6.051 ± 0.127 | - | - | - | - | - | - |
| E1 | LSTM (original) | 5.827 ± 0.019 | - | - | - | - | - | - |
| E1 | MOMENT 256 steps + MLP | 8.130 ± 0.094 | - | 341.2 | 0.26 | 0.0 min | 0.005 s | 0.9 GB |
| E1 | MOMENT 256 steps + ridge | 8.056 ± 0.000 | - | 341.2 | - | - | 2.265 s | 3.3 GB |
| E1 | MOMENT 30 steps + MLP | 7.230 ± 0.134 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E1 | MOMENT 30 steps + ridge | 7.164 ± 0.000 | - | 341.2 | - | - | 2.263 s | 3.3 GB |
| E2 | best baseline | 6.765 ± 0.000 | - | - | - | - | - | - |
| E2 | Chronos-2 fine-tuned | 6.588 ± 0.006 | 0.77 | 119.5 | 119.48 | 2.3 min | 0.339 s | 3.0 GB |
| E2 | Chronos-2 fine-tuned + neighbours + flag | 6.527 ± 0.072 | 0.76 | 119.5 | 119.48 | 2.7 min | 0.942 s | 3.0 GB |
| E2 | Chronos-2 zero-shot | 7.207 ± 0.000 | 0.72 | 119.5 | 0.00 | - | 0.345 s | 0.7 GB |
| E2 | Chronos-2 zero-shot, 120 steps | 6.449 ± 0.000 | 0.74 | 119.5 | 0.00 | - | 0.709 s | 0.9 GB |
| E2 | Chronos-2 zero-shot, 60 steps | 6.735 ± 0.000 | 0.73 | 119.5 | 0.00 | - | 0.462 s | 0.8 GB |
| E2 | Chronos-2 zero-shot + neighbours | 7.222 ± 0.000 | 0.72 | 119.5 | 0.00 | - | 0.629 s | 0.7 GB |
| E2 | Chronos-2 zero-shot + neighbours + flag | 7.009 ± 0.000 | 0.73 | 119.5 | 0.00 | - | 0.947 s | 0.7 GB |
| E2 | Chronos-2 embeddings 120 steps + MLP | 6.970 ± 0.043 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E2 | Chronos-2 embeddings 120 steps + ridge | 7.341 ± 0.000 | - | 119.5 | - | - | 0.783 s | 1.0 GB |
| E2 | Chronos-2 embeddings + MLP | 6.838 ± 0.060 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E2 | Chronos-2 embeddings + ridge | 7.063 ± 0.000 | - | 119.5 | - | - | 0.394 s | 0.7 GB |
| E2 | Ensemble LSTM + Chronos-2 fine-tuned | 6.448 ± 0.038 | - | - | - | - | - | - |
| E2 | LSTM (original) | 6.482 ± 0.058 | - | - | - | - | - | - |
| E2 | MOMENT 256 steps + MLP | 8.454 ± 0.034 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E2 | MOMENT 256 steps + ridge | 8.473 ± 0.000 | - | 341.2 | - | - | 2.264 s | 3.3 GB |
| E2 | MOMENT 30 steps + MLP | 7.059 ± 0.033 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E2 | MOMENT 30 steps + ridge | 7.305 ± 0.000 | - | 341.2 | - | - | 2.262 s | 3.3 GB |
| E3 | best baseline | 6.765 ± 0.000 | - | - | - | - | - | - |
| E3 | Chronos-2 fine-tuned | 6.694 ± 0.051 | 0.73 | 119.5 | 119.48 | 2.1 min | 0.341 s | 3.0 GB |
| E3 | Chronos-2 fine-tuned + neighbours + flag | 6.539 ± 0.034 | 0.77 | 119.5 | 119.48 | 2.4 min | 0.948 s | 3.0 GB |
| E3 | Chronos-2 embeddings 120 steps + MLP | 7.726 ± 0.089 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E3 | Chronos-2 embeddings 120 steps + ridge | 8.292 ± 0.000 | - | 119.5 | - | - | 0.782 s | 1.0 GB |
| E3 | Chronos-2 embeddings + MLP | 7.204 ± 0.041 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E3 | Chronos-2 embeddings + ridge | 7.320 ± 0.000 | - | 119.5 | - | - | 0.412 s | 0.7 GB |
| E3 | Ensemble LSTM + Chronos-2 fine-tuned | 6.463 ± 0.028 | - | - | - | - | - | - |
| E3 | LSTM (original) | 6.571 ± 0.022 | - | - | - | - | - | - |
| E3 | MOMENT 256 steps + MLP | 8.942 ± 0.070 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E3 | MOMENT 256 steps + ridge | 9.030 ± 0.000 | - | 341.2 | - | - | 2.265 s | 3.3 GB |
| E3 | MOMENT 30 steps + MLP | 7.525 ± 0.217 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E3 | MOMENT 30 steps + ridge | 7.570 ± 0.000 | - | 341.2 | - | - | 2.263 s | 3.3 GB |
| E4 | best baseline | 6.765 ± 0.000 | - | - | - | - | - | - |
| E4 | Chronos-2 fine-tuned | 6.895 ± 0.046 | 0.74 | 119.5 | 119.48 | 2.0 min | 0.339 s | 3.0 GB |
| E4 | LSTM (original) | 6.570 ± 0.044 | - | - | - | - | - | - |
| E5 | best baseline | 6.765 ± 0.000 | - | - | - | - | - | - |
| E5 | Chronos-2 fine-tuned | 6.615 ± 0.000 | 0.75 | 119.5 | 119.48 | 2.0 min | 0.337 s | 3.0 GB |
| E5 | LSTM (original) | 6.441 ± 0.069 | - | - | - | - | - | - |

## Claims

| Claim | Allowed | Estimate | 95 % interval |
|---|---|---|---|
| chronos2_ft_beats_baseline_A | no | -0.1064 (skill) | [-0.2417, -0.0059] |
| chronos2_ft_beats_lstm_A | no | -0.8827 mm | [-1.7429, -0.2727] |
| chronos2_ft_coverage_ok_A | yes | 0.796 (coverage) | 0.70-0.90 |
| chronos2_ft_neighfill_beats_baseline_A | no | -0.0280 (skill) | [-0.0769, 0.0169] |
| chronos2_ft_neighfill_beats_lstm_A | no | -0.4073 mm | [-0.6804, -0.0974] |
| chronos2_ft_neighfill_coverage_ok_A | yes | 0.831 (coverage) | 0.70-0.90 |
| chronos2_lora_beats_baseline_A | no | 0.0271 (skill) | [-0.0022, 0.0558] |
| chronos2_lora_beats_lstm_A | no | -0.0731 mm | [-0.1882, 0.0671] |
| chronos2_lora_coverage_ok_A | yes | 0.836 (coverage) | 0.70-0.90 |
| chronos2_lora_lr0.0001_beats_baseline_A | yes | 0.0513 (skill) | [0.0290, 0.0717] |
| chronos2_lora_lr0.0001_beats_lstm_A | no | 0.0736 mm | [-0.0047, 0.1675] |
| chronos2_lora_lr0.0001_coverage_ok_A | yes | 0.857 (coverage) | 0.70-0.90 |
| chronos2_zs_beats_baseline_A | no | 0.0085 (skill) | [-0.0163, 0.0301] |
| chronos2_zs_beats_lstm_A | no | -0.1859 mm | [-0.2827, -0.1014] |
| chronos2_zs_coverage_ok_A | yes | 0.807 (coverage) | 0.70-0.90 |
| chronos2_zs_c120_beats_baseline_A | no | 0.0329 (skill) | [-0.0013, 0.0649] |
| chronos2_zs_c120_beats_lstm_A | no | -0.0377 mm | [-0.1424, 0.0792] |
| chronos2_zs_c120_coverage_ok_A | yes | 0.831 (coverage) | 0.70-0.90 |
| chronos2_zs_c60_beats_baseline_A | no | 0.0030 (skill) | [-0.0409, 0.0415] |
| chronos2_zs_c60_beats_lstm_A | no | -0.2192 mm | [-0.3576, -0.0822] |
| chronos2_zs_c60_coverage_ok_A | yes | 0.803 (coverage) | 0.70-0.90 |
| chronos2_zs_neigh_beats_baseline_A | no | 0.0101 (skill) | [-0.0149, 0.0322] |
| chronos2_zs_neigh_beats_lstm_A | no | -0.1760 mm | [-0.2692, -0.0822] |
| chronos2_zs_neigh_coverage_ok_A | yes | 0.808 (coverage) | 0.70-0.90 |
| chronos2_zs_neighfill_beats_baseline_A | no | 0.0123 (skill) | [-0.0108, 0.0351] |
| chronos2_zs_neighfill_beats_lstm_A | no | -0.1630 mm | [-0.2771, -0.0530] |
| chronos2_zs_neighfill_coverage_ok_A | yes | 0.793 (coverage) | 0.70-0.90 |
| chronos2emb120_mlp_beats_baseline_A | no | -0.1608 (skill) | [-0.2227, -0.0928] |
| chronos2emb120_mlp_beats_lstm_A | no | -1.2128 mm | [-1.4618, -0.9004] |
| chronos2emb120_ridge_beats_baseline_A | no | -0.2416 (skill) | [-0.2988, -0.1756] |
| chronos2emb120_ridge_beats_lstm_A | no | -1.7025 mm | [-1.9575, -1.4348] |
| chronos2emb30_mlp_beats_baseline_A | no | -0.1442 (skill) | [-0.2217, -0.0643] |
| chronos2emb30_mlp_beats_lstm_A | no | -1.1118 mm | [-1.5452, -0.6821] |
| chronos2emb30_ridge_beats_baseline_A | no | -0.1030 (skill) | [-0.1558, -0.0489] |
| chronos2emb30_ridge_beats_lstm_A | no | -0.8622 mm | [-1.1036, -0.5436] |
| ens_lstm_chronos2_beats_baseline_A | no | 0.0024 (skill) | [-0.0476, 0.0435] |
| ens_lstm_chronos2_beats_lstm_A | no | -0.2231 mm | [-0.5600, 0.0490] |
| moment256_mlp_beats_baseline_A | no | -0.3405 (skill) | [-0.4184, -0.2563] |
| moment256_mlp_beats_lstm_A | no | -2.3023 mm | [-2.5999, -1.9608] |
| moment256_ridge_beats_baseline_A | no | -0.3283 (skill) | [-0.3983, -0.2622] |
| moment256_ridge_beats_lstm_A | no | -2.2287 mm | [-2.4793, -2.0067] |
| moment30_mlp_beats_baseline_A | no | -0.1921 (skill) | [-0.2524, -0.1150] |
| moment30_mlp_beats_lstm_A | no | -1.4026 mm | [-1.7537, -1.0162] |
| moment30_ridge_beats_baseline_A | no | -0.1813 (skill) | [-0.2265, -0.1213] |
| moment30_ridge_beats_lstm_A | no | -1.3369 mm | [-1.5683, -1.0637] |
| ft_beats_zs_A | no | -0.6968 mm | [-1.5039, -0.0635] |
| chronos2_ft_neighfill_beats_chronos2_ft_A | yes | 0.4754 mm | [0.0033, 1.0668] |
| chronos2_zs_c120_beats_chronos2_zs_A | yes | 0.1482 mm | [0.0172, 0.2692] |
| chronos2_zs_c60_beats_chronos2_zs_A | no | -0.0333 mm | [-0.1715, 0.0986] |
| chronos2_zs_neigh_beats_chronos2_zs_A | yes | 0.0099 mm | [0.0058, 0.0139] |
| chronos2_zs_neighfill_beats_chronos2_zs_A | no | 0.0229 mm | [-0.0225, 0.0648] |
| chronos2_ft_beats_baseline_B | yes | 0.0261 (skill) | [0.0080, 0.0506] |
| chronos2_ft_beats_lstm_B | no | -0.1059 mm | [-0.1770, -0.0360] |
| chronos2_ft_coverage_ok_B | yes | 0.759 (coverage) | 0.70-0.90 |
| chronos2_ft_neighfill_beats_baseline_B | yes | 0.0351 (skill) | [0.0157, 0.0636] |
| chronos2_ft_neighfill_beats_lstm_B | no | -0.0447 mm | [-0.1327, 0.0451] |
| chronos2_ft_neighfill_coverage_ok_B | yes | 0.765 (coverage) | 0.70-0.90 |
| chronos2_zs_beats_baseline_B | no | -0.0655 (skill) | [-0.0876, -0.0433] |
| chronos2_zs_beats_lstm_B | no | -0.7250 mm | [-0.9460, -0.5636] |
| chronos2_zs_coverage_ok_B | yes | 0.741 (coverage) | 0.70-0.90 |
| chronos2_zs_c120_beats_baseline_B | yes | 0.0466 (skill) | [0.0238, 0.0725] |
| chronos2_zs_c120_beats_lstm_B | no | 0.0329 mm | [-0.0732, 0.1374] |
| chronos2_zs_c120_coverage_ok_B | yes | 0.739 (coverage) | 0.70-0.90 |
| chronos2_zs_c60_beats_baseline_B | no | 0.0043 (skill) | [-0.0199, 0.0280] |
| chronos2_zs_c60_beats_lstm_B | no | -0.2530 mm | [-0.4323, -0.0927] |
| chronos2_zs_c60_coverage_ok_B | yes | 0.717 (coverage) | 0.70-0.90 |
| chronos2_zs_neigh_beats_baseline_B | no | -0.0677 (skill) | [-0.0920, -0.0459] |
| chronos2_zs_neigh_beats_lstm_B | no | -0.7401 mm | [-0.9679, -0.5697] |
| chronos2_zs_neigh_coverage_ok_B | yes | 0.741 (coverage) | 0.70-0.90 |
| chronos2_zs_neighfill_beats_baseline_B | no | -0.0361 (skill) | [-0.0585, -0.0178] |
| chronos2_zs_neighfill_beats_lstm_B | no | -0.5264 mm | [-0.7832, -0.3350] |
| chronos2_zs_neighfill_coverage_ok_B | yes | 0.736 (coverage) | 0.70-0.90 |
| chronos2emb120_mlp_beats_baseline_B | no | -0.0304 (skill) | [-0.0657, 0.0092] |
| chronos2emb120_mlp_beats_lstm_B | no | -0.4880 mm | [-0.7110, -0.2795] |
| chronos2emb120_ridge_beats_baseline_B | no | -0.0852 (skill) | [-0.1309, -0.0301] |
| chronos2emb120_ridge_beats_lstm_B | no | -0.8584 mm | [-1.1167, -0.5961] |
| chronos2emb30_mlp_beats_baseline_B | no | -0.0109 (skill) | [-0.0342, 0.0121] |
| chronos2emb30_mlp_beats_lstm_B | no | -0.3556 mm | [-0.5013, -0.2298] |
| chronos2emb30_ridge_beats_baseline_B | no | -0.0441 (skill) | [-0.0688, -0.0223] |
| chronos2emb30_ridge_beats_lstm_B | no | -0.5803 mm | [-0.7735, -0.4326] |
| ens_lstm_chronos2_beats_baseline_B | yes | 0.0468 (skill) | [0.0284, 0.0731] |
| ens_lstm_chronos2_beats_lstm_B | no | 0.0340 mm | [-0.0016, 0.0689] |
| moment256_mlp_beats_baseline_B | no | -0.2498 (skill) | [-0.2974, -0.1997] |
| moment256_mlp_beats_lstm_B | no | -1.9721 mm | [-2.3221, -1.7163] |
| moment256_ridge_beats_baseline_B | no | -0.2525 (skill) | [-0.2999, -0.2036] |
| moment256_ridge_beats_lstm_B | no | -1.9905 mm | [-2.3046, -1.7312] |
| moment30_mlp_beats_baseline_B | no | -0.0436 (skill) | [-0.0726, -0.0152] |
| moment30_mlp_beats_lstm_B | no | -0.5770 mm | [-0.7390, -0.4168] |
| moment30_ridge_beats_baseline_B | no | -0.0799 (skill) | [-0.1132, -0.0491] |
| moment30_ridge_beats_lstm_B | no | -0.8229 mm | [-1.0432, -0.6307] |
| ft_beats_zs_B | yes | 0.6190 mm | [0.4617, 0.8360] |
| chronos2_ft_neighfill_beats_chronos2_ft_B | no | 0.0612 mm | [-0.0045, 0.1270] |
| chronos2_zs_c120_beats_chronos2_zs_B | yes | 0.7579 mm | [0.5659, 0.9435] |
| chronos2_zs_c60_beats_chronos2_zs_B | yes | 0.4720 mm | [0.3529, 0.6145] |
| chronos2_zs_neigh_beats_chronos2_zs_B | no | -0.0151 mm | [-0.0279, -0.0035] |
| chronos2_zs_neighfill_beats_chronos2_zs_B | yes | 0.1986 mm | [0.1136, 0.2877] |
| chronos2_ft_transfers | yes | 1.0161 (ratio) | [0.9657, 1.0643] |
| chronos2_ft_neighfill_transfers | yes | 1.0019 (ratio) | [0.9645, 1.0395] |
| chronos2emb120_mlp_transfers | no | 1.1084 (ratio) | [1.0418, 1.1751] |
| chronos2emb120_ridge_transfers | no | 1.1296 (ratio) | [1.0492, 1.2167] |
| chronos2emb30_mlp_transfers | yes | 1.0536 (ratio) | [1.0128, 1.0875] |
| chronos2emb30_ridge_transfers | yes | 1.0365 (ratio) | [0.9988, 1.0734] |
| ens_lstm_chronos2_transfers | yes | 1.0023 (ratio) | [0.9747, 1.0307] |
| moment256_mlp_transfers | yes | 1.0576 (ratio) | [1.0266, 1.0934] |
| moment256_ridge_transfers | yes | 1.0657 (ratio) | [1.0194, 1.1169] |
| moment30_mlp_transfers | yes | 1.0660 (ratio) | [1.0474, 1.0849] |
| moment30_ridge_transfers | yes | 1.0363 (ratio) | [1.0046, 1.0627] |
| ft_finetune_on_B_helps | no | -0.2001 mm | [-0.5414, 0.1553] |
| ft_starting_from_A_helps | no | -0.2797 mm | [-0.4624, -0.1069] |

Horizons 1-3 pooled. Intervals: 1000 block-bootstrap draws, paired (same draws for both models). 'allowed' = point estimate in the claimed direction and 95 % interval excluding 0 (transfer: E3/E2 <= 1.10; coverage: 80 % band covers 70-90 % of targets, h1-3).
