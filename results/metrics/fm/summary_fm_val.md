# Foundation models, v1, val split

MAE in mm, horizons 1-3 pooled, mean ± std over seeds. Coverage = share of targets inside the 0.1-0.9 quantile band (ideal 0.80).

| Exp | Model | MAE h1-3 | Coverage h1 | Params (M) | Trainable (M) | Training | Inference / 1000 | Peak GPU |
|---|---|---|---|---|---|---|---|---|
| E1 | best baseline | 7.050 ± 0.000 | - | - | - | - | - | - |
| E1 | Chronos-2 fine-tuned | 7.871 ± 0.050 | 0.72 | 119.5 | 119.48 | 2.1 min | 0.355 s | 3.0 GB |
| E1 | chronos2_ft_lr1e-05 | 7.908 ± 0.000 | 0.72 | - | - | - | 0.170 s | 1.6 GB |
| E1 | chronos2_ft_lr5e-05 | 8.402 ± 0.000 | 0.67 | - | - | - | 0.168 s | 1.6 GB |
| E1 | Chronos-2 fine-tuned + neighbours + flag | 7.526 ± 0.096 | 0.77 | 119.5 | 119.48 | 2.4 min | 0.944 s | 3.0 GB |
| E1 | Chronos-2 LoRA | 7.192 ± 0.000 | 0.74 | 119.5 | 1.21 | 3.0 min | 0.342 s | 1.9 GB |
| E1 | Chronos-2 LoRA, lr 1e-4 | 7.280 ± 0.000 | 0.77 | 119.5 | 1.21 | 3.0 min | 0.335 s | 1.9 GB |
| E1 | Chronos-2 zero-shot | 7.365 ± 0.000 | 0.72 | 119.5 | 0.00 | - | 0.359 s | 0.7 GB |
| E1 | Chronos-2 zero-shot, 120 steps | 7.373 ± 0.000 | 0.73 | 119.5 | 0.00 | - | 0.709 s | 0.9 GB |
| E1 | Chronos-2 zero-shot, 60 steps | 7.265 ± 0.000 | 0.72 | 119.5 | 0.00 | - | 0.462 s | 0.8 GB |
| E1 | Chronos-2 zero-shot + neighbours | 7.355 ± 0.000 | 0.72 | 119.5 | 0.00 | - | 0.631 s | 0.7 GB |
| E1 | Chronos-2 zero-shot + neighbours + flag | 7.232 ± 0.000 | 0.69 | 119.5 | 0.00 | - | 0.944 s | 0.7 GB |
| E1 | Chronos-2 embeddings 120 steps + MLP | 8.340 ± 0.053 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E1 | Chronos-2 embeddings 120 steps + ridge | 9.420 ± 0.000 | - | 119.5 | - | - | 0.782 s | 1.0 GB |
| E1 | Chronos-2 embeddings + MLP | 8.218 ± 0.035 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E1 | Chronos-2 embeddings + ridge | 8.412 ± 0.000 | - | 119.5 | - | - | 0.412 s | 0.7 GB |
| E1 | Ensemble LSTM + Chronos-2 fine-tuned | 7.319 ± 0.010 | - | - | - | - | - | - |
| E1 | LSTM (original) | 7.105 ± 0.050 | - | - | - | - | - | - |
| E1 | MOMENT 256 steps + MLP | 9.801 ± 0.036 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E1 | MOMENT 256 steps + ridge | 9.809 ± 0.000 | - | 341.2 | - | - | 2.265 s | 3.3 GB |
| E1 | MOMENT 30 steps + MLP | 8.517 ± 0.016 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E1 | MOMENT 30 steps + ridge | 9.020 ± 0.000 | - | 341.2 | - | - | 2.263 s | 3.3 GB |
| E2 | best baseline | 7.303 ± 0.000 | - | - | - | - | - | - |
| E2 | Chronos-2 fine-tuned | 7.244 ± 0.014 | 0.71 | 119.5 | 119.48 | 2.3 min | 0.343 s | 3.0 GB |
| E2 | chronos2_ft_lr1e-05 | 7.229 ± 0.000 | 0.72 | - | - | - | 0.170 s | 1.4 GB |
| E2 | chronos2_ft_lr5e-05 | 7.789 ± 0.000 | 0.67 | - | - | - | 0.170 s | 1.4 GB |
| E2 | Chronos-2 fine-tuned + neighbours + flag | 7.181 ± 0.010 | 0.72 | 119.5 | 119.48 | 2.7 min | 0.936 s | 3.0 GB |
| E2 | Chronos-2 zero-shot | 7.566 ± 0.000 | 0.67 | 119.5 | 0.00 | - | 0.338 s | 0.7 GB |
| E2 | Chronos-2 zero-shot, 120 steps | 7.259 ± 0.000 | 0.74 | 119.5 | 0.00 | - | 0.707 s | 0.9 GB |
| E2 | Chronos-2 zero-shot, 60 steps | 7.375 ± 0.000 | 0.68 | 119.5 | 0.00 | - | 0.455 s | 0.8 GB |
| E2 | Chronos-2 zero-shot + neighbours | 7.553 ± 0.000 | 0.67 | 119.5 | 0.00 | - | 0.627 s | 0.7 GB |
| E2 | Chronos-2 zero-shot + neighbours + flag | 7.442 ± 0.000 | 0.64 | 119.5 | 0.00 | - | 0.941 s | 0.7 GB |
| E2 | Chronos-2 embeddings 120 steps + MLP | 7.912 ± 0.031 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E2 | Chronos-2 embeddings 120 steps + ridge | 8.107 ± 0.000 | - | 119.5 | - | - | 0.783 s | 1.0 GB |
| E2 | Chronos-2 embeddings + MLP | 7.633 ± 0.029 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E2 | Chronos-2 embeddings + ridge | 7.700 ± 0.000 | - | 119.5 | - | - | 0.394 s | 0.7 GB |
| E2 | Ensemble LSTM + Chronos-2 fine-tuned | 7.156 ± 0.008 | - | - | - | - | - | - |
| E2 | LSTM (original) | 7.160 ± 0.021 | - | - | - | - | - | - |
| E2 | MOMENT 256 steps + MLP | 9.146 ± 0.025 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E2 | MOMENT 256 steps + ridge | 9.453 ± 0.000 | - | 341.2 | - | - | 2.264 s | 3.3 GB |
| E2 | MOMENT 30 steps + MLP | 7.665 ± 0.033 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E2 | MOMENT 30 steps + ridge | 7.918 ± 0.000 | - | 341.2 | - | - | 2.262 s | 3.3 GB |
| E3 | best baseline | 7.303 ± 0.000 | - | - | - | - | - | - |
| E3 | Chronos-2 fine-tuned | 7.488 ± 0.119 | 0.66 | 119.5 | 119.48 | 2.1 min | 0.342 s | 3.0 GB |
| E3 | Chronos-2 fine-tuned + neighbours + flag | 7.168 ± 0.011 | 0.72 | 119.5 | 119.48 | 2.4 min | 0.945 s | 3.0 GB |
| E3 | Chronos-2 embeddings 120 steps + MLP | 8.419 ± 0.074 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E3 | Chronos-2 embeddings 120 steps + ridge | 8.838 ± 0.000 | - | 119.5 | - | - | 0.782 s | 1.0 GB |
| E3 | Chronos-2 embeddings + MLP | 7.824 ± 0.050 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E3 | Chronos-2 embeddings + ridge | 8.004 ± 0.000 | - | 119.5 | - | - | 0.412 s | 0.7 GB |
| E3 | Ensemble LSTM + Chronos-2 fine-tuned | 7.210 ± 0.040 | - | - | - | - | - | - |
| E3 | LSTM (original) | 7.231 ± 0.006 | - | - | - | - | - | - |
| E3 | MOMENT 256 steps + MLP | 9.560 ± 0.035 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E3 | MOMENT 256 steps + ridge | 9.766 ± 0.000 | - | 341.2 | - | - | 2.265 s | 3.3 GB |
| E3 | MOMENT 30 steps + MLP | 8.285 ± 0.087 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E3 | MOMENT 30 steps + ridge | 8.377 ± 0.000 | - | 341.2 | - | - | 2.263 s | 3.3 GB |
| E4 | best baseline | 7.303 ± 0.000 | - | - | - | - | - | - |
| E4 | Chronos-2 fine-tuned | 7.283 ± 0.050 | 0.71 | 119.5 | 119.48 | 2.0 min | 0.340 s | 3.0 GB |
| E4 | LSTM (original) | 7.202 ± 0.031 | - | - | - | - | - | - |
| E5 | best baseline | 7.303 ± 0.000 | - | - | - | - | - | - |
| E5 | Chronos-2 fine-tuned | 7.235 ± 0.000 | 0.71 | 119.5 | 119.48 | 2.0 min | 0.338 s | 3.0 GB |
| E5 | LSTM (original) | 7.166 ± 0.046 | - | - | - | - | - | - |

## Claims

| Claim | Allowed | Estimate | 95 % interval |
|---|---|---|---|
| chronos2_ft_beats_baseline_A | no | -0.1165 (skill) | [-0.1673, -0.0780] |
| chronos2_ft_beats_lstm_A | no | -0.7666 mm | [-1.2091, -0.4533] |
| chronos2_ft_coverage_ok_A | yes | 0.703 (coverage) | 0.70-0.90 |
| chronos2_ft_lr1e-05_beats_baseline_A | no | -0.1217 (skill) | [-0.1766, -0.0817] |
| chronos2_ft_lr1e-05_beats_lstm_A | no | -0.8032 mm | [-1.2738, -0.5015] |
| chronos2_ft_lr1e-05_coverage_ok_A | yes | 0.702 (coverage) | 0.70-0.90 |
| chronos2_ft_lr5e-05_beats_baseline_A | no | -0.1918 (skill) | [-0.2515, -0.1374] |
| chronos2_ft_lr5e-05_beats_lstm_A | no | -1.2976 mm | [-1.8701, -0.8494] |
| chronos2_ft_lr5e-05_coverage_ok_A | no | 0.637 (coverage) | 0.70-0.90 |
| chronos2_ft_neighfill_beats_baseline_A | no | -0.0675 (skill) | [-0.0931, -0.0469] |
| chronos2_ft_neighfill_beats_lstm_A | no | -0.4213 mm | [-0.6272, -0.2885] |
| chronos2_ft_neighfill_coverage_ok_A | yes | 0.760 (coverage) | 0.70-0.90 |
| chronos2_lora_beats_baseline_A | no | -0.0201 (skill) | [-0.0377, 0.0017] |
| chronos2_lora_beats_lstm_A | no | -0.0868 mm | [-0.1883, 0.0177] |
| chronos2_lora_coverage_ok_A | yes | 0.731 (coverage) | 0.70-0.90 |
| chronos2_lora_lr0.0001_beats_baseline_A | no | -0.0327 (skill) | [-0.0526, -0.0145] |
| chronos2_lora_lr0.0001_beats_lstm_A | no | -0.1756 mm | [-0.2965, -0.0731] |
| chronos2_lora_lr0.0001_coverage_ok_A | yes | 0.755 (coverage) | 0.70-0.90 |
| chronos2_zs_beats_baseline_A | no | -0.0447 (skill) | [-0.0729, -0.0208] |
| chronos2_zs_beats_lstm_A | no | -0.2604 mm | [-0.4612, -0.1041] |
| chronos2_zs_coverage_ok_A | yes | 0.746 (coverage) | 0.70-0.90 |
| chronos2_zs_c120_beats_baseline_A | no | -0.0458 (skill) | [-0.0725, -0.0180] |
| chronos2_zs_c120_beats_lstm_A | no | -0.2680 mm | [-0.5256, -0.0540] |
| chronos2_zs_c120_coverage_ok_A | yes | 0.730 (coverage) | 0.70-0.90 |
| chronos2_zs_c60_beats_baseline_A | no | -0.0305 (skill) | [-0.0462, -0.0125] |
| chronos2_zs_c60_beats_lstm_A | no | -0.1601 mm | [-0.2831, -0.0538] |
| chronos2_zs_c60_coverage_ok_A | yes | 0.712 (coverage) | 0.70-0.90 |
| chronos2_zs_neigh_beats_baseline_A | no | -0.0432 (skill) | [-0.0705, -0.0180] |
| chronos2_zs_neigh_beats_lstm_A | no | -0.2499 mm | [-0.4613, -0.0887] |
| chronos2_zs_neigh_coverage_ok_A | yes | 0.746 (coverage) | 0.70-0.90 |
| chronos2_zs_neighfill_beats_baseline_A | no | -0.0258 (skill) | [-0.0441, -0.0081] |
| chronos2_zs_neighfill_beats_lstm_A | no | -0.1274 mm | [-0.2638, -0.0136] |
| chronos2_zs_neighfill_coverage_ok_A | yes | 0.701 (coverage) | 0.70-0.90 |
| chronos2emb120_mlp_beats_baseline_A | no | -0.1830 (skill) | [-0.2097, -0.1482] |
| chronos2emb120_mlp_beats_lstm_A | no | -1.2354 mm | [-1.4361, -1.0322] |
| chronos2emb120_ridge_beats_baseline_A | no | -0.3361 (skill) | [-0.4223, -0.2577] |
| chronos2emb120_ridge_beats_lstm_A | no | -2.3148 mm | [-2.7998, -1.8038] |
| chronos2emb30_mlp_beats_baseline_A | no | -0.1657 (skill) | [-0.1972, -0.1364] |
| chronos2emb30_mlp_beats_lstm_A | no | -1.1135 mm | [-1.3436, -0.9097] |
| chronos2emb30_ridge_beats_baseline_A | no | -0.1932 (skill) | [-0.2187, -0.1652] |
| chronos2emb30_ridge_beats_lstm_A | no | -1.3074 mm | [-1.5040, -1.1513] |
| ens_lstm_chronos2_beats_baseline_A | no | -0.0382 (skill) | [-0.0616, -0.0182] |
| ens_lstm_chronos2_beats_lstm_A | no | -0.2142 mm | [-0.4008, -0.0796] |
| moment256_mlp_beats_baseline_A | no | -0.3903 (skill) | [-0.4348, -0.3376] |
| moment256_mlp_beats_lstm_A | no | -2.6965 mm | [-3.2266, -2.2209] |
| moment256_ridge_beats_baseline_A | no | -0.3914 (skill) | [-0.4324, -0.3343] |
| moment256_ridge_beats_lstm_A | no | -2.7043 mm | [-3.2532, -2.1968] |
| moment30_mlp_beats_baseline_A | no | -0.2081 (skill) | [-0.2418, -0.1737] |
| moment30_mlp_beats_lstm_A | no | -1.4126 mm | [-1.7625, -1.1483] |
| moment30_ridge_beats_baseline_A | no | -0.2794 (skill) | [-0.3256, -0.2161] |
| moment30_ridge_beats_lstm_A | no | -1.9148 mm | [-2.2919, -1.5295] |
| ft_beats_zs_A | no | -0.5063 mm | [-0.8430, -0.2497] |
| chronos2_ft_lr1e-05_beats_chronos2_ft_A | no | -0.0365 mm | [-0.1097, 0.0196] |
| chronos2_ft_lr5e-05_beats_chronos2_ft_A | no | -0.5310 mm | [-0.7538, -0.3302] |
| chronos2_ft_neighfill_beats_chronos2_ft_A | yes | 0.3453 mm | [0.1575, 0.6194] |
| chronos2_zs_c120_beats_chronos2_zs_A | no | -0.0077 mm | [-0.1510, 0.1118] |
| chronos2_zs_c60_beats_chronos2_zs_A | yes | 0.1002 mm | [0.0127, 0.2082] |
| chronos2_zs_neigh_beats_chronos2_zs_A | no | 0.0104 mm | [-0.0022, 0.0184] |
| chronos2_zs_neighfill_beats_chronos2_zs_A | yes | 0.1330 mm | [0.0755, 0.2150] |
| chronos2_ft_beats_baseline_B | no | 0.0081 (skill) | [-0.0046, 0.0253] |
| chronos2_ft_beats_lstm_B | no | -0.0836 mm | [-0.2003, 0.0418] |
| chronos2_ft_coverage_ok_B | yes | 0.710 (coverage) | 0.70-0.90 |
| chronos2_ft_lr1e-05_beats_baseline_B | no | 0.0101 (skill) | [-0.0022, 0.0255] |
| chronos2_ft_lr1e-05_beats_lstm_B | no | -0.0689 mm | [-0.1788, 0.0382] |
| chronos2_ft_lr1e-05_coverage_ok_B | yes | 0.719 (coverage) | 0.70-0.90 |
| chronos2_ft_lr5e-05_beats_baseline_B | no | -0.0666 (skill) | [-0.0973, -0.0341] |
| chronos2_ft_lr5e-05_beats_lstm_B | no | -0.6289 mm | [-0.9245, -0.3713] |
| chronos2_ft_lr5e-05_coverage_ok_B | no | 0.664 (coverage) | 0.70-0.90 |
| chronos2_ft_neighfill_beats_baseline_B | yes | 0.0166 (skill) | [0.0073, 0.0302] |
| chronos2_ft_neighfill_beats_lstm_B | no | -0.0210 mm | [-0.0940, 0.0604] |
| chronos2_ft_neighfill_coverage_ok_B | yes | 0.722 (coverage) | 0.70-0.90 |
| chronos2_zs_beats_baseline_B | no | -0.0361 (skill) | [-0.0442, -0.0275] |
| chronos2_zs_beats_lstm_B | no | -0.4060 mm | [-0.5014, -0.3292] |
| chronos2_zs_coverage_ok_B | no | 0.692 (coverage) | 0.70-0.90 |
| chronos2_zs_c120_beats_baseline_B | no | 0.0061 (skill) | [-0.0097, 0.0219] |
| chronos2_zs_c120_beats_lstm_B | no | -0.0983 mm | [-0.1945, -0.0001] |
| chronos2_zs_c120_coverage_ok_B | yes | 0.740 (coverage) | 0.70-0.90 |
| chronos2_zs_c60_beats_baseline_B | no | -0.0098 (skill) | [-0.0209, -0.0001] |
| chronos2_zs_c60_beats_lstm_B | no | -0.2143 mm | [-0.3627, -0.1089] |
| chronos2_zs_c60_coverage_ok_B | no | 0.687 (coverage) | 0.70-0.90 |
| chronos2_zs_neigh_beats_baseline_B | no | -0.0342 (skill) | [-0.0429, -0.0260] |
| chronos2_zs_neigh_beats_lstm_B | no | -0.3923 mm | [-0.4770, -0.3087] |
| chronos2_zs_neigh_coverage_ok_B | no | 0.692 (coverage) | 0.70-0.90 |
| chronos2_zs_neighfill_beats_baseline_B | no | -0.0191 (skill) | [-0.0293, -0.0101] |
| chronos2_zs_neighfill_beats_lstm_B | no | -0.2821 mm | [-0.3958, -0.1856] |
| chronos2_zs_neighfill_coverage_ok_B | no | 0.651 (coverage) | 0.70-0.90 |
| chronos2emb120_mlp_beats_baseline_B | no | -0.0834 (skill) | [-0.1043, -0.0587] |
| chronos2emb120_mlp_beats_lstm_B | no | -0.7517 mm | [-0.8974, -0.5612] |
| chronos2emb120_ridge_beats_baseline_B | no | -0.1101 (skill) | [-0.1379, -0.0780] |
| chronos2emb120_ridge_beats_lstm_B | no | -0.9469 mm | [-1.1409, -0.7067] |
| chronos2emb30_mlp_beats_baseline_B | no | -0.0452 (skill) | [-0.0655, -0.0246] |
| chronos2emb30_mlp_beats_lstm_B | no | -0.4724 mm | [-0.6442, -0.2909] |
| chronos2emb30_ridge_beats_baseline_B | no | -0.0544 (skill) | [-0.0767, -0.0279] |
| chronos2emb30_ridge_beats_lstm_B | no | -0.5398 mm | [-0.7078, -0.3448] |
| ens_lstm_chronos2_beats_baseline_B | yes | 0.0202 (skill) | [0.0098, 0.0340] |
| ens_lstm_chronos2_beats_lstm_B | no | 0.0046 mm | [-0.0543, 0.0670] |
| moment256_mlp_beats_baseline_B | no | -0.2524 (skill) | [-0.2868, -0.2193] |
| moment256_mlp_beats_lstm_B | no | -1.9860 mm | [-2.2660, -1.6753] |
| moment256_ridge_beats_baseline_B | no | -0.2944 (skill) | [-0.3391, -0.2509] |
| moment256_ridge_beats_lstm_B | no | -2.2927 mm | [-2.5739, -2.0093] |
| moment30_mlp_beats_baseline_B | no | -0.0495 (skill) | [-0.0697, -0.0255] |
| moment30_mlp_beats_lstm_B | no | -0.5043 mm | [-0.6583, -0.3370] |
| moment30_ridge_beats_baseline_B | no | -0.0842 (skill) | [-0.1057, -0.0595] |
| moment30_ridge_beats_lstm_B | no | -0.7574 mm | [-0.9119, -0.5987] |
| ft_beats_zs_B | yes | 0.3225 mm | [0.2395, 0.4289] |
| chronos2_ft_lr1e-05_beats_chronos2_ft_B | no | 0.0147 mm | [-0.0119, 0.0360] |
| chronos2_ft_lr5e-05_beats_chronos2_ft_B | no | -0.5453 mm | [-0.8011, -0.3482] |
| chronos2_ft_neighfill_beats_chronos2_ft_B | no | 0.0625 mm | [-0.0014, 0.1309] |
| chronos2_zs_c120_beats_chronos2_zs_B | yes | 0.3077 mm | [0.1855, 0.4444] |
| chronos2_zs_c60_beats_chronos2_zs_B | yes | 0.1917 mm | [0.1090, 0.2658] |
| chronos2_zs_neigh_beats_chronos2_zs_B | yes | 0.0137 mm | [0.0060, 0.0224] |
| chronos2_zs_neighfill_beats_chronos2_zs_B | yes | 0.1239 mm | [0.0640, 0.1767] |
| chronos2_ft_transfers | yes | 1.0338 (ratio) | [1.0123, 1.0525] |
| chronos2_ft_neighfill_transfers | yes | 0.9981 (ratio) | [0.9869, 1.0099] |
| chronos2emb120_mlp_transfers | yes | 1.0641 (ratio) | [1.0290, 1.0957] |
| chronos2emb120_ridge_transfers | yes | 1.0901 (ratio) | [1.0473, 1.1264] |
| chronos2emb30_mlp_transfers | yes | 1.0250 (ratio) | [1.0006, 1.0486] |
| chronos2emb30_ridge_transfers | yes | 1.0394 (ratio) | [1.0050, 1.0735] |
| ens_lstm_chronos2_transfers | yes | 1.0075 (ratio) | [0.9975, 1.0169] |
| moment256_mlp_transfers | yes | 1.0453 (ratio) | [1.0266, 1.0684] |
| moment256_ridge_transfers | yes | 1.0331 (ratio) | [1.0046, 1.0645] |
| moment30_mlp_transfers | yes | 1.0809 (ratio) | [1.0575, 1.1025] |
| moment30_ridge_transfers | yes | 1.0580 (ratio) | [1.0365, 1.0776] |
| ft_finetune_on_B_helps | yes | 0.2056 mm | [0.0537, 0.3416] |
| ft_starting_from_A_helps | no | -0.0473 mm | [-0.1540, 0.0645] |

Horizons 1-3 pooled. Intervals: 1000 block-bootstrap draws, paired (same draws for both models). 'allowed' = point estimate in the claimed direction and 95 % interval excluding 0 (transfer: E3/E2 <= 1.10; coverage: 80 % band covers 70-90 % of targets, h1-3).
