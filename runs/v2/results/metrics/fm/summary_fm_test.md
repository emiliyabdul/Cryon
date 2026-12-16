# Foundation models, v2, test split

MAE in mm, horizons 1-3 pooled, mean ± std over seeds. Coverage = share of targets inside the 0.1-0.9 quantile band (ideal 0.80).

| Exp | Model | MAE h1-3 | Coverage h1 | Params (M) | Trainable (M) | Training | Inference / 1000 | Peak GPU |
|---|---|---|---|---|---|---|---|---|
| E1 | best baseline | 3.041 ± 0.000 | - | - | - | - | - | - |
| E1 | Chronos-2 fine-tuned | 3.023 ± 0.001 | 0.80 | 119.5 | 119.48 | 2.2 min | 0.364 s | 3.0 GB |
| E1 | Chronos-2 fine-tuned + neighbours + flag | 3.013 ± 0.007 | 0.79 | 119.5 | 119.48 | 2.5 min | 0.944 s | 3.0 GB |
| E1 | Chronos-2 LoRA | 3.022 ± 0.000 | 0.80 | 119.5 | 1.21 | 4.7 min | 0.341 s | 1.9 GB |
| E1 | Chronos-2 LoRA, lr 1e-4 | 3.014 ± 0.000 | 0.79 | 119.5 | 1.21 | 2.9 min | 0.337 s | 1.9 GB |
| E1 | Chronos-2 zero-shot | 3.224 ± 0.000 | 0.75 | 119.5 | 0.00 | - | 0.365 s | 0.7 GB |
| E1 | Chronos-2 zero-shot, 120 steps | 3.091 ± 0.000 | 0.72 | 119.5 | 0.00 | - | 0.710 s | 0.9 GB |
| E1 | Chronos-2 zero-shot, 60 steps | 3.124 ± 0.000 | 0.72 | 119.5 | 0.00 | - | 0.478 s | 0.8 GB |
| E1 | Chronos-2 zero-shot + neighbours | 3.204 ± 0.000 | 0.75 | 119.5 | 0.00 | - | 0.638 s | 0.7 GB |
| E1 | Chronos-2 zero-shot + neighbours + flag | 3.189 ± 0.000 | 0.74 | 119.5 | 0.00 | - | 0.950 s | 0.7 GB |
| E1 | Chronos-2 embeddings 120 steps + MLP | 3.133 ± 0.003 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E1 | Chronos-2 embeddings 120 steps + ridge | 3.230 ± 0.000 | - | 119.5 | - | - | 0.783 s | 1.0 GB |
| E1 | Chronos-2 embeddings + MLP | 3.121 ± 0.009 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E1 | Chronos-2 embeddings + ridge | 3.144 ± 0.000 | - | 119.5 | - | - | 0.416 s | 0.7 GB |
| E1 | Ensemble LSTM + Chronos-2 fine-tuned | 3.009 ± 0.002 | - | - | - | - | - | - |
| E1 | LSTM (original) | 3.009 ± 0.004 | - | - | - | - | - | - |
| E1 | MOMENT 256 steps + MLP | 3.822 ± 0.008 | - | 341.2 | 0.26 | 0.1 min | 0.006 s | 0.9 GB |
| E1 | MOMENT 256 steps + ridge | 3.858 ± 0.000 | - | 341.2 | - | - | 2.266 s | 3.3 GB |
| E1 | MOMENT 30 steps + MLP | 3.229 ± 0.013 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E1 | MOMENT 30 steps + ridge | 3.295 ± 0.000 | - | 341.2 | - | - | 2.263 s | 3.3 GB |
| E2 | best baseline | 2.786 ± 0.000 | - | - | - | - | - | - |
| E2 | Chronos-2 fine-tuned | 2.756 ± 0.007 | 0.82 | 119.5 | 119.48 | 2.8 min | 0.338 s | 3.0 GB |
| E2 | Chronos-2 fine-tuned + neighbours + flag | 2.751 ± 0.006 | 0.80 | 119.5 | 119.48 | 2.8 min | 0.944 s | 3.0 GB |
| E2 | Chronos-2 zero-shot | 2.986 ± 0.000 | 0.76 | 119.5 | 0.00 | - | 0.346 s | 0.7 GB |
| E2 | Chronos-2 zero-shot, 120 steps | 2.766 ± 0.000 | 0.75 | 119.5 | 0.00 | - | 0.711 s | 0.9 GB |
| E2 | Chronos-2 zero-shot, 60 steps | 2.849 ± 0.000 | 0.75 | 119.5 | 0.00 | - | 0.464 s | 0.8 GB |
| E2 | Chronos-2 zero-shot + neighbours | 2.976 ± 0.000 | 0.76 | 119.5 | 0.00 | - | 0.634 s | 0.7 GB |
| E2 | Chronos-2 zero-shot + neighbours + flag | 2.900 ± 0.000 | 0.76 | 119.5 | 0.00 | - | 0.950 s | 0.7 GB |
| E2 | Chronos-2 embeddings 120 steps + MLP | 2.868 ± 0.011 | - | 119.5 | 0.40 | 0.1 min | 0.001 s | 1.3 GB |
| E2 | Chronos-2 embeddings 120 steps + ridge | 2.952 ± 0.000 | - | 119.5 | - | - | 0.785 s | 1.0 GB |
| E2 | Chronos-2 embeddings + MLP | 2.842 ± 0.019 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E2 | Chronos-2 embeddings + ridge | 2.904 ± 0.000 | - | 119.5 | - | - | 0.401 s | 0.7 GB |
| E2 | Ensemble LSTM + Chronos-2 fine-tuned | 2.752 ± 0.002 | - | - | - | - | - | - |
| E2 | LSTM (original) | 2.762 ± 0.004 | - | - | - | - | - | - |
| E2 | MOMENT 256 steps + MLP | 3.562 ± 0.012 | - | 341.2 | 0.26 | 0.1 min | 0.000 s | 0.9 GB |
| E2 | MOMENT 256 steps + ridge | 3.668 ± 0.000 | - | 341.2 | - | - | 2.264 s | 3.3 GB |
| E2 | MOMENT 30 steps + MLP | 2.925 ± 0.006 | - | 341.2 | 0.26 | 0.1 min | 0.000 s | 0.9 GB |
| E2 | MOMENT 30 steps + ridge | 3.070 ± 0.000 | - | 341.2 | - | - | 2.263 s | 3.3 GB |
| E3 | best baseline | 2.786 ± 0.000 | - | - | - | - | - | - |
| E3 | Chronos-2 fine-tuned | 2.796 ± 0.004 | 0.82 | 119.5 | 119.48 | 2.2 min | 0.351 s | 3.0 GB |
| E3 | Chronos-2 fine-tuned + neighbours + flag | 2.781 ± 0.002 | 0.80 | 119.5 | 119.48 | 2.5 min | 0.946 s | 3.0 GB |
| E3 | Chronos-2 embeddings 120 steps + MLP | 2.957 ± 0.012 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E3 | Chronos-2 embeddings 120 steps + ridge | 3.003 ± 0.000 | - | 119.5 | - | - | 0.783 s | 1.0 GB |
| E3 | Chronos-2 embeddings + MLP | 2.919 ± 0.006 | - | 119.5 | 0.40 | 0.0 min | 0.001 s | 1.3 GB |
| E3 | Chronos-2 embeddings + ridge | 2.973 ± 0.000 | - | 119.5 | - | - | 0.416 s | 0.7 GB |
| E3 | Ensemble LSTM + Chronos-2 fine-tuned | 2.796 ± 0.005 | - | - | - | - | - | - |
| E3 | LSTM (original) | 2.810 ± 0.005 | - | - | - | - | - | - |
| E3 | MOMENT 256 steps + MLP | 3.645 ± 0.009 | - | 341.2 | 0.26 | 0.1 min | 0.000 s | 0.9 GB |
| E3 | MOMENT 256 steps + ridge | 3.681 ± 0.000 | - | 341.2 | - | - | 2.266 s | 3.3 GB |
| E3 | MOMENT 30 steps + MLP | 3.030 ± 0.006 | - | 341.2 | 0.26 | 0.0 min | 0.000 s | 0.9 GB |
| E3 | MOMENT 30 steps + ridge | 3.114 ± 0.000 | - | 341.2 | - | - | 2.263 s | 3.3 GB |
| E4 | best baseline | 2.786 ± 0.000 | - | - | - | - | - | - |
| E4 | Chronos-2 fine-tuned | 2.765 ± 0.001 | 0.81 | 119.5 | 119.48 | 2.1 min | 0.339 s | 3.0 GB |
| E4 | LSTM (original) | 2.789 ± 0.009 | - | - | - | - | - | - |
| E5 | best baseline | 2.786 ± 0.000 | - | - | - | - | - | - |
| E5 | Chronos-2 fine-tuned | 2.764 ± 0.000 | 0.82 | 119.5 | 119.48 | 2.1 min | 0.338 s | 3.0 GB |
| E5 | LSTM (original) | 2.802 ± 0.011 | - | - | - | - | - | - |

## Claims

| Claim | Allowed | Estimate | 95 % interval |
|---|---|---|---|
| chronos2_ft_beats_baseline_A | no | 0.0057 (skill) | [-0.0005, 0.0124] |
| chronos2_ft_beats_lstm_A | no | -0.0140 mm | [-0.0366, 0.0150] |
| chronos2_ft_coverage_ok_A | yes | 0.809 (coverage) | 0.70-0.90 |
| chronos2_ft_neighfill_beats_baseline_A | yes | 0.0090 (skill) | [0.0008, 0.0166] |
| chronos2_ft_neighfill_beats_lstm_A | no | -0.0037 mm | [-0.0275, 0.0212] |
| chronos2_ft_neighfill_coverage_ok_A | yes | 0.800 (coverage) | 0.70-0.90 |
| chronos2_lora_beats_baseline_A | no | 0.0060 (skill) | [-0.0047, 0.0144] |
| chronos2_lora_beats_lstm_A | no | -0.0129 mm | [-0.0404, 0.0121] |
| chronos2_lora_coverage_ok_A | yes | 0.809 (coverage) | 0.70-0.90 |
| chronos2_lora_lr0.0001_beats_baseline_A | yes | 0.0088 (skill) | [0.0027, 0.0156] |
| chronos2_lora_lr0.0001_beats_lstm_A | no | -0.0044 mm | [-0.0218, 0.0180] |
| chronos2_lora_lr0.0001_coverage_ok_A | yes | 0.801 (coverage) | 0.70-0.90 |
| chronos2_zs_beats_baseline_A | no | -0.0604 (skill) | [-0.0887, -0.0389] |
| chronos2_zs_beats_lstm_A | no | -0.2150 mm | [-0.2935, -0.1512] |
| chronos2_zs_coverage_ok_A | yes | 0.756 (coverage) | 0.70-0.90 |
| chronos2_zs_c120_beats_baseline_A | no | -0.0167 (skill) | [-0.0306, -0.0020] |
| chronos2_zs_c120_beats_lstm_A | no | -0.0819 mm | [-0.1284, -0.0401] |
| chronos2_zs_c120_coverage_ok_A | yes | 0.720 (coverage) | 0.70-0.90 |
| chronos2_zs_c60_beats_baseline_A | no | -0.0273 (skill) | [-0.0460, -0.0120] |
| chronos2_zs_c60_beats_lstm_A | no | -0.1141 mm | [-0.1675, -0.0665] |
| chronos2_zs_c60_coverage_ok_A | yes | 0.720 (coverage) | 0.70-0.90 |
| chronos2_zs_neigh_beats_baseline_A | no | -0.0537 (skill) | [-0.0823, -0.0340] |
| chronos2_zs_neigh_beats_lstm_A | no | -0.1946 mm | [-0.2639, -0.1345] |
| chronos2_zs_neigh_coverage_ok_A | yes | 0.758 (coverage) | 0.70-0.90 |
| chronos2_zs_neighfill_beats_baseline_A | no | -0.0488 (skill) | [-0.0794, -0.0247] |
| chronos2_zs_neighfill_beats_lstm_A | no | -0.1795 mm | [-0.2637, -0.1088] |
| chronos2_zs_neighfill_coverage_ok_A | yes | 0.742 (coverage) | 0.70-0.90 |
| chronos2emb120_mlp_beats_baseline_A | no | -0.0305 (skill) | [-0.0420, -0.0208] |
| chronos2emb120_mlp_beats_lstm_A | no | -0.1240 mm | [-0.1600, -0.0925] |
| chronos2emb120_ridge_beats_baseline_A | no | -0.0624 (skill) | [-0.0747, -0.0477] |
| chronos2emb120_ridge_beats_lstm_A | no | -0.2210 mm | [-0.2527, -0.1803] |
| chronos2emb30_mlp_beats_baseline_A | no | -0.0264 (skill) | [-0.0360, -0.0170] |
| chronos2emb30_mlp_beats_lstm_A | no | -0.1115 mm | [-0.1374, -0.0835] |
| chronos2emb30_ridge_beats_baseline_A | no | -0.0340 (skill) | [-0.0494, -0.0221] |
| chronos2emb30_ridge_beats_lstm_A | no | -0.1345 mm | [-0.1736, -0.0965] |
| ens_lstm_chronos2_beats_baseline_A | yes | 0.0103 (skill) | [0.0059, 0.0149] |
| ens_lstm_chronos2_beats_lstm_A | no | 0.0000 mm | [-0.0109, 0.0140] |
| moment256_mlp_beats_baseline_A | no | -0.2568 (skill) | [-0.2900, -0.2212] |
| moment256_mlp_beats_lstm_A | no | -0.8122 mm | [-0.8856, -0.7333] |
| moment256_ridge_beats_baseline_A | no | -0.2686 (skill) | [-0.2946, -0.2352] |
| moment256_ridge_beats_lstm_A | no | -0.8481 mm | [-0.9261, -0.7730] |
| moment30_mlp_beats_baseline_A | no | -0.0621 (skill) | [-0.0771, -0.0462] |
| moment30_mlp_beats_lstm_A | no | -0.2200 mm | [-0.2606, -0.1749] |
| moment30_ridge_beats_baseline_A | no | -0.0837 (skill) | [-0.1001, -0.0663] |
| moment30_ridge_beats_lstm_A | no | -0.2857 mm | [-0.3321, -0.2382] |
| ft_beats_zs_A | yes | 0.2010 mm | [0.1405, 0.2692] |
| chronos2_ft_neighfill_beats_chronos2_ft_A | no | 0.0102 mm | [-0.0064, 0.0341] |
| chronos2_zs_c120_beats_chronos2_zs_A | yes | 0.1330 mm | [0.0784, 0.1973] |
| chronos2_zs_c60_beats_chronos2_zs_A | yes | 0.1009 mm | [0.0522, 0.1685] |
| chronos2_zs_neigh_beats_chronos2_zs_A | yes | 0.0204 mm | [0.0105, 0.0287] |
| chronos2_zs_neighfill_beats_chronos2_zs_A | yes | 0.0355 mm | [0.0232, 0.0492] |
| chronos2_ft_beats_baseline_B | yes | 0.0110 (skill) | [0.0025, 0.0208] |
| chronos2_ft_beats_lstm_B | no | 0.0060 mm | [-0.0084, 0.0190] |
| chronos2_ft_coverage_ok_B | yes | 0.825 (coverage) | 0.70-0.90 |
| chronos2_ft_neighfill_beats_baseline_B | yes | 0.0126 (skill) | [0.0044, 0.0218] |
| chronos2_ft_neighfill_beats_lstm_B | no | 0.0106 mm | [-0.0038, 0.0237] |
| chronos2_ft_neighfill_coverage_ok_B | yes | 0.818 (coverage) | 0.70-0.90 |
| chronos2_zs_beats_baseline_B | no | -0.0716 (skill) | [-0.0929, -0.0510] |
| chronos2_zs_beats_lstm_B | no | -0.2241 mm | [-0.2886, -0.1648] |
| chronos2_zs_coverage_ok_B | yes | 0.771 (coverage) | 0.70-0.90 |
| chronos2_zs_c120_beats_baseline_B | no | 0.0071 (skill) | [-0.0058, 0.0212] |
| chronos2_zs_c120_beats_lstm_B | no | -0.0047 mm | [-0.0315, 0.0179] |
| chronos2_zs_c120_coverage_ok_B | yes | 0.747 (coverage) | 0.70-0.90 |
| chronos2_zs_c60_beats_baseline_B | no | -0.0226 (skill) | [-0.0398, -0.0048] |
| chronos2_zs_c60_beats_lstm_B | no | -0.0876 mm | [-0.1376, -0.0449] |
| chronos2_zs_c60_coverage_ok_B | yes | 0.741 (coverage) | 0.70-0.90 |
| chronos2_zs_neigh_beats_baseline_B | no | -0.0680 (skill) | [-0.0892, -0.0475] |
| chronos2_zs_neigh_beats_lstm_B | no | -0.2140 mm | [-0.2791, -0.1497] |
| chronos2_zs_neigh_coverage_ok_B | yes | 0.772 (coverage) | 0.70-0.90 |
| chronos2_zs_neighfill_beats_baseline_B | no | -0.0409 (skill) | [-0.0613, -0.0196] |
| chronos2_zs_neighfill_beats_lstm_B | no | -0.1386 mm | [-0.1975, -0.0872] |
| chronos2_zs_neighfill_coverage_ok_B | yes | 0.761 (coverage) | 0.70-0.90 |
| chronos2emb120_mlp_beats_baseline_B | no | -0.0292 (skill) | [-0.0421, -0.0152] |
| chronos2emb120_mlp_beats_lstm_B | no | -0.1060 mm | [-0.1434, -0.0649] |
| chronos2emb120_ridge_beats_baseline_B | no | -0.0595 (skill) | [-0.0811, -0.0412] |
| chronos2emb120_ridge_beats_lstm_B | no | -0.1904 mm | [-0.2546, -0.1353] |
| chronos2emb30_mlp_beats_baseline_B | no | -0.0199 (skill) | [-0.0275, -0.0120] |
| chronos2emb30_mlp_beats_lstm_B | no | -0.0800 mm | [-0.0968, -0.0628] |
| chronos2emb30_ridge_beats_baseline_B | no | -0.0421 (skill) | [-0.0568, -0.0285] |
| chronos2emb30_ridge_beats_lstm_B | no | -0.1420 mm | [-0.1837, -0.1004] |
| ens_lstm_chronos2_beats_baseline_B | yes | 0.0123 (skill) | [0.0056, 0.0218] |
| ens_lstm_chronos2_beats_lstm_B | yes | 0.0097 mm | [0.0035, 0.0155] |
| moment256_mlp_beats_baseline_B | no | -0.2785 (skill) | [-0.2989, -0.2557] |
| moment256_mlp_beats_lstm_B | no | -0.8006 mm | [-0.8987, -0.7147] |
| moment256_ridge_beats_baseline_B | no | -0.3163 (skill) | [-0.3395, -0.2887] |
| moment256_ridge_beats_lstm_B | no | -0.9058 mm | [-1.0111, -0.7965] |
| moment30_mlp_beats_baseline_B | no | -0.0499 (skill) | [-0.0611, -0.0401] |
| moment30_mlp_beats_lstm_B | no | -0.1637 mm | [-0.1974, -0.1296] |
| moment30_ridge_beats_baseline_B | no | -0.1018 (skill) | [-0.1211, -0.0831] |
| moment30_ridge_beats_lstm_B | no | -0.3082 mm | [-0.3835, -0.2446] |
| ft_beats_zs_B | yes | 0.2301 mm | [0.1802, 0.2897] |
| chronos2_ft_neighfill_beats_chronos2_ft_B | no | 0.0046 mm | [-0.0003, 0.0101] |
| chronos2_zs_c120_beats_chronos2_zs_B | yes | 0.2193 mm | [0.1668, 0.2751] |
| chronos2_zs_c60_beats_chronos2_zs_B | yes | 0.1365 mm | [0.1078, 0.1676] |
| chronos2_zs_neigh_beats_chronos2_zs_B | yes | 0.0100 mm | [0.0004, 0.0198] |
| chronos2_zs_neighfill_beats_chronos2_zs_B | yes | 0.0855 mm | [0.0720, 0.0990] |
| chronos2_ft_transfers | yes | 1.0145 (ratio) | [1.0086, 1.0213] |
| chronos2_ft_neighfill_transfers | yes | 1.0109 (ratio) | [1.0045, 1.0169] |
| chronos2emb120_mlp_transfers | yes | 1.0311 (ratio) | [1.0159, 1.0445] |
| chronos2emb120_ridge_transfers | yes | 1.0173 (ratio) | [1.0032, 1.0290] |
| chronos2emb30_mlp_transfers | yes | 1.0271 (ratio) | [1.0188, 1.0339] |
| chronos2emb30_ridge_transfers | yes | 1.0239 (ratio) | [1.0155, 1.0321] |
| ens_lstm_chronos2_transfers | yes | 1.0158 (ratio) | [1.0085, 1.0235] |
| moment256_mlp_transfers | yes | 1.0232 (ratio) | [1.0136, 1.0335] |
| moment256_ridge_transfers | yes | 1.0037 (ratio) | [0.9985, 1.0098] |
| moment30_mlp_transfers | yes | 1.0359 (ratio) | [1.0260, 1.0433] |
| moment30_ridge_transfers | yes | 1.0144 (ratio) | [1.0079, 1.0212] |
| ft_finetune_on_B_helps | yes | 0.0306 mm | [0.0171, 0.0445] |
| ft_starting_from_A_helps | no | -0.0016 mm | [-0.0054, 0.0015] |

Horizons 1-3 pooled. Intervals: 1000 block-bootstrap draws, paired (same draws for both models). 'allowed' = point estimate in the claimed direction and 95 % interval excluding 0 (transfer: E3/E2 <= 1.10; coverage: 80 % band covers 70-90 % of targets, h1-3).
