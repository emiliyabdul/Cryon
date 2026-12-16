/**
 * Frozen test results shown on the intro and "How it works" pages. Do not edit by hand:
 * every number is copied from a committed result file (test split, scored once with --final).
 *   v1: results/report/summary.md      v2: runs/v2/results/report/summary.md
 * MAE in mm over horizons 1-3 (12-36 days); skill = MAE reduction vs the best baseline chosen on validation.
 * robust: post-hoc check (src/cryon/robustness.py, Slurm job 191) that resamples test dates as well as blocks;
 *   the claimed LSTM gain keeps an interval above 0 in 2 of 4 cases (v1 B, v2 A) and in none against the
 *   best baseline of a wider grid. Source: results/metrics/robustness.md, runs/v2/results/metrics/robustness.md.
 */
export const RESULTS = {
  source: "results/report/summary.md (v1, test split)",
  areaA: { lstm: 5.83, baseline: 6.06, skill: 3.9, ciLo: 0.7, ciHi: 6.7 },
  areaB: { lstm: 6.48, baseline: 6.76, skill: 4.2, ciLo: 2.3, ciHi: 6.6 },
  transfer: { ratio: 1.014, ciLo: 1.007, ciHi: 1.025, limit: 1.1 },
  v2: { lstmA: 3.01, baseA: 3.04, skillA: 1.0, lstmB: 2.76, baseB: 2.79, skillB: 0.9, transfer: 1.017 },
  robust: { holds: 2, cases: 4, v2A: { ciLo: 0.1, ciHi: 1.8 }, v1A: { ciLo: -1.9, ciHi: 8.8 } },
} as const;
