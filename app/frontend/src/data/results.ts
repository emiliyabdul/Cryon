/**
 * Frozen test results shown on the intro and "How it works" pages. Do not edit by hand:
 * every number is copied from a committed result file (test split, scored once with --final).
 *   v1: results/report/summary.md      v2: runs/v2/results/report/summary.md
 * MAE in mm over horizons 1-3 (12-36 days); skill = MAE reduction vs the best baseline chosen on validation.
 */
export const RESULTS = {
  source: "results/report/summary.md (v1, test split)",
  areaA: { lstm: 5.83, baseline: 6.06, skill: 3.9, ciLo: 0.7, ciHi: 6.7 },
  areaB: { lstm: 6.48, baseline: 6.76, skill: 4.2, ciLo: 2.3, ciHi: 6.6 },
  transfer: { ratio: 1.014, ciLo: 1.007, ciHi: 1.025, limit: 1.1 },
  v2: { lstmA: 3.01, baseA: 3.04, skillA: 1.0, lstmB: 2.76, baseB: 2.79, skillB: 0.9, transfer: 1.017 },
} as const;
