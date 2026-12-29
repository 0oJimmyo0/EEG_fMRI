# R9 Prospective Fixed-Projector Synthetic Verification Protocol (v1.0)

**Status:** `FROZEN_BEFORE_FRESH_FIXTURES` (2026-12-22). Synthetic verification only; no real-pilot data are read or modified; no prior P7-A2-P/P7-A2-R decision or threshold is changed.

## Defect being audited

P7-A2-R combined-condition paired counterfactual ran `evaluate_combined_fixture` by calling `_run_combined_condition` separately on artifact-only and mixture arrays. Each call fitted its own SSP BCG rank-2 projector (`compute_proj_ecg`), giving `P_A` on artifact-only and `P_M` on mixture. The paired difference

`paired_old = F_M(A + N) - F_A(A) = P_M N + (P_M - P_A) A`

therefore contains an adaptation term `(P_M - P_A) A` (where `A` is the artifact-only array after gradient AAS and `N` the neural array). Any neural-transfer retention metric computed from `paired_old` is confounded unless `P_M = P_A`, which is not guaranteed and was not checked. The same issue may affect `bcg_artifact_metrics` if a projector is fitted differently across conditions.

## Prospective corrected estimator

For each fresh fixture and each window ([32,32] primary; [4,4] historical comparator), after identical gradient AAS cropping:

1. Fit an official MNE 1.13.2 `compute_proj_ecg` rank-2 SSP projector once on a chosen source condition: (a) mixture condition `P_M`, and separately (b) artifact-only condition `P_A`.
2. Store the fitted projector vectors (2 rows × 19 required channels, with channel names) and their hashes.
3. Apply the **same stored projector** identically to both artifact-only and mixture gradient-AAS crops using MNE’s `add_proj`/`apply_proj`.
4. Compute the paired counterfactual `F_P(mixture) - F_P(artifact_only)` for each stored `P`.
5. Verify identity: `F_P(mixture) - F_P(artifact_only)` equals `F_P(neural-only crop)` where `neural-only crop = mixture crop - artifact-only crop`; tolerance `1e-6 µV` maximum absolute difference.
6. Verify decomposition: old paired output equals `fixed P_M paired + (P_M - P_A) applied to artifact-only crop`; tolerance `1e-6 µV`.
7. Quantify the old data-dependent adaptation bias `(P_M - P_A) A` (RMS vs neural RMS, max absolute, neural-transfer metric deltas) and compare old vs corrected metrics on all four fresh seeds.
8. For each fixed projector, compute P7-A2-R BCG artifact metrics on the artifact-only condition pre/post fixed projection, plus QRS, gradient and support metrics; apply frozen P7-A2-R gates **descriptively** (no new qualification threshold and no real-pilot application). Record overlap-adverse flag using the frozen `alpha_narrowband_power_ratio < 0.75` rule where applicable.

## Fresh fixtures (seeds disjoint from all historical P7-A2-P/P7-A2-R seeds)

| ID | Seed | Gate mode | Alpha overlap rho | HR / RR CV | QRS stress |
|---|---:|---|---:|---|---|
| `r9_fp_nonoverlap` | 9101 | `combined` | 0.05 | 72 bpm / 0.04 | none |
| `r9_fp_overlap` | 9102 | `combined_overlap` | 0.50 | 68 bpm / 0.045 | none |
| `r9_fp_nonoverlap_qrs_jitter` | 9103 | `report_only` | 0.05 | 76 bpm / 0.06 | jitter 8 ms, error rate 0.02 |
| `r9_fp_overlap_qrs_jitter` | 9104 | `report_only` | 0.50 | 64 bpm / 0.08 | jitter 8 ms, error rate 0.02 |

All other fixture parameters are in `R9_FIXED_PROJECTOR_FROZEN_CONFIG.json`, frozen by `R9_FIXED_PROJECTOR_FREEZE_MANIFEST.json` before execution. Historical fixture generator and preprocessing modules under `pilot/transfer/p7/p7a2r/` are imported read-only. Verification passing means the corrected estimator is mathematically identified on fresh synthetic fixtures; it does **not** qualify any real dataset or authorize real-pilot BCG recomputation in R9.
