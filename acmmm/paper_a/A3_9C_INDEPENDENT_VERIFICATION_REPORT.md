# A3-9C Independent Verification Report

**Status:** `A3_9C_VERIFY_VERIFIED` — **13/13 checks**, **5/5 representative training replays exact (`0.0` max abs diff)**, **12/12 tamper mutations rejected**  
**Verifier:** `acmmm/paper_a/a3_9c_verify.py` (zero imports from A3-9C training/analysis/report modules; independent ArmModel definition; CPU-only)  
**Results receipt SHA-256:** `8c5bdd97a66e...` (full hash in receipt)  
**Verification receipt:** `receipts/A3_9C_VERIFY_RECEIPT.json`  
**Elapsed / CPU:** 22.87 s wall / 22.66 s process CPU

## Checks passed

1. **`pins_and_status`:** frozen protocol SHA-256 `b22506d6...` matches preflight receipt, preflight `A3_9C_PREFLIGHT_VERIFIED`, training `A3_9C_TRAINING_VERIFIED` with 150 runs, results `A3_9C_ANALYSIS_VERIFIED`, all preflight checks true.
2. **`manifest_hashes`:** all A3-9B-R private manifest byte sizes/SHA-256 match protocol/preflight receipt.
3. **`role_isolation`:** source_train/source_select/source_assess/development_assess clip and speaker sets are disjoint per frozen protocol manifest.
4. **`saved_artifact_hashes`:** all 150 runs' `logits.npz`, `state_epoch20.pt`, `state_secondary.pt` file hashes/sizes match run metadata and training receipt.
5. **`primary_metrics_from_scores`:** independently reimplemented block-equal evaluation metrics from saved raw logits for all 140 main runs × epoch-20 dev eval; U/NLL/AUROC/accuracy/balanced accuracy for E,S,1-S, state means/effects, agreement/conflict, identity residuals match results receipt within `1e-9` (0 mismatches).
6. **`secondary_metrics_and_calibration`:** independently recomputed scalar temperatures from saved source_assess logits (max diff from run meta <=1e-8) and all secondary raw/calibrated development metrics for 140 runs; 0 mismatches.
7. **`identity_relations`:** reconstructed raw/half state means across all runs: raw `UE-US=(DE_raw-DS_raw)/4` max abs residual `5.55e-16` (tol 1e-9), half-scaled `/2` max residual `5.55e-16`; requested raw `/2` residual max `0.665` and explicitly recorded false (factor-2 specification discrepancy verified, not hidden).
8. **`additive_ADD2_checks`:** independently recomputed 70 ADD2 runs: `max UE = -0.000684` (<=0, 0 violations) and max |DE/DS/DES| = `8.53e-9` (tolerance 1e-4, 0 violations); matches receipt pass flags.
9. **`speaker_positive_control_from_scores`:** independently recomputed speaker positive control FUSE2 target S q=.5 for 10 runs across all fixed roles and development summary means; negative U_S, near-chance AUROC/accuracy reproduced.
10. **`primary_and_sensitivity_contrasts`:** independently recomputed per-seed/per-block H1/H2/H3 metrics, seed-averaged block contrasts, G=14 delete-one-speaker jackknife SE/t/p, LOO min/max, Holm-3 adjusted p and reject decisions for primary design and descriptive sensitivity design; point/SE/t/p/LOO/Holm match results receipt (all no reject decisions; H3 negative).
11. **`representative_training_replays`:** independently reconstructed standardization/manifests/features and replayed five runs from scratch with independent ArmModel/loss/optimizer/minibatch generator: primary ADD2 q=.5 seed42 (100 ep), primary FUSE2 q=0 seed42 (100 ep), sensitivity ADD2 q=.25 seed1027 (100 ep), sensitivity FUSE2 q=.9 seed3407 (100 ep), primary FUSE2 S q=.5 seed67 (20 ep control). Epoch-20 state, secondary selected state/epoch, histories, and fixed-role logits matched saved artifacts with **max abs diff 0.0** for all five.
12. **`learning_curves_summary`:** verified reported checkpoint train-loss summaries across all design/arm/q cells against run histories.
13. **`tamper_rejection`:** 12/12 rejected — logits flip not matching receipt, metric tamper, identity requested flag tamper, ADD2 receipt tamper, primary contrast theta tamper, Holm decision tamper, artifact hash tamper, manifest hash tamper, speaker-control summary tamper, secondary selected-epoch tamper, preflight check tamper, replayed state tamper.

## Scope statement

Verification confirms that all A3-9C training artifacts, saved logits, metrics, state/identity relations, ADD2/additive checks, speaker control results, primary/sensitivity contrasts/Holm decisions, learning-curve summaries, and frozen-manifest isolation are reproducible and internally consistent. It does not eliminate the documented discrepancies (raw `/2` identity factor-2; negative fixed-budget FUSE2 results; failed positive speaker control; small-G/dyadic dependence) and makes no causal, novelty, publication, or methodological-redesign claim. No literature review, download, install, or sealed access was performed.
