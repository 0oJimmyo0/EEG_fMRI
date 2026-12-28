# A3-8G Independent Verification Report

**Status:** `A3_8G_VERIFY_VERIFIED` — **18/18 checks**, **1,507 statistical comparisons with 0 mismatches**, **2 exact training replays**, **13/13 tamper rejections**  
**Verifier:** `acmmm/paper_a/a3_8g_verify.py` (zero production-module imports; independent source/model/training/metrics implementation)  
**Receipt:** `receipts/A3_8G_VERIFY_RECEIPT.json`  
**Elapsed/CPU:** 122.0 s wall / 290.3 s process CPU

## Checks passed

1. `hash_and_status_links`: audit/feasibility/freeze/training/analysis status and protocol/receipt hash chain.
2. `manifest_and_standardization_hashes`; 3. `freeze_before_scoring_training` (protocol mtime precedes all candidate artifacts).
4. `source_dedupe_and_feature_consistency`: rehashed all 26,000 source PNGs; reconstructed 25,999 unique content images, 23,999 train / 2,000 test, one duplicate with ≤1e-6 feature diff, 0 attribute/filename conflicts; content/feature train-test overlap 0.
5. `a3_8f_content_cache_matches_source`: A3-8F private content cache equals independent source reconstruction.
6. `roles_reconstructed_match_a3_8f`: exact original role counts and hash-sorted split.
7. `audit_conjunction_certificate_reconstructed`: reconfirmed conjunction `color_diff AND texture_diff` solves all A3-8F supports with 0/102,944 errors.
8. `a3_8f_shared_task_agnostic_confirmed`.
9. `manifests_reconstructed_exact_hash_and_certificates`: independently solved all 40 MILP block-packing problems, rebuilt both orientations/cross-render/state rows from source blocks, compared reconstructed manifest SHA-256 exactly to protocol/feasibility, and verified all block/label/state/balance/K4,4/weight certificates.
10. `additive_block_certificate_reconstructed`: independent convex block optimization reproduces min NLL=ln2 (diff ≤1e-8).
11. `standardization_reconstructed`: independent fit-only μ/σ and indices match private file.
12. `independent_model_predictions_and_calibration`: independently implemented `ArmModel`, loaded all 20 selected states and 10 frozen A3-8F states, recomputed evaluation predictions (**max forward error 0.0**), calibration temperatures (**max relative error 1.32e-6 ≤5e-6 numerical tolerance**), selection NLL, and calibration on recomputed calibration scores.
13. `selection_rule_and_state_integrity`: 40 candidate histories/metadata/state hashes, LR tie rule, selected-state copy, encoder-init parity across arms/targets, and recomputed selection NLL all verified.
14. `statistics_controls_and_bootstrap_reconstructed`: **1,507** independently recomputed comparisons across arm/target/state metrics, primary P1/P2/P3, contrasts, reciprocal-target evaluation, frozen A3-8F/shared ceiling metrics, nuisance lookup, unimodal zero-slot, randomized-orientation null, block bootstrap (B=2000), LOSO, and ADD2 block bounds; **0 mismatches**.
15. `slot_swap_reconstructed`.
16. `gates_and_verdict_reconstructed`: independent gates and verdict reproduce `A3_8G_TARGET_SPECIFIC_UTILITY_SUPPORTED` (P1/P2 `SUPPORTED_MEANINGFUL_U`, P3 `SUPPORTED_ABOVE_SHARED_CEILING`) and all F1/F2/F3 gates true.
17. `representative_training_replays`: independently replayed `texture_diff/FUSE2/seed42/lr0.003` and `color_diff/ADD2/seed3407/lr0.001` from scratch (data, standardization, init, AdamW, batches, early stopping/selection); both exact **0.0** for init hash, best epoch, epochs run, best val NLL, history, and final state parameters.
18. `tamper_rejection`: **13/13** scenarios rejected — manifest label, duplicate image, protocol hash, role overlap, feasibility status, analysis primary, prediction, temperature, standardization, ADD2 bound, verdict, shared-ceiling detector, packing count.

## Independent verdict

`A3_8G_TARGET_SPECIFIC_UTILITY_SUPPORTED`; all F1/F2/F3 gates pass; `meaningfully_exceeds_shared_ceiling = true`; no causal shortcut-exploitation claim. Verification confirms manifest/packing/statistical integrity only; scientific scope remains cached single-modality CoMM with historical exposure.
