# A3-8F Independent Verification Report

**Status:** `A3_8F_VERIFY_VERIFIED` (19/19 checks, 2,029 statistical comparisons, 2 exact training replays, 12/12 tamper rejections)  
**Verifier:** `acmmm/paper_a/a3_8f_verify.py` (zero production-module imports; independent model/training/metrics implementation)  
**Receipt:** `receipts/A3_8F_VERIFY_RECEIPT.json`  
**Elapsed/CPU:** 99.9 s wall / 253.0 s process CPU

## Checks passed

1. `protocol_hash_matches_freeze`; 2. `statuses`; 3. `analysis_hash_links`; 4. `manifests_hashes_match`; 5. `standardization_hash_matches`; 6. `freeze_mtime_before_training` (freeze protocol file predates every candidate artifact).
7. `independent_source_dedupe_and_feature_consistency`: rehashed all 26,000 cached PNGs from source; 25,999 unique contents, 23,999 train / 2,000 test, 1 duplicate content with ≤1e-6 feature difference, 0 attribute conflict/filename mismatch, 0 content/feature train-test overlap, 893 attribute-combo overlap; matches feasibility receipt.
8. `independent_split_reconstruction`: re-derived `(shape,color)` hash-sorted 60/20/20 roles and exact counts 14,354/4,803/4,842/2,000; disjoint and complete.
9. `standardization_reconstructed`: recomputed fit-role unique-image mean/std; max abs difference ≤1e-7; indices identical.
10. `manifests_reconstructed_and_certificates`: independently checked every manifest row/rectangle: four distinct images, ordered same-shape nuisance, cell attribute match, exact task label patterns, orientation/slot balance, XOR contrast 2.0, disjoint roles, weight formula/sums, manifest hashes.
11. `exact_packing_reconstructed`: independently solved all 40 role/shape MILP packing problems from reconstructed source pools; certified optima equal manifest rectangle counts and feasibility receipt optima for every role/shape.
12. `independent_model_prediction_reconstruction`: independently defined `ArmModel(ADD2/FUSE2)` and loaded stored states; evaluation logits/score recomputation max error ≤1e-5 against selected npz.
13. `independent_calibration_reconstruction`: independently fit temperature from recomputed calibration scores/weights; max abs difference from stored selected temperatures ≤1e-6.
14. `candidate_selection_and_state_integrity`: verified 20 candidate metadata/history/state hashes, selection rule tie-breaking, selected state copy, and independently recomputed selection NLL equals selected meta.
15. `statistics_reconstructed`: 2,029 independently recomputed comparisons across all arm metrics/means/shape-means, primary tests, contrasts, 2,000-replicate shape-stratified bootstrap, leave-one-shape-out, nuisance control, randomized orientation control, unimodal bound, and ADD2 certificates; **0 mismatches**.
16. `slot_swap_reconstructed`: independent swapped-feature forward predictions match recorded slot-swap diagnostics.
17. `gates_and_verdict_reconstructed`: independent gate checks and verdict reproduce `A3_8F_PRIMARY_SUPPORTED_BOTH_TASKS`, both primary tasks supported, `meaningfully_extends_A3_8D=true`.
18. `representative_training_replays`: independently replayed `FUSE2 seed67 lr0.003` and `ADD2 seed67 lr0.003` from scratch (fit data, standardization, model init, AdamW, batch order, early stopping, selection NLL). Both matched **exactly 0.0** for init hash, best epoch, number of epochs, best validation NLL, full validation history, and final best state parameters.
19. `tamper_rejection`: all 12 tamper scenarios rejected — manifest label flip, duplicate slot image, protocol manifest-hash tamper, role image overlap, feasibility status tamper, analysis primary-metric tamper, prediction value tamper, temperature tamper, standardization tamper, ADD2 bound tamper, verdict status tamper, packing count tamper.

## Independent verdict

`A3_8F_PRIMARY_SUPPORTED_BOTH_TASKS`; gates all pass; `meaningfully_extends_A3_8D = true` under the frozen rule. Verification confirms manifest/packing/statistical integrity only; scientific scope remains bounded to cached single-modality CoMM rectangles (no image-text/multimodal generalization, no pristine attribute-combo holdout, no external evaluation).
