# A3-9E Preflight and Frozen Protocol Report
**Date:** 2026-12-28  
**Starting HEAD:** `1a3b101e2de1129f599183fc428bfcd0f16200a9`  
**Status:** `A3_9E_PROTOCOL_FROZEN_VERIFIED`  
**Protocol SHA-256:** `547e66dfdbcd5ce05a25d0406c54125d9aaff336570f5fccb436f93b2a2a5694`  
**Freeze receipt:** `receipts/A3_9E_FREEZE_RECEIPT.json`
- Preflight checks: `preserved_artifacts_exist=True`, `a3_9d_statuses=True`, `inventory_1700_q_grid=True`, `features_shape_finite=True`, `supports_13600_images_N27200=True`, `targets_labels_and_margins=True`, `shape_equal_weights_0p1=True`, `a3_9d_certificates_verified=True`, `standardization_finite_positive=True`, `no_training_artifacts_before_freeze=True`.
- Reused A3-9D exact 1,700-block training inventory, q grid `[0,.10,.25,.50,.75,.90,1]`, 35 supports (27,200 rows each), 13,600 unique training images, shape-equal weights (0.1/shape), exact fixed selection/calibration/evaluation roles; preserved all A3-9D/A3-8G/cached-feature hashes listed in receipt.
- Standardization fit once on 13,600 unique selected training images: `mu`/`sd` float32 ddof=0 floor `1e-6`; private file SHA-256 `be984a1f96dbd4a159e77a6c548b1913fe2b0dddbf42b7c7ac5313f7364e4565`.
- Training frozen before any run: 140 ordinary runs (ADD2/FUSE2 × C/T × 7 q × 5 seeds) with A3-8G ArmModel/AdamW lr=.001 wd=1e-4 batch256, shared init/batch order, primary fixed epoch20 at epochs 1,2,5,10,20 trajectories, secondary A3-8G early-stop selection/calibration max100 epochs kept separate; 10 q=1 FUSE2 output-head-swapped controls.
- Evaluation/metrics frozen before outcomes: fixed evaluation role shape-equal weighting, half-credit ties, intended/alternative U/AUROC/accuracy, raw DC/DT/DCT, four-state means, agreement/conflict accuracy, additive bounds and UC-UT=(DC-DT)/4; distinguishing accuracy A(target,q), delta pooling, M(delta); primary FUSE2 H1/H2/H3 shape-level paired t df=9, Holm-3, CIs, exact sign-flip, LOSO, seed ranges, all other analyses descriptive. CPU-only cap 12 core-hours, GPU0, no downloads/installs/backbone extraction/sealed access/ICME/Paper B. **STOP after A3-9E.**
