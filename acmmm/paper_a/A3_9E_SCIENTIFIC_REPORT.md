# A3-9E Competing Interaction Acquisition — Scientific Report
**Date:** 2026-12-28  
**Starting HEAD:** `1a3b101e2de1129f599183fc428bfcd0f16200a9`  
**Frozen protocol:** `A3_9E_FROZEN_PROTOCOL.json` SHA-256 `547e66dfdbcd5ce05a25d0406c54125d9aaff336570f5fccb436f93b2a2a5694` (committed/pushed `908b3d5...` before training)  
**Status:** training `A3_9E_TRAINING_VERIFIED`; analysis `A3_9E_ANALYSIS_VERIFIED`; independent verification `A3_9E_VERIFY_VERIFIED`

## 1. Scope and frozen design
- Reused exact A3-9D 1,700-block training inventory, q grid `[0,.10,.25,.50,.75,.90,1]`, 35 supports (27,200 rows), 13,600 unique images, shape-equal weights, and A3-8G certified fixed selection/calibration/evaluation roles. Standardization fit once on the 13,600 unique selected training images. Cached CoMM features only; official CoMM pin preserved; no downloads/installs/backbone training/sealed access.
- Trained exact A3-8G ADD2/FUSE2 ArmModel with AdamW lr=.001 wd=1e-4 batch=256, shared initialization/batch order across targets/q, CPU single-thread deterministic workers. Primary fixed epoch20 raw evaluation (no validation-dependent selection); secondary A3-8G selection/calibration max100 epochs kept separate; q0 C/T parity and q1 FUSE2 output-head-swap controls frozen before outcomes.
- Achieved support q documented directly from the 35 frozen A3-9D manifests: max unweighted q gap `0.00e+00` (exact); `25/35` interior supports have explicit weighted-q conflicts under shape-equal weights, max absolute weighted gap `3.16e-05` (A3-9D certificate; not hidden or reweighted).

## 2. Primary FUSE2 distinguishing-accuracy contrasts
- **H1 (M(0.10)-M(0)):** estimate `+0.43305`, 95% CI `[+0.41935, +0.44674]`, t(9)=`+71.525`, raw p `0.00000`, Holm-3 p `0.00000` → **REJECT H0** at .05; exact sign-flip p `0.00098`; LOSO mean range `[+0.4309, +0.4375]`, LOSO Holm p range `[0.0000, 0.0000]`; seed estimates range `[+0.4004, +0.4534]`.
- **H2 (M(0.50)-M(0.10)):** estimate `+0.02502`, 95% CI `[+0.01962, +0.03041]`, t(9)=`+10.493`, raw p `0.00000`, Holm-3 p `0.00000` → **REJECT H0** at .05; exact sign-flip p `0.00098`; LOSO mean range `[+0.0238, +0.0260]`, LOSO Holm p range `[0.0000, 0.0000]`; seed estimates range `[+0.0206, +0.0373]`.
- **H3 (A_color(0.10 pooled)-A_texture(0.10 pooled)):** estimate `+0.04681`, 95% CI `[+0.02126, +0.07236]`, t(9)=`+4.144`, raw p `0.00251`, Holm-3 p `0.00251` → **REJECT H0** at .05; exact sign-flip p `0.00195`; LOSO mean range `[+0.0390, +0.0514]`, LOSO Holm p range `[0.0021, 0.0069]`; seed estimates range `[+0.0323, +0.0553]`.

These are shape-level tests across 10 shapes (df=9, Holm-3), not iid row/block/seed inference. Limited shape population and historical exposure remain; all other analyses are descriptive.

## 3. Q-response, state and control highlights
- Full per-target/seed/q/epoch tables: `A3_9E_Q_RESPONSE_TABLES.md/.csv`; distinguishing accuracy and direction/target tables: `A3_9E_DISTINGUISHING_ACCURACY_TABLES.md` (`A3_9E_DISTINGUISHING_ACCURACY_TABLE.csv`); four-state means/accuracies: `A3_9E_STATE_TABLES.md` (`A3_9E_STATE_TABLE.csv`); controls: `A3_9E_CONTROL_TABLES.md` (`A3_9E_CONTROL_TABLE.csv`); secondary separate: `A3_9E_SECONDARY_TABLES.csv`.
- Controls passed: q0 C/T exact parity (max state diff `0.0`, max eval logit diff `0.0`, max train-loss diff `0.0`); q1 FUSE2 swapped-head complementary logits/predictions (max state diff `0.00e+00`, max logit diff `0.00e+00`, max score sum `0.00e+00`; all pairs pass); ADD2 additive bounds max block violation `0.00e+00`, max aggregate U `-1.39e-05`; identity residuals `{'diff': 2.6645352591003757e-15, 'pass': True, 'tolerance': 1e-08, 'uc': 1.7763568394002505e-15, 'ut': 1.7763568394002505e-15}`; encoder/full init parity `True/True`.

## 4. Discrepancies and limitations
- Alternative U/AUROC/accuracy use the same raw score against the other target label without sign flip; at q=1 the targets are complementary so negative alternative U for well-fit intended models is expected, and the swapped-head control verifies complement symmetry. Primary inference is FUSE2 epoch-20 raw only; all other arms/q-trajectories/secondary selected-calibrated results are descriptive.
- Supports inherit A3-9D shape-equal weights: unweighted q is exact, while 25/35 interior supports have explicit weighted-q conflicts (max gap `3.16e-5`; endpoints exact within float rounding); no reweighting or relabeling was performed.
- Limitations: only 10 shape clusters (df=9) for primary inference; cached CoMM features/blocks are historically exposed (no pristine combination holdout); model scope is single-modality cached 512-D features paired in two slots; no causal mechanism, publication verdict, or external generalization claim is made. Exact sign-flip p-value tie rounding was corrected before final analysis (see `A3_9E_FAILURE_LOG.md`); no training outcome was altered.

## 5. Training and verification provenance
- Training runs: 140 ordinary (ADD2/FUSE2 × C/T × 7 q × 5 seeds) + 10 q=1 FUSE2 swapped-head controls; measured 8203 epochs, training CPU sum `4433.5` s, selected epoch range `[1, 100]`, epochs-run range `[21, 100]`; all run file hashes verified.
- Independent verifier: `16/16` checks true, `872` comparisons, 0 errors; independently reconstructed metrics/inference/controls, verified forward logits/temperatures from saved states, and replayed representative runs (`3`) with max state/logit differences reported in `receipts/A3_9E_VERIFY_RECEIPT.json`.
- Resource accounting: CPU-only (CUDA unavailable, GPU 0), no downloads/installs/backbone extraction/sealed access; private outputs under `private:paper_a-a3_9e/*`; resource receipt `A3_9E_RESOURCE_ACCOUNTING_RECEIPT.json`.
- **STOP after A3-9E.** No literature review, publication verdict, experimental redesign, ICME or Paper B.
