# PB-R2A — Foundational Audit and Sufficient-Statistic Feasibility

**Status:** `PB_R2A_COMPLETE_VERIFIED` — foundational WEAR extraction/implementation audit; omitted R1E pairwise foreground AUROC diagnostics with shared-index bootstrap; constant-effective-regularization comparison; and exact sufficient-statistic feasibility audit. No new transfer algorithm, no moment substitution on real outcomes, no external acquisition, no target-label fitting/selection, no new datasets or GPU; historical artifacts preserved.

- **Protocol:** `acmmm/paper_b/pbr2a/CMJ_PBR2A_PROTOCOL_FROZEN.json` v6 SHA-256 `3b6677bab798d0196b1aa644abece13f6653f738995695cf77ce3c35e0f7129e`; base HEAD `04bcc040a7253469e3522de4bcd1fba2318c0ab3`; full preserved chain v1–v6 SHA-256 v1 `9d4b91af352cfa52286b3ecead8c2efab5bf1686a38c1ea881cc79a8264508b5`, v2 `a03f5bb5aefcb11f39d6d30d7bb61ecd0adc2030f406fe9157ba089788f01d7c`, v3 `c4c68cb4d8b5a7b0cfe7c31ff456bb0c0ef7f7b984a6e4046433f846e4777eb5`, v4 `0c959c7ff428e0e40f1771d8ea1aa5a74862bbcea47f7bcc264279635e6c3334`, v5 `7b71aa9b2f515119cc51d6b554ac0d7146c9970a6ee2566620128525a0e40441`.
- **Inherited provenance:** PB-R1E/PB-R1D/PB-R1C-R/PB-R1C/PB-R1B-R/PB-R1A deterministic CPU environment, rotations, manifests, maps, teacher targets, metrics, bootstrap and information restrictions; all listed public/private historical files byte-verified unchanged.

## 1. Task 1 — Source and implementation audit

Official WEAR repository pinned at `mariusbock/wear@65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba`; public source/doc files fetched read-only and SHA-verified against PB-N3A provenance (`4_create_features_and_annotations.py`, `data_creation/utils.py`, ActionFormer configs, `wear.py`, `utils/data_utils.py`).

**Verified timing/extraction facts (from code/config, not directory names):**
- Inertial: 50 Hz, 50-sample (1.0 s) window, 50% overlap -> 25-sample (0.5 s) step; official code uses strict `while curr < len(data)-win_len`, 12 axes × 50 samples = 600-d; equal row counts 5,554/7,126 verified for sbj_1/sbj_2.
- Visual: two-stream RGB+flow 2048-d; official config 60 frames / stride 30 at 60 fps -> 1.0 s feature support / 0.5 s grid step; ActionFormer loader `feat_offset = 0.5*num_frames/feat_stride = 1.0`; combined features truncate inertial to I3D row count. Internal I3D receptive field, optical-flow/padding boundary and checkpoint provenance remain **UNVERIFIED** because extraction code/checkpoint are not in pinned repo; PB-N3A provenance cites Kinetics-400 from paper and flags this unknown.
- Label timestamps: official annotations are THUMOS-style JSON segments in seconds/frames derived from 50 Hz raw labels. Source code inspection found two official quirks: terminal segment is not appended after the loop and each transition starts the next interval at `i+1` (one 50 Hz sample transition gap); null segments are skipped. The inherited official annotation JSON is treated as reference; local midpoint half-open labeling at 1 s sampled rows [j,j+1) is unchanged. These are source quirks, not silent redefinitions and not material under the inherited contract.

**Local implementation audit:**
- Temporal coverage: sampled grid comprises `51717` 1 s nonoverlapping rows total from original 0.5 s grid row `2j`, supporting `[j,j+1)`; max trailing gap vs annotated duration `1.0 s`; foreground row fraction range `0.430–0.807`.
- Roles: 17 cyclic rotations partition all 17 participants into 5 IMU-only, 5 video-labeled, 3 paired-anchor, 4 evaluation; each participant appears in 5/5/3/4 rotations respectively; 68 participant-rotation evaluation units; repeated-rotation dependence explicit (same participant features/annotations reused; bootstrap over participant means descriptive).
- PCA/statistics: all standardizers/PCA bases fit only on unpaired modality pools (`imu_only` for inertial, `video_labeled` for visual), disjoint from anchors/eval; population ddof=0 standardization, active-dim covariance, deterministic signs, standardized components; pool sizes 12,164–17,109 rows, active dim 600 inertial/2048 visual, 16 components retained.
- Source class weights: teacher logistic uses `class_weight='balanced'` on video-labeled source labels only, `n_samples/(19*n_class)`; observed min/max balanced weights `0.1093`–`2.3820`. Anchor labels are not used for soft-distillation targets, C/D offsets or F offsets; evaluation labels used only after predictions for metrics/pairwise diagnostics.
- Anchor selection: 85 manifests (17 rotations ×5 seeds) SHA-master verified; nested budgets use 6/20/60 contiguous 10 s blocks per anchor (3m/10m/30m) or all available anchor rows (`all_pair`); selection construction is label-blind/feature-blind (only sampled lengths, roles, seed/rotation RNG).
- Selected duration vs observation span: 3m `180 s` = `2.00%` of mean 3-anchor span / `0.35%` of full 17-participant span; 10m `600 s` = `6.66%`/`1.16%`; 30m `1800 s` = `19.97%`/`3.48%`; all_pair mean `9126.5 s` = 100% of anchor rows / `17.65%` of full 17-participant span.
- Shuffle controls: matched row permutations use RNG key `[2028, seed, rotation]` over seeds `[42,1027,3407,67,666]`; evaluation aggregation computes per-rotation per-participant metrics first, then participant means over 4 eval rotations, then group/paired bootstrap across 17 participants. **No material implementation defect blocking dependent scoring was found**; unresolved visual extraction/receptive-field/normalization assumptions are explicitly flagged. Audit checks 13/13 passed.

## 2. Task 2 — Omitted R1E pairwise AUROC diagnostics

For each rotation/eval participant and each of 153 foreground pairs `a<b`, rows with labels `{a,b}` and both classes present were evaluated with raw `z_a−z_b`, positive class `a`, exact tie-aware Mann-Whitney AUROC (tie credit 0.5); valid pairs averaged within participant/rotation before 17-participant aggregation. All new pairwise/shared-index analyses are exploratory.
- Coverage: 68 participant-rotation units; mean valid pairs `152.00/153` (`99.35%`), range `88.89%–100.00%`; per-pair valid instance count `64–68/68`; coverage is label-only identical across cells/arms.
- Invariance including ties: A/C foreground logits exact (`max diff=0.0`); F adds class-specific constants (`max foreground shift=3.500`), so pairwise raw scores shift by a pair-specific constant; max A/C/F pairwise AUROC difference `0.0` including synthetic tie test (passed); zero tied-score pairs observed in WEAR eval data; A/C/F invariance exact.
- **Shared 10,000-draw participant indices** (base `20261232`): point E−A=(E−F)+(F−A) max error `1.110e-16`; replicate max error `1.110e-16`; E−C identity point `1.110e-16`, replicate `0.000e+00`. 80 new contrasts ×12 metrics computed; 80 historical CI objects copied unchanged from PB-R1D/PB-R1E.

| Primary 10m native/PCA16 | Pairwise AUROC diff | Restricted macro-F1 | 19-class macro-F1 | Background recall | NLL | Brier | FG/BG AUROC | FG/BG AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E−A | +0.0046 [+0.0004, +0.0087] | +0.0108 [+0.0028, +0.0179] | +0.0428 [+0.0306, +0.0556] | -0.4768 [-0.5562, -0.3953] | +0.0825 [-0.0378, +0.2119] | +0.0639 [+0.0257, +0.1053] | -0.0081 [-0.0276, +0.0110] | -0.0164 [-0.0314, -0.0022] |
| E−F | +0.0046 [+0.0004, +0.0087] | -0.0010 [-0.0071, +0.0048] | -0.0013 [-0.0066, +0.0040] | +0.0171 [-0.0210, +0.0511] | -0.0637 [-0.0900, -0.0380] | -0.0142 [-0.0228, -0.0048] | -0.0118 [-0.0299, +0.0066] | -0.0141 [-0.0289, +0.0003] |
| F−A | +0.0000 [+0.0000, +0.0000] | +0.0118 [+0.0071, +0.0167] | +0.0441 [+0.0324, +0.0563] | -0.4939 [-0.5890, -0.3957] | +0.1462 [+0.0352, +0.2658] | +0.0781 [+0.0396, +0.1188] | +0.0037 [+0.0003, +0.0071] | -0.0023 [-0.0045, -0.0001] |

Pairwise AUROC is intercept-shift invariant (F−A = 0 exactly, so E−F=E−A=E−C); the primary E−A/E−F pairwise AUROC gain is `+0.00460` with CI `[+0.00038,+0.00874]`. At all-pair E−A pairwise AUROC is negative for native teacher/native student `-0.00977 [-0.01294,-0.00645]`, near zero for native/PCA16 `-0.00271 [-0.00534,+0.00004]`, and `+0.00146`/`-0.00093` for PCA16 teacher/native/PCA16 students. Restricted and 19-class metrics differ from pairwise AUROC and are reported together in JSON/CSV.

## 3. Task 3 — Regularization confound

Historical objective `0.5||W||² + C∑CE` with `C=1` has effective `λ=1/n` after dividing by `n`: `(1/(2n))||W||² + mean CE`. Constant `λ=1/600` is implemented with `C=600/n`. Algebra verified numerically (`diff<=2.3e-13`), and for 10m uniform `n=600` exactly gives `C=1`; all 136 historical 10m A/E fits were reused after objective/gradient/metric parity (`max objective diff=1.48e-12`, metric diff `0.0`).

- 408 new A/E fits (`3m/30m/all_pair` ×2 teachers ×2 students ×2 variants ×17 rotations) all converged (`max grad_inf=4.329e-09 <=1e-8`); 204 new F offsets +68 reused 10m F offsets all accepted (max residual `8.157e-13`). No hyperparameter search or selection.
- **Primary 10m uniform native/PCA16** is identical across regimes by construction: E−F restricted macro-F1 `-0.0010 [-0.0072,+0.0049]`, 19-class macro-F1 `-0.0013 [-0.0068,+0.0041]`; F−A `+0.0118 [+0.0070,+0.0167]` restricted, `+0.0441 [+0.0327,+0.0561]` 19-class. Regime-change contrasts are exactly zero for 10m.
- **All-pair paired contrasts across both regimes / regime change (constant minus historical):**

| Teacher | Student | E−F rMF1 hist | E−F rMF1 const | ΔrMF1 [CI] | F−A rMF1 hist | F−A rMF1 const | ΔrMF1 [CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| native | native | -0.0166 | -0.0211 | -0.0045 [-0.0072, -0.0021] | +0.0065 | +0.0082 | +0.0017 [-0.0003, +0.0040] |
| native | pca16 | -0.0153 | -0.0129 | +0.0024 [-0.0000, +0.0048] | +0.0143 | +0.0178 | +0.0035 [+0.0001, +0.0073] |
| pca16_standardized | native | +0.0090 | +0.0110 | +0.0020 [-0.0001, +0.0044] | -0.0016 | -0.0028 | -0.0013 [-0.0036, +0.0010] |
| pca16_standardized | pca16 | +0.0091 | +0.0033 | -0.0058 [-0.0099, -0.0018] | -0.0021 | -0.0016 | +0.0005 [-0.0026, +0.0033] |

- **Representation/budget dependence and trade-offs:** regularization regime changes are modest and heterogeneous (all-pair E−F regime change ranges about -0.0045 to +0.0024 restricted macro-F1; F−A changes up to +0.0137 19-class macro-F1 for native/native). Paired budget interaction for native/PCA16 E−F between 3m and 30m is `-0.0052 [-0.0099,-0.0008]` restricted macro-F1; most other budget interactions are small/CI-spanning-zero. New-regime fit objectives/gradients and full metric tables (including NLL/Brier/background/AUROC/AUPRC) are in `CMJ_PBR2A_REGULARIZATION_RESULTS.json`/CSV. F remains an intercept-only post-hoc control, not causal isolation.

## 4. Task 4 — Exact sufficient-statistic feasibility

For fixed X,Q: `mu_x=mean(X)`, `mu_q=mean(Q)`, `S=(Q-mu_q)^T(X-mu_x)/n`, `M=mu_q mu_x^T+S=Q^T X/n`. The normalized objective `λ/2||W||²+mean LSE(XW^T+b)−<W,M>−b^T mu_q` equals ordinary normalized soft distillation. Synthetic audit (`n=73,d=7,K=19,λ=1/600`): M identity error `1.39e-17`, objective diff `4.44e-16`, W/b gradient diffs `4.16e-17/5.55e-17`, fresh ordinary-vs-sufficient Newton objective diff `4.44e-16`, W diff `4.96e-15`, prediction argmax identical. Target-change invariance preserving row sums/nonnegative probabilities/`mu_q`/`X^TΔ` (hence S,M): `mu_q`/`M` diffs `~1e-17`, sufficient objective/gradient equal, fitted W diff `~1e-15`, logits diff `~1e-14`, prediction argmax identical.

Representative existing WEAR cells (4 cells at rotation0 covering 10m/3m/30m/all_pair, both teacher/student reps and original/corrected variants): ordinary-vs-sufficient objective and gradient differences `<=1.78e-15`/`<=4.35e-16`; historical solver-objective parity `0`–`1.82e-12`; historical full gradient `<=4.55e-14`; prediction parity exact; fresh Newton ordinary-vs-sufficient objective diff `<=1.33e-15`, W diff `<=1.35e-14`, argmax predictions identical.

- Teacher-shift quantification (272 rows = 17 rotations ×4 conditions ×2 teachers ×2 student feature reps): `mu_q` total variation max `0.4833`; S relative Frobenius difference mean `0.4446`, max `0.8779`; mean energy effective rank of S original `2.950` vs corrected `2.940`; M identity error max `8.05e-15`. Full singular-value spectra and normalized differences are in JSON/CSV.
- **Independent-pool audit:** `mu_x` can use an independent IMU-only pool only under exchangeability/representativeness; `mu_q` requires teacher probability distribution on the target query rows (or calibrated/domain-exchangeable transfer); `S` is a joint cross-covariance between teacher Q and student X and cannot generally be estimated from separate independent modality pools (independent samples imply zero cross-covariance). `(mu_q,M)` moment combinations need not be realizable by row-valid simplex probabilities; distribution mismatch, limited 3-anchor sampling and repeated rotation reuse are explicit risks. No moment substitution was applied to real outcomes and **E−F cannot be causally isolated by these statistics**.

## 5. Independent verification, failures and resources

- **Receipts:** task1 `32/32`, task2 `33/33`, task3 `32/32`, task4 `34/34` all `VERIFIED` failures0; tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact, offset/F residual `<=1e-10`, solver grad `<=1e-8`.
- **Preserved failures/errata:** protocol v1 audit attempt1 failed two audit-script self-checks (preserved; v2); pairwise attempt1 job array failed before output on over-strict F foreground-logit invariance check (preserved; v3); sufficient rot0 attempt1/attempt2 failed on swapped `(srep,cond)` key (preserved; v4/v5/v6 chain); pre-reg parity local attempt1 had mismatched synthetic row count (preserved); verifier attempts for stale audit protocol/final-receipt and missing `BLOCK_ROWS` preserved privately. No scoring/tolerance/method changes after failures; all v1–v6 protocols preserved and pushed.
- **Resources:** CPU `2.2347` core-hours / 20 cap (Slurm `1.8347` + local conservative `0.40`); GPU `0`; private `58,142,646` B / 3 GiB cap; public additions `7,731,575` B / 12 MB cap; downloads `0`; installations `0`; dataset acquisition `False`. Slurm failed/canceled attempts preserved `9` plus local attempt dirs.
- **Limitations:** development cohort processed WEAR `sbj_1..17` only; no sealed/`sbj_0`; official I3D extraction/receptive-field/normalization provenance unresolved; source annotation conversion quirks inherited; pairwise/historical/reg tests are exploratory; no transfer algorithm/moment substitution on outcomes; no causal isolation claim; no PB-R2B/follow-on authorized.

**STOP after PB-R2A** — no PB-R2/follow-on/new data/redesign/gate changes without explicit authorization.
