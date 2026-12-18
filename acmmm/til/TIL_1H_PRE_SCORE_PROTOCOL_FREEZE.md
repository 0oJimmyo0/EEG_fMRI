# TIL-1H H2.1 — Prospective HAC Experimental Protocol Freeze

**Date:** 2026-12-18
**Branch / Worktree:** `codex/acmmm-mm11` / `.work/acmmm-mm11`
**Freeze Status:** Frozen **before** any HAC model training or assessment-partition scoring. HAC assessment risks (`source_assess`, `target_assess`) have not been scored for TIL models at freeze time.
**Mathematical Contract:** `acmmm/til/TIL_1R_REVISED_MATHEMATICAL_CONTRACT.md` (`v2`, `D-089`): `U_e=R_e(f_uni)-R_e(f_add)`, `I_e=R_e(f_add)-R_e(f_int)`, `M_e=R_e(f_uni)-R_e(f_int)`, `L_I=I_src-I_tgt`, identity `M_e=U_e+I_e`; primary risk = stable unclipped group-macro NLL.

---

## 1. Dataset, Feature, Manifest, and Revision Freeze

| Artifact | Frozen identity / checksum |
|---|---|
| Dataset | `hdong51/Human-Animal-Cartoon`, revision `799cccce4d335a6ff44654ee7d18220802edefb4` |
| Official reference | `MMDG_Benchmark` `82180e88b18004c8a21de79c02d7044424b0cbb9` (`Action recognition/`) |
| Private partition manifest | `acmmm-data/til1h-hac/derived/partition_manifest_v1.json`, size `3,274,843` B, SHA-256 `4972aa5efce85b19a2798ea59043e62ccaca1a3f4c02fc58b51710811ab35197` |
| Public partition audit | `acmmm-data/til1h-results/hac_partition_audit_v1.json`, SHA-256 `8fdd23c2ad6d6a288f8585dc8d323d7ca0bac5930d5e5808fb41de182b1ddb97` |
| Feature extraction receipt | `acmmm-data/til1h-hac/derived/features_v1/extraction_receipt_v1.json`, SHA-256 `484bdc11a2334ef96533214c30bc15a0deaad3a4bc07c450a8f27b71d2cb3d41` |
| Feature catalog (private) | `acmmm-data/til1h-hac/derived/features_v1/feature_catalog_v1.json`, size `4,377,852` B, SHA-256 `db8f7852550bd65226901196efd2f0c0540376593347597670869893e26505c8` |
| RGB primary features | `features_rgb_slowfast_r101_global_2304_v1.npy`, `[3357,2304]` float32, SHA-256 `61f334ef99e07a21b24c25b2a8ab332b76a38fe3abede9e50290e810df487edf` |
| Audio primary features | `features_audio_avenet_layer3_mean_256_v1.npy`, `[3357,256]` float32, SHA-256 `51c3a4d6b03cf7965cbd875c41bdfbbfb16f89024a77b413fd262e6b685d2d78` |
| Checkpoint digests | SlowFast R101 RGB `0dd540259c38edd49879c2d1995417a708212bd86c460022e836ab01330dda34`; VGGSound `AVENet` `6d89897c2e9be11ff296799137eedc7bbfbedae0cce2d7e70a7aab83f379535f` |
| Approx. primary feature dimensions | `modality_a`/`modality_b` assignment: **A = RGB SlowFast 2304-D**, **B = Audio AVENet 256-D** (fixed across all configs/seeds; no swapping) |

- **Configurations** (exactly three leave-one-domain-out; test domains rotate and this is development qualification, not untouched final confirmatory benchmark):
  - `HAC_LODO_AC_TO_HUMAN`
  - `HAC_LODO_HC_TO_ANIMAL`
  - `HAC_LODO_HA_TO_CARTOON`
- **Role semantics** from frozen manifest: `source_train` fit only; `source_select` comparator/checkpoint/temperature selection only; `source_assess` fixed-source risk assessment; `target_assess` fixed-source target risk only. `target_train` is never loaded/used in any role; no target-based normalization, model selection, calibration, threshold tuning, or architecture selection.
- **Group identities** = frozen manifest source-video/hash-component group IDs (not clip-level); all roles group-disjoint within each config. Documented limitations carried: physical recording independence approximate beyond source-video/exact-video clusters; official 24-fps timing assumption does not match native frame rates for 91.15% clips; group-level inference must report these limitations and no independent recording-level claim beyond documented clusters.
- **Class labels** `0..6` all present in every role; global sample identity unique via `HAC::{domain}::{filename}`; all feature/label/group links verified `0` errors.

---

## 2. Model Families, Training Settings, and Selection Contract

Reuse existing `acmmm/til/baselines/models_v2.py::fit_and_predict_til_v2` and `acmmm/til/protocols/schema_v2.py::TILDatasetBundleV2`. Construct bundle features from frozen RGB/audio arrays with manifest roles/labels/groups/sample IDs; no feature recomputation/normalization outside model code.

- **Approved model families (7):** `unimodal_a`, `unimodal_b`, `add_indep`, `add_joint`, `add_cap`, `int_erm`, `frozen_add_plus_res`.
  - Existing `fit_and_predict_til_v2` also computes legacy `mro_adapted`; it is **not** an approved family and will not be used in any comparator, selection, gate, or reported primary result. (`emap` is a diagnostic, not a family; `emap_int_erm` only for H3.1.)
- **Established training settings preserved:** `hidden_dim=64`, `epochs=80`, `lr=1e-3`, `weight_decay=1e-3`, `capacity_tol=0.05`, full-batch training per existing `_train_model`, early stopping/checkpoint selection on `source_select` unclipped NLL per existing implementation; seeds `0,1,2,3,4`; `add_cap` hidden width matched to `int_erm` within `<=5%` parameter tolerance; `frozen_add_plus_res` freezes `add_cap` and trains rank-16 bilinear residual head.
- **Normalization:** Existing implementation computes feature standardization mean/std from `source_train` only (`std` floored `1e-6`) and applies fixed statistics to all roles; verify no target/source_select statistics enter normalization.
- **Selection pools (source_select only, unclipped group-macro NLL, deterministic tie-break in pool order):**
  - `UNI_POOL = (unimodal_a, unimodal_b)` -> `f_uni_selected` per config/seed.
  - `ADD_POOL = (add_indep, add_joint, add_cap)` -> `f_add_selected` per config/seed.
  - `f_int = int_erm`; `f_res = frozen_add_plus_res` secondary residual comparator.
  - Selected predictors remain fixed for `source_assess` and `target_assess`.
- **Optimizer/architecture changes:** none; no hyperparameter search, no target-informed tuning, no added architectures, no temporal architecture.

---

## 3. Metrics, Calibration, and Diagnostics Frozen

- **Primary metric:** stable unclipped group-macro NLL in float64 (`logsumexp` stable); group-macro = unweighted mean over unique groups of mean per-observation NLL.
- **Secondary metrics:** micro unclipped NLL; class-balanced unclipped NLL; balanced accuracy (`bAcc`); macro-F1; multiclass Brier score `mean_i sum_c (p_ic - 1_{y_i=c})^2` (micro and group-macro); historical clipped NLL with `eps=1e-7` compatibility sensitivity; source-only temperature-scaled NLL (unclipped group-macro); calibration diagnostics including per-config/seed temperature `T` fitted on `source_select` micro unclipped NLL with `log T in [-3,3]`, boundary hits `|logT|>=2.99`, near-flat objective count `<1e-4`, NLL gap `NLL - NLL_temp`, and 15-bin expected calibration error (ECE) on source/target assessment for selected predictors (report descriptively).
- **Source-only temperature scaling:** per config, seed, model fit scalar `T>0` minimizing `source_select` unclipped micro NLL (`log T in [-3,3]` bounded 1-D `scipy.optimize.minimize_scalar` per existing TIL-1R convention); apply fixed `T` to `source_assess` and `target_assess`; never fit on assessment. `I_src_temp = R_src_temp(f_add_selected) - R_src_temp(int_erm)` on source_assess unclipped group-macro.
- **EMAP functional non-additivity diagnostic:** reuse existing `emap_project_model` / `fit_and_predict_til_v2(..., run_emap=True)`. Deterministic group-stratified subsets via existing `select_group_stratified_subset` with per-seed `seed` and cap `<=300`; persist exact source/target subset indices; verify original and projected predictions use identical subsets; group aggregation for NLL uses groups of selected subset; compute `EMAP_gap_source = NLL_unclipped_group_macro(EMAP(f_int_erm)) - NLL_unclipped_group_macro(f_int_erm)` on identical source subset and target analog; report per-seed and mean.
- **Dependence interventions (joint-support diagnostics only, not functional non-additivity proof):** reuse existing class-conditional (`(environment, class)` strata) and group-conditional (`(environment, group, class)` strata) re-pairing implementations (`acmmm/til/diagnostics/interventions.py`). For each config/seed and each role (`source_assess`, `target_assess`) apply deterministic seeds `cc_seed = 3000 + seed`, `gc_seed = 4000 + seed` (matching TIL-1-V convention), persist exact donor index arrays, and verify: donor bijection; stratum invariance; feature marginal/stratum multiset preservation; exact `unimodal_a` logit invariance under modality-B re-pairing; changed-pair fraction; number of effective intervention groups; degenerate/singleton strata. Interventions never used to select models or tune hyperparameters.
- **Risk decomposition:** for each config/seed compute selected fixed-source predictors' risks on `source_assess` and `target_assess`, `U_src/U_tgt`, `I_src/I_tgt`, `M_src/M_tgt`, `L_I=I_src-I_tgt`; verify algebraic identity `M_e=U_e+I_e` to `<=1e-12` and independent replay; report additive-fusion benefit separately from incremental interaction utility, marginal degradation, calibration degradation, class-specific errors, group-level paired differences, seed-level variation separately from independent group-level variation (group-clustered descriptive uncertainty when group identities support it), and limitations.

---

## 4. Prospective HAC Interaction Qualification Gates (H3.3, Frozen)

A configuration is interaction-positive only when all six hold; evaluate and report all three LODO configs, never select favorable domains, never count the 3 domains as 3 independent dataset families:

1. **Technical fidelity/baseline observability:** Gate H0/H1/H2 passed (corrected synthetic/historical replay, encoder fidelity, acquisition/partition/preprocessing fidelity, protocol freeze, baseline observability report).
2. **Mean source incremental interaction utility:** mean over 5 seeds of `I_src = R_source_assess(f_add_selected) - R_source_assess(int_erm)` using stable unclipped group-macro NLL is `>= 0.02`.
3. **Seed consistency:** `I_src > 0` in at least `4/5` seeds.
4. **Group-level consistency:** seed-averaged `I_src` positive in at least `60%` of independent source assessment groups, computed using frozen source-video/hash-component group IDs (never clip-level substitution). **Unresolved-independence policy:** because physical recording independence cannot be fully established beyond documented groups (H1.2), the independence limitation must be explicitly reported; do not claim independent-recording qualification beyond documented clusters. The group-level computation is reported with exact group identity counts, and if physical independence is deemed unresolved for the configuration, report this gate as unresolved/limited rather than silently passing.
5. **Functional non-additivity diagnostic:** mean source EMAP gap `NLL(EMAP(f_int_erm)) - NLL(f_int_erm) >= 0.02` on identical assessment subsets.
6. **Temperature-scaled robustness:** mean source interaction utility remains positive (`> 0.0`) after source-select-only temperature scaling (`I_src_temp > 0`).

These thresholds are prospective screening criteria, not formal statistical significance claims. Report seed-level variation separately from group-level variation; include group-clustered descriptive uncertainty when supported.

## 5. H4 Transport Assessment Rules (Frozen)

Apply identical fixed source-selected predictors to `target_assess`, no target refit/recalibration. Report `U_src/U_tgt`, `I_src/I_tgt`, `M_src/M_tgt`, `L_I`, marginal unimodal degradation, calibration degradation, class-specific errors, group-level paired differences, EMAP diagnostics, dependence-intervention sensitivity. Material interaction transport loss `L_I >= 0.02`; stable interaction control `I_src >= 0.02` and `I_tgt >= 0.02`; interpret `L_I` as loss of previously useful interaction only if source incremental interaction utility (`I_src >= 0.02`) was first established. Do not infer causal interaction-mechanism change from predictive risk differences. Report HAC limitations explicitly (development qualification/rotating test splits, approximate recording groups, official 24fps timing mismatch).

## 6. Resource Ceilings and Stop Conditions

- Cumulative TIL-1H used at H1 close: `~0.1403` aggregate A6000 GPUh of `4` GPUh cap (`~3.86` GPUh remaining), `~1.1` CPU-core-hours of `8` CPU-coreh cap (`~6.9` remaining), HAC payload `10,778,069,648` B exact (+ `1,884,829` B required metadata Range inventory), packages `+19,925,524` B of `500 MB`, persistent storage `~15.7 GiB` of `30 GiB` additional cap (`~14.3 GiB` remaining).
- No additional datasets/checkpoints authorized beyond existing; no TIL-2.
- Official HAC RGB+Audio ERM positive control is a **separate protocol** from frozen-feature TIL; H2.2 inspects/verifies official recipe and measures throughput/estimates full runtime **before** any launch. If faithful execution exceeds remaining GPU/CPU/storage budget, stop and report exact recipe, measured throughput, estimated GPU-hours, remaining budget, and a clearly labeled bounded proposal; never silently replace with a weaker baseline.
- H3/H4 training runs bounded; estimate/check remaining budget before launch; stop if cap reached or gate fails. Any verification failure triggers systematic debugging and report.
