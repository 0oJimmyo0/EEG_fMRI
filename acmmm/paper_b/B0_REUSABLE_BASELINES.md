# B0 Reusable Baselines Inventory: HAC and HUST

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Verified Base Commit:** `bcc0ae0ac1db98952f973b640fbc15230576ea3e`
**Status:** Inventory of **existing** reusable pipelines, official scripts, model states, predictions, manifests, and verification infrastructure. Private artifacts are read-only research caches and are **not** committed or modified by B0. No downloads, training, rescoring, or sealed-partition access occurred.

---

## 1. Repository Code Modules (Public-Safe Reusable Code at Base Commit)

All paths below are relative to the worktree root. Hashes are SHA-256 of the working-tree files verified at the base commit; no implementation file was changed in B0.

### 1.1 Adapters / Data Interfaces

| Path | SHA-256 | Purpose / reuse notes |
|---|---|---|
| `acmmm/til/adapters/hust_adapter.py` | `768ca94e5e1c5d77b7f2320fb6838714c8c445fa94ffdb938715a55727e2c1de` | HUST LODO adapter: official `HUST_preprocess.py` parsing/fusion and official `data_loader_1d.py::process_signal` spectral features; defines `HEALTH_STATES`, `WORKING_CONDITIONS`, chronological `DEFAULT_BLOCKS`, bundle roles/groups. Reuse requires reading only the approved private raw root or an audited copy. |
| `acmmm/til/adapters/hac_adapter.py` | `8e0824460989416f341b151105c3ee5dbdf4c1980468f143c1d07cd75d6f9f5b` | HAC official eval transform pipeline adapter, audio spectrogram call, strict SlowFast/AVENet checkpoint loaders and `PreloadedVideoFrameDecode`; importable for controlled re-extraction if authorized. |
| `acmmm/til/adapters/hac_timing_adapter.py` | `87df33531ebc48a1b56556b76fd8c385310bb1049b751f93f1a127033186e41b` | TIL-1P corrected physical PTS/audio metadata timing and native temporal pooling interface (R01/R10/R11 support). |
| `acmmm/til/adapters/hac_official_erm_compat.py` | `898f0b31cedef0cb8e7ec3f5d30e06154b7ba2cc64c8b40d4b6b4c7cbd8a6818` | Runtime compatibility shim for pinned official HAC `train_ERM.py` (no recipe rewrite; preserves official CSV target test+train semantics). |
| `acmmm/til/adapters/mmsa_adapter.py` | not part of HAC/HUST B0 evidence | Historical MMSA adapter; B0 excluded MMSA from quantitative evidence because feature provenance is unresolved (preserved untouched). |
| `acmmm/til/protocols/schema.py`, `schema_v2.py` | tracked base files | Bundle schema/validation for roles, identities, modalities, groups. |
| `acmmm/til/protocols/TIL_0C_MATHEMATICAL_AND_EVALUATION_CONTRACT.md`, `TIL_1A_PROTOCOL_AMENDMENT.md` | tracked base docs | Historical mathematical/evaluation contract references. |

### 1.2 Baselines / Metrics / Runners

| Path | SHA-256 | Purpose / reuse notes |
|---|---|---|
| `acmmm/til/baselines/models.py` | `00cb74021c9d02844553f35ad201204d174c4fd1741a5113d14a7fe810a78494` | Original `UnimodalMLP`, `JointAdditiveFusion`, `InteractionMLP`, `MROAdaptedClassifier`, `_train_model`, `emap_project_model`, capacity matcher. Historical semantics preserved; do not treat MRO as approved. |
| `acmmm/til/baselines/models_v2.py` | `976d1f852ac203dff5f59b8ec5be129709e97695adb04782f3c4f2452f52a346` | Historical `fit_and_predict_arrays_v2` and `fit_and_predict_til_v2` (TIL-1D/TIL-1H/TIL-1V). `frozen_add_plus_res` there always freezes `add_cap`; historical defect documented. |
| `acmmm/til/baselines/models_v3p.py` | `54a01e47f2f184785db0fc80ebe557f2f5238ceb9d395100dac7e5e34e0df1aa` | Approved-only TIL-1P versioned fitter: unclipped checkpoint selection, source-train-only standardization, source-select comparator selection, selected-additive frozen residual with state-invariance assertions, low-rank bilinear capacity match, histories/states/normalization persistence; no MRO. |
| `acmmm/til/verification/metrics.py` | `4f4237f5507377357428c338e8b32dfda1c29cbd4e7d90fef702dcaeaa0f2aa5` | Historical clipped `per_observation_nll` (`EPS=1e-7`) and interaction/transport helpers. Use `til1v_runner`/`metrics_v2` conventions for unclipped primary reporting. |
| `acmmm/til/verification/metrics_v2.py` | `00ed6137976140af6472d3c50dbae93c34e458db9c04374f86a6577ad766b812` | Historical group-macro NLL/bAcc/macro-F1 evaluation; inherits clipped NLL default unless replaced; TIL-1V adds its own `_eval_full` for unclipped/Brier. |
| `acmmm/til/diagnostics/til1d_runner.py` | `5afa7ed10b17c668c9efcfe15a6a022128d513944af2403487aa8361a0cc1841` | TIL-1D 5-seed HUST/MMSA runner; private output paths hard-coded under `.../acmmm-data/til1-results`. |
| `acmmm/til/diagnostics/til1v_runner.py` | `d65106474890727c3b0bd2c2d652cbf580987de2cfb6b6df58e80597a41ca554` | TIL-1V exact seeded refit, unclipped/clipped metrics, Brier, source-select temperatures, HUST time-matched target block `[111,135)` and interventions; saves `til1v_private.npz` logits/receipts. |
| `acmmm/til/diagnostics/til1h_hac_runner.py` | `c46e7742e7951b39714fde2ce479761ddea464d0efa515c07764c5aa629bd5a3` | TIL-1H H3/H4 runner, pre-score verification, source-only temperature/ECE, EMAP deterministic subsets, CC/GC interventions, group-paired summaries, persistence of 15 fold states/results/predictions. |
| `acmmm/til/diagnostics/til1p_hac_assessment.py` | `047d37ff21e737a1a6b0213eccc345df83cb02dfef05246e6cc46ba019751362` | TIL-1P P3 factorial assessment runner across R00/R10/R01/R11; post `sd`-aggregation fix; saves 60 fold states, predictions, metrics, decompositions, contrasts, decision. |
| `acmmm/til/diagnostics/til1p_p0_audit.py` | tracked base file | Read-only diagnosis of historical residual-MRO issues; outputs public-safe aggregate `p0_historical_diagnosis_v1.json` privately. |
| `acmmm/til/diagnostics/til1p_hac_representation_extract.py` | tracked base file | TIL-1P P2 representation extraction interface (R00/R10/R01/R11); needs isolated `hac-mmdg-py310` environment for re-extraction only if authorized. |
| `acmmm/til/diagnostics/til1h_hac_smoke.py`, `til1h_hac_extract.py`, `til1r_hac_encoder_smoke.py` | tracked base files | HAC preprocessing/encoder smoke and extraction scripts; do not execute on unauthorized data. |
| `acmmm/til/diagnostics/til1c_gate_c.py` | `a37a15ffba386e2a974e7f7d2481e105b170547647a5cc8ffee2079320b5893b` | Historical Gate C HUST official-CNN project-loop control (`til1c_gate_c.json`); not full official HUST recipe. |
| `acmmm/til/diagnostics/til1r_synthetic_qual.py`, `til1h_synthetic_qual.py`, `til1p_synthetic_qual.py` | tracked base files | Synthetic contract/oracle qualification generators (no real-data signal access needed for rerun under future approval). |
| `acmmm/til/diagnostics/interventions.py` | tracked base file | CC/GC donor-permutation re-pairing wrappers preserving RNG and exact marginal multiset; used by HAC/HUST diagnostics. |
| `acmmm/til/diagnostics/til1h_hac_erm_preflight.py`, `til1h_hac_erm_completion.py`, `til1h_hac_erm_eval.py`, `til1h_hac_erm_throughput.py` | tracked base files | Official HAC ERM preflight/throughput/execution/eval verification scripts; public-safe code, private paths/outputs. |

### 1.3 Protocol / Report / Test Documentation

- Mathematical and evaluation contract: `acmmm/til/TIL_1R_REVISED_MATHEMATICAL_CONTRACT.md`, `TIL_1H_PRE_SCORE_PROTOCOL_FREEZE.md`, `TIL_1P_PRE_SCORE_PROTOCOL_FREEZE.md`, `TIL_1P_IMPLEMENTATION_AUDIT.md`.
- Results/verification reports: `TIL_1_FINAL_REPORT.md`, `TIL_1V_EXECUTION_REPORT.md`, `TIL_1V_A_IMPLEMENTATION_FIDELITY_AUDIT.md`, `TIL_1H_FINAL_REPORT.md`, `TIL_1H_INTERACTION_RESULTS.md`, `TIL_1H_BASELINE_QUALIFICATION_REPORT.md`, `TIL_1H_INDEPENDENT_VERIFICATION_REPORT.md`, `TIL_1P_FINAL_REPORT.md`, `TIL_1P_INTERACTION_RESULTS.md`, `TIL_1P_FEATURE_FIDELITY_REPORT.md`, `TIL_1P_INDEPENDENT_VERIFICATION_REPORT.md`.
- Public test modules: `acmmm/til/tests/test_til0.py`, `test_til1a.py`, `test_til1bc.py`, `test_til1h_hac_replay.py`, `test_til1h_synthetic.py`, `test_til1p_baselines.py`, `test_til1p_hac_replay.py`, `test_til1p_synthetic_replay.py`, `test_til1v.py`; plus `acmmm/tests/` (164 tests). Last verified complete suites at base: `acmmm/til/tests` 99/99 in 246.007 s; `acmmm/tests` 164/164 in 17.502 s (documented `venv-nifti` environment).

**Reuse hazard:** several runners hard-code `WORKTREE = Path(".../.work/acmmm-mm11")` in `sys.path` (e.g., `til1h_hac_runner.py`, `til1p_hac_assessment.py`) and private absolute data roots under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/...` (which resolves to the same filesystem as `/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/...`). Running from a future branch should use `PYTHONPATH`/explicit audited path updates, never mutate historical worktrees.

---

## 2. HAC Reusable Private Artifacts (Read-Only Inventory)

Private root on host: `/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/` (same resolved path as `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/`). Never commit raw data, private manifests, sample-level catalogs, predictions, or checkpoints.

### 2.1 Data / Acquisition / Manifests

| Artifact | Path | Size / identity | Reuse status |
|---|---|---|---|
| HAC dataset revision | `hdong51/Human-Animal-Cartoon` @ `799cccce4d335a6ff44654ee7d18220802edefb4` | 9 authorized objects, `10,778,069,648` B payload verified (`9/9` checksums) | Read-only existing data; no new transfer/no sealed access |
| Zips + extracted official layout | `acmmm-data/til1h-hac/{human,animal,cartoon}.zip`, `acmmm-data/til1h-hac/HAC_Splits/{human,animal,cartoon}/{videos,audio}`, `HAC_Splits/HAC_*.csv` | `7,796` non-flow files `6,010,044,053` B extracted (flow never extracted); 3,357 official CSV clips plus 541 archive extras documented | Read-only; source for future authorized HAC work; never commit |
| Acquisition/extraction receipts | `acmmm-data/til1h-hac/acquisition/{download_receipt_v1.json,extraction_receipt_v1.json,inventory_summary.json,pre_transfer_receipt.json}` | Checksums/object sizes/LFS/git-blob validation; extraction CRC/size checks | Read-only provenance |
| Frozen partition manifest (private) | `acmmm-data/til1h-hac/derived/partition_manifest_v1.json` | `3,274,843` B; SHA-256 `4972aa5efce85b19a2798ea59043e62ccaca1a3f4c02fc58b51710811ab35197` | Read-only freeze; must not be regenerated silently; public audit is `hac_partition_audit_v1.json` |
| Public partition audit | `acmmm-data/til1h-results/hac_partition_audit_v1.json` | `10,283` B; SHA-256 `8fdd23c2ad6d6a288f8585dc8d323d7ca0bac5930d5e5808fb41de182b1ddb97` | Public-safe aggregate; can be cited; not committed in B0 |
| Frozen role/feature link verification | `acmmm-data/til1h-hac/derived/feature_link_verification_v1.json`; `acmmm-data/til1h-results/hac_feature_link_summary_v1.json` | `0` link errors; all manifest rows checked | Read-only provenance |

HAC role counts (from frozen manifest/public audit): `AC_TO_HUMAN` `1103/474/394/276` samples and `1075/462/376/276` groups (`train/select/source_assess/target_assess`); `HC_TO_ANIMAL` `1368/587/494/176` and `1368/587/494/158`; `HA_TO_CARTOON` `1255/539/452/218` and `1227/527/434/218`; excluded source-train overlap rows `23/26/47`; `target_train_used=false`. HAC limitations preserved: rotating LODO development targets, approximate physical group independence/duplicate clusters, mixed-label animal groups, 24-fps timing mismatch, no cross-modal native-bin correspondence.

### 2.2 HAC Feature Arrays / Representations

| Artifact | Path | Shape / size / SHA-256 | Status |
|---|---|---|---|
| TIL-1H RGB global | `acmmm-data/til1h-hac/derived/features_v1/features_rgb_slowfast_r101_global_2304_v1.npy` | `[3357,2304]` float32; `30,938,240` B; `61f334ef99e07a21b24c25b2a8ab332b76a38fe3abede9e50290e810df487edf` | Frozen R00 RGB; verified finite/no-zero rows |
| TIL-1H audio global | `.../features_audio_avenet_layer3_mean_256_v1.npy` | `[3357,256]` float32; `3,437,696` B; `51c3a4d6b03cf7965cbd875c41bdfbbfb16f89024a77b413fd262e6b685d2d78` | Frozen R00 audio (AVENet layer3 mean; excludes partially initialized AudioAttGenModule 512-D) |
| TIL-1H feature catalog (private/public) | `.../feature_catalog_v1.json` (`4,377,852` B, SHA `db8f7852...`); `.../feature_catalog_public_v1.json` (`1,687,263` B) | 3,357 rows, identity/label/group-hash/status | Private catalog has sample identities; do not commit |
| TIL-1P interface manifest | `acmmm-data/til1p-results/features_v1/interface_manifest_v1.json` | `7,533` B; SHA `2bdb201090e6fb83a3658b878714d26de2da312e6acd6e3333857102342c9e79` | Maps R00/R10/R01/R11 to six feature files/hashes/dims/timing semantics |
| TIL-1P feature catalog & timing | `.../feature_catalog_v1.json` (`10,654,546` B, SHA `12e15286...`), `.../timing_metadata_v1.json` (`14,235,425` B, SHA `c0536e00047ec3dac0b3e2ce08780892dcebabd7f3af36fdcf71f1c07bec3da5`) | Row hashes, decoded/selected timestamps, official/corrected endpoints, audio metadata | Private; read-only; contains per-clip timing |
| TIL-1P feature arrays | `acmmm-data/til1p-results/features_v1/features_*.npy` | Six arrays: RGB global `[3357,2304]`, RGB temporal `[3357,24576]`, audio global `[3357,256]` (official + corrected), audio temporal `[3357,16128]` (official + corrected); hashes in `TIL_1P_FEATURE_FIDELITY_REPORT.md`: RGB temporal `fcc98573...`, audio temporal official `5ada0f80...`, audio global corrected `f319068b...`, audio temporal corrected `337d4554...` | Frozen P2 interfaces; R00 global parity exact `0.0` vs TIL-1H; read-only |

### 2.3 HAC Model States, Predictions, Results, Official ERM Workdir

| Artifact | Path | Size / count / hash | Reuse status |
|---|---|---|---|
| TIL-1H private results JSON | `acmmm-data/til1h-hac/results/h3h4_results_private_v1.json` | `4,814,361` B; SHA `0345c8a95a5910d995aca7f4eb63b7e92c3c00256473d049e40b7de17a2c3661` | Contains per-seed metrics/temps/ECE/per-class/EMAP/interventions/group paired arrays; private |
| TIL-1H predictions NPZ | `acmmm-data/til1h-hac/results/h3h4_predictions_private_v1.npz` | `8,800,690` B; SHA `e6d0d8d27e0e25d23690552dedc5abfa50fa6d37f4a5739a07791b99a6cc02f6` | All role/intervention/EMAP logits; private; replay-verified |
| TIL-1H model-state files | `acmmm-data/til1h-hac/results/model_states_v1/` | **15 files** (`3 configs × 5 seeds`), directory total ~`54.5 MB` | Per-fold final-epoch states/normalization; forward provenance independently replayed |
| TIL-1H public aggregates | `acmmm-data/til1h-results/hac_interaction_results_v1.json` (`71,650` B, SHA `033d951e...`); `hac_partition_audit_v1.json`; `hac_feature_extraction_summary_v1.json`; `hac_feature_link_summary_v1.json`; `hac_encoder_smoke_v1.json`; `hac_h3_pre_score_verification_v1.json` | Public-safe aggregate metadata; no sample identities | Can be cited; still not auto-committed in B0 |
| TIL-1P private assessment JSON | `acmmm-data/til1p-results/assessment_v1/til1p_hac_assessment_private_v1.json` | `15,122,402` B; SHA `38707de260eecf609aa6e347aece9f9230acc6bad69a45e363a43f58d98a969a` | Full per-fold metrics/temps/selection/histories/contrasts/screening + predictions manifest; private |
| TIL-1P public assessment JSON | `.../til1p_hac_assessment_public_v1.json` | `3,734,270` B; SHA `2b93c827c5e244f178bacb5d96b13c70dc8c4a3bf266bb141540412284359e7b` | Aggregate metrics/decomposition/contrasts/screening; private root but public-safe content |
| TIL-1P predictions NPZ | `.../til1p_hac_predictions_private_v1.npz` | `28,629,770` B; SHA `0949142959e3702e7080a704f2cb596f184f1c6e1d2a916eecaa17e5dbb24fd6` | Per-fold logits, donor arrays, histories, EMAP subsets; manifest SHA `89f9663a...`; private |
| TIL-1P frozen model states | `.../model_states_v1/{config}/{interface}/seed{0..4}.pt` | **60 files**, `2,450,208,749` B total (`2.345 GiB` apparent) | Per-fold eight model states + normalization + state hashes; 12 seed-0 folds (480 forward arrays) provenance replayed; private |
| TIL-1P preserved pre-fix JSONs | `.../pre_sd_fix/` | `18,856,672` B | Preserved pre-`sd`-fix JSONs; do not delete/replace |
| TIL-1P feature extraction receipts | `acmmm-data/til1p-results/features_v1/{extraction_receipt_v1.json,smoke_receipt_v1.json,feature_summary_public_v1.json,smoke_summary_public_v1.json}` | Hash-bound receipts; failed/smoke logs under `acmmm-data/til1p-results/slurm_logs/` | Read-only provenance; failure history preserved |
| HAC official ERM working code | `acmmm-data/til1h-hac/official_erm/code/` | 394 files, `2,143,367,317` B (unmodified pinned `Action recognition` working copy + `outputs/` snapshots) | Read-only historical official baseline; do not run unguarded; contains checkpoints/logs under private root |
| HAC official ERM checkpoints/logs/results | `.../official_erm/code/outputs/models/HAC/...` (3 files, `1,752,469,701` B), `.../outputs/logs/HAC/...` (3 files, `16,214` B), `acmmm-data/til1h-results/hac_official_erm_{baseline_audit,preflight,baseline_completion}_v1.json`, `acmmm-data/til1h-hac/results/official_erm/*_eval_v1.json` | Completion receipt `c674f669...` (`gate_h2_passed=true`); checkpoints/logs private | Read-only reference/evidence; not TIL model states; never commit |
| HAC failed/cancelled logs | `acmmm-data/til1h-results/slurm_logs/`, `acmmm-data/til1p-results/slurm_logs/`, `acmmm-data/til1p-results/synthetic_v1_failed_run1/` | Preserved failure history including P1 oracle bug, P2 batch-1 debug/header mismatch/summary key failures | Preserve; useful for systematic-debugging provenance |

---

## 3. HUST Reusable Private Artifacts (Read-Only Inventory)

Private root: `/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/`.

| Artifact | Path | Size / identity | Reuse notes |
|---|---|---|---|
| HUST raw TXT files | `acmmm-data/til1-hust/raw/{H,BF,BOW,BROKEN,MISAL,UNBAL}_{5,10,20,30}HZ.txt` | 24 files, `234,422,288` B total | Official raw recordings; read-only; no feature cache persisted |
| HUST receipt | `acmmm-data/til1-hust/hust_receipt_private.json` | `4,634` B; SHA `144a2a5613947498a066afa5cf0bcb979cff948d257f28a9c258328e1ca51ef5` | Acquisition/preprocessing provenance |
| HUST role/protocol contract | `acmmm/til/adapters/hust_adapter.py::DEFAULT_BLOCKS`, `HEALTH_STATES`, `WORKING_CONDITIONS`; `til1d_runner.py::_build_hust_lodo_from_cache` | Chronological blocks `source_train [0,88)`, `source_select [89,110)`, `source_assess [111,135)`, historical target `[136,160)`; margins at 88,110,135 | `1,584` train / `378` select / `432` source_assess / `144` target samples per fold (`2,538` total), 6 classes; `group_id = rec_id__role`; source roles reuse same 18 physical recordings; target = 6 recordings/groups |
| HUST TIL-1D results JSON | `acmmm-data/til1-results/til1d_results.json` | `663,399` B; SHA `10abf713aff93615724f0c3898b6fe7b4c48136d5e8e75326b7acb882283927c` | 5-seed metrics/gains/receipts for 5 configs including all 4 HUST folds; historical clipped NLL default; no model states |
| HUST TIL-1D predictions NPZ | `acmmm-data/til1-results/til1d_preds_private.npz` | `7,085,873` B; SHA `e577233d5cd2527a0c99602d056c6e88bc049973f156fd8d8e1e77dea860ffde` | Logits, labels, group IDs, EMAP subsets/projections, intervention logits; private |
| HUST/MMSA Gate C control JSON | `acmmm-data/til1-results/til1c_gate_c.json` | `7,800` B; SHA `4e9cc8a553031ce5a9d55377f849da7bed1678a3e4d3681c8b961e4e9fdbd549` | `HUST_LODO_30HZ` official-CNN project control + MMSA; no model state/checkpoint archived |
| HUST TIL-1V results JSON | `acmmm-data/til1v-results/til1v_results.json` | `1,206,509` B; SHA `22a8a385223a5883d03c7d388802480301156d51501495e049cd33ecde73852f` | Exact seeded refit (`max_refit_parity_diff=0.0` all HUST folds), unclipped/clipped/Brier/bAcc/temp metrics, source_select logits metadata, time-matched target `[111,135)` sensitivity, selected comparators; primary HUST evidence for B0 |
| HUST TIL-1V private NPZ | `acmmm-data/til1v-results/til1v_private.npz` | `2,999,486` B; SHA `5d9e33efc00d9eda5bd21278d65ce01ba2c1f84d0c98b3228ae3b91f58f83db2` | Source_select logits, time-matched/CC/GC predictions, donor indices, labels/groups; private |
| TIL-1V audit/replay artifacts | `acmmm-data/til1v-results/{til1v_replay_receipt.json,til1r_group_paired_diffs.json,til1r_synthetic_qual.json,til1v_mmsa_audit.json}` | `1,064` B / `36,226` B / `4,913` B / `3,665` B | Replay receipt verified; group-paired stats; MMSA audit excluded from B0 quantitative claims |
| HUST model states/checkpoints | **None persisted** in these archived TIL-1/HUST roots | No per-fold HUST model-state files or checkpoints found; only final logits/predictions/results and deterministic refit parity `0.0` | Future work needing forward-state provenance must either refit under an approved protocol and persist states or treat HUST evidence as prediction/logit-level only; do not claim saved-state forward verification for HUST |

**Official HUST reference files** live read-only under `/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/MMDG_Benchmark/HUSTmotor/` with pinned parent commit `82180e88b18004c8a21de79c02d7044424b0cbb9`; script hashes are in `B0_IMPLEMENTATION_AUDIT.md` §5. The official `.mat` `Motor_Vib.mat`/`Motor_Aud.mat` do not exist; TIL computed features in memory from raw TXT via official preprocessing functions. Full official `train_HUST_EMR.py` was not executed; its exact recipe requires future authorization/audit if needed.

---

## 4. Other Reusable / Reference Artifact Paths

- Official reference checkouts (read-only, no network actions in B0): `acmmm-data/til-refs/MMDG_Benchmark` (`82180e88...`), `EMAP_EMNLP2020` (`b14bed3dbb4b2bba417fa4974f113506e596483c`), `MultimodalResidualOptimization` (`937c9ca6cf20c2ae125b7402c47ab68d79982656`), `LSMI_Estimator` (`13e4db2e033a3721d5ea7c0e31c540b3445a5532`), plus other reference directories not needed for HAC/HUST B0.
- Isolated environments: `acmmm-data/envs/hac-mmdg-py310` (Python 3.10.13, `torch 2.0.1+cu118`, `mmaction 0.13.0`, `mmcv 1.2.7`, `soundfile`, `imageio`, `av`, `numpy 1.24.4`) for HAC official preprocessing/encoder/official ERM compatibility; documented NIfTI test env `acmmm-data/natview-mm2a2/mm2f-work/venv-nifti/bin/python` for full `acmmm/tests`. No environment was modified or installed in B0.
- HAC official checkpoints (existing, verified, private): `acmmm-data/til1r-hac-preflight/checkpoints/slowfast_r101_8x8x1_256e_kinetics400_rgb_20210218-0dd54025.pth` (SHA-256 `0dd54025...`) and `vggsound_avgpool.pth.tar` (SHA-256 `6d89897c...`); also copied/used in official ERM workdir under private root. No new checkpoints downloaded.
- Historical HAC/TIL reports/decisions under tracked `acmmm/til` and `acmmm/planning` remain at base; B0 created branch-specific docs only under `acmmm/paper_b/` and updated root `MEMORY.md`.

---

## 5. Independent Verification Infrastructure Inventory

| Path | Role | Verified evidence at base (historical receipts) |
|---|---|---|
| `acmmm/til/verification/metrics.py`, `metrics_v2.py` | Production metric definitions | Historical clipped/unclipped distinction documented; TIL-1V adds explicit unclipped/Brier evaluator in `til1v_runner.py` |
| `acmmm/til/verification/til1_replay.py` | TIL-1 independent replay (zero production model/metric imports) | `til1_replay_receipt.json` in `til1-results/`: `VERIFIED`, `6,500` checks, `max_abs_diff=2.66e-15`, `max_unimodal_a_repairing_shift=0.0` |
| `acmmm/til/verification/til1v_replay.py` | TIL-1V independent replay incl temperature bounds, comparator selection, unique-family gates | `til1v_replay_receipt.json`: `VERIFIED`, `19,480` checks, `max_abs_diff=1.42e-14`, `max_unimodal_a_shift=0.0`; tested in `test_til1v.py` (14/14 at H0 snapshot) |
| `acmmm/til/verification/til1h_synthetic_replay.py`, `til1p_synthetic_replay.py` | Synthetic oracle/calibration/interaction replay | H0 synthetic `15,342` value checks / `251` gate checks, `max_abs_diff=1.04e-08`; TIL-1P P1 `16,020` checks `max_abs_diff=2.43e-11`; failed P1 artifacts preserved separately |
| `acmmm/til/verification/til1h_hac_replay.py` | TIL-1H metric/gate + forward provenance replay (AST-enforced no production imports; float64; non-finite before tolerance) | `hac_h5_replay_receipt_metric_gate_v1.json`: `VERIFIED`, `31,563` checks, `max_abs_diff=6.99e-07`; provenance receipt `32,307` checks, `max_abs_diff=3.82e-06`, all 15 model states forward-replayed + bounded seed-0 EMAP; 21/21 H5 tests |
| `acmmm/til/verification/til1p_hac_replay.py` | TIL-1P factorial replay + representative provenance (12 seed-0 folds / 480 predictions) | `til1p_hac_replay_receipt_v1.json`: `VERIFIED`, `96,767` value checks (`96,239` core `0.0`, `528` provenance `7.63e-06`), `61` gate checks, decision `MIXED OR INCONCLUSIVE EVIDENCE`, screens false; 23/23 P4 tests |
| `acmmm/til/tests/` | TIL unit/regression/fail-closed negative suites | At base: 99/99 passed (`246.007s`) including 23 P4, 21 H5, fail-closed negative tests for corrupted artifacts/identity/non-finite/temperature/EMAP/donor/gates/imports |
| `acmmm/tests/` | Broader ACM MM repository tests | At base: 164/164 passed (`17.502s`) in documented `venv-nifti` environment |
| Public-safe replay/audit metadata in `acmmm-data/til1h-results/`, `acmmm-data/til1p-results/assessment_v1/`, `acmmm-data/til1v-results/`, `acmmm-data/til1-results/` | Receipts with input hashes/check counts/bound artifacts | Read-only; paths/hashes recorded in `B0_FAILURE_MODE_EVIDENCE.md` §1; do not overwrite |

Replay scripts are designed to load private artifacts read-only and verify hashes, identities, predictions, metrics, gates, temperatures, EMAP subsets, and donor receipts. They are the preferred verification layer for future approved reuse because they are zero-production-import, float64, fail-closed, and bind artifact hashes. Any future rerun must first adapt hard-coded `.work/acmmm-mm11`/private paths in a fresh audited worktree and must not overwrite historical receipts.

---

## 6. Reuse Boundaries and Quick Checklist

1. **Read-only caches:** all files under `acmmm-data/` are existing private research artifacts; B0 read only what was needed for consolidation. No raw recordings, private manifests, predictions, checkpoints, or credentials were copied into Git or the worktree.
2. **No execution in B0:** no training, assessment rescoring, downloads, checkpoint transfer, or sealed-partition access. Future reuse of HAC/HUST pipelines requires explicit researcher approval and a fresh scoped audit/execution contract; reuse of existing results for documentation/analysis remains read-only.
3. **Identity checks before reuse:** verify artifact SHA-256 against receipts (`partition_manifest_v1.json`, `interface_manifest_v1.json`, feature arrays, prediction NPZs, model states, completion/replay receipts) and preserve source-only role semantics. Do not use target labels for normalization, model/comparator selection, calibration, or thresholding.
4. **Scope separation:** HAC frozen-feature TIL, HAC official MMDG ERM, HUST chronological TIL, HUST official `train_HUST_EMR.py`, and MMSA (feature-provenance unresolved) are distinct protocols. Never label one as another or mix their metrics as a single baseline.
5. **Historical preservation:** keep old failures/logs/pre-fix artifacts and all 15 HAC TIL-1H + 60 TIL-1P model states untouched; use new versioned namespaces for any future authorized work.
6. **Known gaps:** HUST lacks persisted per-fold model states/checkpoints and lacks an executed exact official baseline; HAC physical group independence and 24-fps timing remain unresolved; ECE is only persisted for HAC TIL-1H selected predictors; HUST source-select temperatures hit bounds. These gaps must be addressed explicitly in any future qualification protocol rather than papered over.
7. **Storage/compute for B0:** B0 itself added only documentation and memory/planning updates (well under 100 MB; 0 GPU; read-only parsing/CPU work well under 2 CPU-core-hours). See `B0_FINAL_HANDOFF.md` and `acmmm/paper_b/DATA_STORAGE_LEDGER.md`.
