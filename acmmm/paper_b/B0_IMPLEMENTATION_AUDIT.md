# B0 Implementation Audit: Additive Models, Selection, Normalization, Optimization, Calibration, and MMDG Baseline Fidelity

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Verified Base Commit:** `bcc0ae0ac1db98952f973b640fbc15230576ea3e`
**Scope:** Read-only source/artifact audit for B0. No implementation code was changed, no new method/architecture was designed, and no experiment, training, assessment rescoring, download, or sealed-partition access was performed. Historical TIL-1H/TIL-1P outcomes and TIL-2 block are preserved.

---

## 1. Audit Method and Source Binding

We inspected the tracked implementation at the verified base commit against the approved mathematical/evaluation contract (`acmmm/til/TIL_1R_REVISED_MATHEMATICAL_CONTRACT.md`), the frozen TIL-1H/TIL-1P protocols, and the pinned official `MMDG_Benchmark` scripts. Existing verified reports and independent replay receipts were used for execution facts; no historical artifact was modified.

| Implementation file | SHA-256 (current worktree, verified base) | Role in audit |
|---|---|---|
| `acmmm/til/baselines/models.py` | `00cb74021c9d02844553f35ad201204d174c4fd1741a5113d14a7fe810a78494` | Original unimodal/additive/interaction/MRO definitions, `_train_model`, EMAP wrapper |
| `acmmm/til/baselines/models_v2.py` | `976d1f852ac203dff5f59b8ec5be129709e97695adb04782f3c4f2452f52a346` | Historical TIL-1A/TIL-1H fitter `fit_and_predict_arrays_v2`, residual wrapper, EMAP subset selector |
| `acmmm/til/baselines/models_v3p.py` | `54a01e47f2f184785db0fc80ebe557f2f5238ceb9d395100dac7e5e34e0df1aa` | Versioned TIL-1P approved-only fitter, selected-additive residual, low-rank bilinear readout, aliases |
| `acmmm/til/verification/metrics.py` | `4f4237f5507377357428c338e8b32dfda1c29cbd4e7d90fef702dcaeaa0f2aa5` | Historical clipped NLL (`EPS=1e-7`), interaction gain, transport loss |
| `acmmm/til/verification/metrics_v2.py` | `00ed6137976140af6472d3c50dbae93c34e458db9c04374f86a6577ad766b812` | Historical group-macro NLL/bAcc/macro-F1 evaluation |
| `acmmm/til/adapters/hust_adapter.py` | `768ca94e5e1c5d77b7f2320fb6838714c8c445fa94ffdb938715a55727e2c1de` | HUST LODO role construction and official preprocessing reuse |
| `acmmm/til/adapters/hac_adapter.py` | `8e0824460989416f341b151105c3ee5dbdf4c1980468f143c1d07cd75d6f9f5b` | Official HAC preprocessing/encoder adapter and minimal runtime compatibility transforms |
| `acmmm/til/adapters/hac_timing_adapter.py` | `87df33531ebc48a1b56556b76fd8c385310bb1049b751f93f1a127033186e41b` | TIL-1P corrected-PTS/audio-metadata timing and native temporal feature interface |
| `acmmm/til/adapters/hac_official_erm_compat.py` | `898f0b31cedef0cb8e7ec3f5d30e06154b7ba2cc64c8b40d4b6b4c7cbd8a6818` | Runtime compatibility shim for pinned official HAC `train_ERM.py` |
| `acmmm/til/diagnostics/til1d_runner.py` | `5afa7ed10b17c668c9efcfe15a6a022128d513944af2403487aa8361a0cc1841` | TIL-1D multi-dataset 5-seed runner (HUST/MMSA) |
| `acmmm/til/diagnostics/til1v_runner.py` | `d65106474890727c3b0bd2c2d652cbf580987de2cfb6b6df58e80597a41ca554` | TIL-1V exact refit, unclipped/Brier metrics, source-only temperature, time-matched HUST target |
| `acmmm/til/diagnostics/til1h_hac_runner.py` | `c46e7742e7951b39714fde2ce479761ddea464d0efa515c07764c5aa629bd5a3` | TIL-1H HAC H3/H4 runner, pre-score verification, calibration/ECE/EMAP/interventions |
| `acmmm/til/diagnostics/til1p_hac_assessment.py` | `047d37ff21e737a1a6b0213eccc345df83cb02dfef05246e6cc46ba019751362` | TIL-1P P3 factorial assessment runner (post `sd` aggregation fix) |
| `acmmm/til/diagnostics/til1c_gate_c.py` | `a37a15ffba386e2a974e7f7d2481e105b170547647a5cc8ffee2079320b5893b` | HUST Gate C project-loop official-CNN control |
| `acmmm/til/verification/til1v_replay.py` | `9601a5e13fe2b184475682dfd2c96b1216d6e74263c4e5517e89060e86d5cab0` | Zero-production-import historical replay |
| `acmmm/til/verification/til1h_hac_replay.py` | `8cbbbd500d13cd57f2f191b119a2a3fbb64c14d8ea7467eb3c2a6f778ab5b5bd` | TIL-1H independent metric/gate/provenance replay |
| `acmmm/til/verification/til1p_hac_replay.py` | `09f941df02b47a81ab56c7eea5e579412ca148341ef36f8b699a1ffc9ed4b61b` | TIL-1P independent replay |

Historical verification receipts at this code state: `acmmm/til/tests` `99/99` passed and `acmmm/tests` `164/164` passed in the TIL-1P P4 run (246.007 s and 17.502 s in the documented environments); P4 replay `96,767` checks / `61` gates; TIL-1H H5 `21/21` negative tests and `31,563` metric/gate + `32,307` provenance checks; TIL-1V replay `19,480` checks `max_abs_diff=1.42e-14`, `14/14` tests; TIL-1 replay `6,500` checks `2.66e-15`. B0 made no implementation changes; no new execution receipt is claimed beyond the document/diff checks reported in `B0_FINAL_HANDOFF.md`.

---

## 2. Additive-Model Implementation Audit

### 2.1 Model definitions and exact additive structure

- `UnimodalMLP` (`models.py`): `Linear(d,64) → ReLU → Linear(64,64) → ReLU → Linear(64,C)`, biases on all layers.
- `JointAdditiveFusion` (`models.py` / `models_v3p.py`): two independent branch MLPs `g_a(a)` and `g_b(b)`, each ending with `Linear(64,C,bias=False)`, summed with one learned class bias: `g_A(A)+g_B(B)+bias`. This is additive in logits (no cross-modal multiplicative/hidden interaction term). `add_joint` uses `hidden_dim=64`.
- `InteractionMLP` (`int_erm`): MLP on `[A;B]` concatenation (`Linear(d_a+d_b,64) → ReLU → Linear(64,64) → ReLU → Linear(64,C)`), allowing arbitrary hidden cross-modal interactions.
- `add_indep` (`models_v2.py` / `models_v3p.py` `IndependentAdditiveFusion`): sum of separately trained `UnimodalMLP` logits `m_a(a)+m_b(b)`. Each branch has its own bias and its own checkpoint-selected epoch chosen on `source_select`; it is an additive comparator but **not** jointly trained and not capacity-matched by the `capacity_tol` check.
- `add_cap`: `JointAdditiveFusion` with hidden width chosen deterministically by matching the parameter count of `int_erm` within `capacity_tol=0.05` (hidden `60` on HUST 512+512 features; `62` on HAC 2304+256 R00 features). The observed parameter counts are recorded per fold.
- `frozen_add_plus_res` historical (`models_v2.py`): `FrozenAdditivePlusResidual` freezes `add_cap` unconditionally, then trains rank-16 bilinear residual `u_a(a)*u_b(b)` with zero-initialized head. **This is a confirmed historical mismatch relative to the TIL-1P definition of a residual extending the strongest source-selected additive predictor**, though it matched the frozen TIL-1H pre-score wording that explicitly said it freezes `add_cap`. The historical TIL-1H/TIL-1V residual results are preserved and flagged; they are not silently reinterpreted.
- `frozen_selected_add_plus_res` versioned (`models_v3p.py`): deep-copies the actual source-selected additive module (`add_indep`, `add_joint`, or `add_cap`), freezes its parameters, enforces state-invariance and base-state SHA equality after residual training, and zero-initializes the residual head. This is new versioned code for TIL-1P only; historical modules are untouched.
- `lowrank_bilinear` versioned (`models_v3p.py`): end-to-end additive projections plus rank-r bilinear interaction term; hidden/rank deterministically matched to `int_erm` within `5%` (`hidden=64, rank=27` in R00/TIL-1P; parameter counts recorded per fold). Not an additive model; it is an interaction readout diagnostic in TIL-1P.
- `MROAdaptedClassifier` (`models.py`): adapted wrapper reusing official `MMRouting` with shallow encoders, omitting official MRO residual loss and multi-stage optimization. It is an **unapproved** family for TIL-1P and was historically instantiated/trained by `fit_and_predict_til_v2` even when excluded from approved comparisons. `models_v3p.py` never imports, constructs, or trains MRO (covered by behavioral/AST test).

### 2.2 Capacity, optimization, and comparator parity findings

| Dataset / feature interface | `int_erm` params | `add_indep` params | `add_joint` params | `add_cap` params (relative diff vs `int_erm`) | Notes |
|---|---:|---:|---:|---:|---|
| HUST 512+512 (6 classes, seed-0 Gate C counts) | 70,150 | 74,764 (**+6.58%**) | 74,758 (**+6.57%**) | 69,606 (`-0.78%`) | Only `add_cap` is capacity-tolerance constrained; `add_indep`/`add_joint` are larger and trained with separate/joint early stopping |
| HAC R00 2304+256 (7 classes, TIL-1H/TIL-1P counts) | 168,519 | 173,198 (`+2.78%`) | 173,191 (`+2.77%`) | 167,531 (`-0.59%`) | `selected_add` is usually `add_indep`; historical residual trainable count `41,175` atop `add_cap`; TIL-1P residual total base+residual counted separately |
| HAC R10/R11 24576+16128 (7 classes) | 2,609,735 | 2,614,414 (`+0.179%`) | 2,614,407 (`+0.179%`) | 2,614,407 (`+0.179%`) | Capacity tolerance applies to `add_cap`; low-rank matched to `2,609,746` (`+0.0004%`); R10/R11 residual trainable `651,479` (total `3,265,893`) |

Key audit conclusions:

1. **Historical HUST "interaction gain" against `add_cap` was comparator-sensitive.** TIL-1V showed `G_add_sel = R(add_selected)-R(int_erm)` is negative on all four HUST source folds (`-0.0163`, `-0.0059`, `-0.0185`, `-0.0690`), while `add_cap` had a capacity bottleneck relative to `add_indep`; source additive fusion itself is robust (HUST `10/20/30HZ` beat unimodal on 5/5 or 4/5 seeds). Therefore `add_cap`-only comparison is not a valid strong additive baseline; source-selected `ADD_POOL` selection is required.
2. **`selected_add` can exceed `int_erm` capacity** on HUST (because `add_indep`/`add_joint` are selected when they win `source_select`). This is a deliberate strong-baseline choice; reports must always include parameter counts and note that an `int_erm` win over `add_selected` is against a larger comparator, while a loss is not explained by under-capacity alone.
3. **Optimization parity:** approved fitter uses deterministic full-batch Adam (`lr=1e-3`, `weight_decay=1e-3`, 80 epochs, CE loss), seeded initialization, no scheduler/dropout/augmentation, checkpoint choice by best `source_select` per-epoch NLL. `add_indep` branches each have their own per-epoch early stopping, so it has different effective optimization/selection degrees of freedom; `add_joint`/`add_cap`/`int_erm` share the same schedule. A fair additive comparison therefore needs the full pool and reported counts, not a single capacity-only variant.
4. **Historical residual defect:** TIL-1H's `frozen_add_plus_res` always extended `add_cap`; P0 diagnosis recomputed source residual gain versus the actual selected additive as `-0.0102`, `-0.0073`, `+0.0019` NLL for `AC/HC/HA` (whereas gain versus `add_cap` was `+0.0006`, `+0.0003`, `+0.0005`). TIL-1P fixed this in `models_v3p.py`; behavioral tests verify all three base types and frozen invariance. This is exactly the kind of silent comparator mismatch B0 must prevent in future qualification.
5. **Unapproved MRO training** was a historical protocol deviation in `fit_and_predict_til_v2` (trained `mro_adapted` even when excluded in TIL-1H); TIL-1P versioned fitter excludes it and tests AST/behavior. Historical TIL-1H artifacts remain valid for the recorded frozen protocol with this deviation explicitly documented.
6. **HAC TIL-1P model histories/selection:** versioned trainer records per-epoch train loss and source-select micro NLL for all 60 folds; historical TIL-1H/TIL-1V training curves were not persisted (unavailable evidence). P0 diagnosis recovered large train→source_select gaps for historical TIL-1H `int_erm` (about `+0.397/+0.381/+0.230` micro NLL for `AC/HC/HA`), confirming optimization/finite-sample overfit concerns and motivating seed/group uncertainty reporting.

---

## 3. Source-Only Model Selection, Normalization, and Role Isolation

### 3.1 Normalization

- `models_v2.py::fit_and_predict_arrays_v2` and `models_v3p.py::fit_and_predict_arrays_v3p` compute feature mean/std **only from `source_train`** (`a_tr`, `b_tr`), floor std at `1e-6`, cast to float32, and apply the fixed statistics to `source_select`, `source_assess`, `target_assess`, intervention roles, and extra eval sets. No target/source_select feature statistics enter normalization.
- HAC TIL-1P persistence writes per-fold normalization stats/hashes (`normalization_stats_sha256`) and P4 replay independently recomputed all 12 seed-0 fold statistics source_train-only and matched stored hashes.
- Behavioral test `test_source_only_normalization_and_training_isolation` in `test_til1p_baselines.py` mutates both assessment features and labels and asserts fitted model states, normalization stats, comparator selections, and source_select predictions are unchanged while target predictions respond to changed target features. `test_source_select_selection_ignores_target_assessment_labels` flips target labels and asserts fitted states/selections/predictions unchanged. These are existing verified tests from P0 (5/5 pass at base).

### 3.2 Selection and calibration isolation

- Comparator selection: `UNI_POOL={unimodal_a, unimodal_b}` → `selected_uni`; `ADD_POOL={add_indep, add_joint, add_cap}` → `selected_add`, chosen strictly on `source_select` by stable **unclipped group-macro NLL** (TIL-1H/1P; TIL-1V same), deterministic pool-order tie-break. `int_erm` is fixed primary interaction comparator, never selected using assessment outcomes.
- Checkpoint selection: historical `models.py::_train_model` uses `per_observation_nll` with default `EPS=1e-7` clipping (capped at `-log(1e-7)=16.1181`) for per-epoch `source_select` micro NLL; TIL-1P `models_v3p.py::train_model_v3` uses `_unclipped_nll` (log-sum-exp, float64) for per-epoch `source_select` micro NLL and records histories. The pre-score TIL-1H wording "source_select unclipped NLL per existing implementation" is therefore imprecise at code level for the historical per-epoch selector; TIL-1V/TIL-1P reports and P4 replay make clipped vs unclipped behavior explicit. This code-level distinction explains small R00 TIL-1H vs TIL-1P differences; it did not change historical frozen decisions.
- Source-only temperature calibration: one scalar `T=exp(logT)` per model/config/seed (or interface in TIL-1P) minimizes **source_select** unclipped micro NLL using bounded `scipy.optimize.minimize_scalar(bounds=(-3,3), method="bounded")`; fixed `T` applied to source/target assessment logits; boundary `|logT|>=2.99` and near-flat objective `<1e-4` flags persisted. No target labels enter temperature fitting. Historical `til1v`/`til1h`/`til1p` replay audited objective optimum within tolerance and bounds. HUST near-ceiling instability is summarized in `B0_FAILURE_MODE_EVIDENCE.md` §5.4.
- Role isolation: frozen TIL bundles define `source_train` fit only, `source_select` comparator/checkpoint/temperature selection only, `source_assess` and `target_assess` evaluation only; target official train is never loaded in HAC frozen manifests (`target_train_used=False`); HUST roles are chronological disjoint window blocks with margins. Tests/replays validate no wrong-role leakage, donor role closure, group/sample identity, and duplicate/stale artifact rejection. Caveats: HAC target official train rows exist in the extracted catalog for other configs but are excluded from frozen manifest roles; `partition_manifest`/private features are not committed.

### 3.3 Bugs, deviations, and limitations found or preserved

| Category | Finding | Location / evidence | B0 disposition |
|---|---|---|---|
| **Confirmed metric defect (historical)** | `EPS=1e-7` NLL clipping caps extreme target losses at `16.1181`; HUST `30HZ` seed-0 `unimodal_a` target clipped `4.0833` vs unclipped `4.4193` | `acmmm/til/verification/metrics.py`; `metrics_v2.py`; TIL-1V audit Task A | Historical TIL-1D clipped results preserved; TIL-1V adds unclipped primary/Brier; B0 uses unclipped results for HUST; no rescoring performed |
| **Confirmed/flagged implementation issue** | Historical residual always extends `add_cap`, not source-selected additive | `models_v2.py::FrozenAdditivePlusResidual`; TIL-1P P0 diagnosis | Fixed only in new `models_v3p.py`; historical TIL-1H results preserved/flagged; TIL-1P verified |
| **Protocol deviation** | Historical `fit_and_predict_til_v2` trains unapproved `mro_adapted` even when excluded from comparisons | `models_v2.py`; TIL-1H P0 diagnosis | Fixed in `models_v3p.py` (approved-only, AST test); historical artifacts preserved |
| **Design limitation** | HUST source roles (`[0,88)`, `[89,110)`, `[111,135)`) come from same 18 physical recordings; `source_assess` is held-out temporal block, not independent recordings; historical target block `[136,160)` vs source `[111,135)` mismatch | `hust_adapter.py::DEFAULT_BLOCKS`; TIL-1V Task C | Documented; time-matched sensitivity in B0 evidence; future protocol must not treat source-assess as independent-recording generalization |
| **Design limitation** | HUST 6 target groups (one recording per class/speed), limited target per-recording windows, group macro over 6 groups | `hust_adapter.py`; `til1v_results.json` | Report group/seed uncertainty; no population/causal claim |
| **Design limitation** | HAC physical group independence approximate (source-video/exact-video clusters; mixed-label animal groups; duplicate audio tracks); rotating LODO target domains; 24-fps timing mismatch (`297/3357` exact 24 fps; `95` end>duration); native temporal grids not one-to-one | HAC partition audit; `hac_adapter.py`; TIL-1P P2 report | Preserved as explicit limitations; no temporal synchrony claim; future protocol must predeclare benchmark limitations |
| **Design limitation** | `add_indep`/`add_joint` can exceed `int_erm` capacity (>5% on HUST); `selected_add` is not capacity matched by design | `models.py`; TIL-1V Task A; parameter counts | Report comparisons against strong source-selected additive pool and all parameter counts; never rely on `add_cap` alone |
| **Unavailable historical evidence** | Historical TIL-1H/TIL-1V per-epoch training curves/selected epochs not persisted; only final states/predictions and fit times recoverable | TIL-1P P0 diagnosis | Not reconstructed/fabricated; TIL-1P records full histories for future reuse |
| **Hard-coded paths** | Several runners/adapters hard-code `.work/acmmm-mm11` and private absolute `/panfs/.../acmmm-data/...` paths | e.g., `til1h_hac_runner.py`, `til1p_hac_assessment.py`, adapters | Reuse hazard documented in `B0_REUSABLE_BASELINES.md`; no code changed in B0 |

---

## 4. Calibration and Metric Implementation Audit

- **Primary risk:** stable unclipped group-macro NLL in float64 (log-sum-exp), unweighted mean over unique groups of mean per-observation NLL; decomposition identity `M_e = U_e + I_e` enforced to `<=1e-12` in production and replay. Micro/class-balanced intersections and clipped compatibility sensitivity are persisted separately.
- **Secondary metrics:** balanced accuracy, macro-F1, multiclass Brier `mean_i Σ_c (p_ic - 1_{y_i=c}^2)` group-macro/micro; 15-bin ECE only in TIL-1H selected predictors (`_ece_15` over top-1 confidence bins, last bin inclusive, weighted by bin fraction); `NLL - NLL_temp` gap persisted alongside ECE. TIL-1P/HUST saved artifacts have 10 NLL/Brier/bAcc/F1 keys but no ECE fields.
- **Temperature scaling:** source_select-only bounded 1-D scalar minimization on unclipped micro NLL; each fold persists `T`, `logT`, objectives at optimum/`T=1`/bounds, boundary/near-flat flags, and temp-scaled metrics. HAC TIL-1H: 105 temps in `1.073–1.603`, 0 boundary/near-flat; TIL-1P: 480 temps in `0.955–2.559`, 0 boundary/near-flat; HUST: 160 saved temps (including 20 MRO) with 30 at lower bound `0.049787`, mainly near-ceiling source folds, and temp-scaled target NLL can explode. This is a calibration-control design limitation, not a reason to silently switch to target recalibration.
- **Interpretation control:** temperature scaling leaves argmax predictions/bAcc/macro-F1 unchanged; NLL/Brier/ECE change. Therefore any claimed failure-mode sign change after temperature scaling must be accompanied by raw unclipped risk, Brier, bAcc, boundary/near-flat flags, and seed/group variation, and may not be used as target-based model selection. Source-only scaling is a diagnostic/control, not a fix.

---

## 5. Official MMDG-Benchmark Baseline Fidelity Audit

Pinned official reference: `MMDG_Benchmark` commit `82180e88b18004c8a21de79c02d7044424b0cbb9`; local read-only checkout `.../til-refs/MMDG_Benchmark`. Relevant official script hashes verified directly:

| Official script | SHA-256 | Observed execution/reuse status |
|---|---|---|
| `Action recognition/train_ERM.py` | `dd0fdb99a8f8aa5cc587460f4f51554804a121636fd31059f9a089b9841a0e5d` | Executed directly in private unmodified working copy for HAC via runtime compatibility adapter; 3 configs × 20 epochs completed |
| `Action recognition/dataloaders/dataloader_HAC.py` | `dd844436e03a01bd970a33a6dd350b24f8b29a479ae0a009bbcafd8f86286281` | Official functions reused; `CompatHACDOMAIN` shim preserves official CSV split semantics including target test+train (`source=False`) |
| `HUSTmotor/train_HUST_EMR.py` | `3ec1bfc69c3b80845b85a62087d9f2bf3cbb96bf8c56c229cbc346a4d6739a75` | **Not executed** in TIL-1/TIL-1V; official recipe audited but historical Gate C used project control loop |
| `HUSTmotor/models/ERM_Model.py` | `ce761cd42c084960f809c97738197c78a63dc66a8c7c1730985fd1611b2ecc13` | Official `CNN` class reused inside project `_run_mmdg_erm_cnn_control`; wrapper `ERM` not used |
| `HUSTmotor/utils/HUST_preprocess.py` | `0ee98840a90f10dd72a2d28302ad819f2d19ddb122a2369bf8127c929f6a17a3` | Official `parse_txt_file`, `fuse_triaxial_vibration` reused; official `convert_txt_to_mat` random 800/200 sampling not used |
| `HUSTmotor/utils/data_loader_1d.py` | `503baa538d81af3f8786d9f626e263511ca3740894fc7ccdeb3b63c88526de47` | Official `process_signal` (512-FFT + min-max + z-score) reused; role construction is project chronological blocks |

### 5.1 HAC official baseline fidelity

- **Executed path:** private unmodified copy of pinned `Action recognition/` tree; official `train_ERM.py` invoked for each LODO config with RGB+Audio (`--use_video --use_audio`, no optical flow), `num_class=7`, `nepochs=20`, `seed=0`, `lr=1e-4`, `bsz=16`, official `save_checkpoint` final-epoch option; runtime compatibility shim handles NumPy `np.int`, installed `mmaction==0.13.0` missing vendored `get_feature/get_predict`/tuple head, in-memory video decoder, and Compose/frame-index capture without changing official recipe math.
- **Preflight:** SlowFast `1254/1254` keys exact from official Kinetics-400 R101 checkpoint (`0dd54025...`), AVENet `122/122` keys exact from VGGSound (`6d89897c...`), `31,302,677` unique optimizer parameters; SlowFast layer4 + head + `AudioAttGenModule` trainable, AVENet frozen/eval; official auxiliary `cls_head.fc_cls` and `AudioAttGenModule.fc` receive zero gradients because only main MLP loss is used; `AudioAttGenModule` has 27 missing checkpoint entries (all 25 `layer4.*` + `fc.weight/bias`) and 122 unexpected `audnet.*` entries — zero checkpoint tensors loaded into that branch, downstream layer4/fc randomly initialized.
- **Execution fidelity:** all 3 configs completed 20/20 epochs; eval jobs verified exact checkpoint-state load and final-epoch combined target accuracy/loss parity with official log (`abs_diff=0.0`); official source-domain official-test validation selects checkpoint epoch, not target accuracy. Summary: official target combined accuracy `0.702235/0.771523/0.494485`, mean `0.656081`; TIL-compatible final-epoch target-test-only accuracy mean `0.629619`; published Table 1 multi-trial/3-seed context `75.91/77.48/53.40%` mean `68.93%` is **not** an exact reproduction target.
- **Fidelity classification:** **official released recipe executed with documented runtime shims and single-seed default setting for RGB+Audio only**, but still distinct from (i) paper multi-trial/3-seed protocol, (ii) optical-flow/full-modality variants if any, (iii) frozen-feature TIL protocols (`2304-D` SlowFast + `256-D` frozen AVENet mean vs official `2816-D` SlowFast + trainable partially random `AudioAttGenModule` 512-D branch), and (iv) TIL target official-test-only role. It is not a frozen-feature TIL interaction baseline.
- **HAC feature protocol audit:** official `get_spectrogram_piece` timing hardcodes 24 fps; only `297/3357` clips are exactly 24 fps and `95` have end>duration; corrected physical timing differs in `3,053` clips. Frozen TIL features pass strict encoder/checkpoint/feature identity checks and R00 historical parity `0.0`, but temporal correspondence between SlowFast and AVENet native grids is not one-to-one; all HAC temporal interpretation remains development-limited.

### 5.2 HUST official baseline fidelity (partial / architecture-only)

- **Official recipe audited:** `train_HUST_EMR.py` uses `.mat` features produced by random overlapping 800 train + 200 test windows per class/domain from `HUST_preprocess.py`; source train/val split uses `val_per_class=200` per class/domain with `seed=8`; trains `ERM_Model.ERM` for `10,000` iterations, batch `128`, initial `lr=1e-3`, `l2_decay=5e-4`, per-iteration step-decayed LR, Adam, seed `8`; evaluates target official test accuracy. Target domain scripts provided via `run_all_cross_domain.sh` (`D1..D4`).
- **What TIL executed:** `til1c_gate_c.py::_run_mmdg_erm_cnn_control` loaded only the official `ERM_Model.py::CNN` class, constructed two CNN branches + `nn.Linear(256,6)` under a project `ModuleDict`, trained for `30` epochs with mini-batch Adam (`lr=1e-3`, `weight_decay=1e-4`), project chronological `HUST_LODO_30HZ` roles, `source_select` loss checkpointing, seed `0`, and reported source/target group-macro NLL/bAcc (`0.1059/0.9699` source; `2.7368/0.5069` target). It did **not** execute official `train_HUST_EMR.py`, official `ERM` wrapper, official optimizer/iteration schedule, or official random `.mat` split. No official HUST checkpoint/log-completion receipt exists in the archived artifacts (only this JSON).
- **Fidelity classification:** **PARTIAL / ARCHITECTURE-ONLY positive control, not an official recipe reproduction.** The TIL-1D/TIL-1V HUST results are **project-matched adaptations** using official preprocessing functions but chronological non-overlapping windows, not official benchmark protocol results. Future HUST qualification should either execute the exact official recipe separately under explicit authorization/audit (including exact train-val split semantics) or label the project protocol explicitly and never present it as official reproduction.
- **HUST protocol limitations:** source roles are blocks of the same 18 physical recordings; target historical block `[136,160)` differed from source `[111,135)`; time-matched sensitivity changed the `5HZ` total-multimodal sign (see B0 failure evidence); each speed has one recording per class (6 target groups); source `10HZ` selected `unimodal_b` in 2/5 seeds on `source_select`, illustrating finite-selection variability.

### 5.3 Other official references (inventory only; no execution)

- `EMAP_EMNLP2020` commit `b14bed3dbb4b2bba417fa4974f113506e596483c`: official `emap.py` loaded by path for functional non-additivity diagnostics; verified device config and deterministic subsets in HAC pre-score/H5 replay.
- `MultimodalResidualOptimization` commit `937c9ca6cf20c2ae125b7402c47ab68d79982656`: official `routing.py::MMRouting` reused by historical unapproved adapted `mro_adapted`; official residual loss/multi-stage training not used. No new MRO work authorized.
- No literature review was performed in B0; no new reference repositories or weights were downloaded.

---

## 6. B0 Audit Disposition

| Item | Disposition |
|---|---|
| Additive implementations (`add_indep`, `add_joint`, `add_cap`, residual) | Audited; strong-pool selection and parameter counts recorded; historical residual defect and MRO deviation documented; no new code |
| Source-only normalization/selection/calibration | Audited; source_train normalization, source_select comparator/checkpoint/temperature isolation verified by code/replay/existing tests; historical clipped vs versioned unclipped checkpoint-selection distinction documented |
| Optimization/reproducibility | Audited; full-batch schedule and seed/state/precision details documented; historical curves unavailable where not persisted; TIL1P histories/provenance reusable |
| Calibration/metrics | Audited; unclipped primary, Brier, bAcc, ECE availability, source-only temp scaling and HUST boundary instability documented |
| HAC official MMDG baseline fidelity | Official recipe executed with documented shims/single-seed differences; distinct from TIL; usable as contextual reference, not TIL comparator |
| HUST official MMDG baseline fidelity | **Partial/architecture-only**; exact official `train_HUST_EMR.py` recipe not executed in archived work; must be fixed or clearly labeled in future qualification |
| Code/artifact changes in B0 | **Documentation only**; no change to models, data, predictions, checkpoints, tests, historical worktrees, or official references |
