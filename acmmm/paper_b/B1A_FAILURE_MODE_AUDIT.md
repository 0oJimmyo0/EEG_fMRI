# B1A Failure-Mode Audit: HAC and HUST Evidence from B0

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Verified B1A Start HEAD:** `f71792d4c15945aea1bb48150238cf63c884e189`
**Scope:** Read-only audit of the verified B0 evidence and its limitations. **No rescoring from raw predictions, no new model execution, no training, no downloads, no sealed-partition access.** All numerical values below are copied from or are arithmetic summaries of already persisted B0 aggregates/receipts. Historical decisions and failures are preserved; `TIL-2` remains blocked.

---

## 1. Evidence Basis and Audit Method

This audit relies on the five committed B0 reports and the already verified read-only artifacts/receipts they bind:

| Evidence block | Protocol / role | Verified source artifact | Verified receipt / status (from B0) |
|---|---|---|---|
| HUST TIL-1D | 4 LODO speed folds, 5 seeds, 8 model families | `acmmm-data/til1-results/til1d_results.json`; private predictions | `til1_replay_receipt.json`: `VERIFIED`, `6,500` metric checks, `max_abs_diff=2.66e-15` |
| HUST TIL-1V | Exact seeded refit, source-only calibration, time-matched target block, unclipped/Brier metrics | `acmmm-data/til1v-results/til1v_results.json`; private NPZ | `til1v_replay_receipt.json`: `VERIFIED`, `19,480` checks, `max_abs_diff=1.42e-14`; refit parity `0.0` for all 4 HUST configs |
| HAC TIL-1H | Frozen-feature R00, 3 LODO configs, 5 seeds, 7 approved families | `acmmm-data/til1h-results/hac_interaction_results_v1.json`; private results | H5 metric/gate replay `31,563` checks `max_abs_diff=6.99e-07`; provenance replay `32,307` checks `3.82e-06`, 15/15 states verified |
| HAC TIL-1P | Frozen factorial interfaces `R00/R10/R01/R11`, 3 LODO configs, 5 seeds, 8 approved families | Private `til1p_hac_assessment_private_v1.json`; public `til1p_hac_assessment_public_v1.json` | P4 replay `VERIFIED`: `96,767` value checks (`96,239` core exact `0.0`; `528` provenance `7.63e-06`), `61` gate checks; decision `MIXED OR INCONCLUSIVE EVIDENCE` |
| HAC official MMDG ERM reference | Pinned official `Action recognition/train_ERM.py`, official combined target protocol, single-seed default recipe | `hac_official_erm_baseline_completion_v1.json` | `gate_h2_passed=true`; distinct from frozen-feature TIL and published multi-trial protocol |
| HUST official-model control | Pinned official `ERM_Model.py::CNN` class in project loop, seed 0, `HUST_LODO_30HZ` only | `til1c_gate_c.json` | **Partial/architecture-only**, not exact official `train_HUST_EMR.py` recipe |

**Audit method:** source/receipt binding review, independent arithmetic verification of published B0 summary counts, review of B0 implementation/fidelity audit, and logical counterexample checks for equivalence between endpoints. **No historical result file was modified and no prediction/logit was rescored in B1A.** Quantitative statements not in the committed B0 reports are not newly derived here.

**Preserved historical decisions:** TIL-1H `HAC INTERACTION NOT ESTABLISHED`; TIL-1P `MIXED OR INCONCLUSIVE EVIDENCE`; TIL-1V `CURRENT TIL FORMULATION REQUIRES RESEARCHER REVISION`; TIL-1 `PARTIAL SUPPORT — RESEARCHER REVIEW REQUIRED`; MMSA remains excluded from B0 quantitative evidence due unresolved feature provenance; `TIL-2` remains blocked.

---

## 2. Definitions and Why the Phenomena Must Stay Separate

For each frozen configuration/interface and role `e ∈ {source, target}` (`source_assess` / `target_assess`), using primary **unclipped group-macro NLL** (lower is better) and fixed source-selected predictors:

- `f_uni`: strongest source-selected unimodal predictor from `UNI_POOL = {unimodal_a, unimodal_b}` by `source_select` unclipped group-macro NLL;
- `f_add`: strongest source-selected additive predictor from `ADD_POOL = {add_indep, add_joint, add_cap}` by the same source-only rule with deterministic tie-break;
- `f_int`: primary interaction-capable comparator `int_erm` (not selected on assessment roles).

Define:

| Quantity | Definition | Meaning |
|---|---|---|
| **Additive benefit/harm** | `U_e = R_e(f_uni) - R_e(f_add)` | `U_e > 0`: additive fusion improves over selected unimodal; `U_e < 0`: additive fusion is worse. |
| **Incremental interaction benefit/harm** | `I_e = R_e(f_add) - R_e(f_int)` | `I_e > 0`: interaction predictor improves over selected additive; `I_e < 0`: interaction hurts. |
| **Total multimodal benefit/harm** | `M_e = R_e(f_uni) - R_e(f_int) = U_e + I_e` | `M_e < 0`: interaction-capable multimodal predictor is worse than selected unimodal. |
| **Absolute marginal degradation** | `D(f) = R_tgt(f) - R_src(f)` | Absolute source→target worsening of any fixed model; distinct from relative fusion harm. |
| **Interaction transport loss** | `L_I = I_src - I_tgt` | Descriptive only if source interaction was established; not evidence of additive deterioration. |

**Mechanical non-equivalence:** `M_e = U_e + I_e` permits four qualitatively different regimes: (i) `U_tgt<0` and `I_tgt>0` offsetting additive harm; (ii) `U_tgt<0` and `I_tgt<0` compounding harm; (iii) `U_tgt>0` and `I_tgt<0` causing total multimodal harm even while additive fusion improves; (iv) both positive. Therefore `U_tgt<0` (target additive deterioration, TAD) and `M_tgt<0` (total multimodal deterioration, TMD) are **not** interchangeable endpoints.

---

## 3. Verified Evidence Matrix and Counts

### 3.1 Verified 19 config/interface rows (5-seed means)

| Evidence block | Config | Interface / protocol | `U_src` | `U_tgt` | `M_tgt` | SAB `U_src>0`? | TAD `U_tgt<0`? | TMD `M_tgt<0`? | Seed/sign notes from B0 |
|---|---|---|---:|---:|---:|---|---|---|---|---|
| HAC TIL-1H | `AC_TO_HUMAN` | R00 | +0.0689 | -0.0802 | -0.0513 | Yes | Yes | Yes | `U_src` 5/5; `U_tgt` 1/5 positive (4/5 negative); `M_tgt` 2/5 positive |
| HAC TIL-1H | `HC_TO_ANIMAL` | R00 | +0.0604 | +0.0388 | +0.0579 | Yes | No | No | `U_tgt` 5/5 positive; `M_tgt` 4/5 positive |
| HAC TIL-1H | `HA_TO_CARTOON` | R00 | +0.0181 | +0.3173 | +0.3620 | Yes | No | No | `U_src` 4/5; `U_tgt` 4/5; `M_tgt` 3/5; high target variability (SD 0.4903 on `U_tgt`) |
| HAC TIL-1P | `AC_TO_HUMAN` | R00 | +0.0677 | -0.0925 | -0.0518 | Yes | Yes | Yes | `U_src` 5/5; `U_tgt` 0/5 positive (5/5 negative); `M_tgt` 2/5 positive |
| HAC TIL-1P | `AC_TO_HUMAN` | R10 | +0.0842 | -0.2135 | -0.1289 | Yes | Yes | Yes | `U_src` 5/5; `U_tgt` 0/5 positive; `M_tgt` 0/5 positive |
| HAC TIL-1P | `AC_TO_HUMAN` | R01 | +0.0523 | -0.0795 | -0.0454 | Yes | Yes | Yes | `U_src` 5/5; `U_tgt` 0/5 positive; `M_tgt` 1/5 positive |
| HAC TIL-1P | `AC_TO_HUMAN` | R11 | +0.0791 | -0.1729 | -0.1456 | Yes | Yes | Yes | `U_src` 5/5; `U_tgt` 0/5 positive; `M_tgt` 0/5 positive |
| HAC TIL-1P | `HC_TO_ANIMAL` | R00 | +0.0614 | +0.0273 | +0.0583 | Yes | No | No | `U_src` 5/5; `U_tgt` 5/5 positive; `M_tgt` 4/5 positive |
| HAC TIL-1P | `HC_TO_ANIMAL` | R10 | +0.0498 | +0.0075 | **-0.0696** | Yes | **No** | **Yes** | `U_tgt` 2/5 positive; `I_tgt=-0.0771`; `M_tgt` 1/5 positive — **TMD without TAD** |
| HAC TIL-1P | `HC_TO_ANIMAL` | R01 | +0.0436 | +0.0730 | +0.0621 | Yes | No | No | `U_src` 5/5; `U_tgt` 5/5 positive; `M_tgt` 4/5 positive |
| HAC TIL-1P | `HC_TO_ANIMAL` | R11 | +0.0263 | **-0.0019** | -0.0590 | Yes | Yes (marginal below `0.02`) | Yes | `U_src` 4/5; `U_tgt` 3/5 positive; `I_tgt=-0.0571`; `M_tgt` 2/5 positive |
| HAC TIL-1P | `HA_TO_CARTOON` | R00 | +0.0285 | +0.2585 | +0.3610 | Yes | No | No | `U_src` 4/5; `U_tgt` 3/5 positive; `M_tgt` 3/5 positive |
| HAC TIL-1P | `HA_TO_CARTOON` | R10 | +0.0234 | +0.6429 | +0.8432 | Yes | No | No | `U_src` 4/5; `U_tgt` 5/5 positive; `M_tgt` 5/5 positive |
| HAC TIL-1P | `HA_TO_CARTOON` | R01 | +0.0197 | +0.2718 | +0.3351 | Yes | No | No | `U_src` 4/5; `U_tgt` 4/5 positive; `M_tgt` 3/5 positive |
| HAC TIL-1P | `HA_TO_CARTOON` | R11 | +0.0156 | +0.6531 | +0.8314 | Yes | No | No | `U_src` 4/5; `U_tgt` 5/5 positive; `M_tgt` 5/5 positive |
| HUST TIL-1V | `5HZ` | historical target `[136,160)` | +0.0505 | -0.6192 | -0.1462 | Yes | Yes | Yes | `U_src` 5/5; `U_tgt` 0/5 positive; `M_tgt` 1/5 positive; `I_tgt=+0.4730` offsets additive harm |
| HUST TIL-1V | `10HZ` | historical target `[136,160)` | +0.0965 | +0.3447 | +0.1526 | Yes | No | No | `U_src` 5/5; `U_tgt` 5/5 positive; `M_tgt` 4/5 positive |
| HUST TIL-1V | `20HZ` | historical target `[136,160)` | +0.0807 | +0.0878 | +0.1887 | Yes | No | No | `U_src` 5/5; `U_tgt` 4/5 positive; `M_tgt` 4/5 positive |
| HUST TIL-1V | `30HZ` | historical target `[136,160)` | +0.0495 | +1.7090 | +1.3509 | Yes | No | No | `U_src` 5/5; `U_tgt` 5/5 positive; `M_tgt` 5/5 positive |
| HUST TIL-1V sensitivity | `5HZ` | time-matched target `[111,135)` | +0.0505 | -0.6380 | **+0.0373** | Yes | **Yes** | **No** | `U_tgt` 0/5 positive; `I_tgt=+0.6752` (5/5 positive); `M_tgt` 3/5 positive — **TAD but no mean TMD** |

**Counts (means, 19 config/interface rows):**

- **Source additive benefit (SAB, `U_src>0`):** **19/19** rows; positive seed counts 4/5–5/5.
- **Target additive deterioration (TAD, `U_tgt<0`):** **7/19** rows on means: HAC TIL-1H `AC_TO_HUMAN` (1); HAC TIL-1P `AC_TO_HUMAN` R00/R10/R01/R11 (4) and `HC_TO_ANIMAL` R11 (1); HUST `5HZ` historical (1). Of these, `HC_TO_ANIMAL` R11 is marginal (`-0.0019`, below provisional `0.02` materiality); the AC and HUST `5HZ` effects are material and seed-consistent on means. Time-matched HUST `5HZ` also shows material TAD (`-0.6380`, 0/5 positive seeds).
- **Total multimodal deterioration (TMD, `M_tgt<0`):** **8/19** rows on means: HAC TIL-1H `AC_TO_HUMAN` (1); HAC TIL-1P `AC_TO_HUMAN` R00/R10/R01/R11 (4) and `HC_TO_ANIMAL` R10/R11 (2); HUST `5HZ` historical (1). Time-matched HUST `5HZ` does **not** show mean TMD (`+0.0373`).

**Important reading:** the seed counts and means are descriptive B0 evidence, not predeclared statistical significance tests. B0 did not freeze a material-threshold/CI decision rule for these historical results; the provisional `δ=0.02` was introduced in the B0 future protocol specification, not as a retroactive test.

### 3.2 Absolute degradation is widespread but not fusion-specific

Representative source→target risk changes (unclipped group-macro NLL, 5-seed means; values from B0 tables):

- HAC TIL-1H `AC_TO_HUMAN`: `R_uni` 0.5844 → 0.6692; selected additive 0.5155 → 0.7494; `int_erm` 0.5214 → 0.7205.
- HAC TIL-1P R00 `AC_TO_HUMAN`: `R_uni` 0.5844 → 0.6691; `R_add` 0.5167 → 0.7616; `R_int` 0.5214 → 0.7209.
- HUST TIL-1V `5HZ`: `R_uni` 0.0718 → 2.6986; `R_add` 0.0213 → 3.3178; `R_int` 0.0376 → 2.8449.
- HUST TIL-1V `10HZ`: `R_uni` 0.3272 → 0.9102; `R_add` 0.2307 → 0.5656; `R_int` 0.2365 → 0.7576.

Absolute marginal degradation `D(f)>0` is common across both unimodal and fusion predictors; it does **not** by itself establish TAD or TMD. In HAC `HC_TO_ANIMAL`/`HA_TO_CARTOON` and HUST `10/20/30HZ`, absolute degradation occurs while relative fusion benefit over the selected unimodal predictor remains positive on target means.

---

## 4. Independent-Unit and Replication Audit

**Do not count seeds, representation variants, interfaces, or speed folds as independent dataset families.**

| Unit | Count in B0 evidence | Why it is not an independent family/confirmation unit |
|---|---:|---|
| Training seeds | 5 per config/interface/family | Repeated optimization/fit randomness within the same dataset/protocol; quantifies seed variability only. |
| HAC LODO configs | 3 rotating target domains (`AC_TO_HUMAN`, `HC_TO_ANIMAL`, `HA_TO_CARTOON`) | One measurement family (HAC) sharing underlying videos/features; domains rotate through the same corpus. |
| HAC TIL-1P representation interfaces | 4 (`R00/R10/R01/R11`) | Factorial representation variants of the same HAC data/features, not four independent datasets; TIL-1H and TIL-1P also share HAC corpus/protocol lineage. |
| HUST speed folds | 4 (`5HZ/10HZ/20HZ/30HZ`) | One measurement family; source roles are chronological blocks of the same 18 physical recordings; each target speed has 6 target groups (one recording per class/speed). |
| HUST target block sensitivity | 1 historical vs 1 time-matched target block for `5HZ` | Sensitivity analysis within the same recording/domain, not independent replication; changed TMD sign. |
| **Independent measurement families** | **2 development families (HAC, HUST)** | Both were used in B0 development/evidence consolidation; **0 untouched independent confirmation families** exist in B0. |

**Replication implication:** HAC `AC_TO_HUMAN` shows TAD/TMD on means across TIL-1H and multiple TIL-1P representation interfaces, and HUST `5HZ` shows TAD/TMD on historical target; however these are one configuration within each of two development families, while other HAC/HUST configurations show target benefit. There is **no cross-family replication of a universal TAD/TMD phenomenon** from an untouched family, and no independent confirmation of any specific candidate method. This supports treating the phenomenon as configuration/protocol-dependent and not established as a broad law.

---

## 5. Comparator, Capacity, Selection, and Optimization Audit

| Factor | Audited finding (from B0 implementation/evidence reports) | Consequence for failure-mode interpretation |
|---|---|---|
| Source-only normalization | Feature mean/std computed only from `source_train`; fixed statistics applied to all roles; TIL-1P seed-0 stats independently replayed (`normalization_stats_sha256`). | No evidence of target feature normalization leakage in verified protocols. |
| Source-only comparator selection | `f_uni` selected from `{unimodal_a, unimodal_b}` on `source_select`; `f_add` selected from `{add_indep, add_joint, add_cap}` on `source_select` by stable unclipped group-macro NLL; `int_erm` fixed. | Comparators are genuinely strong source-selected baselines and not chosen by target outcomes; target sign counts reflect frozen predictors. |
| Parameter capacity | HUST `int_erm` 70,150 params; `add_indep` 74,764 (+6.58%); `add_joint` 74,758 (+6.57%); `add_cap` 69,606 (-0.78%). HAC R00 `int_erm` 168,519; `add_indep` 173,198 (+2.78%); `add_joint` 173,191 (+2.77%); `add_cap` 167,531 (-0.59%). HAC R10/R11: `int_erm` 2,609,735; additive variants ~2,614,407–2,614,414 (+0.179%); `add_cap` 2,614,407 (+0.179%). | `add_cap`-only comparisons can understate strong additive performance; `selected_add` can exceed `int_erm` capacity. Reports must include full additive pool and parameter counts; interaction claims would need to survive the larger selected additive comparator. |
| Optimization/early stopping parity | Approved fitter: deterministic full-batch Adam (`lr=1e-3`, `weight_decay=1e-3`), 80 epochs, CE loss, seeded initialization, no scheduler/dropout/augmentation; checkpoint selected by best `source_select` per-epoch NLL. `add_indep` branches each perform their own per-epoch early stopping (different effective selection degrees of freedom); `add_joint`/`add_cap`/`int_erm` share the same schedule. | Additive pool selection is fair in the sense of source-only selection, but optimization/selection degrees of freedom differ; capacity/selection differences are plausible contributors to some outcomes. |
| Historical checkpoint-selector metric | Historical `models.py` per-observation NLL used `EPS=1e-7` clipping for per-epoch source-select selection; versioned `models_v3p.py` uses unclipped float64 log-sum-exp NLL. Historical TIL-1H artifacts preserved; small TIL-1H vs TIL-1P R00 differences are partly explained. | Historical TIL-1H numbers are preserved as recorded; they are not identical-code reruns of TIL-1P. Do not silently mix protocols. |
| Historical residual defect | TIL-1H `FrozenAdditivePlusResidual` always extended `add_cap` rather than the actual source-selected additive; fixed only in versioned `models_v3p.py` with frozen-base invariance tests for TIL-1P. TIL-1H residual results are flagged, not reinterpreted. | Residual-specific historical claims cannot be treated as testing “selected additive plus residual.” |
| Historical unapproved MRO training | Historical `fit_and_predict_til_v2` trained `mro_adapted` even when excluded; TIL-1P versioned fitter excludes it and tests AST/behavior. | Historical protocol deviation preserved/documented; eligible-family comparisons are reported separately; no rescoring/claim of clean rerun. |
| Historical residual capacity/selection | `add_cap` is capacity-matched within `capacity_tol=0.05`; `add_indep`/`add_joint` are not guaranteed matched. TIL-1V showed source `G_add_sel` negative on all four HUST folds while `add_cap` was bottlenecked relative to `add_indep`. | Reinforces using source-selected `ADD_POOL` and reporting full counts rather than `add_cap` alone. |
| Calibration isolation | Temperature fit only on `source_select` unclipped micro NLL, bounded `logT∈[-3,3]`; fixed `T` applied to source/target assessment; no target tuning. | Source-only calibration control is legitimate, but HUST near-ceiling boundary instability limits interpretation of temperature-scaled signs. |
| Historical selection curves | TIL-1P records per-epoch train/source-select histories and selected states; historical TIL-1H/TIL-1V training curves not persisted. P0 diagnosis recovered large train→source-select micro NLL gaps for historical `int_erm` (~`+0.397/+0.381/+0.230` for AC/HC/HA). | Overfitting/representation/finite-sample explanations remain plausible for historical results; curves cannot be reconstructed under B1A no-rescoring restriction. |

---

## 6. Calibration, Representation, and Alternative-Explanation Audit

### 6.1 Calibration

B0 consolidated unclipped group-macro NLL, Brier, balanced accuracy, and ECE where saved; it did **not** recompute missing ECE. Key audit facts:

- **HAC TIL-1H:** 105 source-only temperatures (3 configs × 5 seeds × 7 families) all in bounds `1.073–1.603`, 0 boundary/near-flat. ECE saved only for selected predictors: target ECE is higher than source ECE in all three configs, with large target miscalibration especially `HA_TO_CARTOON`; raw/temp metrics both persisted.
- **HAC TIL-1P:** 480 temperatures all in bounds `0.955–2.559`, 0 boundary/near-flat; ECE not persisted in saved metrics.
- **HUST TIL-1V:** 160 saved temperatures (including 20 historical MRO); 140 approved-family temperatures; **30 hit the lower bound `T≈0.049787`**, mainly near-ceiling source folds. Applying source-fitted temperatures to target logits can explode NLL and flip sign/magnitude of `U/I/M` (for example `5HZ` target `U_temp=+13.7791`, `I_temp=-30.8845`, `M_temp=-17.1053`). HUST ECE not persisted.
- Balanced accuracy/macro-F1 are invariant to temperature scaling; NLL/Brier/ECE change. On HAC `AC_TO_HUMAN` target, selected additive remains worse than selected unimodal in bAcc (e.g., TIL-1H selected additive 0.7699 vs `unimodal_a` 0.7952) and Brier (0.3444 vs 0.3073), while raw NLL is worse; on HUST `5HZ` target, selected additive and `unimodal_a` have equal bAcc (0.3403) while Brier/NLL are worse. These facts show temperature scaling is not a complete explanation/fix for all observed harm, but ECE absence and HUST boundary instability leave calibration separation incomplete on TIL-1P/HUST.

### 6.2 Representation, prior, finite-sample, and reliability cause

- **Representation/interface effects:** HAC TIL-1P varies representation interfaces `R00/R10/R01/R11`; target metrics/signs change across interfaces (e.g., `HA_TO_CARTOON` R10/R11 target means improve strongly with additive; `HC_TO_ANIMAL` R10 shows TMD without TAD). This demonstrates sensitivity to representation choices, but it also means interfaces are not independent replications. Feature provenance/timing limitations (HAC 24-fps mismatch; native temporal grids non-corresponding; HUST project windowing) remain.
- **Class-prior shift:** B0 did not persist a full target-prior decomposition or prior-reweighted risk analysis; metrics include balanced accuracy/class-balanced NLL in relevant artifacts, but B1A cannot rescore. Class-prior shift is therefore an **unresolved alternative explanation** for absolute and relative target changes, particularly with finite 6/158–276-group target sets.
- **Finite-sample/model-selection error:** HAC/HUST have modest group counts (HUST target only 6 groups; HAC target 158/218/276 groups in TIL-1H; source groups 376/494/434); seed SDs can be large (e.g., HAC `HA_TO_CARTOON` target `U_tgt` SD 0.4903; HUST target SDs large on 5HZ); source selection can flip (`HUST 10HZ` selected `unimodal_b` in 2/5 seeds); historical overfitting gaps recovered. These are serious threats to any strong/efficacious claim and were not fully quantified with predeclared group-clustered CIs in B0.
- **Reliability change:** No controlled degradation experiment, no paired source/target reliability-shift signature, and no causal identification were performed in B0. Predictive decomposition `U/I/M` alone cannot establish that modality reliability changed or caused harm. B0's alternative-explanation matrix (`B0_PROBLEM_QUALIFICATION_SPEC.md` §6) remains prospective.

---

## 7. Classification Audit: Claim Status Table

Status definitions:

- **Established:** verified persistent aggregate/receipt supports the statement under the stated protocol, without relying on unverified mechanism or unsupported generalization.
- **Suggestive / configuration-specific:** direction/magnitude appears in specific verified cells, often seed/material, but lacks independent-family replication and/or predeclared uncertainty criteria; not generalized.
- **Confounded:** observed signal could plausibly arise from comparator/capacity/calibration/representation/prior/finite-sample/protocol factors not separated.
- **Unsupported:** no verified evidence or contradicted by counterexample.

| Claim / phenomenon | Status in B0 evidence | Evidence and boundary |
|---|---|---|
| Source additive benefit on HAC/HUST development protocols (`U_src>0`) | **Established within these frozen protocols** | 19/19 rows mean positive; 4/5–5/5 positive seeds; source-only strong comparator selection. Does not generalize beyond HAC/HUST protocols or prove target benefit. |
| Target additive deterioration is universal/necessary | **Unsupported** | Only 7/19 rows on means; target additive benefit on means in HAC `HC_TO_ANIMAL` (except marginal R11), `HA_TO_CARTOON`, HUST `10/20/30HZ`; counterexamples explicit. |
| Target additive deterioration in specific development cells (`AC_TO_HUMAN` across HAC interfaces; HUST `5HZ` historical/time-matched) | **Suggestive/configuration-specific (strong in named cells; not independently replicated)** | `AC` TIL-1P all 4 interfaces `U_tgt=-0.0795` to `-0.2135` (0/5 positive seeds); HUST `5HZ` historical `-0.6192` and time-matched `-0.6380` (0/5 positive seeds); HAC TIL-1H AC `-0.0802` (1/5 positive). HAC `HC_TO_ANIMAL` R11 `-0.0019` is marginal below `0.02`. Only two development families, no untouched confirmation family; HUST block sensitivity; no predeclared CI/decision threshold in B0. |
| Total multimodal deterioration is distinct from additive deterioration | **Established (mechanical and empirical counterexamples)** | `M=U+I`; HAC TIL-1P `HC_TO_ANIMAL` R10 `U_tgt=+0.0075`, `I_tgt=-0.0771`, `M_tgt=-0.0696` (TMD without TAD); HAC AC and HUST `5HZ` positive `I_tgt` offsets TAD; HUST time-matched `5HZ` keeps TAD (`-0.6380`) but gives `M_tgt=+0.0373`. |
| Total multimodal deterioration is universal/equal to TAD | **Unsupported** | Only 8/19 rows on means; many rows show target multimodal benefit; HUST time-matched sign change; not the same endpoint as TAD. |
| Absolute source→target marginal degradation | **Established descriptively; non-specific** | Target risks worsen for unimodal and fusion predictors in the reported examples; does not isolate relative fusion harm; must not be equated with TAD/TMD. |
| Calibration deterioration as sole explanation/fix | **Suggestive but insufficiently separated / not established as sole cause** | HAC target ECE worsens on TIL-1H; temp scaling changes metrics; but HUST temperatures hit bounds and explode target NLL; ECE missing for TIL-1P/HUST; bAcc/Brier harm persists in examples; calibration is a confound/control, not a validated fix. |
| Representation/interface effects as sole explanation | **Confounded / suggestive** | HAC R00/R10/R01/R11 vary target signs/magnitudes; TIL-1H vs TIL-1P protocol differences; feature/timing limitations; representation variants are not independent replication. |
| Class-prior shift as sole explanation | **Unresolved/not tested in B0 aggregate audit** | No target-prior reweighted decomposition frozen in B0; class-balanced/bAcc metrics exist but B1A cannot rescore; future protocol requires explicit prior diagnostics. |
| Finite-sample/model-selection error as major threat | **Confounded / insufficiently ruled out** | Small group counts (HUST 6 target groups; HAC 158–276 target groups), large seed SDs, source selection flips, historical overfitting gaps, no predeclared group-clustered CIs; historical implementation/clipping/selector issues. |
| Modality reliability change as established cause | **Unsupported** | No controlled degradation or identification in B0; predictive risk decomposition alone cannot identify cause; must remain a hypothesis for future prospective controlled-degradation protocol. |
| Negative transfer universal; additive-only optimal | **Unsupported** | Contradicted by target additive benefit in many cells and by target interaction offsets/counterexamples. |

---

## 8. Audit Limitations and B1A Disposition

**Limitations:**

1. No rescoring, refitting, new metrics, missing-results reconstruction, or alternative diagnostic computation was performed; B1A cannot recover ECE, prior-reweighted risks, group CIs, or reliability curves not persisted in B0.
2. HAC/HUST are development resources with limited group/domain independence and fidelity gaps; they are two measurement families, not a representative panel of multimodal tasks. HUST official MMDG baseline is architecture-only/partial, not an exact official recipe reproduction; HAC official ERM is single-seed/shims and not comparable to frozen-feature TIL.
3. Historical TIL-1H residual defect, clipped checkpoint-selection metric, unapproved MRO training, capacity mismatches, and missing training curves remain documented limitations; B0 preserves rather than silently repairs them.
4. The 19-row matrix includes correlated protocol/interface variants; counting rows or seeds as independent replications would overstate evidence. No causal/mechanistic claim, no universal failure claim, and no “reliability is the cause” claim is justified.
5. B0's provisional `δ=0.02` materiality threshold was introduced for future protocol review, not applied retroactively; uncertainty/CI qualification remains for B1B/prospective work.

**Disposition:** The audit confirms a real but **configuration/protocol-dependent and narrowly evidenced** pattern within HAC/HUST development protocols, with strong source-selected baselines and clear separation of TAD/TMD/absolute degradation. It does **not** establish a universal failure mode, reliability causality, a method contribution, or multi-family qualification. Coupled with the literature preemption findings, the appropriate B1A outcome is **NOVELTY OR BENCHMARK REVISION REQUIRED**, not readiness for B1B. No B1B/B2 execution is authorized by this audit; `TIL-2` remains blocked.
