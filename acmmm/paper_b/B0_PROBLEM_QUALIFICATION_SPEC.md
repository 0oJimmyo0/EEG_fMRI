# B0 Problem-Qualification Protocol Specification: Robust Complementary Multimodal Prediction Under Distribution Shift

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Verified Base Commit:** `bcc0ae0ac1db98952f973b640fbc15230576ea3e`
**Status:** **Proposed specification for future researcher review/freeze. Not executed in B0, not an authorization to run experiments, and not a new fusion architecture or literature/novelty claim.** B0 made no dataset downloads, training, rescoring, or sealed-partition access; TIL-2 remains blocked.

---

## 1. Scientific Question and Qualification Target

The candidate failure mode is:

> **Additive multimodal fusion improves source prediction relative to a strong unimodal predictor but deteriorates relative to that strong unimodal predictor on an unseen target domain.**

Do **not** assume this phenomenon is universal, and do **not** assume reliability weighting or any particular remedy is novel; novelty findings and official reference repositories will be supplied by the researcher. This protocol qualifies the **problem/evidence**, not a method.

For each frozen dataset/config/role and fixed source-selected predictors:

- `f_uni` = strongest source-selected unimodal predictor from `UNI_POOL = {unimodal_a, unimodal_b}`;
- `f_add` = strongest source-selected additive predictor from `ADD_POOL = {add_indep, add_joint, add_cap}`;
- `f_int` = primary interaction-capable comparator `int_erm` (and optional secondary readouts only if separately approved);

define, using primary **unclipped group-macro NLL** (lower is better):

- `U_e = R_e(f_uni) - R_e(f_add)` — additive benefit (`>0`) or additive harm (`<0`);
- `I_e = R_e(f_add) - R_e(f_int)` — incremental interaction benefit/harm;
- `M_e = R_e(f_uni) - R_e(f_int) = U_e + I_e` — total multimodal benefit/harm relative to the selected unimodal reference;
- `L_I = I_src - I_tgt` — interaction transport loss (interpretable only if source interaction was established; separate from the additive failure mode);
- `D(f) = R_tgt(f) - R_src(f)` — absolute marginal degradation of any fixed model from source to target.

**The candidate failure mode is specifically `U_src > 0` followed by `U_tgt < 0`.** Total multimodal deterioration is a separate endpoint (`M_tgt < 0`). Report `U`, `I`, and `M` in every table and never infer one from another. Absolute `D(f) > 0` for every model on target is not sufficient evidence that fusion deteriorates relative to unimodal.

---

## 2. Dataset, Natural-Shift, and Manifest Requirements

### 2.1 Natural domain-shift environments

Qualification must be evaluated on **natural domain shifts** in which the target domain is an unseen, predeclared domain/condition, not a random row split or overlapping windows:

- HAC development resource: rotating LODO domains `human`/`animal`/`cartoon`; one measurement family (three domains are not three independent dataset families). Existing roles and limitations must remain explicit.
- HUST development resource: four speed conditions `5HZ/10HZ/20HZ/30HZ`; one measurement family. Source roles are chronological blocks of the same 18 source recordings, not independent recordings; target has one recording per class/speed. Treat natural shift as speed-condition shift; do not promote temporal-block source assessment to independent-recording generalization.
- Future approved datasets may add natural domain shifts (e.g., corpus/species/style/site/condition shifts) only after the researcher provides/approves official references and licenses. Dataset selection must not be based on observed failure-mode outcomes.

For qualification claims beyond a single development family, use at least two independent measurement families with verified feature provenance (target three where feasible). A single dataset family/one rotating LODO configuration is hypothesis-generating only. Exclude datasets with unresolved feature provenance (e.g., historical MMSA cross-lingual/cross-scale mismatch) from quantitative qualification until provenance is fully resolved.

### 2.2 Split, grouping, and target isolation

Every future evaluation must freeze a four-role split before any model fitting or scoring:

| Role | Permitted use |
|---|---|
| `source_train` | Fit all model parameters and source-train-only normalization/standardization statistics |
| `source_select` | Select comparator models, checkpoint epochs, and source-only calibration; no model parameter fitting on assessment roles |
| `source_assess` | Held-out source-domain evaluation only |
| `target_assess` | Unseen target-domain evaluation only; target labels are used only for offline assessment metrics/diagnostics after predictor freeze |

Requirements:

- Group-disjoint splits by physical recording/source participant/video/session/cluster; no overlapping temporal windows or duplicate content across roles; report group counts and group-level paired effects. HUST's single-recording per class/speed and same-recording source blocks must be reported as limitations, not hidden.
- Keep target official train unused, sealed, and inaccessible for frozen TIL protocols; no target labels may enter fitting, normalization, model/comparator selection, checkpoint selection, calibration, thresholding, feature selection, or architecture choice. Target normalization/adaptation is prohibited unless a future protocol explicitly authorizes and separates it.
- Freeze dataset identity (`dataset`, version/revision, checksums), modality definitions/preprocessing, feature dimensionality/provenance, class counts, role sample/group counts, timing/alignment limitations, exclusion logs, and all known benchmark warnings in an immutable manifest with a hash. Never commit raw data, private manifests, sample IDs, predictions, checkpoints, or credentials.

### 2.3 Required manifest fields (minimum)

Dataset ID/version/hash; license/access basis; modality A/B definitions and feature lineage (official code revision, processing, normalization, dimensions, units); natural-shift definition; split role counts and group counts; class counts per role; grouping rule and known duplicate/overlap clusters; timing/synchronization status and known flaws; target official train seal status; predeclared limitations; frozen code/config/environment hashes; budget and authorized access scope.

---

## 3. Reference Predictors, Strong Additive Baselines, and Calibration Controls

### 3.1 Unimodal reference predictors

Report both `unimodal_a` and `unimodal_b` individually and the source-selected `f_uni` on both `source_assess` and `target_assess`. Include:

- source-only normalization and source-only model selection;
- per-modality performance/calibration diagnostics so a degenerate/near-chance modality is visible (do not treat a weak modality as meaningful complementarity);
- optionally, a per-role **diagnostic** best-unimodal oracle (best of A/B chosen on that assessment role) for descriptive bounds, explicitly labeled non-deployable and never used for selection or qualification claims.

### 3.2 Strong additive baselines

The primary additive comparison must be the `source_select`-selected predictor from the full approved pool, not a single capacity-bottlenecked variant:

- `add_indep`: sum of separately trained unimodal MLP logits; report per-branch checkpoint selection and parameter count;
- `add_joint`: jointly trained additive model (`g_A(A)+g_B(B)+bias`) on the common budget;
- `add_cap`: jointly trained additive model deterministically capacity-matched to `int_erm` within `capacity_tol <= 0.05` (report hidden width, parameter count, and relative difference);
- `f_add = argmin_{m ∈ ADD_POOL} R_{source_select}(m)` by stable unclipped group-macro NLL, with deterministic tie-break. Report all pool members, parameter counts, and selection counts; never report only `add_cap` vs `int_erm`.
- Report optimization/selection parity: same seeds, epochs, optimizer/loss family, source-only normalization, source_select checkpoint selection, no target tuning. If `f_add` has more parameters than `int_erm`, state it; interaction claims must survive comparison against the larger strong additive baseline.
- The current approved baseline code is `acmmm/til/baselines/models_v3p.py` (unclipped checkpoint selection, approved-only families, no MRO). Any future baseline beyond these families requires separate approval; this B0 protocol does not design a new architecture.

### 3.3 Calibration controls and metric set

All models in the comparison grid must be evaluated with source-only calibration controls:

- **Primary:** unclipped group-macro NLL (float64 log-sum-exp; no `EPS=1e-7` clipping). Retain clipped NLL only as a compatibility sensitivity.
- **Secondary:** micro/class-balanced unclipped NLL, balanced accuracy (`bAcc`), macro-F1, multiclass Brier score (group-macro and micro), and 15-bin ECE raw/temperature-scaled where persisted.
- **Source-only temperature scaling:** fit one scalar `T=exp(logT)` per config/seed/model/interface on `source_select` unclipped micro NLL with `logT ∈ [-3,3]` bounded optimization; apply the fixed `T` to source/target assessment without target tuning. Persist `T`, objective optimum vs `T=1`/bounds, boundary-hit flag (`|logT|>=2.99`), near-flat flag, and temp-scaled metrics. Report the fraction of boundary/flat fits; do not interpret unstable temperature-scaled signs as substantive mechanism.
- **Calibration vs discrimination:** bAcc/macro-F1 are invariant to temperature scaling while NLL/Brier/ECE change; report both raw and temp-scaled results and treat calibration as an alternative explanation to be tested, not a correction applied to target labels.

---

## 4. Natural-Shift Evaluation Protocol

1. **Freeze before scoring:** dataset manifest, splits, group IDs, code/model/config hashes, seed list (at least 5 seeds; more if feasible), comparator pools, normalization, optimizer, primary/secondary metrics, calibration procedure, diagnostic definitions, thresholds, decision rules, and budgets. Do not change thresholds, pools, or domains after observing results.
2. **Fit once per seed/config:** fit on `source_train`, select checkpoint/comparator/temperature on `source_select`; freeze all predictors; predict `source_assess` and `target_assess` without target labels entering selection. Report per-seed and group-paired arrays.
3. **Report all domains/configs/seeds:** no favorable-domain or favorable-seed selection; domain counts are not dataset-family counts; report means, SDs, seed ranges, positive seed counts, group-paired mean/SD/SE/positive fractions, and uncertainty.
4. **Candidate failure-mode classification (provisional defaults; researcher must freeze before execution):**
   - source additive benefit: `mean U_src >= δ_U` and positive in `>=4/5` seeds and specified group fraction; use provisional `δ_U=0.02` NLL from the existing TIL contract unless researcher chooses otherwise before freeze;
   - target additive deterioration: `mean U_tgt <= -δ_U` with consistent negative seed/group sign; **separately** report whether total multimodal `M_tgt <= -δ_M` and whether interaction `I_tgt` offsets or causes it;
   - report effect sizes with paired group/seed uncertainty and avoid calling a sign flips/CI-crossing result established;
   - qualification outcomes must include at least: **qualified candidate failure mode**, **additive deterioration observed but total multimodal not (or vice versa)**, **not established / mixed / inconclusive**, and **blocked** (provenance, leakage, fidelity, or resource failure). Explicitly distinguish “not established” from “evidence of absence.”

---

## 5. Controlled Modality-Degradation Protocol

Natural shifts entangle reliability, priors, and representation changes. Add a **predeclared paired controlled degradation suite** that varies modality reliability without changing labels, source/target roles, or model parameters:

- **Fit clean models once** on source roles under the frozen protocol; freeze all weights, normalization, comparators, and source-only temperatures before evaluating degraded inputs. No retraining on degraded data, no selection of degradation severity by outcomes, and no target-based tuning.
- **Apply degradation only to evaluation inputs** (`source_assess` and `target_assess` separately, and optionally a predeclared clean-source control set): same samples, same labels, paired clean/degraded evaluation; preserve role boundaries. Do not corrupt `source_train`/`source_select` for fitting.
- **Operators and grid (provisional; freeze exact definitions before execution):**
  - modality-specific additive noise at predeclared SNR levels, standardized using `source_train` feature scales (feature-space) or documented signal-level perturbations (raw/feature-appropriate);
  - temporal/frequency masking or block dropout at predeclared severity fractions (for feature vectors or temporal maps, respecting native support);
  - amplitude scaling/attenuation and modality-specific channel/feature dropout;
  - modality corruption/random permutation or source-mean replacement (zero after standardization) as a reliability-collapse endpoint;
  - asymmetric schedules: degrade modality A only, modality B only, and both across severity levels. Match severity grids across modalities where dimensional/interface differences allow; otherwise predefine per-dataset conversion rules and report them.
  - fixed deterministic seeds for each degradation draw; report paired per-sample deltas and seed/group uncertainty; no degradation-dependent retuning.
- For every degradation cell, report `R_uni_A`, `R_uni_B`, `R_add`, `R_int`, `U`, `I`, `M` (raw and source-only temp-scaled), Brier, bAcc, ECE where available, and whether additive deterioration appears as reliability drops. This tests whether the failure mode expected from changing modality reliability is reproducible under controlled conditions and provides a reference signature against which natural-shift degradation can be compared.

Control caveat: controlled feature perturbations induce both reliability loss and covariate shift; the protocol therefore compares the **pattern across paired clean/degraded curves** and uses calibration/prior/representation diagnostics below rather than claiming a single degradation operator identifies a unique causal mechanism.

---

## 6. Evidence Required to Distinguish Alternative Explanations

The following matrix is mandatory reporting for any future qualification claim. For each candidate explanation, collect the listed evidence and evaluate whether it explains the observed `U/I/M` pattern better than modality reliability change.

| Explanation | Observable signature / evidence required | Required controls & diagnostics | Discriminating interpretation |
|---|---|---|---|
| **Modality reliability changes** | Degradation-response curves for A-only, B-only, and both; paired clean→degraded changes in `U/I/M`; unimodal risk trajectories; whether source additive benefit turns into target/additive deterioration specifically when one modality becomes unreliable; compare natural target shift signature to controlled reliability curves | Fit clean models once; identical degradation grid across roles; source-only calibration; report raw NLL/Brier/bAcc and temp-scaled; do not retrain/select on degraded data; report exact operator/severity/seed | If a modality-specific reliability pattern reproduces the target direction and magnitude across seeds/domains, and alternative controls (calibration/prior/representation) do not explain it, evidence supports reliability change. Conversely, if controlled reliability changes do not produce the pattern or natural harm persists without matching reliability signature, do not attribute to reliability alone. |
| **Calibration errors** | Raw vs source-only temperature-scaled NLL/Brier/ECE/reliability diagrams; ECE bin counts/confidence-accuracy gaps; NLL−temp NLL gap; calibration vs discrimination separation (bAcc/macro-F1 invariant; per-class calibration); source_select vs assessment calibration; boundary/flat temperature flags | Fit `T` only on `source_select`, bounded `logT∈[-3,3]`; never target-recalibrate for selection; report proportions at bounds; evaluate whether sign of `U/I/M` and magnitude/ordering persist across raw and calibrated metrics; report Brier as proper score alongside NLL | If target deterioration is concentrated in miscalibration (raw vs temp NLL/Brier/ECE improvement, confidence-accuracy gap) while discrimination/relative rankings and calibrated risks preserve conclusions, classify as calibration error rather than reliability shift. If harm persists after source-only calibration and in discrimination/Brier, calibration alone is insufficient. Unbounded/unstable HUST temperatures at bounds must be reported as calibration-control limitation, not hidden. |
| **Class-prior shifts** | Target class marginal vs source class marginal (offline diagnostic only); per-class recall/NLL and confusion structure; class-balanced NLL; source class-conditional risks reweighted to target prior; accuracy vs bAcc divergence; source-prior vs target-prior risk decomposition; confidence/intercept shifts conditional on class | Report class-balanced NLL, macro recall/F1, per-class NLL/ECE; compute prior-adjusted risk using source-fitted class-conditional metrics without using target labels for selection; optionally predeclared controlled prior-resampling/reweighting evaluation on held-out assessment (labels only for offline diagnostic); compare pure label-shift synthetic/analytic check if needed | If absolute target degradation and `U/I/M` differences are explained by changed class frequencies (e.g., balanced/class-conditional risks and prior-reweighted source risks account for effect; accuracy shifts align with prevalence while bAcc stable), classify as prior shift. If class-balanced/class-conditional deterioration persists under matched priors, prior shift is not the explanation. |
| **Representation incompatibility** | Label-free feature distribution/shift diagnostics between source/target (per-modality mean/covariance/variance shifts, nearest-neighbor/energy/MMD-style overlap, classifier two-sample separability/A-distance, subspace/rank or drift summaries), feature-scale/provenance audit, per-modality unimodal target degradation and calibration shifts; compare natural shift to controlled feature degradation; check unresolved cross-lingual/cross-scale mismatch | Compute label-free drift diagnostics in a frozen, predeclared way; no target normalization/adaptation for primary models; report feature provenance/identity audit; compare source vs target feature distributions across roles and class-conditional distributions (labels offline only for diagnostic); evaluate whether representation drift explains risk beyond calibration/prior and controlled reliability | If strong source-target feature incompatibility is present and shows up as modality-specific unimodal degradation/interaction failure even after calibration and prior controls, and cannot be reproduced by controlled reliability changes alone, classify as representation incompatibility. If feature-provenance mismatch is unresolved (e.g., incompatible audio scale/language), block qualification rather than interpreting as reliability/remedy need. |
| **Finite-sample estimation error** | Per-seed and per-group paired differences; seed SD/SE/range/positive counts; group-level SD/SE/positive fraction; cluster/participant bootstrap confidence intervals; sample/group counts and effective information per class/domain; sensitivity to seed list/split; replication across independent families; predeclared power/precision assessment | Freeze seeds, analysis unit (group/participant), thresholds, and multiplicity/aggregation before scoring; report all seeds/groups; use group-clustered paired bootstrap CIs (not IID window resampling); avoid interpreting single-seed or singleton-group effects; repeat with independent predeclared source splits/domains and independent families | If effect is small relative to seed/group variability, sign is unstable across seeds/groups, CI crosses the predeclared material threshold/zero, or it does not replicate in an independent family, classify as not established / estimation-limited. A large, seed/group-consistent, replicated effect with CI excluding immateriality supports a substantive failure-mode claim; absence of significance alone is not proof of absence. |

Additional mandatory separations:

- **`I/L_I` confusion:** interaction transport loss `L_I` and `I_src` thresholds are separate from `U_src/U_tgt`; do not use `L_I` as evidence of additive deterioration or vice versa.
- **Temporal/synchronization shift:** timing mismatches (e.g., HAC 24-fps assumption, native grid non-correspondence, HUST block difference) must be reported as benchmark limitations and included in natural-shift sensitivity checks; do not silently repair timing in a way that changes the task without a separate protocol.
- **Dataset-family independence:** multiple domains/configs from one family count as one family; group/family-level aggregation and predeclared replication are required before broad claims.

---

## 7. Verification, Persistence, and Stop Conditions

Before any future scoring run:

1. Freeze a versioned pre-score protocol and hashes of code/config/manifest/features; record official reference revisions and deviations.
2. Implement fail-closed tests for wrong role/cache/seed/feature/model-state identity, duplicate/missing artifacts, non-finite logits/metrics, out-of-bound labels/temperature, target-label leakage into normalization/selection/calibration, and corrupted receipts; independently replay metrics/decompositions/selection/calibration/contrasts in float64 with zero production model/selection imports where feasible.
3. Persist private per-seed/per-group/per-class metrics, logits, temperature diagnostics, calibration bins, degradation grids, priors/feature-drift diagnostics, provenance receipts, and state hashes outside Git; keep public-safe aggregates only in Git. Never commit raw/private data, manifests, sample IDs, predictions, checkpoints, or credentials.
4. Run verification after every implementation or contract change; if a check fails or results deviate, use `$systematic-debugging` to find root cause before fixes; use `$verification-before-completion` before status claims. Do not silently modify methodology or proceed past a failed gate.
5. Stop and report `BLOCKED` on unresolved provenance, leakage, official-fidelity or resource violations; do not tune to recover a desired outcome.

**B0 boundary:** This document specifies future qualification only. No new dataset processing, training, assessment scoring, architecture development, literature review, or TIL-2 work is authorized by B0. Stop after B0 and await explicit researcher approval/freeze of any subsequent protocol.
