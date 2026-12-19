# B1A Prospective B1B Problem-Qualification Protocol (Proposed, Not Authorized)

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Verified B1A Start HEAD:** `f71792d4c15945aea1bb48150238cf63c884e189`
**Status:** **PROPOSED PROTOCOL SPECIFICATION FOR RESEARCHER REVIEW/FREEZE. NOT EXECUTED. NOT AN AUTHORIZATION TO LAUNCH B1B OR B2.** B1A performs no dataset/checkpoint downloads, no feature extraction/training, no assessment scoring/rescoring, no sealed-partition access, and no architecture implementation. `TIL-2` remains blocked.

---

## 1. Purpose, Scope, and Separation from Method Development

This protocol specifies how a future B1B **problem-qualification** stage should prospectively test whether the candidate failure mode is material, reproducible across independent dataset families, and distinguishable from alternative explanations, before any method-development stage (B2). It refines the B0 specification into freeze-ready rules but deliberately does **not** authorize execution.

**Core candidate question (empirical, not a novelty claim):** For frozen source-only strong unimodal/additive predictors under natural domain shift, does additive multimodal fusion show material source additive benefit followed by material target additive deterioration (`U_src ≥ δ_U` then `U_tgt ≤ -δ_U`), and is target additive deterioration distinct from total multimodal deterioration (`M_tgt`) and controlled modality-degradation signatures?

**Explicit non-assumptions:**

- Do not assume negative transfer is universal.
- Do not assume additive-only fusion is optimal.
- Do not assume modality-reliability change is the established cause of harm.
- Do not assume adaptive/reliability/uncertainty/risk-constrained fusion is novel; B1A literature review identifies extensive prior work (see `B1A_NOVELTY_MATRIX.md`).
- B0 is not a method contribution and does not justify B2 without researcher revision.
- No new architecture or candidate method implementation is in B1B scope. B1B may evaluate only the approved comparator baseline grid and predeclared existing remedy controls explicitly authorized under a future contract.

**B1A final decision:** `NOVELTY OR BENCHMARK REVISION REQUIRED`. This protocol is therefore **conditional documentation** of what a revised B1B would need if the researcher authorizes benchmark/problem revision; it must not be executed as-is.

---

## 2. Target-Information Taxonomy and Claim Boundaries

Every method/model/remedy evaluated in a future protocol must be assigned one and only one target-information regime before scoring. Target labels are **never** used for fitting, normalization, comparator/checkpoint selection, calibration/thresholding, architecture choice, or feature selection; they are used only for offline assessment metrics/diagnostics after predictors are frozen, except in the explicitly non-deployable oracle diagnostic.

| Regime | Target inputs allowed before/at inference | Target labels allowed | Permitted claim | Mandatory disclosure / controls |
|---|---|---|---|---|
| **Source-only domain generalization (DG)** — primary B0-compatible regime | **None** in training, normalization, model/comparator selection, calibration, thresholds, or feature statistics. Only source_train/source_select enter fitting/selection. Target inputs are read only for frozen-model evaluation metrics. | Offline target assessment labels only after full predictor/temperature freeze; never loading target official train. | “Under source-only training/selection, frozen model X has target risk …” | No target feature normalization/adaptation; source_train-only normalization; source_select-only selection/calibration; target labels flipped test must not change fitted states/selections/predictions. |
| **Unsupervised domain adaptation (UDA)** | Target unlabeled inputs may enter adaptation/training/representation alignment (transductive vs inductive must be predeclared: whether target_assess unlabeled data are used during adaptation vs a separate unlabeled target pool). | Offline target assessment labels only after adaptation/selection freeze; never for adaptation, model selection, or calibration. | “With predeclared target-unlabeled access (transductive/inductive), adapted model X …” | Must report exact target split/inputs used, target-information budget, adaptation loss/objective, no target-label leakage, and cannot be compared as if source-only DG. Separate UDA arm from DG results. |
| **Test-time adaptation (TTA)** | Target unlabeled test stream/samples at inference; per-sample, batch, or online state update as predeclared. | No target labels; no offline target-label adaptation/selection. | “With predeclared test-time stream access and reset/order policy, model X …” | Must predeclare stream construction/order, batch size, state reset/update, transductive per-sample vs batch behavior, no test-label/checkpoint/threshold tuning; report stability and failure modes. Separate from source-only DG and UDA. |
| **Target-supervised oracle diagnostic (non-deployable)** | Target inputs and labels allowed only for descriptive upper-bound/error analysis, never for selection/claims of deployable method. | Offline diagnostic only; not deployable. | Clearly labeled “oracle diagnostic bound; not a deployable predictor.” | Never used in comparator/method selection, thresholding, or primary qualification claims; report only as descriptive context if authorized. |

**Rule:** Any candidate method requiring target unlabeled data must be evaluated in its declared UDA/TTA arm with matched information budget and compared against source-only strong baselines at the same regime. A source-only-DG claim cannot be rescued by target recalibration or target normalization.

---

## 3. Prespecified Research Questions and Falsifiable Hypotheses

For each predeclared dataset family, natural-shift configuration, frozen interface, and source-selected predictor tuple `(f_uni, f_add, f_int)`:

- **RQ1 (source additive benefit).** Is `f_add` better than `f_uni` on `source_assess` by material unclipped group-macro NLL (`U_src ≥ δ_U`)?
- **RQ2 (target additive deterioration).** Does this source-selected additive advantage reverse materially on the predeclared target domain (`U_tgt ≤ -δ_U`)?
- **RQ3 (total multimodal deterioration).** Is total multimodal harm `M_tgt = U_tgt + I_tgt ≤ -δ_M` observed separately, and does `I_tgt` offset or cause it?
- **RQ4 (alternative explanations).** Do calibration, class-prior shift, representation/interface incompatibility, or finite-sample/selection variability plausibly explain or remove the observed pattern?
- **RQ5 (controlled degradation signature).** Do predeclared modality-specific degradation curves reproduce a reliability-associated harm signature across source/target and families, and is the natural-shift signature distinguishable from it given perturbation caveats?
- **RQ6 (existing remedy sensitivity — separately authorized only).** If predeclared existing remedy controls are authorized, do they remove or shift the failure mode under matched source-only/target-information budgets without hidden target-label use?

**Falsifiable hypotheses:** The protocol must state before scoring which outcomes would falsify (a) universal negative transfer, (b) additive-only optimality, (c) a reliability-causation claim, and (d) any candidate method’s claimed benefit. Specifically, finding target additive benefit in a predeclared family/config, or observing no material TAD under the frozen criterion, falsifies a universal-TAD claim. Failure of natural-shift TAD to replicate across independent families falsifies a broad cross-family claim. Failure of controlled degradation to produce the predicted signature, or persistence of harm after alternative-explanation controls, constrains the reliability-causation interpretation.

---

## 4. Dataset-Family Panel and Gates

### 4.1 Proposed panel (conditional; no acquisition authorized)

- **Development/sensitivity anchors:** HAC and HUST (existing private read-only artifacts), retained with explicit limitations; they are two development families and **not** independent confirmation.
- **New independent candidate families:** CREMA-D, AVE, FakeAVCeleb, each conditional on all gates below; these carry the independent-family burden.
- **Secondary scale-up only:** EPIC-KITCHENS-100, deferred unless a separately approved manifest/license/cost plan supports a constrained feature-subset study.
- **Do not count** multiple HAC interfaces (`R00/R10/R01/R11`), HAC LODO configs, HUST speed folds, seeds, or model variants as independent dataset families.

### 4.2 Mandatory per-family gates before any scoring

1. **License/access/institutional gate:** exact provider terms and permitted research use/derived features confirmed; request/DUA/institutional approvals completed; no restricted raw media or IDs committed.
2. **Provider manifest/cost gate:** official URLs/revisions, file counts/sizes/checksums, and measured transfer/storage/wall-clock plan frozen and inside an explicitly approved future resource cap. Stop if size/license/external-access preconditions fail.
3. **Natural-shift definition gate:** predeclare the natural target domain/condition and justify why it is not a random row split or overlapping window. For CREMA-D/AVE, if a defensible natural-shift stratum is not established from complete metadata/source grouping, classify strict natural-shift evidence as **not established** and use the family only for actor/group/controlled-degradation generalization (separate endpoint, not silently promoted to natural shift). For FakeAVCeleb, explicitly frame natural shift as real-vs-fake/cross-forgery-method/cell shift, not general natural-environment shift.
4. **Leakage/grouping gate:** four roles (`source_train`, `source_select`, `source_assess`, `target_assess`) frozen before fitting; group-disjoint by physical recording/actor/identity/source/video/participant/session; audit duplicates/near-duplicates/source URLs/AudioSet IDs/same-actor clips/identity swaps; report role/group/class counts and exclusions; seal target official train. Any unresolved identity/actor/YouTube leakage blocks scoring.
5. **Feature/modality provenance gate:** modality definitions, native sampling/timing, preprocessing, frozen official/pretrained extractor revision/checkpoint hash, dimensionality, units, normalization source, and known timing/alignment limitations frozen in a manifest hash. Unresolved cross-language/cross-scale/feature provenance blocks qualification.
6. **Official baseline fidelity gate:** where an “official benchmark” baseline is claimed, execute/audit the official recipe or explicitly label the project protocol. HUST cannot be described as exact official recipe reproduction until `train_HUST_EMR.py` recipe/optimizer/random split is separately executed and verified; HAC official ERM remains single-seed/shim/protocol-distinct from frozen TIL and published multi-trial context. New-family feature pipelines must be frozen and verified, not tuned on target.
7. **Power/precision and resource gate:** report available group/class counts and projected uncertainty before scoring; if target groups are too few (e.g., HUST six target groups), predeclare that inference will be group-clustered/descriptive and that null/wide intervals mean inconclusive rather than established. Freeze compute/seed budget in the approved contract.

---

## 5. Role Construction, Normalization, Selection, and Calibration

### 5.1 Four-role split and target isolation

| Role | Permitted use |
|---|---|
| `source_train` | Fit all model parameters; compute source-only normalization statistics (feature mean/std floor as approved code defines); never fit target statistics. |
| `source_select` | Select checkpoints/epochs, comparator pool members, and source-only calibration temperature; no model-parameter fitting on assessment roles; target never enters. |
| `source_assess` | Held-out source-domain evaluation only. |
| `target_assess` | Unseen target-domain evaluation only; labels used only for offline assessment metrics/diagnostics after complete predictor/comparator/temperature freeze. |

Group-disjoint physical/recording/identity rules must be documented per family; no overlapping temporal windows or duplicate content across roles. Target official train rows are sealed and excluded from frozen manifests; verify they are never loaded. Report group counts, class counts per role, and known benchmark warnings in an immutable public-safe manifest/hash (private IDs/paths stay outside Git).

### 5.2 Feature normalization and comparator pools

- **Normalization:** compute feature mean/std only on `source_train`; apply fixed statistics to `source_select`, `source_assess`, `target_assess`, and evaluation-only degraded inputs. Never use target/source_assess statistics. Verify by behavioral tests (mutating assessment features/labels must not change fitted states, normalization stats, comparator selections, or source_select predictions except deterministic evaluation response to changed inputs).
- **Unimodal pool (`UNI_POOL`):** `{unimodal_a, unimodal_b}` — separately trained modality-specific reference predictors. Report both individually on source and target; do not hide a degenerate/near-chance modality. A per-role best-unimodal oracle is optional only as a clearly non-deployable descriptive bound, never for selection/qualification claims.
- **Strong additive pool (`ADD_POOL`):** `{add_indep, add_joint, add_cap}`:
  - `add_indep`: sum of separately trained unimodal branch logits, each branch with its own checkpoint selection; report that selection degrees of freedom;
  - `add_joint`: jointly trained additive logit branches `g_A(A)+g_B(B)+bias` on common budget;
  - `add_cap`: jointly trained additive model deterministically capacity-matched to `int_erm` within `capacity_tol ≤ 0.05`; report hidden width, parameter counts, relative difference.
- **Interaction reference:** `int_erm` is the primary fixed interaction-capable comparator; do not select `int_erm` on assessment outcomes, and report optional secondary interaction readouts only if separately approved. Never report only `add_cap` vs `int_erm` or only one additive variant; the primary additive baseline is the `source_select`-selected `f_add` from the full pool.
- **Comparator selection:** choose `f_uni` and `f_add` strictly on `source_select` stable unclipped group-macro NLL with deterministic tie-break; report per-member source_select/source_assess/target_assess metrics, selection counts, parameter counts, and optimization/early-stopping parity. `selected_add` may exceed `int_erm` capacity; report this explicitly. Use versioned approved-only fitter rules (no historical residual-add_cap defect, no unapproved MRO training; unclipped checkpoint selection); historical B0 results are not rerun/modified by this protocol.
- **Optimization parity:** same seeds, epochs, optimizer/loss family, source-only normalization, source-select checkpoint selection, no target tuning across comparable families; document any unavoidable differences for `add_indep` branch early stopping. No architecture/dropout/augmentation changes within the primary comparator grid.

### 5.3 Source-only calibration control

- Fit one scalar temperature `T=exp(logT)` per config/seed/model/interface only on `source_select` unclipped micro NLL with bounded `logT ∈ [-3,3]` (bounded scalar optimizer) and apply the fixed `T` unchanged to source/target assessment. Persist `T`, `logT`, objective optimum vs `T=1`/bounds, boundary-hit flag (`|logT| ≥ 2.99`), near-flat flag, calibration bin counts, and temp-scaled metrics. **No target recalibration** and no selecting temperature on target.
- Report raw unclipped primary NLL separately from temp-scaled sensitivity; do not interpret boundary-hit/unstable temperature-induced sign changes as substantive mechanism. The primary failure-mode decision uses raw unclipped group-macro NLL; temp scaling is a calibration diagnostic/control. Report fraction of boundary/near-flat fits per family/model (recall HUST historical near-ceiling instability: 30/160 saved temps at `T≈0.049787` in B0 evidence).
- Because ECE was not persisted for TIL-1P/HUST in B0, a future protocol must predeclare ECE/reliability-diagram computation from saved logits (offline, before sealing) for all selected predictors, or explicitly state its absence; do not claim post hoc ECE evidence where unavailable.

---

## 6. Metric Set and Uncertainty Protocol

### 6.1 Metrics

| Tier | Metric | Role |
|---|---|---|
| **Primary** | Unclipped **group-macro NLL** (float64 log-sum-exp; no `EPS=1e-7` clipping), computed as unweighted mean over unique groups of mean per-observation NLL | Primary qualification endpoint for `R_e`, `U_e`, `I_e`, `M_e`; lower is better. Decomposition identity `M_e=U_e+I_e` verified to `≤1e-12`. |
| **Secondary proper scores** | Micro/class-balanced unclipped NLL; multiclass Brier score (group-macro and micro); raw and source-only temp-scaled NLL/Brier | Sensitivity/robustness to weighting and calibration; class-balanced/prior diagnostics. |
| **Discrimination** | Balanced accuracy (`bAcc`), macro-F1; optionally per-class recall/precision/confusion diagnostics | Invariant to temperature scaling; separates discrimination from calibration; class-imbalance/prior awareness. |
| **Calibration** | 15-bin ECE (raw and temp-scaled), reliability diagrams, `NLL - NLL_temp` gap, ECE bin counts/confidence-accuracy gaps, calibration by role and selected predictor | Calibration alternative explanation and control; only claim when persisted/computed under frozen protocol. |
| **Secondary task metrics** | For binary authenticity or event tasks, task-appropriate metrics (e.g., per-class NLL/Brier/bAcc/macro-F1/recall); predeclare any AUROC/AUPRC or per-cell metrics if used, never replace primary NLL post hoc | Keep cross-family comparison transparent without switching endpoint after results. |
| **Decomposition/diagnostic** | `U_e`, `I_e`, `M_e`, `L_I=I_src-I_tgt` (descriptive only if source interaction established), absolute `D(f)=R_tgt(f)-R_src(f)`; calibration/drift/prior diagnostics | Separate phenomena; never infer one from another; no causal claim from predictive decomposition alone. |

**Clipping compatibility:** clipped historical NLL (`EPS=1e-7`, capped extreme loss) may be retained only as a clearly labeled backward-compatibility sensitivity, never as primary endpoint. Report all important raw/temp-scaled pairs, including cases where temp scaling flips sign/magnitude.

### 6.2 Seeds, groups, and group-clustered uncertainty

- **Seeds:** freeze a minimum of **5 model seeds** per family/config/interface (more if approved/power permits); report every seed, per-seed mean/SD/range and direction counts; no best-seed selection. Seeds are repeated fits, **not** independent dataset families.
- **Groups:** freeze the physical group/recording/actor/identity cluster unit; compute paired group-level differences for each seed and summaries over seeds; report group counts, paired mean/SD/SE, positive/negative fractions, and group-clustered paired bootstrap 95% confidence intervals (resampling groups, not IID windows/samples). For hierarchical data, predeclare family/domain/group aggregation and multi-seed summary (e.g., seed-level paired differences summarized over seeds with group-cluster bootstrap); never treat windows as independent when group effects dominate.
- **Small-group caveat:** HUST has six target groups; family/domain-level general claims cannot be supported by HUST alone. If group count/power is insufficient, report precision limits and classify as inconclusive/not established rather than significance-hunting.
- **Multiplicity/transparency:** report all predeclared domains/configs/seeds/metrics; no favorable-subset selection. Predeclare primary versus secondary endpoints and whether family-level claims require replication across ≥2 independent families (target ≥3). Domain counts/interfaces/seeds are not family counts. Avoid binary “significant/not significant” claims; emphasize effect sizes, paired intervals, materiality, and replication.
- **Power/precision:** before scoring, document projected group/seed precision based on available metadata or variance-only planning (without examining target outcome contrasts in a way that tunes thresholds). If data are used for planning, only outcome-blind variance estimation is allowed; thresholds/rules remain frozen.

---

## 7. Natural-Shift Evaluation Protocol

1. **Freeze before fitting/scoring:** panel manifest, version/checksums, licenses, role assignments/grouping, natural-shift definitions, modality/features, seeds, comparator/augmentation/remedy list, primary/secondary metrics, calibration procedure, diagnostics, effect thresholds, uncertainty rules, multiplicity/aggregation, budgets, and stop conditions. Record protocol/code/config/feature/manifest hashes.
2. **Role isolation:** fit/select/temperature only on `source_train`/`source_select`; verify target official train never loaded; verify target-label flips cannot alter fitted parameters, normalization, comparator selection, temperature, or predictions; verify source-only normalization stats by replay.
3. **Evaluate all predeclared configurations/domains/seeds:** report every `R_uni_a`, `R_uni_b`, `R_uni`, `R_add` (pool members), `R_int`, `U`, `I`, `M`, raw and source-only temp-scaled, secondary metrics, group-level paired summaries, and seed/group uncertainty. Never choose favorable domain/seed/interface after seeing results.
4. **Interaction and transport:** interaction screening remains separate; `L_I` only descriptive if source interaction was established. Do not use `L_I` as evidence of additive TAD or vice versa. Historical B0 interaction decisions remain preserved.
5. **official-benchmark fidelity:** if any official MMDG recipe comparison is reported, run exact approved official pipeline/split under separate audit or label as non-official project protocol; never mix official combined target test+train accuracy with frozen target_test-only protocol.
6. **Stop conditions:** block/report `BLOCKED` on provenance, leakage, license, identity, official-fidelity, or resource failure; do not tune to recover a desired result.

---

## 8. Controlled Modality-Degradation Suite

Natural shifts entangle reliability, priors, representation, and task/domain changes. The controlled suite must be **predeclared and paired**:

1. **Fit clean models once** on source roles under the frozen protocol; freeze weights, normalization, comparator pools, source-only temperatures, and all thresholds before any degraded-input evaluation. **No retraining on degraded data and no selecting severity/models on degraded outcomes.**
2. **Apply perturbations only to evaluation inputs** (`source_assess` and `target_assess`, and optionally a predeclared clean-source control subset), preserving same samples, labels, role boundaries, and model parameters; keep `source_train`/`source_select` clean for fitting. Report paired clean→degraded per-group/per-sample deltas.
3. **Operators and severity grid (exact definitions/levels must be frozen before execution):**
   - modality-specific additive Gaussian noise at predeclared SNR levels, standardized using `source_train` feature scales (or documented signal-level perturbations if raw-input arms are separately approved);
   - temporal/frequency masking or block dropout at predeclared severity fractions, respecting native support/interfaces;
   - amplitude attenuation/scaling and modality-specific channel/feature dropout;
   - reliability-collapse endpoints: random permutation or source-mean/zero replacement of a modality after source-only standardization;
   - **asymmetric schedules:** degrade modality A only, modality B only, and both; match severity grids across modalities where dimensional/interface differences allow, otherwise predeclare conversion rules and report them;
   - deterministic degradation draws/seeds per cell; report all predeclared cells; no degradation-dependent retuning.
4. **Report** `R_uni_A`, `R_uni_B`, `R_add`, `R_int`, `U`, `I`, `M` (raw and temp-scaled), Brier, bAcc, macro-F1, ECE where frozen, and paired clean/degraded curves for every cell; include group/seed uncertainty and model/parameter counts.
5. **Causal caveat:** perturbation induces both reliability loss and covariate/representation shift. Treat paired curves as a **signature test**, not unique causal identification. A natural-shift target direction/magnitude must be compared to controlled curves alongside calibration/prior/representation/finite-sample diagnostics before any reliability interpretation; if controlled degradation does not reproduce the pattern or natural harm persists without matching reliability signature, do not attribute to reliability alone.

---

## 9. Alternative-Explanation Controls and Diagnostics

Mandatory reporting for every future qualification claim (refines B0 §6; all diagnostics must be predeclared and persisted offline):

| Explanation | Observable signature / evidence required | Required controls/diagnostics | Discriminating interpretation |
|---|---|---|---|
| **Modality reliability change** | Degradation-response curves for A-only/B-only/both; paired clean→degraded changes in `U/I/M`; unimodal risk trajectories; compare natural target signature to controlled curves | Clean-fit-once paired suite; identical grid across roles; source-only calibration; raw/temp NLL/Brier/bAcc/ECE; report exact operators/severity/seeds | Supported if modality-specific reliability pattern reproduces target direction/magnitude across seeds/domains/families and alternatives do not explain it; if not reproduced or harm persists without matching signature, reliability attribution unsupported. |
| **Calibration error** | Raw vs source-only temp-scaled NLL/Brier/ECE/reliability diagrams; ECE bins/confidence-accuracy gaps; NLL−temp gap; bAcc/macro-F1 invariance; per-class calibration; boundary/near-flat temperature flags | Fit bounded `T` only on `source_select`; no target recalibration; report raw/temp signs/rankings and boundary fractions; Brier as proper score | Calibration error is insufficient if harm persists in calibrated metrics and discrimination/Brier; if target deterioration concentrates in miscalibration and calibrated rankings erase harm, classify calibration-associated. Unstable/bounded temps are a limitation, not a fix. |
| **Class-prior shift** | Target class marginals vs source (offline only); per-class recall/NLL/confusion; class-balanced NLL; source class-conditional risks reweighted to target prior; accuracy vs bAcc divergence; source/target prior decomposition | Report balanced/class-conditional metrics; prior-reweighted risk using source-fitted class-conditional metrics without target-label selection; optionally predeclared label-shift analytic check/resampling diagnostic offline | If absolute/relative differences track changed class frequencies and balanced/class-conditional/prior-reweighted risks account for effect, classify prior-associated; if class-balanced/class-conditional harm persists at matched priors, prior shift alone insufficient. |
| **Representation incompatibility** | Label-free feature-shift diagnostics between source/target per modality (mean/covariance/variance shifts, subspace/rank, energy/MMD-style overlap, classifier two-sample separability/A-distance as predeclared); feature provenance/scale audit; unimodal target degradation/calibration shifts; compare natural to controlled feature degradation | Frozen predeclared drift metrics; no target normalization/adaptation for primary models; report provenance/identity audit; class-conditional drift offline labels only for diagnostic | If strong source-target feature incompatibility shows modality-specific unimodal degradation/interaction failure even after calibration/prior controls and is not explained by controlled reliability alone, classify representation-associated. Unresolved feature provenance blocks rather than explains. |
| **Finite-sample estimation/selection error** | Per-seed/group paired differences; seed SD/SE/range/positive counts; group SD/SE/positive fraction; group-clustered bootstrap CIs; role/group/class counts/effective information; sensitivity to predeclared seed/split; replication across independent families | Freeze seeds/analysis unit/thresholds/multiplicity before scoring; report all seeds/groups; group-clustered paired bootstrap (not IID windows); replicate in independent predeclared families/domains | If effect is small relative to seed/group variability, sign unstable, CI crosses zero/material threshold, or fails independent-family replication, classify not established/estimation-limited. Large, seed/group-consistent replicated effect supports substantive claim; absence of significance alone is not proof of absence. |

**Additional mandatory separations:**

- `I_src`/`L_I` and interaction qualification are separate from `U_src`/`U_tgt`; do not reinterpret historical negative interaction results.
- Report absolute `D(f)` separately from `U/I/M`.
- Timing/synchronization limitations (HAC 24-fps/native grid mismatch; HUST block alignment; any new dataset timing) must be disclosed and included in sensitivity checks, never silently repaired in a way that changes the task without separate protocol.
- Class-prior/feature-drift diagnostics must not use target labels for normalization, feature selection, comparator selection, or model fitting; offline labels only after freeze.

---

## 10. Existing Robust and Calibration Remedy Controls

To avoid mistaking a known fix for a new problem, B1B must distinguish tiers of control. **None of the training remedies below is authorized merely by this protocol; Tier 1/2 execution requires separate researcher approval, official code/license verification, and resource scoping. B1B cannot implement a new architecture.**

| Tier | Remedy/control | Scope and target-information classification | Required reporting |
|---|---|---|---|
| **Tier 0 — analysis-only (always applicable when logits persisted)** | Source-only bounded temperature scaling; class-balanced/unclipped NLL, macro/bAcc/F1, Brier, ECE; source-prior vs target-prior reweighted risk diagnostics; per-class/confusion analysis; feature-drift diagnostics | Source-only analysis from frozen predictions/logits; no target label use in selection; ECE only where computed under frozen protocol | Raw/temp pairs, temp boundary/near-flat fractions, bAcc invariance, effect signs/rankings; no claim that temperature scaling is a fix on unstable families. |
| **Tier 1 — simple training controls (only if separately approved)** | Predeclared source-only class-balanced loss/prior-reweighting training; predeclared modality dropout/feature-mask or corruption augmentation baseline; source-only calibration-aware loss only if already sanctioned by approved protocol | Source-only DG training controls; no target inputs; same architecture/optimization budget/seed rule as comparator grid | Compare against source-selected additive/unimodal under identical protocol; verify no target access; report all metrics/parameter counts and whether harm persists after the control. |
| **Tier 2 — published robust fusion remedies (only if separately approved and code verified)** | Predeclared subset of published references from literature review, e.g., certifiable/safe/unimodal-relative methods (CRMT, CML, QMF, CoRiM, HAF, CPSC, SimMLM, ACR), adaptive/calibration methods (AdaPGC, READ, etc.), imbalance methods (MNL, ARL, DGL, OGM-GE, MMPareto, etc.), DRO methods (only if formally matched) | Must verify official code/license/checkpoint-free feasibility and classify each as source-only DG vs UDA vs TTA using §2 taxonomy; match target-information budget; no new architecture implementation; no unreviewed reimplementation | Report whether existing remedies already remove harm under matched family/budget, full-text protocol fidelity, class/seed/group uncertainty; do not claim novelty if remedy is preempted. |
| **Tier 3 — new method development** | Any new architecture/objective/guarantee | **Out of scope for B1B.** Requires B1B problem-qualification success, researcher novelty/benchmark revision, and separate B2 authorization/audit. | Not authorized here. |

For any remedy that requires target unlabeled data (e.g., TTA/reliability adaptation), evaluate in its declared regime with matched budget and compare against source-only strong baselines; never mix result rows from different regimes without labels.

---

## 11. Material Negative-Transfer Criteria and Prior Justification

### 11.1 Prior justification for thresholds

- The provisional materiality scale **`δ_U = 0.02` NLL** comes from the existing historical TIL contract / B0 prospective specification; it is documented before B1A and is **not** selected by inspecting B1B outcomes. If a separate `δ_M` is used for total multimodal deterioration, it must be frozen before scoring (may equal `δ_U` by default; researcher may choose a justified alternative in advance).
- Thresholds must be justified relative to score scale/uncertainty and B0 histories before freeze; if future datasets have different NLL scales or class counts, threshold calibration must be predeclared/justified prior to scoring and **not tuned to outcome direction**. Thresholds cannot be retroactively applied to reinterpret B0 decisions; B0 decisions remain as recorded.
- Any change to thresholds, comparator pools, domains, seeds, or analysis units after first scoring is a protocol violation; report results under the original freeze and treat changes as exploratory/future work, not qualification evidence.

### 11.2 Provisional decision rules (freeze before execution)

For each predeclared family/config/interface, with source-selected fixed predictors and raw unclipped group-macro NLL:

1. **Source additive benefit (SAB):** mean `U_src ≥ +δ_U`, supported by direction in at least 4/5 predeclared seeds (report all seed values) and group-level paired summaries/CI. If `U_src` fails materiality, do not classify the row as a source-benefit→target-harm candidate; report it as no material SAB/mixed.
2. **Target additive deterioration (TAD):** mean `U_tgt ≤ -δ_U`, negative in at least 4/5 seeds, with paired group-clustered 95% bootstrap CI excluding zero (and ideally excluding immateriality if precision allows). If effect estimate is material but seed/CI uncertainty crosses zero or the immaterial region, classify **suggestive/inconclusive**, not established. Report absolute `D` separately.
3. **Total multimodal deterioration (TMD):** separately require mean `M_tgt ≤ -δ_M` with the same uncertainty/seed reporting; never infer TMD from TAD or vice versa. Report `I_tgt` offset/cause and both endpoints even if one is null.
4. **Qualification outcome classes:** at minimum classify each family/config as:
   - **qualified candidate failure mode**, only if SAB and TAD criteria are met and, for a cross-family claim, replicated across predeclared independent families with predeclared family-level rule;
   - **additive deterioration observed but total multimodal not (or vice versa)** when one endpoint meets criteria and the other does not;
   - **not established / mixed / inconclusive** when materiality/sign/uncertainty/replication criteria are not met, with explicit distinction from evidence of absence;
   - **blocked** for provenance/leakage/license/fidelity/official-baseline/resource failure.
5. **Cross-family rule:** a broad claim requires material evidence in **at least 2 independent predeclared families** (target 3 where feasible), using only families not used to generate the hypothesis if claiming untouched confirmation; HAC/HUST development anchors and their variants do not count as independent confirmation. A single-family/single-config result is hypothesis-generating only.
6. **Remedy sensitivity:** if Tier 1/2 remedies are authorized, report whether the failure mode persists under each remedy and matched target-information budget; do not collapse remedy results into primary qualification without a separately frozen rule.

### 11.3 Non-retroactivity and pre-registration checklist

Before first fit/scoring, persist a signed/dated protocol freeze including: panel/split/license manifests and hashes; natural-shift definitions; target-information regimes; comparator/remedy lists and parameter counts; seeds; normalization/optimization/selection/calibration code config hashes; metric definitions and primary/secondary hierarchy; `δ_U`/`δ_M` and decision rules; group-clustering/bootstrap/multiplicity/family-aggregation rules; degradation operators/severity/seeds; alternative-explanation diagnostics; resource caps; stop conditions. All B1B results must be reported under that freeze; deviations are logged/blocks, not silent edits. B0 historical decisions are preserved and not retroactively reclassified by B1B thresholds.

---

## 12. Verification, Persistence, and Stop Conditions

Before any future scoring run:

1. **Versioned freeze:** freeze protocol/config/manifest/feature/code hashes; record official baseline reference revisions and documented deviations.
2. **Fail-closed tests:** wrong role/cache/seed/feature/model-state identity; duplicate/missing artifacts; non-finite logits/metrics; out-of-bound labels/temperature; target-label leakage into normalization/selection/calibration; target official train never loaded; source-only normalization invariance; target-label-flip invariance of fitted state/selections/predictions; ensure no raw/private manifest/sample IDs/predictions/checkpoints/credentials staged.
3. **Independent replay:** independently recompute metrics/decomposition/selection/calibration/contrasts in float64 without production model/selection imports where feasible; verify `M=U+I`, temperature optimization/bounds, group/seed summaries; record max absolute differences.
4. **Persistence:** private per-seed/per-group/per-class metrics, logits, temperature diagnostics, calibration bins, degradation grid, priors/drift diagnostics, provenance receipts, and state hashes outside Git; public-safe aggregates only in Git. No raw data/private manifests/IDs/predictions/checkpoints committed.
5. **Systematic debugging:** if any check fails or results deviate from protocol expectations, use `$systematic-debugging` to identify root cause before any fix; preserve failed runs/artifacts and do not silently modify methodology. Use `$verification-before-completion` for status claims; successful execution is not methodological correctness.
6. **Stop rules:** stop/report `BLOCKED` on unresolved provenance, leakage, license/identity, official-fidelity, or resource violation; do not tune to recover a desired outcome; stop after B1B at researcher review and do not launch B2 without separate explicit approval and novelty/benchmark revision.

**Protocol boundary:** This prospective protocol is proposed documentation only. It does not authorize acquisition, feature extraction, training, scoring, official-baseline execution, new architecture implementation, or B1B/B2 launch. Final B1A decision is **NOVELTY OR BENCHMARK REVISION REQUIRED**; `TIL-2` remains blocked.
