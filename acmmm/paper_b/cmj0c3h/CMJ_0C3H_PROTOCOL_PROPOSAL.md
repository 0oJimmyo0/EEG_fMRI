# CMJ-0C3-H-E Protocol Proposal — Task-Aware Intervention Headroom Qualification

**Stage:** CMJ-0C3-H-P preparation proposing `CMJ-0C3-H-E — Intervention Headroom Diagnostic Execution`
**Status:** `DRAFT_PROPOSAL_NOT_FROZEN_AWAITING_RESEARCHER_APPROVAL`
**Schema:** `cmj0c3h-protocol-proposal-v1`
**Machine-readable companion:** `CMJ_0C3H_PROTOCOL_PROPOSAL.json`
**Unresolved decisions companion:** `CMJ_0C3H_GAP_REPORT.md`
**Supporting documents:** `CMJ_0C3H_AUDIT_AMENDMENT.md`, `CMJ_0C3H_READINESS_REPORT.md`, `CMJ_0C3H_LITERATURE_REVIEW.md`

> **No execution is authorized by this document.** CMJ-0C3-P is accepted as preparation; CMJ-0C3-E is deferred due to unresolved novelty/preemption risk. This proposal uses existing frozen artifacts for a CPU-only diagnostic qualification of intervention headroom before any further reliability or adaptation development. No refitting, new feature extraction, dev_test/sealed access, CMJ-0C3-E, CMJ-0M, online adaptation or SIGReg is authorized.

## 1. Objective, scope and preservation

**Objective:** quantify task-aware intervention headroom on frozen CMJ-0B/0C2 sleep-staging artifacts across the clean stream and the eight existing CMJ-0B corruption conditions (`EEG/EOG/EMG/ECG` dropout/noise), separating:

- deployable baselines: **Source-Only** and **quality-guided ridge** (`predicted_latent_ridge_quality_guided`, strongest internal baseline), plus existing residual-ridge guided as descriptive comparator;
- intervention actions: **masking**, **mean imputation** reference control, **full latent replacement**, and **partial replacement** `α ∈ {0, 0.25, 0.5, 0.75, 1}`;
- **corruption-oracle fixed-action interventions** (known synthetic corrupted modality `k`, no validation class labels; not deployable);
- **label-informed task-loss oracles** (CE and Macro-F1; strictly diagnostic, never deployable, not a theoretical upper bound);
- **attribution/intervention disagreement**, **useful observed-information retention** and **action-space sensitivity**;
- a **separate source-only ridge-grid expansion** substudy.

**Frozen inputs:** three existing CMJ-0B checkpoints seeds `2027/2028/2029`; frozen source-role partition fit54/select18/calibrate18 from 90 source_train participants and held-out 20 validation participants/18,242 epochs; existing 9 streams (clean + 8 existing corruptions). No new corruptions are introduced in the main comparison. Existing private artifacts were verified read-only: 3/3 checkpoints, 34/34 model/feature/score files, 2/2 fit metadata hashes matched; private validation embeddings contain `clean (18242,4,128)` and `corrupted_target (8,18242,128)` per seed, so observed latents for any stream/target can be reconstructed without new feature extraction. Existing saved arm logits `(26,9,3,18242,5)` and detection ratios `(3,3,9,18242,4)` are available.

**Preservation:** original CMJ-0C3-P draft/receipts and frozen CMJ-0C2 outcomes (**P PASS, R PASS, D PASS; L FAIL, E FAIL, S FAIL**) remain unchanged. Audit amendment findings (incident-edge max ties; E3/S3 threshold issues; corruption-oracle not an upper bound) are documented separately and do not edit the historical draft.

## 2. Frozen model semantics and observed latent reconstruction

For each seed, stream `s`, and epoch `t`:

- `s = clean`: `z(t)` is the clean `(4,128)` stacked embedding from existing validation embedding arrays.
- `s` = corrupted condition with true target modality `k`: `z(t)` copies clean embeddings for the other three modalities and replaces modality `k` with `corrupted_target[condition_index(s), t]`. No encoder forward or feature extraction is needed.
- `f_m(z_-m)` is the frozen CMJ-0C2 ridge predicted latent for target `m` from the concatenation of the other three observed modalities, using hash-verified `ridge_predictors.npz` parameters and exact CMJ-0C2 standardization/prediction formulas. No predictor is refitted.
- Full logits use frozen CMJ-0B gate networks, softmax fusion and classifier weights from the hash-verified checkpoints. No weights or calibration thresholds are changed.

**Action definitions (primary unique action set = 21 actions):**

| Action ID | Definition |
|---|---|
| `source_only` | Use observed latent `z`; compute all-four-gate logits. Identical to CMJ-0C2 `source_only`. |
| `mask__m` (`m ∈ EEG,EOG,EMG,ECG`) | Exact CMJ-0C2 `masked_fusion` semantics: compute gate scores, remove `m` from softmax normalization, renormalize softmax over the remaining three gates, compute fused sum without `m`, then classifier. |
| `full_replace__m` | Replace `z_m` with `f_m(z_-m)`; keep other observed embeddings; compute all-four-gate logits. `α=1` endpoint. |
| `partial__m__a025`, `__a050`, `__a075` | Replace `z_m` with `(1-α) z_m_observed + α f_m(z_-m)` for `α=0.25,0.50,0.75`; keep other observed embeddings; compute all-four-gate logits. |
| *Endpoints in α curve* | `α=0` is identity = `source_only`; `α=1` is `full_replace__m`. Reported in the α curve for every modality/stream, not duplicated in unique oracle action set. |

**Canonical action order / tie rule:** `source_only` first; then modalities `EEG, EOG, EMG, ECG` in that order; within each modality `mask`, `full_replace`, `partial α=0.25`, `partial α=0.50`, `partial α=0.75`. Ties in any action selection choose the earliest action ID in this canonical order.

**Reference/competitive actions outside primary oracle set:**
- `mean_impute__m`: replace `z_m` with fit-role source clean target mean from `source_means.npz`; full logits; existing saved `mean_imputation_oracle` logits are a parity/comparison reference for true `k`.
- `clean_latent_replace__m`: replace `z_m` with the true clean validation embedding; requires uncorrupted input; existing saved `clean_latent_replacement_oracle` logits are a diagnostic reference only (never an upper bound, never deployable).
- Existing saved CMJ-0C2 arms: `source_only`, `masked_fusion_oracle`, `mean_imputation_oracle`, `predicted_latent_ridge_oracle`, `clean_latent_replacement_oracle`, `predicted_latent_ridge_quality_guided`, `predicted_latent_ridge_residual_ridge_guided`; existing MLP arms may be reported descriptively if verified, never retrained/co-primary.

## 3. Oracles: exact loss, action aggregation and separation

### 3.1 Corruption-oracle fixed-action interventions (no class labels; not deployable)
For each corrupted stream, the true synthetic corrupted modality `k` is known from the stream definition (not from validation class labels). Apply one fixed primary action `A` to modality `k` for every epoch of that stream, and report every action separately (`mask`, `full_replace`, partial α curve `α∈{0,0.25,0.5,0.75,1}`, plus reference controls `mean_impute(k)`, `clean_latent_replace(k)`). Clean stream maps corruption-oracle to Source-Only; also report **clean-action sensitivity** applying each fixed action/target `m` on clean epochs to quantify clean perturbation risk. These actions require no validation class labels but are **not deployable** because `k` is unknown at deployment for unknown corruption; they are diagnostic headroom probes, never theoretical upper bounds.

### 3.2 Label-informed CE oracle (strictly diagnostic)
Validation labels `y_t ∈ {0,…,4}` are used only in the separate diagnostic analyzer after all action logits are frozen. Define natural-log cross-entropy in nats:

`L_CE(y_t, ℓ_a(t)) = -ln softmax(ℓ_a(t))[y_t]`

with stable softmax, no label smoothing, no temperature scaling, no calibration, and all logits finite.

- **Pointwise CE oracle (`CE-oracle-epoch`):** per epoch/seed choose `a*_CE(t) = argmin_{a∈21 actions} L_CE(y_t, ℓ_a(t))` with canonical tie order; report oracle CE, accuracy and primary subject-macro F1 of the selected logits, action frequencies. This is label-overfitting per epoch and strictly diagnostic.
- **Stream-global CE oracle (`CE-oracle-stream`):** per stream/seed choose one action minimizing mean CE over epochs; canonical tie order; report all metrics.
- **Separation:** CE minimization is a pointwise proper loss on predicted probabilities; it is not Macro-F1 optimization. Never use label-informed CE oracle as deployable evidence, threshold/α selector or theoretical upper bound.

### 3.3 Label-informed Macro-F1 oracle (strictly diagnostic; distinct from CE)
Macro-F1 is set-level/nonlinear over all epochs/participants/classes and cannot be meaningfully optimized pointwise per epoch. Define the primary recovery F1 exactly as in CMJ-0C2: per participant, macro-F1 over ground-truth-present classes (`zero_division=0`), participant-equal weighting, seed-specific evaluation.

- **Stream-global Macro-F1 oracle (`MacroF1-oracle-stream`):** per stream/seed choose one action maximizing seed-specific participant-equal primary subject-macro F1 over the 20 validation participants; canonical action tie order. Report selected action per seed/stream and seed-averaged metrics. Strictly diagnostic.
- **Optional participant-level sensitivity:** choose one action per participant/seed maximizing that participant's macro-F1; report as stricter label-overfitting sensitivity, not primary.
- **CE vs Macro-F1 distinction:** the two oracles can select different actions; report action disagreement rate, action-frequency differences and metric gaps separately. Never substitute one for the other and never treat either as deployable evidence or a theoretical upper bound.

## 4. Headroom, attribution/intervention disagreement, retention and sensitivity

**Primary metric:** participant-equal seed-averaged subject-macro F1 (CMJ-0C2 definition, `zero_division=0`). **Secondary:** accuracy, balanced accuracy, per-class F1, predicted/true class proportions, mean CE (nats), collapse warnings; per-seed and seed-averaged. Bootstrap: participant-paired cluster percentile bootstrap, 10,000 replicates, PCG64(2030) shared `(10000,20)` index matrix; seeds averaged within participant before bootstrap for non-oracle policies; two-sided linear percentile 95% exploratory CIs; equal participant weighting primary, pooled secondary; no confirmatory multiplicity claims; collapse never counted as recovery.

**Headroom decomposition (per stream/metric):**
- `H_source(D) = M(D) − M(Source-Only)`;
- `H_quality(D) = M(D) − M(quality_guided_ridge)`;
- `oracle vs fixed/known-target`: compare label-informed oracles to corruption-oracle fixed actions (`selection headroom beyond known-target fixed action`), and corruption-oracle/oracle to quality-guided ridge (`headroom above strongest deployable baseline`);
- `policy/oracle gap`: metric difference between corruption-oracle/oracle action on true `k` and policy-guided action using predicted modality; report gap attributable to missed vs wrong-target interventions;
- report `H_source` and `H_quality` for every fixed action, external reference control and oracle, with all per-condition action tables (no cherry-picking).

**Attribution/intervention disagreement (from frozen CMJ-0C2 detection ratios; no retuning):**
- For each policy `p ∈ {residual_ridge, residual_mlp, quality}`: trigger iff `max_m ratio_p > 1.0` strictly; predicted modality `m_pol = argmax ratio_p` (canonical first-occurrence tie). Report trigger rate, true-modality agreement, missed-detection rate, wrong-modality intervention rate, clean false positive rate, and target disagreement (`m_pol ≠ k` among triggered) for every stream/seed.
- Compose **policy-guided action** `policy_guided(p, A)` in the analyzer from frozen action logits: if triggered apply action `A` to `m_pol`, else Source-Only. (No new model forward or labels needed; action logits already frozen.) Compare `policy_guided(p,A)` to corruption-oracle same `A` on true `k` and to label-informed oracles; report `cost_of_disagreement` and missed-vs-wrong-target decomposition. Existing saved quality-guided/residual-guided arms must match the corresponding policy-guided full-replacement semantics after parity checks.

**Useful observed-information retention:**
For each corrupted stream and true `k`, evaluate partial curve `partial(k, α)` for `α∈{0,0.25,0.5,0.75,1}`:
- `Δα_vs_full(α) = M(partial(k,α)) − M(full_replace(k))`;
- `Δα_vs_source(α) = M(partial(k,α)) − M(source_only)`;
- `interior_retention_gain = max_{α∈{0.25,0.50,0.75}} M(partial(k,α)) − max(M(α=0), M(α=1))` for higher-is-better metrics; positive indicates interior partial observed-information retention beyond both endpoints; report best α as diagnostic only.
- Report latent/gate diagnostics: observed/predicted norms, cosine similarity, gate-weight shifts. Also report clean-stream fixed partial curves per modality `m` as clean-action sensitivity.

**Action-space sensitivity:** compare headroom/rankings/conclusions across action families (`mask`, `full_replace`, partial, `mean_impute`, `clean_latent_replace`), detection policies, aggregation units (pointwise CE, stream-global CE, stream-global Macro-F1, optional participant Macro-F1), and clean vs corrupted streams; report all action-family/condition results, selected action frequencies and any sign/rank changes. Do not claim one action-space definition is universally correct.

## 5. Freeze order, selection safeguards and competitive controls

**Label-free action logit computation and parity (H-P0/H-P1):**
1. Verify all public/private hashes and metadata statuses; CPU-only execution with existing frozen embeddings/models; no labels loaded.
2. Compute all 21 primary action logits, external reference action logits, α-curve endpoints and policy-guided candidate arrays on CPU using frozen checkpoints/ridge predictors; run parity checks against existing saved CMJ-0C2 arm logits (`source_only`, `masked_fusion_oracle` true k, `mean_imputation_oracle` true k, `predicted_latent_ridge_oracle` true k, `clean_latent_replacement_oracle` true k, `predicted_latent_ridge_quality_guided`, `predicted_latent_ridge_residual_ridge_guided`): require max abs parity `≤1e-5`, shape/finite checks; stop/report on any failure.
3. Freeze action logits privately with SHA-256 hash receipt stating `labels_loaded_during_action_scoring=false`, `validation_labels_file_opened=false`, action IDs/order/shapes/hashes.

**Label-isolated diagnostic analyzer (H-P2):** separate process verifies freeze receipt/hashes, then reads validation labels once; computes deployable baseline metrics, fixed corruption-oracle diagnostics, label-informed CE/Macro-F1 oracles (marked `DIAGNOSTIC_NOT_DEPLOYABLE`), attribution/intervention disagreement, retention, action-space sensitivity and bootstrap CIs; never modifies frozen logits/thresholds/weights; keeps deployable and diagnostic tables separate.

**Selection safeguards:** no validation selection of α/model/action/threshold for deployable claims; report all actions/conditions/per-class metrics/collapse warnings; label-informed and input-clean oracles never enter deployable gates, thresholds or capability claims; no cherry-picking best α; preserve original CMJ-0C3-P draft, receipts and frozen CMJ-0C2 outcomes; no private data/predictions/checkpoints/credentials in Git; no dev_test/sealed access; no synthetic-supervision detector retraining.

**Competitive controls:** Source-Only; quality-guided ridge (strongest internal deployable baseline); existing residual-ridge guided; existing masked/mean/full/clean-latent oracle references; external `mean_impute(m)` and `clean_latent_replace(k)` diagnostics; primary predictor family ridge globally; no new predictor/backbone training; existing MLP arms descriptive only if verified.

## 6. Separate source-only ridge-grid expansion

Because historical audit found all 12 CMJ-0C2 ridge predictors selected boundary `λ=1000`, a **separate source-only substudy** is proposed (`H-RIDGEGRID-01`): using existing source_train clean embeddings and frozen fit/select/calibrate roles, fit closed-form ridge on fit role, select `λ` on select-role participant-mean normalized MSE with ties larger `λ`, over existing grid `{0.01,0.1,1,10,100,1000}` plus proposed upper grid `{3000,10000,30000,100000,1000000,10000000}`, and report selection curves/boundary behavior. It must **not** be mixed into the main CMJ-0C3-H-E headroom comparisons; any validation headroom evaluation with expanded-λ predictors requires a separate frozen protocol after main closeout.

## 7. Progression and decision gates

**Mandatory engineering gates (hard):**
- **H-P0 Provenance/parity/CPU profile preflight:** all public/private hashes/metadata verified; parity vs saved CMJ-0C2 arms max abs `≤1e-5`; all finite; CPU/fixture profile within 80% caps; stop if CPU projection >`0.20 core-h` or private storage >`400 MB` or any GPU usage.
- **H-P1 Label-free action-logit freeze:** all action arrays/freeze receipt/hashes written before labels; `labels_loaded=false`, `validation_labels_file_opened=false`.
- **H-P2 Label-isolated diagnostic analyzer:** freeze receipt verified first; labels read once only here; oracle/headroom/retention/disagreement outputs finite and deterministic; deployable/oracle separation enforced.
- **H-P3 Independent replay:** separate CPU job importing no production modules; independently verifies provenance/hashes, action formulas and parity fixtures, CE/Macro-F1 oracle loss/selection/tie rules, participant macro-F1, bootstrap/headroom/retention formulas, freeze order/label isolation and resource accounting; `failure_count=0` required; failed logs preserved.
- **H-P4 Public-safe closeout and stop:** aggregate public results/report/receipts only, memory/planning docs updated, commit/push, local HEAD equals remote, stop for researcher review; no automatic CMJ-0C3-E/CMJ-0M/CMJ-1/TTA/SIGReg/online adaptation.

**Proposed scientific decision rules (diagnostic; thresholds pending H-GATE-01 approval):**
- **H-DEC-01:** If neither label-informed oracle (CE or Macro-F1) exceeds quality-guided ridge by ≥0.03 F1 on any corrupted condition AND no fixed corruption-oracle action exceeds quality-guided ridge by ≥0.03 F1 on any condition, conclude no actionable intervention headroom under frozen model/action space and stop further reliability/TTA development pending researcher decision.
- **H-DEC-02:** If fixed corruption-oracle action headroom vs quality-guided ridge is ≥0.03 F1 on any condition while attribution/intervention disagreement/missed detections exist, prioritize attribution/intervention-selection research over new reconstruction/adaptation; if only label-informed selection yields ≥0.03 F1 headroom above fixed actions, prioritize task-aware selection/uncertainty research; if interior partial-α retention gain is ≥0.03 F1 over both endpoints on any condition, consider partial observed-information retention; if clean-action sensitivity causes clean deficit >0.01, constrain/require clean preservation.

These rules are exploratory decision aids only; thresholds/margins are unresolved and must not be changed after seeing validation headroom. Frozen CMJ-0C2 gates are unchanged.

## 8. Proposed resources, verification and unresolved decisions

**Preparation actual:** GPU 0 h; dataset acquisition 0 B; CPU conservative accounting 0.05 core-h (cap 0.25); public artifacts <1 MB; no labels opened, no feature extraction/refit/scoring. Final accounting in `CMJ_0C3H_PREPARATION_VERIFICATION.json`.

**Proposed execution cap/projection:** CPU-only, GPU **0 h**; CPU cap **≤0.25 core-h**; private storage cap **≤500,000,000 B**; public aggregate artifacts soft cap ≤2,000,000 B; dataset acquisition **0 B**. Planning projection CPU **≤0.10 core-h** (40% cap), private storage **≤300 MB** (60% cap), planned 1 concurrent CPU process; mandatory synthetic/fixture CPU profile + parity preflight before full scoring; stop if projected >80% caps (CPU >0.20 core-h, private storage >400 MB, GPU >0). Dense action logits remain private and are never committed.

**Verification plan:** (i) pre-freeze code/fixture hashes and synthetic numerical fixtures for all action/CE/Macro-F1/metric/bootstrap formulas; (ii) label-free action logit computation with parity checks/freeze receipt; (iii) separate label-only diagnostic analyzer with deployable/oracle separation; (iv) independent replay with no production imports and failure_count 0; (v) public-safe aggregate closeout, planning/memory updates, commit/push remote HEAD verification and stop.

**10 unresolved decisions (`UNRESOLVED_PENDING_RESEARCHER_APPROVAL`; details and alternatives in `CMJ_0C3H_GAP_REPORT.md`):**
`H-ACTION-01` (partial blend/interpolation/α grid), `H-ACTIONSPACE-01` (primary action membership/masking/reference controls), `H-ORACLE-01` (CE loss/log base/aggregation/Macro-F1 oracle/tie rules), `H-CORR-ORACLE-01` (corruption-oracle fixed-action scope/clean behavior), `H-HEADROOM-01` (headroom/retention/disagreement/sensitivity metric definitions), `H-CONTROLS-01` (competitive controls/MLP inclusion), `H-SELECTION-01` (freeze order/label isolation/reporting), `H-RIDGEGRID-01` (separate ridge-grid substudy), `H-GATE-01` (progression/scientific decision thresholds), `H-RESOURCE-01` (execution caps/storage/profile rule). All proposed defaults are pending approval; none is silently adopted.

**Primary literature basis and novelty risk:** see `CMJ_0C3H_LITERATURE_REVIEW.md`. Task-aware modality selection, uncertainty-aware fusion, partial latent reconstruction, decision-theoretic selective/deferral recovery and multimodal TTA are established; algorithm-level novelty risk is high. This stage is an evaluation/headroom diagnostic, not a new deployable method; label-informed oracle performance is never deployable evidence and corruption-oracle replacement is not a theoretical upper bound.
