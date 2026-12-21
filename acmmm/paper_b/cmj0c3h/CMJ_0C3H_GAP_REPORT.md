# CMJ-0C3-H-P Gap Report — Unresolved Scientific Decisions Requiring Researcher Approval

**Stage:** CMJ-0C3-H-P — Intervention Headroom Qualification (preparation only)
**Status:** `DRAFT_PROPOSAL_NOT_FROZEN_AWAITING_RESEARCHER_APPROVAL`
**Companion:** `CMJ_0C3H_PROTOCOL_PROPOSAL.json` / `.md`
**Execution gate:** No CMJ-0C3-H-E execution, new validation scoring/rescoring, refitting, feature extraction, dev_test/sealed access, CMJ-0C3-E, CMJ-0M, backbone retraining, online adaptation or SIGReg is authorized until the researcher resolves all decisions below and approves a separately frozen protocol.

## 1. Summary

- **10 unresolved decisions**, all marked `UNRESOLVED_PENDING_RESEARCHER_APPROVAL` in `CMJ_0C3H_PROTOCOL_PROPOSAL.json`.
- Proposed defaults are planning defaults only; **none is silently adopted**.
- Scenario: use existing clean + eight CMJ-0B corruption streams, frozen CMJ-0B/0C2 artifacts, CPU-only; no new corruptions and no new feature extraction/refit in main comparison.
- Main comparison has 21 unique primary actions (Source-Only + 4 modalities × {mask, full_replace, partial α=0.25/0.50/0.75}) plus alpha endpoints (α=0 identity, α=1 full replacement), external mean/clean-latent references, and strictly diagnostic label-informed CE/Macro-F1 oracles.
- Preparation: CPU ≤0.25 core-h cap, GPU 0, dataset acquisition 0, no labels opened; actual conservative accounting 0.05 core-h in verification receipt.

## 2. Unresolved decisions

### H-ACTION-01 — Partial replacement semantics, interpolation space and α grid
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** raw 128-d latent convex blend `z_m^(α)=(1-α) z_m_observed + α f_m(z_-m)`, `α∈{0,0.25,0.5,0.75,1}`; interior α in primary oracle action set; endpoints reported in α curve; `f_m` uses frozen CMJ-0C2 ridge predictors.
- **Alternatives:** blend in standardized/whitened space; blend predicted toward fit source mean; different α grid; residual shrinkage/learned α (would add fitting and validation safeguards).
- **Why unresolved:** latent interpolation may leave the encoder manifold; gate/classifier behavior is nonlinear; interpolation geometry and grid determine the meaning and conclusions of partial observed-information retention.

### H-ACTIONSPACE-01 — Primary action-set membership, masking semantics and reference controls
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** 21 unique primary actions: `source_only` + per modality `{mask(m), full_replace(m), partial(m,0.25/0.50/0.75)}`. `mask` uses exact CMJ-0C2 `masked_fusion` gate-softmax exclusion semantics. `mean_impute(m)` and `clean_latent_replace(m)` are external controls/references, not in primary label-oracle action set; clean stream evaluates Source-Only, quality-guided ridge and fixed clean-action sensitivity for every primary action.
- **Alternatives:** include `mean_impute(m)` in oracle action set (25 unique actions); include `clean_latent_replace(m)` (uses uncorrupted input; strongly oracle); restrict action set to replacement/partial only; use per-modality subsets.
- **Why unresolved:** action-set membership changes reported headroom and compute/storage; including input-oracle clean replacement answers a different scientific question from deployable action headroom; masking semantics need explicit confirmation.

### H-ORACLE-01 — Exact oracle loss, aggregation units, Macro-F1 optimization and tie rules
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** natural-log CE in nats, `CE_a(t)=-ln softmax(logits_a(t))[y_t]`, no temperature/label smoothing/calibration. Report (i) pointwise per-epoch CE oracle, (ii) stream-global CE oracle (one action per stream×seed minimizing mean CE), (iii) stream-global Macro-F1 oracle (one action per stream×seed maximizing seed-specific participant-equal primary subject-macro F1; per-participant macro-F1 over true-present classes, `zero_division=0`, equal participant weighting). Canonical action order tie-break; participant-level Macro-F1 oracle optional sensitivity; all label-informed oracles strictly diagnostic/non-deployable.
- **Alternatives:** log2 bits; temperature scaling/calibration before CE; regularized/ensemble oracle; different aggregation units (participant/global/all streams); seed-averaged vs per-seed selection.
- **Why unresolved:** CE is pointwise and probability-based while Macro-F1 is set-level/nonlinear and class-present dependent; aggregation unit changes selection bias and headroom estimates; per-epoch label selection can heavily overfit.

### H-CORR-ORACLE-01 — Corruption-oracle fixed-action intervention definition and clean-stream behavior
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** true corrupted modality `k` known from stream definition (not class labels); apply each fixed primary action to `k` for all epochs and report every action separately; clean stream maps corruption-oracle to Source-Only with separate fixed clean-action sensitivity per modality; never call corruption-oracle a theoretical upper bound or deployable; label-informed selection kept separate.
- **Alternatives:** choose single best fixed action per stream using validation labels (becomes label-informed diagnostic); restrict to full replacement only (existing predicted_latent_ridge_oracle); report clean-stream per-modality actions only as separate sensitivity not in corrupted headroom.
- **Why unresolved:** must distinguish known corrupted target from class labels and input-clean oracle for valid interpretation; clean-stream action behavior and whether fixed action selection may use labels need approval.

### H-HEADROOM-01 — Headroom, attribution/intervention disagreement, retention and sensitivity metric definitions
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** primary participant-equal seed-averaged subject-macro F1; secondary accuracy/balanced accuracy/per-class F1/predictions/mean CE (nats)/collapse warnings; per seed and seed-averaged. Define `H_source(D)=M(D)-M(Source-Only)`, `H_quality(D)=M(D)-M(quality_guided_ridge)`, fixed corruption-oracle vs label-oracle selection gap, policy/oracle gap. Attribution/intervention disagreement from frozen CMJ-0C2 detection ratios (strict max ratio>1 trigger, canonical argmax): agree/missed/wrong/clean-FP rates, target disagreement, and policy-guided action composition from frozen action logits vs corruption-oracle same action. Retention from α curves: `Δα_vs_full`, `Δα_vs_source`, `interior_retention_gain = max_{α∈{0.25,0.50,0.75}} M(α) - max(M(α=0),M(α=1))`; report best α diagnostic only and latent/gate diagnostics. Action-space sensitivity across families/policies/aggregation/clean stream. Participant bootstrap 10k PCG64(2030) shared matrix, two-sided linear percentile 95% exploratory CIs, no confirmatory multiplicity claims.
- **Alternatives:** pooled-epoch metrics primary; CE/accuracy primary instead of F1; retention relative to full replacement only; different bootstrap/CI or matched-FPR weighting; omit policy-guided composition.
- **Why unresolved:** metric scaling, reference contrasts, bootstrap weighting and retention definitions can change conclusions and create apparent headroom; must be predeclared and not chosen post hoc.

### H-CONTROLS-01 — Competitive controls and descriptive members
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** primary deployable controls Source-Only and quality-guided ridge (strongest internal baseline), existing residual-ridge guided as reliability comparator; intervention reference controls masked_fusion_oracle, mean_imputation_oracle, predicted_latent_ridge_oracle, clean_latent_replacement_oracle; external mean_impute(m) for action-space sensitivity; existing MLP arms descriptive only if hash-verified, not retrained/co-primary; primary family ridge globally with no per-condition family selection.
- **Alternatives:** include MLP-guided/oracle arms co-primary; exclude clean-latent replacement from report; add remaining-modality classifiers as extra action families; only two controls.
- **Why unresolved:** control set changes apparent headroom and interpretation; co-primary/descriptive status and exclusions need approval.

### H-SELECTION-01 — Label-leakage safeguards, action logit freeze order and deployable/oracle separation
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** compute all label-free action logits/metrics first from hash-verified artifacts; parity vs saved CMJ-0C2 arms ≤1e-5; freeze action logits with SHA-256 receipt stating labels not loaded and validation labels file not opened; separate diagnostic analyzer then reads validation labels once, tags label-informed outputs `DIAGNOSTIC_NOT_DEPLOYABLE`, never modifies frozen logits; no validation selection of α/model/threshold for deployable claims; report all actions/conditions/per-class/collapse warnings; preserve original CMJ-0C3-P draft, historical receipts and frozen CMJ-0C2 outcomes; no private data in Git.
- **Alternatives:** analyzer recomputes logits with labels present (rejected: leakage risk); label-informed oracle uses test-time stream identity; report single best oracle action as headline without all-action table; validation-based α selection for deployable policy (would require separate nested/matched-FPR protocol, not proposed).
- **Why unresolved:** freeze order/reporting prevent label leakage and oracle overinterpretation; whether oracle diagnostics may use stream identity or clean-stream labels are scope choices.

### H-RIDGEGRID-01 — Separate source-only ridge-grid expansion scope, grid and timing
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** separate CPU-only source-only substudy on existing source_train clean embeddings/roles: closed-form ridge with existing grid `{0.01,0.1,1,10,100,1000}` plus extended upper grid `{3000,10000,30000,100000,1000000,10000000}`; fit-role fit, select-role participant-mean normalized MSE selection, ties larger λ; report selection curves/boundary behavior. Do not use expanded-λ predictors in main CMJ-0C3-H-E headroom comparisons; any validation headroom evaluation requires separately frozen protocol after main closeout.
- **Alternatives:** no expansion (retain λ=1000 boundary audit only); use expanded grid in main headroom actions (confounds regularization and headroom; not recommended); run expansion later standalone; different upper grid/selection metric.
- **Why unresolved:** historical all-12 predictors selected boundary λ=1000, so predictor bias could affect reconstruction; but mixing expansion into main comparisons confounds regularization with action headroom and adds scope.

### H-GATE-01 — Progression gates and scientific headroom decision criteria
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** mandatory engineering gates H-P0 provenance/parity/CPU profile, H-P1 label-free action-logit freeze, H-P2 label-isolated diagnostic analyzer, H-P3 independent replay failure_count 0, H-P4 public-safe closeout/remote verification/stop. Proposed scientific decision rules (diagnostic; thresholds pending approval): H-DEC-01 no actionable headroom if neither label-informed oracle exceeds quality-guided ridge by ≥0.03 F1 on any condition and no fixed corruption-oracle action exceeds it by ≥0.03 F1 on any condition; H-DEC-02 prioritize attribution/intervention selection if fixed corruption-oracle headroom ≥0.03 F1 with attribution/missed disagreement; prioritize task-aware selection/uncertainty if only label-informed selection gives ≥0.03 F1 above fixed actions; consider partial retention if interior α gain ≥0.03 F1 over both endpoints on any condition; constrain action/require clean preservation if clean action sensitivity causes clean deficit >0.01.
- **Alternatives:** descriptive report only with no scientific stop/prioritization rules; different headroom threshold/margin (0.01/0.02/0.05) or CI requirement; require mean across conditions rather than any condition; CE/accuracy instead of F1 for decision rules.
- **Why unresolved:** thresholds decide whether further reliability/TTA investment is justified; must be approved before seeing validation headroom and not chosen post hoc; frozen CMJ-0C2 gates remain unchanged.

### H-RESOURCE-01 — Proposed CPU-first execution resource caps, storage policy and profiling rule
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** CMJ-0C3-H-E GPU 0 h, CPU cap ≤0.25 core-h, private output storage cap ≤500,000,000 B, public aggregate artifacts soft cap ≤2,000,000 B, dataset acquisition 0 B; planning projection CPU ≤0.10 core-h, private storage ≤300 MB, planned 1 concurrent CPU process; synthetic/fixture CPU profile and actual parity preflight first; stop if projected >80% caps (CPU >0.20 core-h, private storage >400 MB, GPU >0); preserve failed logs; no parallel heavy jobs.
- **Alternatives:** tighter CPU/storage cap; GPU only if CPU profiling unexpectedly exceeds cap (would require new authorization); store only aggregated metrics and delete dense action logits after freeze hash (not recommended before independent replay).
- **Why unresolved:** resource caps/storage policy require approval; dense float32 action logits fit proposed storage, but retention/replay strategy is a scope choice.

## 3. Researcher approval checklist

- [ ] Approve/amend all **10** decisions above; no decision is implicitly approved.
- [ ] Confirm 21-action primary space, partial blend interpolation formula/α grid, and external reference controls (`mean_impute`, `clean_latent_replace`) status.
- [ ] Confirm natural-log CE oracle definitions/aggregation and distinct stream-global Macro-F1 oracle; confirm all label-informed oracles are strictly diagnostic and never deployable.
- [ ] Confirm corruption-oracle fixed-action scope and clean-action sensitivity; confirm corruption-oracle replacement is never called a theoretical upper bound.
- [ ] Confirm metric/headroom/retention/disagreement definitions, bootstrap settings and all-action reporting safeguards.
- [ ] Confirm action logit freeze-before-labels order, independent replay requirements and private/public artifact policy.
- [ ] Confirm separate source-only ridge-grid expansion scope/timing and exclusion from main headroom comparisons.
- [ ] Approve or revise scientific decision thresholds/decision rules and proposed CPU/storage caps.
- [ ] Authorize a separately frozen CMJ-0C3-H-E protocol/code/fixture freeze and execution; otherwise remain stopped.

## 4. Preparation accounting and proposed execution budget

- **Preparation actual (CMJ-0C3-H-P):** documentation/public inspection/read-only private hash & header verification and verification script only; GPU **0 h**, dataset acquisition **0 B**, CPU conservative accounting **0.05 core-h** (cap 0.25), public artifacts <1 MB; **no validation labels opened, no refitting, no new feature extraction, no validation rescoring**. Exact final accounting/hashes are in `CMJ_0C3H_PREPARATION_VERIFICATION.json`.
- **Proposed CMJ-0C3-H-E caps:** GPU **0 h**; CPU **≤0.25 core-h**; private storage **≤500,000,000 B**; public aggregate artifacts soft cap **≤2,000,000 B**; dataset acquisition **0 B**.
- **Planning projection:** CPU **≤0.10 core-h** (40% cap), private storage **≤300 MB** (60% cap), planned single CPU process. Mandatory synthetic/fixture CPU profile and parity preflight before full action scoring; stop/report if projected CPU >0.20 core-h, private storage >400 MB or GPU usage >0. Dense action logits remain private and are never committed; existing frozen embeddings/models are reused read-only after hash checks.

## 5. Open scientific and methodological risks

1. **Action-space restriction / no theoretical upper bound:** label-informed oracle is restricted to 21 frozen actions and a fixed model; it is not a theoretical upper bound, can overfit validation labels, and may be outperformed by actions outside the set or adapted models. Corruption-oracle replacement recovers a specific reference action, not a ceiling; clean-latent replacement is not an upper bound and requires uncorrupted input.
2. **CE vs Macro-F1 misalignment:** per-epoch CE minimization optimizes proper log-loss, not set-level Macro-F1; stream-global Macro-F1 selection is nonlinear and uses labels; reporting one as the other would be misleading. Both are diagnostic only.
3. **Partial interpolation validity:** linear convex blending in raw latent space may be off-manifold; interior gains/regressions can reflect gate nonlinearity or interpolation artifacts, not real clean information; report all latent/gate diagnostics and clean-action sensitivity.
4. **Label leakage / oracle overinterpretation:** per-epoch label-informed selection on 20 participants can heavily overfit; only label-free frozen action logits may be used for deployable baselines; analyzer isolation/freeze receipts and clearly tagged diagnostic outputs are mandatory; never report label-informed oracle performance as deployable evidence.
5. **Attribution/intervention disagreement:** saved detection ratios include missed and wrong-modality interventions and clean false positives; policy-guided action composition must be reported against corruption-oracle and label-oracle contrasts with full decomposition; no post hoc detector threshold tuning.
6. **Regression/conditioning:** historical all-12 ridge predictors selected boundary λ=1000; main headroom uses frozen predictors (no confounding) and separate source-only ridge-grid substudy explores regularization; expanded predictors must not enter main comparisons.
7. **Resource/implementation risk:** CPU-only action logit computation over 3 seeds × 9 streams × ~21 actions × 18,242 epochs is feasible (projected ≤0.10 CPU-h, ≤300 MB private) but requires parity checks against saved CMJ-0C2 arms and strict storage limits; any mismatch/profiling overrun stops execution.
8. **Stop state:** CMJ-0C3-E remains deferred; no CMJ-0C3-H-E, CMJ-0M, CMJ-1, online adaptation or SIGReg until approval. Historical drafts/failures/receipts/frozen CMJ-0C2 outcomes preserved.
