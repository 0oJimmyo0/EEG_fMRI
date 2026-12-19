# P6-A0 — Proposed Experimental Roadmap and Next-Stage Authorization Scope

Status: **planning proposal only; P6-A0 stops here. No P6-A1/P6-B0/P6-B1/P6-C/P6-D/P7 work is authorized or executed by this document.** Starting point for future authorization remains this repository/branch state after P6-A0 commit. The five exposed locked-test NeuroBOLT participants/eight scans are unavailable for new model selection, feature extraction, random controls or scientific evaluation; the development partition remains closed; P4-S0 NO-GO and ACM MM isolation remain preserved.

## 1. Recommended model inventory

### Essential (minimum package)

| Candidate | Why essential | Next requirement |
|---|---|---|
| **C1 historical band power** | Frozen P5-B1 conventional anchor; cheap CPU baseline; must be retained to compare representation-dependent allocation against historical context. | Fresh 19ch extraction/contract qualification; preserve 26ch P5-B1 result separately. |
| **C2 band power + log-covariance** | Stronger reproducible conventional baseline explicitly requested; avoids reducing “conventional” to low-rank band power alone; directly tests covariance/log-Euclidean geometry and cross-participant calibration/covariance shift. | Freeze Ledoit–Wolf/matrix-log/vectorization/off-diagonal/block weighting rules; train-only readout/reference/PCA controls. |
| **F1 CBraMod** | Historical anchor and existing verified checkpoint/env; native 19-channel pretraining; low resource footprint; only EEG FM with prior same-cohort P1–P5-B1 evidence. | Fresh 19ch source/preprocessing/pooling parity qualification; essential random-control architecture. |
| **F2 LaBraM Base** | Historical verified P0/P1 cache and existing checkpoint/env; second EEG FM already referenced in P1/P2; tests whether the phenomenon extends beyond CBraMod and exposes learned patch-tokenizer/channel-position differences. | Fresh 19ch parity/channel-map/checkpoint verification; essential random-control architecture. |

Minimum two-architecture random-control package = **CBraMod + LaBraM × five seeds `[11,23,47,89,137]`** (P6-C).

### Conditional (preferred expanded package, only after explicit P6-A1 gates)

| Candidate | Condition for inclusion | Reason to include if qualified |
|---|---|---|
| **F4 REVE Base** | Acceptable custom responsible-use weight license/no-redistribution terms + isolated `transformers==4.56.2` environment + exact 19-name position lookup/runtime parity/16-s behavior qualification. | Modern any-montage 69M EEG FM pretrained at scale; strong 200 Hz arbitrary-montage design; tests representation geometry/linear probing beyond CBraMod/LaBraM. |
| **F3 EEGPT** | Official checkpoint artifact bytes/SHA-256/license resolved (official Figshare/source, not unverified mirror) + isolated environment compatibility + 19ch/16-s (or predeclared 4×4-s) runtime/memory qualification. | Hierarchical summary-token EEG transformer with official 19-channel downstream conventions; tests linear-probe accessibility and different tokenization/condensed token geometry. |
| **M2 Brain-OF Base** | Acceptable CC BY-NC 4.0 weight terms + isolated official environment + frozen native-vs-common preprocessing decision + 19ch/16s runtime/parity; resolve dataset-count discrepancy. | Smallest officially supplied EEG-capable multimodal brain FM (47.5M/21.5M active); tests joint fMRI/EEG/MEG pretraining and ARNESS latent geometry under unimodal EEG inference; low memory footprint. |
| **M1 Universal Brain Model Base** | Acceptable CC BY-NC 4.0 weight terms + isolated Python ≥3.12/neuroai environment + frozen 19-channel MNI305 coordinate source + two contiguous 8-s half-window native parity + overlap disclosure remains recorded `UNKNOWN_INSUFFICIENT_DISCLOSURE` unless resolved. | Large multi-device/multi-modal pretraining corpus and explicit 200 Hz/8s EEG contract; tests whether multi-device scale/robust scaling transfers to paired EEG–BOLD. |

Preferred expanded package = essential four + conditionally qualified F4/F3/M2/M1. Conditional models that fail a technical/license/checkpoint gate are **not** silently replaced or included as if qualified; report exact qualified coverage. Four-architecture random controls (`CBraMod + LaBraM + REVE + EEGPT ×5 seeds`) are conditional on REVE/EEGPT passing P6-A1 and are separate from the essential two-architecture package.

### Optional / sensitivity only (not current core inventory)

- Finer native-token/final-layer/layer-wise readouts or single strongest-model pooling sensitivity, only if separately justified/predeclared; no broad architecture sweep.
- Riemannian tangent-space covariance / reference-whitened covariance sensitivity (fold-local reference covariance) and other conventional feature-geometry controls only as clearly labeled secondary baselines.
- Larger/alternative model variants (Brain-OF Large/Huge/Giant, UBM xtiny/tiny/small, REVE large/small) only after explicit need/resource/license review; Huge/Giant currently lack published weight files on their Hub repositories and 9B Giant is out of bounded scope; UBM large unreleased.
- Optional partially pretrained tokenizer-only random controls (e.g., LaBraM pretrained VQ tokenizer + random transformer) clearly labeled secondary; not primary P6-C.

### Excluded from current ICME scope / baseline inventory

- **NeuroBOLT/UnEBOLT task-trained supervised checkpoints** as generic frozen initializers or fair baselines on this cohort: trained on the same VU/NeuroBOLT release with unknown/incompatible split membership; retain as literature/source context only. Do not evaluate them on our exposed/closed partitions or initialize generic models from them.
- **Brain-OF Huge/Giant / UBM Large** and other unreleased/extreme-resource variants for this stage; no weights available or disproportionate resource.
- **fMRI foundation-model latent prediction and privileged teacher training** (using raw fMRI latent targets, privileged fMRI distillation/teacher training, etc.): explicitly **deferred/excluded from current ICME scope**; may be considered only if a future separate researcher-approved scope establishes a distinct question, cohort/overlap audit, and resource/license plan.
- **Retrospective P5-B1 rescue/retuning, extended-grid re-scoring of P5-B1, development/exposed-test reuse for new models, NATVIEW/ds003768/ds006040/ACM MM private payload acquisition without new authorization**, and any universal scaling-law/novelty claim.

## 2. Roadmap

### P6-A1 — Official model implementation and bounded feature qualification (proposal only; not authorized)

**Objective:** establish source-faithful, reproducible official-code adapters and bounded qualification evidence for the minimum package and, if gates pass, conditional expanded models, before any scientific fitting/scoring.

**Entry criteria:** P6-A0 deliverables/verification accepted; reviewer explicitly authorizes P6-A1 with exact scope/resource caps below; clean worktree/branch/remote verified.

**Activities (proposed):**
1. Re-verify clean state, branch/PR, P6-A0 records and preserved P5 historical artifacts.
2. Pin and record for each candidate: paper/proceedings/DOI status, official repository commit, README/license/config snapshots, dependency manifests; build only task-local isolated envs where required; record actual Python/PyTorch/CUDA/package hashes; no shared-env modifications.
3. Retrieve/resolve model checkpoints only under explicit exact URL/revision/hash/license cap; verify local bytes/SHA-256/LFS OID and parameter/tensor load coverage against expected official keys/shapes; keep unverified mirrors out. CBraMod/LaBraM may reuse existing verified local checkpoints; REVE/Brain-OF Base/UBM Base download only if terms accepted and within cap; EEGPT Figshare official metadata/checksum/license must be resolved or recorded technically unqualified.
4. Implement project adapters/extraction contracts under a new `pilot/transfer/p6/p6a1/` namespace (never modify historical P5 code), following official README/defaults and documenting every necessary deviation (harmonized 19ch support, native preprocessing/centering/scaling, EEGPT resampling/fallback, UBM two-8s halves, REVE positions, Brain-OF DataTransform, pooling conventions). Preserve official source clean; adapters are explicit partial/project-matched qualification, not claims of exact official downstream score reproduction.
5. Qualify on synthetic fixtures and a bounded set of authorized training-role scans only (proposal: at most 3 prespecified metadata-selected training-role scans; no development/exposed-test scans; no target decode/scoring): verify finite outputs, exact shapes/dtypes/dims, channel order/name/coordinate mapping, interval/frame/support bounds (no extra context), deterministic repeated extraction/precision, official-vs-adapter forward parity where feasible, source/channel permutation/edge tests, cache hashes/sizes, and independent replay/verifier. Profile one batch/one scan per model for peak GPU memory/time and record actual resource ledger.
6. Produce per-model qualification decision: `SOURCE_AND_RUNTIME_QUALIFIED`, `CONDITIONAL_TECHNICAL_GATE_FAILED`, or `EXCLUDED_TECHNICAL_FAILURE` with exact evidence; separate technical failure from negative science; stop. Do not perform full 15-scan P6-B1 extraction, Ridge scientific fitting, model selection, outcome scoring or random-control runs in P6-A1.

**Proposed exact P6-A1 authorization scope and caps (for reviewer decision; NOT authorized by P6-A0):**
- **Models/environments:** bounded qualification of essential C1/C2/CBraMod/LaBraM plus conditional REVE Base/EEGPT/Brain-OF Base/UBM Base; task-local isolated envs for conditional models, reuse verified existing envs for CBraMod/LaBraM/conventional after parity.
- **Data access:** existing authorized NeuroBOLT training role only (12 participants/15 scans); for qualification smoke at most **3 prespecified metadata-selected training-role scans** per model; synthetic fixtures for target-free readout-contract checks; **zero development-role, zero exposed locked-test, zero external/NeuroSync/ds003768/ds006040/ACM MM private payload access**; zero new neural dataset payload acquisition.
- **Checkpoint/network:** ≤**2.0 GB** new model checkpoint/source-package transfer total (pinned known URLs/revisions/SHA-256 where available; license acceptance logged; no third-party unverified EEGPT mirror); zero dataset payload; no raw data downloads; no automatic checkpoint refresh beyond pinned files.
- **Compute/storage:** CPU ≤**12 allocated CPU-core-hours** (env builds/preprocessing/QA); GPU one A6000 at a time, ≤**6 allocated A6000 GPU-hours** total including failed attempts/profile smokes (qualification only, no training); new private/environment storage ≤**30 GB** total including isolated envs, checkpoints, frozen qualification caches/logs (preserve all historical storage) — actual request must confirm current quota headroom at launch; scheduler-compliant isolated jobs with per-job walltime limits, no GPU on login node, no shared env edits.
- **Training/fitting/scoring:** zero neural training/fine-tuning, zero new model checkpoints from training, zero scientific Ridge fitting/selection/scoring, zero target decoding/outcome comparisons; only frozen-inference feature qualification and synthetic/fixture readout-contract numeric tests.
- **Deliverables/stop:** public-safe source/fidelity contracts, environment snapshots, checkpoint/license/hash ledger, adapter code/tests, synthetic+training-role qualification reports, actual resource ledger, independent verification/receipt; update current-state/registries; commit/push public-safe changes to `codex/t0-transfer`; verify remote branch/PR head; **STOP after P6-A1** and await separate P6-B0/P6-B1 authorization. If a model fails technical gate after bounded repair, report exact failure and proceed only with qualified candidates per reviewer instruction; do not access extra data or silently change protocol.

### P6-B0 — Prospective experimental protocol freeze

**Entry:** P6-A1 accepted; qualified model list known; reviewer authorizes protocol freeze.
**Outputs:** frozen machine-readable P6-B0 config/protocol with: qualified representations/pooling/dims; 19ch harmonized support rules (Track A/B if adopted); UBM/EEGPT predeclared native/fallback rules frozen before outcomes; participant-grouped outer/inner folds, allocation budgets/N/draws/shared-support policy (and distinction from historical P5-B1); extended Ridge grid `1e-7…1e5`, exact tie wording/rule, training-only standardization, common-reference evaluator-only normalization; primary/secondary/control endpoints and prespecified analysis/uncertainty criteria; random-control seeds/aggregation; P6-D mechanistic prespecifications (decomposition/ESS/normalization arms); privacy/evaluation-isolation guards; resource caps. No outcome access during freeze; static/source/synthetic verification and fresh receipts; preserve historical P5-B1 untouched.

### P6-B1 — Multi-representation discovery experiment

**Entry:** P6-B0 frozen/verified; separate explicit authorization; only authorized training-role data (no development/exposed-test); fresh feature extraction allowed under each model's approved qualification.
**Activities:** extract/freeze authorized 19ch features for qualified representations (stream/pool as planned); verify feature/model hashes, channel/support/frame contracts, no target leakage; fit full prespecified Ridge matrix under extended readout protocol with inner selection/no refitting leakage; compute primary participant-macro ROI-macro common-reference NMSE interaction, condition/control endpoints, MSE decomposition/secondary/descriptive/ranking/boundary/effective-df metrics; independent refit/replay/complete-scan scoring; report all results (including flat/negative/contradictory). No new model selection from outcomes; no automatic expansion or threshold lowering.

### P6-C — Architecture-matched random controls

**Entry:** P6-B1 feature/readout pipeline verified; separate authorization; frozen random-control spec/seeds.
**Scope:** run essential two-architecture package first (CBraMod+LaBraM × seeds 11,23,47,89,137); run conditional four-architecture extension (adds REVE/EEGPT) only for architectures qualified in P6-A1 and authorized; fully random architecture-matched encoders (all learned weights reinitialized; fixed buffers/coords/preprocessing/pooling/precision/readout matched); participant-level seed aggregation (no biological n inflation); compare pretrained vs seed distribution/contrast; report contradictory/negative/within-seed-variation findings; technical failures separate; reversible fallback to two-package if conditional models fail.

### P6-D — Mechanistic diagnostics and controlled interventions

**Entry:** P6-B1/P6-C outputs frozen and verified; separate authorization; prespecified P6-D SAP/config.
**Scope:** exact common-reference-normalized MSE decomposition (bias/amplitude-calibration/unexplained-correlation; both primary and diagnostic identities; closure checks); spectra/participation ratio/effective rank/condition number; achieved effective df/alpha boundary rates; cross-participant covariance/subspace similarity (no unmatched CKA); temporal autocorrelation/ESS with explicit assumptions; training-universe variability/composition; controlled feature-normalization intervention (training-only global standardization vs prespecified EEG-only evaluation-participant calibration vs explicitly transductive full-record evaluation EEG normalization), target/BOLD isolation and access ledger; continuous calibration curves/no arbitrary 70% threshold; zero-variance handling; no causal claims from descriptive correlations. All interventions prespecified/frozen before outcomes; retain contradictory results.

### P7 — External replication

**Entry:** P6 discovery/mechanism findings ready for external test; separate explicit authorization for metadata and then, if eligible, dataset access; no automatic acquisition from P4-S0 or current plan.
**Required steps:** fresh metadata-only cohort identification and independence/exposure/overlap audit (including pretraining overlap risk for qualified models); dataset/access/license/trigger/montage/target/timing eligibility; freeze protocol/endpoints/resource caps before payload access; obtain genuinely independent/untouched cohort (NATVIEW was found infeasible under tested gates and must not be rerun; ds003768/ds006040 sealed/ACM MM exposures remain restricted; no assumption NeuroSync-Bench code/data will be available); qualify cohort with fail-closed guards; run prespecified external evaluation once; independent verification; report technical failure separately from negative replication; stop; no protocol changes/rescue. If no feasible independent cohort/access is authorized, report feasibility blocker rather than substituting an exposed/reused cohort or claiming external validation.

## 3. Technical qualification gates and failure taxonomy

| Stage/gate | Positive requirement (evidence, not README alone) | If fails |
|---|---|---|
| Source/license/provenance | Exact paper/repo commit/Hub revision, README/license/config/source snapshots, checkpoint file bytes/SHA-256/LFS OID, tensor load coverage/hashes, allowed deviations documented; no unverified mirrors. | Block/report technical/license gate failure; do not silently substitute or claim reproduction. |
| Environment | Isolated environment snapshot with actual Python/PyTorch/CUDA/package versions/origins; shared env untouched; runtime imports verified. | Stop/repair in authorized isolated env; do not modify shared env. |
| Channel/support/alignment | Exact 19-channel names/order mapping, required 3D coords (UBM) or channel vocab (LaBraM/EEGPT/REVE), exact 16-s pre-trigger support/frames 33–533, no extra context, UBM two-8s/EEGPT sampling rules honored, target alignment unchanged. | Technical failure; do not silently alter channel/window/data mapping. |
| Forward/precision/feature contract | Real loaded tensors/weights, finite outputs, expected shapes/dtypes/dims, repeated extraction deterministic within predeclared tolerance, official-vs-adapter parity where feasible, preprocessing fingerprints/hashes, streaming/cache checks, permission/role guards reject wrong scans/roles. | Technical failure; bounded repair/retest or exclude candidate from stage; not negative science. |
| Readout/numerical | Frozen extended grid, training-only standardizer, grouped inner validation, correct tie wording/implementation, independent solver/effective-df/replay parity, common-reference normalization only evaluator-side, boundary/tie reporting, PCA/reference transforms fold-local. | Block before outcomes; fix and rerun verification; never silently tune thresholds/grid. |
| Evaluation isolation/privacy | Exposed locked-test and closed development untouched; no new payload without authorization; no private IDs/raw arrays/predictions/credentials/checkpoints committed; resource caps/one-shot where applicable enforced. | Stop/report governance breach; preserve evidence; no silent rerun. |
| Scientific completion | All prespecified models/endpoints/seeds/analyses reported regardless of outcome; contradictory/negative findings retained; uncertainty/limitations explicit; no universal/causal novelty overclaim. | Report result honestly with limitations; do not demand a desired reproduction or drop valid contradictory models. |

**Technical failure versus negative scientific finding:** a failed hash/checkpoint/environment/channel/coordinate/parity/memory/guard check means the candidate/stage is **technically unqualified** and cannot support a scientific conclusion until repaired and re-qualified; it must not be reported as evidence that a representation lacks signal. Once a candidate/protocol passes technical gates, a flat, reversed, weak, inconsistent or null prespecified interaction/effect is a **valid negative or contradictory scientific finding** and must be retained/reported, not hidden by adding models, changing thresholds, or requiring models to reproduce any desired negative interaction. High-performing or contradictory qualified models remain in the reported inventory.

## 4. Explicitly deferred / excluded scope

- **fMRI foundation-model latent prediction and privileged teacher training:** deferred from the current ICME scope; no privileged fMRI teacher/distillation experiment, latent fMRI decoder training, or teacher-guided adaptation is authorized or planned in P6-A1–P6-D/P7 under this proposal. A future separate scope must justify scientific question, sources/overlaps/licenses, resources and non-duplication of competing work.
- **External dataset acquisition or evaluation:** not authorized; P7 is a future metadata/qualification/separate-authorization stage only. P4-S0 NO-GO, exposed NeuroBOLT locked-test partition, closed development partition and ACM MM isolation remain preserved.
- **Universal novelty/scaling-law claims:** the literature review does not prove universal novelty; future claims must remain specific to the prespecified estimand and verified evidence.
- **Automatic progression:** P6-A0 stops here; each subsequent stage requires independent explicit authorization and fresh governance/receipts. P6-A1 in particular is **not** authorized by P6-A0.
