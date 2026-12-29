# P7-R0 — Proposed Separately Authorizable Next-Stage Protocol (NOT AUTHORIZED)

Status: **proposal only; NOT AUTHORIZED; no payload, access, GPU, model extraction, fitting, scoring or replication is authorized by this document.** P7-R0 ends with STOP. Any next stage requires explicit researcher authorization recorded in `CURRENT_STAGE.md` before access, a fresh versioned protocol/config freeze, fresh pre-access and payload gates, separate resource caps, synthetic qualification before real-data processing, independent verification and a bounded STOP. Historical P7-A1a `TECHNICAL_NO_GO`, P4-B1/P4-R/P4-S0 decisions and all exposure/role restrictions remain preserved and are not modified by this proposal.

## 1. Recommended next action and requested authorization

**Recommending exactly one primary next action: Option 2 — Proceed to a different dataset's technical qualification.**

Requested stage: **P7-A2 — Bounded access, metadata/payload technical qualification for the EBRAINS Charité/TVB 50-subject simultaneous resting-state EEG-fMRI dataset (`10.25493/rsfp-ps6`)** as the primary candidate for a future exact B1440/N3 Design A protocol. This stage is technical qualification only; it does not authorize scientific replication, model extraction/fitting/scoring, EEG foundation-model inference, real EEG–BOLD association, or cohort-wide acquisition.

Rationale (metadata/audit-based, no outcomes): Charité provides 50 unique participants, 22-min continuous resting-state simultaneous EEG-fMRI, raw 61-channel EEG + ECG/EOG at 5 kHz, TR 1.94 s, 666 acquired EPI volumes (first 5 removed → 661 saved to verify), raw BIDS multimodal data, and metadata arithmetic fitting both the P6-B1 501-frame support contract and exact/duration-matched B1440/N3 with large slack (644 max possible frames vs 501/480; 30 attrition slots). Its access/license/exposure status is not yet cleared, so Gate 0 precedes any payload access. If Gate 0 fails, STOP and return to the researcher; separately authorizable fallback options are outlined in §7 but must not start automatically.

## 2. Scope and exposure/role boundary

In scope if authorized:

- Gate 0 access/license/exposure/pretraining-overlap clearance and EBRAINS Data Use Agreement (DUA) execution if required by the researcher/institution.
- Metadata-only deterministic selection of **3 technical-pilot participants** from the public provider participant list: sort participant IDs and order by `SHA-256("p7a2-charite-qual|20261221|" + participant_id)`, select first 3 distinct IDs; select the resting-state run (~22 min) per participant. No neural signal, QC metric, BOLD value or outcome enters selection.
- The 3 selected participants become **technical-pilot exposed** and permanently ineligible for untouched external evaluation; they may later enter a training core only under frozen eligibility rules. Public artifacts use pseudonymous codes `pilot_A/B/C`; participant identifiers, private paths/checksums/allowlist and raw signals stay outside Git.
- Exact allowlist of only the resting-state raw EEG/BOLD/T1w/fieldmap/sidecar files for the 3 selected participants and required dataset-root metadata; exclude dwMRI, author connectivity derivatives, simulation outputs, other subjects, full cohort and all model checkpoints.
- Metadata/payload audit and technical qualification: raw EEG channel/units/reference/finite/5000 Hz audit, exact 19 channel names/order; trigger/R128/event decoding vs BOLD NIfTI volume count (including the published first-5-volume removal/dummy policy); temporal mapping; gradient/BCG/EOG preprocessing qualification with realistic synthetic fixtures before real data; bad-channel/bad-interval/support/attrition measurement under a fresh pre-access frozen protocol; fMRI geometry/fieldmap and pinned task-local fMRIPrep feasibility measurement; technical target-path/atlas geometry check if separately permitted under the frozen scope.
- Public-safe reports, source manifest, independent verification receipt, resource ledger and GO/NO-GO decision for a future scientific protocol freeze.

Out of scope / prohibited:

- No scientific Ridge fitting/scoring, prediction, EEG-to-BOLD association, real DiMo-64 target statistical analysis, outcome access, model/representation extraction (C1/C2/CBraMod/LaBraM/M1/M2), checkpoints, GPU execution, shared-environment modification, ACM MM modification, historical frozen-file modification, private payload/allowlist access, or stage progression.
- No comparison of methods/ranks/thresholds on real pilot outcomes; all algorithm choices and acceptance criteria must be fixed before signal access. Any post-access change requires fresh versioned researcher authorization, not self-amendment.

## 3. Gate 0 — access, license, exposure and independence (before any payload)

**Acceptance criteria (all required):**

1. Explicit researcher authorization and recorded institutional/EBRAINS account/DUA compliance for `10.25493/rsfp-ps6`; verify actual download permission is available, not merely metadata visibility. EBRAINS instance page indicated restricted access; DataCite license is CC BY-SA 4.0, which permits adaptation with attribution/share-alike; confirm that analysis/publication of aggregate results and any derived feature files comply and that no redistribution of raw restricted data occurs. If restricted access cannot be granted, STOP.
2. Exposure/independence audit: verify no overlap of Charité 50 participants with NeuroBOLT discovery/development/former locked-test scans, ACM MM data, or any previously exposed participant list; document prior publications using the same dataset (TVB/connectome studies) and confirm no prior access/outcome involving the representation-by-allocation estimand in this track; search for pretraining overlap of CBraMod/LaBraM/UBM/Brain-OF pretraining corpora with this dataset and record `NO_DOCUMENTED_OVERLAP`/`UNKNOWN_INSUFFICIENT_DISCLOSURE` exactly as P6-A0 did.
3. Verified dataset identity/version/DOI/license and unique participant count 50; participant list obtained metadata-only; confirm one resting-state simultaneous EEG-fMRI run per participant; confirm dataset size/allowlist estimate and that no dwMRI/derivatives are required.
4. No payload acquisition until Gate 0 receipt is created and independently verified.

**STOP conditions Gate 0:** access/DUA denied or ambiguous; license/CC BY-SA compliance unresolved; any participant overlap/exposure unresolved; unique count <50 or resting run absent/incomplete; any demand to waive privacy/role boundary; unverifiable source/pinning.

## 4. P7-A2 technical qualification scope and acceptance criteria

A fresh pre-access protocol/config freeze must predeclare every algorithm, parameter, threshold, role rule and resource cap before any neural payload/signal access. Historical P7-A1a thresholds/methods remain historically preserved; P7-A2 may propose prospectively justified qualification criteria for the new dataset, but it must not retrospectively relax P7-A1a or call a changed protocol an exact historical pass. No post-outcome self-amendment.

### 4.1 Payload/allowlist and raw-audit gate

- Exact 3-participant allowlist with provider checksum/size expectations before transfer and independent verification after; total payload cap ≤**8,000,000,000 B decimal** (estimate: ~0.8 GB raw EEG + ~0.2 GB BOLD + T1w/fieldmaps/sidecars per participant; exact metadata measured after Gate 0; if >8 GB, STOP and request revised cap, do not silently subset additional data).
- Raw EEG audit: exact sampling rate 5000 Hz from vendor header and file-size arithmetic; channel count/labels/order including exact required 19 names; units/resolution; finite raw data; reference FCz (confirm); 2 ECG + 1 EOG; per-channel raw std/RMS/median saved publicly only as aggregate/pseudonymous QC (private detail outside Git). No interpolation/re-reference.
- Synchronization audit: count and timing of scanner triggers/events in EEG vs actual saved BOLD NIfTI 4th dimension; resolve the published “first five images removed due to saturation” against trigger count/dummy policy; establish unique one-to-one mapping if counts match or resolve exact offset only from source metadata; if multiple mappings remain, STOP. Verify TR 1.94 s in BOLD JSON and NIfTI zooms; check slice timing/readout time; record trigger-to-volume timing convention uncertainty.
- fMRI geometry/header checks: BOLD/T1w/fieldmap shapes, voxels, affine/qform/sform, finite data, TR, slice count, fieldmap magnitude/phase/B0 availability/units. If phase/B0 SDC metadata is inadequate, record SDC not justified; do not invent distortion correction.
- Independent verification: all allowlist objects/sizes/checksums re-read/recomputed; public-safety scan clean.

**STOP conditions:** any allowlist/checksum/acquisition mismatch; unexplained channel/unit/sampling failure; trigger/volume count or 5-removed-volume alignment unresolved; unresolved dummy/offset ambiguity; non-finite data; required-19 absent/flatline without predeclared participant/attrition rule; payload/storage cap exceeded.

### 4.2 Prospective EEG preprocessing and realistic synthetic qualification gate

Before any pilot real-data processing, a fresh frozen protocol must predeclare the artifact-correction/QC candidate set and acceptance criteria, evaluated on **synthetic fixtures first**. Historical P7-A1a findings require:

- Fixture battery includes: realistic multi-rank BCG (≥2 spatial/temporal components), frequency-dependent spatial topography, slow <1 Hz drift, nonstationary/narrowband neural signals (e.g., amplitude-modulated alpha-like 10 Hz plus broadband/pink EEG), realistic channel count/reference/filter chain, gradient artifact drift/jitter, EOG blink, QRS boundary-straddling ECG; include negative controls that must be detected as failures (e.g., the independent P7-R0 synthetic probes). The old 3-channel rank-1 orthogonal fixture is insufficient by itself.
- Artifact suppression must be evaluated in the **same band/window/domain** as the estimator (e.g., matched filtered window for SSP) and additionally reported in full-band/alternative windows as diagnostics; neural preservation must be evaluated with realistic embedded nonstationary neural signals (and/or external-reference data if ethically/legally available); no single cross-method proxy threshold is accepted as “method valid.” Report template RMS, spectral/INPS-like metrics, and neural retention/spectral contrast jointly.
- Candidate methods must be source-supported official implementations (e.g., MNE 1.13.2 AAS gradient, MNE SSP/PCA-OBS/ICA/official alternatives) with exact version/source/docs; no ordinary-filter substitute; no post-payload method or rank tuning. The researcher may authorize a predeclared candidate set; selection among candidates must be based on frozen synthetic pass criteria only and then applied once to real pilot data. If no candidate satisfies the frozen synthetic and real artifact/neural-preservation criteria, STOP; do not relax thresholds. Any change to P7-A1a’s frozen criteria is explicitly a new prospective P7-A2 criterion justified before signal access and does not reverse history.
- QRS detection must include predeclared physiological refractory-period/deduplication QC and boundary-stress synthetic tests; report duplicate rate impact on template/projection.
- Bad-channel handling: raw per-channel QC before and after correction; required-19 all present/non-bad/finite; no interpolation; deterministic predeclared replacement/attrition rule if needed.
- Contamination/support: predeclare bad-interval rule and propagation; explicitly use edge-inclusive max frames `V−8−ceil(16/TR)`; for exact B1440/Design A require **S=501 contiguous valid target frames** per eligible participant (plus predeclared safety margin), no concatenation. For the 3 pilot runs, require at least 501 contiguous valid frames after preprocessing/QC in **all 3** pilots (and total≥501); if any fails, STOP and report exact reason; do not shrink budget/relax support or select replacement after outcome.
- Cohort attrition planning gate: from pilot pass fraction, compute exact binomial/Clopper-Pearson projection and require that a predeclared conservative scenario still yields ≥20 eligible participants (10 training core +≥10 untouched eval) among 50 nominal; because 3 pilots cannot prove cohort attrition, predeclare the payload/cohort qualification rule for the remaining 47 participants and a STOP threshold before outcome access. Do not claim cohort feasibility from 3/3 alone; report explicitly the projection uncertainty.

**STOP conditions:** synthetic battery failure for all candidates or failure of a required negative control; real pilot channel/unit/QC/flatline failure outside predeclared replacement rule; any pilot run <501 contiguous valid frames; unresolved contamination propagation/method ambiguity; any post-payload parameter/method change without fresh authorization; any outcome/BOLD association touched.

### 4.3 fMRI preprocessing and target-path technical feasibility gate

- Pin exact **fMRIPrep 23.0.1** (or explicitly approved equivalent) container digest, versions, licenses; measure container/image/workdir size, CPU time, peak RAM and storage on the 3-pilot BOLD/T1w/fieldmap payload. Run frozen preprocessing (motion correction, BOLD–T1w/MNI registration, confounds, brain extraction/segmentation as required) if authorized; quantify motion/registration QC metrics and fieldmap SDC decision based on actual phase/B0/units evidence (if inadequate, document no SDC; do not invent).
- Verify the ordered DiMo-64 atlas/affine extraction path and ROI coverage on pilot BOLD geometry/masks without scientific EEG–BOLD association or model fitting; any real ROI time-series storage/analysis requires explicit later target-generation authorization. If real DiMo extraction is included by the researcher, it is technical-only (no outcome scoring/association) and is explicitly labeled target-qualification, not outcome access.
- Report measured resources and failure recovery; no silent simplification of motion/registration/SDC/target steps.

**STOP conditions:** container/license unavailable or exceeds caps; registration/motion QC outside predeclared technical thresholds; fieldmap ambiguity unresolved such that preprocessing would need arbitrary choices; real target extraction cannot be qualified; CPU/storage caps exceeded; unresolved license (FreeSurfer/FSL/ANTs/fMRIPrep) issue.

## 5. Resource estimates and caps (planning proposal; require explicit approval)

| Resource | Proposed P7-A2 cap (technical qualification; 3 pilots + fMRIPrep) | Basis |
|---|---:|---|
| Participants/runs | exactly 3 deterministic metadata-selected participants, 1 rest run each; technical-pilot exposed | P7-A1a-style bounded pilot; remaining 47 untouched |
| Payload transfer | ≤8,000,000,000 B decimal (allowlist only; exclude dwMRI/derivatives) | Estimate ~1.1–1.3 GB/participant for EEG+BOLD+T1w+fieldmap; verify exact after Gate 0 |
| Source/dependency/container | ≤15,000,000,000 B decimal | P7-A1a measured env ~0.46 GB; fMRIPrep/FSL/ANTs/FreeSurfer container/workdir likely multi-GB; measure before full run; planning only |
| Peak new private storage | ≤40,000,000,000 B decimal | Raw 3-participant subset + container/staging/intermediate/results; preserve failed attempts |
| CPU | ≤150 core-hours including failed attempts and verification | Planning envelope for 3-subject EEG preprocessing + fMRIPrep + container measurement; measure; stop/review if exceeded |
| GPU | 0 GPU-hours | Technical qualification only |
| Checkpoints/model extraction | 0 | No representation extraction/fitting |
| Shared environment / ACM MM | 0 modifications | Isolated task-local environment only |
| Output | public-safe protocol/config/receipts/reports/scripts; private raw/staging outside Git | Privacy/exposure rules preserved |

If exact B1440 Design A is later authorized after P7-A2 GO, a separate resource plan is required; preliminary planning (not authorized, not a commitment): 50-participant resting EEG+BOLD+T1w/fmap payload likely tens of GB (measure at access; cap to be set), fMRIPrep CPU likely ~100–300 CPU-hours (assumption to be measured), feature extraction GPU/checkpoints separately authorized; no other subjects/dwMRI/derivatives acquired unless justified.

## 6. Deliverables and independent verification

If P7-A2 is authorized, public-safe deliverables under `pilot/transfer/p7/p7a2/`: fresh frozen protocol/config/pre-access freeze; Gate 0 access/license/exposure/independence audit; exact allowlist/checksum receipts (private allowlist outside Git); raw EEG/channel/unit/trigger/synchronization/dummy report; synthetic qualification battery/results; preprocessing source/implementation audit; real pilot channel/artifact/support/attrition report; fMRIPrep/target-path feasibility/resource report; independent verifier script/report/receipt (fresh recomputation of hashes, synthetic results, arithmetic, decisions, public safety); scientific/technical decision (`TECHNICAL_GO_FOR_FUTURE_SCIENTIFIC_PROTOCOL_FREEZE`, `TECHNICAL_NO_GO`, or `PARTIAL` per frozen rule) and separately scoped future proposal. STOP after P7-A2; no scientific execution is authorized by a P7-A2 GO alone.

## 7. Separately authorizable fallback options (not authorized; no automatic progression)

- **ATR CWL 39 (`atr-EfP-2025`) route:** access application + noncommercial license review; exact observation-count B1440/N3 on Prisma (694 volumes, TR 0.8 s; max 666 frames), requires verifying ≥20 participants with Prisma resting runs and explicit TR 0.8 s temporal-duration difference (duration-matched 1008 s infeasible; 480 frames span 384 s). Raw 63 EEG + ECG + 4 CWL allows raw pipeline; CWL offers artifact-correction option. Estimated resource scale similar/larger than P7-A2; access/noncommercial gate.
- **MULTI-CLARID ds005795 (CC0) reduced-budget route:** direct OpenNeuro; B720/B360 reduced-support contract only (max 284 frames; cannot meet B1440/N3 or P6 501 support); distributed preprocessed 500 Hz EEG (0.3–125 Hz, CWL-corrected; raw on request) requires declaring external-preprocessing track; 34 participants/14 attrition slots; snapshot 6.89 GB; technical qualification needed for exact names/units/reference/QC/support and fMRIPrep/DiMo.
- **Task/naturalistic transportability route (Design C):** only if independent resting replication infeasible; candidates ds002725 (21 participants, conflicts/1 attrition slot), ds002739 (24 participants, preprocessed-only/4 slots), ds002158 (20 zero attrition), ds007216 (conditional), ATR n-back (access gate); requires separate prospective protocol explicitly labeled cross-domain transportability, not resting-state replication.
- **ds003768 remediation route (Option 1):** not selected as primary; separately authorizable only with fresh P7-A1b caps and protocol. It cannot support B1440/N3 or P6 501-frame support (270 max under frozen AAS rules), must resolve raw flatline/channel mechanism, BCG criterion validity, realistic synthetic qualification, support/attrition over 33 participants (13 slots), and fMRIPrep feasibility; any successful remediation would still be a reduced-budget/support-changed estimand relative to B1440 unless a new prospectively justified contract is explicitly accepted.

No fallback begins automatically. Every fallback requires a new explicit researcher authorization, fresh access/license/exposure audit, fresh pre-access freeze and resource caps.
