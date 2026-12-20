# P7-A0 — Proposed Subsequent Stage Scope (Proposal Only; NOT AUTHORIZED)

Status: **proposal only following P7-A0 metadata-only closeout; no subsequent stage is authorized by this document.** P7-A0 verified metadata-only closeout triggers STOP; await explicit researcher decision and fresh authorization. This proposal does not authorize payload transfer, preprocessing execution, feature extraction, model execution, scientific Ridge fitting/scoring, BOLD target decode, random controls, training/fine-tuning, GPU/Slurm jobs, shared-environment edits, ACM MM changes, development/exposed-test access or automatic stage progression.

## 1. Decision to be made by researcher before any next stage

| Option | Scope | Feasibility finding | Proposed action |
|---|---|---|---|
| **A. Exact B1440/N3 rest replication** | Historical primary contrast 480 vs 160 frames/participant at TR 2.1 s | **No metadata-qualified independent resting-state cohort with ≥20 participants** (all arithmetic/sample/exposure gates fail) | Do not authorize payload substitution under current contract; seek new acquisition/collaboration with ≥20 participants, ≥480 contiguous volumes, exact 19-channel names, documented trigger/dummy policy and verified independence. |
| **B. Predeclared reduced-budget external transport** | Explicit new estimand on **ds003768 v1.0.13**: primary B720 N3=240 vs N9=80; N6=120 sensitivity; B360 N3=120/N6=60/N9=40 supporting bridge | ds003768 metadata-qualified for reduced-budget payload gate only; exact B1440/N3 infeasible | Optionally authorize a bounded **P7-A1 payload/timing gate** (below) and later a fresh scientific protocol freeze if gate passes. Must be labeled reduced-budget, not exact B1440 replication. |
| **C. Fragmented/quasi-rest extension** | ds007216 ExperienceSampling extension | Conditional metadata only; marker/report anomalies; no probe-free rest block; B1440/N3 impossible; 24 participants/4 attrition slots | Not recommended as primary; only if explicitly scoped after anomaly resolution and new protocol review. |
| **D. Task-conditioned extension** | ds002739/ds002725/ds002158 | Not resting-state; raw/preprocessing metadata gaps; no fMRI/DiMo targets | Not recommended under current research question; would require separate protocol/authorization. |

## 2. Proposed P7-A1 scope if Option B is authorized (proposal only)

**Stage label:** P7-A1 — Bounded ds003768 reduced-budget payload/timing qualification gate (metadata-to-payload gate; no scientific replication).

- **Dataset pin:** ds003768 OpenNeuro v1.0.13, snapshot commit `a3b1ccbc491ab764618bda8611311eb710ebbe38`, DOI `10.18112/openneuro.ds003768.v1.0.13`, CC0.
- **Acquisition allowlist:** exact minimal rest subset only: **436 objects / 18,292,039,434 B** (~17.04 GiB) = 66 rest BOLD NIfTI + 66 BOLD JSON + 66 raw EEG `.eeg` + 66 `.vhdr` + 66 `.vmrk` + 7 root metadata files + 33 T1w NIfTI + 33 T1w JSON + 33 fieldmap NIfTI (optional fieldmaps within cap). No sleep runs, no `sourcedata/fMRI_processed_file_1` (217 GB), no eye-tracker data, no derivatives, no checkpoints. Fresh manifest/checksum receipt before transfer.
- **Exposure/role gate before payload access:** verify `NO_DOCUMENTED_ACM_MM_EXPOSURE` externally/authorization; freeze participant eligibility/role split using metadata-only deterministic rules before any target/outcome access; require ≥20 eligible participants (10 training-core + ≥10 untouched evaluation); evaluation targets never used for normalization/fitting/selection. Participant identifiers/private paths stay private; public receipts aggregate only.
- **Technical checks in P7-A1 (no model extraction/fitting/target decode unless separately authorized):**
  1. Per-run channel-name/order audit: exact standard 19 names in all included rest `.vhdr`; unit/scale/finite-value checks; verify 5000 Hz sampling (resolve root 250-Hz sidecar conflict); verify no missing/bad channels under predeclared QC.
  2. Temporal synchronization audit: parse 286 R128 markers vs actual BOLD NIfTI volume count/header for every rest run; verify TR 2.1 s, trigger spacing 2.1 s, dummy-volume policy (currently unknown), first/last-edge alignment, 16-s pre-trigger support availability, and realized valid-frame counts (expect 283–286 before extra exclusions). Verify no silent concatenation; record boundary/quality exclusions.
  3. Preprocessing feasibility: freeze/prospective gradient/BCG/ocular artifact-correction/QC pipeline on a predeclared calibration subset without target outcomes; verify determinism, units, output finite/rank checks, and resource usage; document deviations from historical release preprocessing and avoid evaluation-outcome tuning.
  4. Target feasibility: verify raw BOLD geometry/motion/registration/DiFuMo-64 extraction path with pinned official extractor and label order; verify TR/volume alignment; **do not run scientific BOLD target decode/model fitting** in P7-A1.
  5. Attrition report: quantify eligible participant count and per-participant max valid frames at B360/B720/N6/N9 tiers; decide GO/NO-GO for a future protocol freeze against ≥20 participants and ≥240 valid frames for B720 N3=240. If below gate, STOP/request protocol review; do not shrink or change budgets silently.
- **Resource caps proposed (planning only):** transfer ≤**20,000,000,000 B decimal**; peak private storage ≤**30,000,000,000 B decimal**; CPU ≤**24 core-hours**; GPU **0**; new checkpoints **0**; shared-environment changes **0**; scientific fitting/scoring/target decode **0**; no P7-B/P6 execution. Re-run `accre_storage`/`df`/`squeue` before launch; no automatic cap expansion.
- **Deliverables proposed if authorized:** refreshed provenance/allowlist receipts, channel/unit/finite audit, trigger-volume/timing/edge/dummy audit, preprocessing feasibility report, target-extraction feasibility report (metadata/header/QC only), attrition/role eligibility report with GO/NO-GO for next protocol freeze, resource ledger, independent verification report/receipt and public-safe closeout. Stop after P7-A1; scientific protocol freeze and execution remain separately unauthorized.

## 3. Proposed option for exact-replication path (if Option A chosen)

No payload stage is proposed on existing candidates because exact B1440/N3 is metadata-infeasible. Instead, researcher would need to specify/authorize a new data-acquisition or collaboration qualification target meeting at least: ≥20 participants with 10 training-core + ≥10 untouched evaluation roles; continuous resting-state runs with ≥480 contiguous volumes per participant at acceptable TR + 16-s pre-trigger EEG; exact standard 19-channel names verified in headers/sidecars; documented volume/trigger synchronization and dummy/boundary policy; clear license/independence/overlap status; and raw/preprocessed EEG/fMRI suitable for the qualified representations. P7-A0 performs no acquisition/contact.

## 4. Explicit stop and preserved blockers

- **P7-A0 is complete; STOP after verified closeout.** No payload acquisition, preprocessing execution, feature/model extraction, fitting/scoring, BOLD decode, GPU/Slurm work or stage transition is authorized by P7-A0.
- Preserve P4-S0 NO-GO, NATVIEW `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`, ds006040 exposure/sealed restrictions, NeuroBOLT development CLOSED/former locked-test EXPOSED, ACM MM isolation, F3 EEGPT/F4 REVE blocked statuses, and all historical P1–P6 artifacts/receipts.
- Do not reopen sealed ACM MM splits or use private drafts as authorization. If instructions conflict with `CURRENT_STAGE.md`, stop and report.
