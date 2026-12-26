# P4-S0 — Scientific Decision

Status: **P4-S0 COMPLETE — metadata/source qualification only. Decision:
NO-GO for ds006040 acquisition or external validation under current
authorization. STOP and return to reviewer.** No dataset files were acquired,
no features/targets extracted, no roles assigned, no fitting/scoring performed,
no GPU/Slurm job run, no new checkpoints created, and no ACM MM/NATVIEW artifacts
modified.

## 1. Decision in one paragraph

OpenNeuro ds006040 v1.0.2 (CC0, 28 released adults) is metadata-identifiable and
nominally relevant: paired eyes-open/eyes-closed resting scans include Scan ON
simultaneous EEG-fMRI with author-processed 5000-Hz, 63-EEG+1-ECG, FCz EEG
derivatives and fMRIPrep-23.0.1 MNI BOLD derivatives at native TR 2.0 s.
However, **NO-GO is recommended now** for two independent reasons. First, actual
technical eligibility is **UNKNOWN** from metadata/source inspection alone:
common standard-19 rest montage availability, rest-specific trigger↔volume
parity, dummy-volume provenance, strict boundary/timing residual, unit/finite
signal state, preprocessing-edge support, ≥120 contiguous valid frames, target
geometry/atlas coverage and quality attrition are all unverified; exact
B1440/N3 (480 contiguous frames) is arithmetically **FAILED** at TR 2.0 s and
360–380 s nominal duration, leaving only the already duration-scaled B360 design
as a hypothesis. Second, the cross-project independence gate is **FAILED under
current authorization**: committed ACM MM documentation at read-only HEAD
`8e389b1…` establishes prior exposure of **16/28** participants (8 active-task
development + 8 prospective-qualification participants; one GRAD run excluded
for `n_tp=188 != 190`) and records the remaining **12** nominal participants as
sealed/unavailable; exposed participants cannot be claimed untouched, sealed
participants require separate explicit authorization/fresh audit, and no
authorized pool can establish ≥20 eligible / ≥10 untouched evaluation
participants. The minimal acquisition plan is retained as a conditional proposal
only; it is not authorized and cannot by itself resolve the independence gate.

## 2. Exact evidence supporting NO-GO

1. **Technical eligibility not established (all `UNKNOWN` except noted):**
   - Nominal release has 28 subjects, 28×2 paired EO/EC rest ON files, raw and
     derivative JSON sidecars consistent on 5000 Hz/63 EEG+1 ECG/FCz/60 Hz and
     TR=2.0 s; no rest `channels.tsv`, `events.tsv` or `scans.tsv` exists.
   - **FAILED:** exact B1440/N3 contiguous 480-frame is impossible (480×2.0 s =
     960 s vs nominal rest 360 s / 190 TR=380 s inconsistency).
   - **UNKNOWN requiring acquisition/qualification:** actual rest chanlocs and
     standard 10–20 19-channel completeness/order; actual sample units/finite
     values; rest scanner trigger identity/spacing/volume parity; dummy/start
     volume provenance; strict boundary-residual timing; conservative
     preprocessing/resampling edge support (3.358 s is NATVIEW-derived, not
     established for the 5000-Hz lineage); ≥120 contiguous valid frames;
     fMRIPrep BOLD volume counts/affine/qform/sform/mask/DiFuMo-64 coverage;
     motion-confound handling; quality attrition across rest runs.
   - Source inconsistencies reinforce that nominal metadata cannot substitute
     for qualification: paper equipment table 61 vs methods/README/sidecars 63
     cortical channels; paper "every 4 seconds" trigger statement vs TR 2.0 s;
     paper/README 360 s vs 190 TR=380 s; paper reports different quality
     subsets (26 fMRI QC, 21 gradCPT, 19 checkerboard) and README lists 7
     present participants excluded from a paper validation; provider manifest
     per-file sum 729,766,797,903 B disagrees with snapshot-level
     185,217,929,633 B and has 13 duplicate filename records.
2. **Cross-project exposure/independence failure:**
   - Read-only committed ACM MM docs establish 8 development + 8 prospective
     qualification ds006040 participants (16/28) used in active-task GRAD/IMGRAD
     studies; remaining 12 recorded sealed/unacquired. Exact rest-file exposure
     beyond committed docs is `UNKNOWN`/not inspected; private ACM data/caches/
     outcomes/sealed manifests were not opened. No exposed participant is
     claimed untouched; the 12 sealed participants are not available without
     separate authorization.
   - Therefore ≥20 eligible / ≥10 untouched evaluation participants cannot be
     established from the currently authorized clean pool.
3. **Compatibility deviations require a matched discovery bridge:** ds006040
   would use a changed 19-channel montage (vs frozen 26-channel discovery
   features), 5000-Hz/FASTR+PAS/FCz preprocessing lineage, native TR 2.0 s vs
   2.1 s (120 frames = 240 s vs 252 s) and fMRIPrep BOLD/confounds. Fresh frozen
   19-channel CBraMod/LaBraM feature extraction and a **matched NeuroBOLT
   discovery bridge** on existing verified training-role caches are mandatory
   before any external outcome scoring, even with contiguous support; cached
   26-channel features cannot be converted. No such bridge or extraction was
   performed or authorized here; P4-B0 declines causal budget interpretation and
   C-fixed absolute df remains 3.6 at B360 vs 14.4 at B1440.
4. **ds003768 is not a fallback:** bounded metadata comparison shows 33
   participants and rest/sleep raw files but no derivatives directory, no
   processed fMRI/ROI targets, and a README-vs-sidecar 5000-vs-250 Hz conflict;
   it requires separate preprocessing, protocol, resource and independence
   authorization and was not acquired/qualified.

## 3. What P4-S0 does not conclude

- It does **not** conclude that ds006040 can never become technically feasible,
  nor that the central representation × allocation hypothesis is false or lacks
  external transportability. Technical/source incompatibility and cross-project
  exposure are qualification/governance blockers, not scientific falsification.
- It does **not** create an external validation result; none exists. P1–P3 and
  P4-B0 remain same-cohort discovery evidence only, with P4-B0 descriptive/
  non-causal caveats.
- It does **not** revise NATVIEW's original P4-B1 `BLOCKED_ELIGIBILITY_GATE` or
  P4-R `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`; no NATVIEW rerun is authorized.
  P4-R reviewer qualifications are recorded without changing original receipts:
  boundary-residual inconsistency does not prove physical EEG–BOLD
  misalignment; 3.358 s is not independent proof of complete resampling-edge
  safety; whole-recording vs block-local resampling grids may differ; montage
  infeasibility applies only to the three tested candidates; changed montage
  requires matched discovery bridge even with contiguous support.

## 4. Exact conditions that would justify revisiting

A future reviewer would need to provide separate explicit authorization covering
all of: (a) resolution of cross-project independence/exposure—either approving
a documented role split with explicit acknowledgement of exposed participants
and an authorized untouched evaluation pool of ≥10, or unsealing/reviewing the
sealed participants under fresh exposure audit, or selecting a different
independently sourced cohort; (b) bounded Q0/Q1 metadata/header then minimal
technical qualification per [P4S0_MINIMAL_ACQUISITION_PLAN.md](P4S0_MINIMAL_ACQUISITION_PLAN.md)
(Q1 224 objects, 16,190,249,905 B, ≤40 GB peak storage, ≤4 CPU-core-hours,
zero GPU; no fitting/outcomes); (c) fresh qualification receipt proving all
montage/unit/timing/dummy/edge/contiguous-support/target gates and ≥20 eligible /
≥10 untouched evaluation participants; (d) approved fresh caps/environment/
atlas receipt and matched 19-channel NeuroBOLT discovery bridge before external
outcome scoring; (e) fresh role/seed manifest, evaluation isolation and
independent post-verification. Until then, stop.

## 5. Final action

P4-S0 is complete and **stops here**. Public-safe qualification, source map,
independence audit, acquisition proposal, protocol contract, resource plan and
verification report are under `pilot/transfer/p4/alternative/`. No acquisition
or experiment should begin without a new explicit researcher authorization.
