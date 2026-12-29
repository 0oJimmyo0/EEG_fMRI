# P7-A0 — Proposed External Replication Protocol (Proposal Only; NOT AUTHORIZED)

Status: **PROPOSED / NOT AUTHORIZED FOR EXECUTION. Metadata/source planning only, 2026-12-19.** No payload acquisition, preprocessing, feature extraction, model execution, Ridge fitting/scoring, BOLD target decoding, GPU job or Slurm job is authorized or was run in P7-A0. This document proposes what a future explicit authorization could consider after researcher decision and a separately authorized P7-A1 payload/timing gate.

## 1. Feasibility-driven protocol choice (explicit, not silent)

**Exact historical B1440/N3 independent resting-state replication is metadata-infeasible across all audited candidates** (see `P7A0_ALLOCATION_FEASIBILITY.md`): no independent resting-state cohort with ≥20 participants has 480 contiguous valid target frames per participant at a qualifying TR and clean metadata. Concatenation across runs/gaps/sessions is forbidden; task-conditioned or probe-fragmented data may not be silently relabeled resting-state; and no dataset may be selected by outcomes.

Therefore two explicit researcher choices remain (neither authorized now):

1. **Exact-replication path (no metadata-qualified cohort currently):** do not acquire a substitute cohort; stop or pursue new data acquisition/authorized collaboration with a ≥20-participant resting-state protocol that provides at least 480 contiguous volumes per participant at acceptable TR plus 16-s pre-trigger EEG support and exact 19-channel names. Do not weaken the estimand silently.
2. **Pre-registered reduced-budget external transport path (proposed candidate: ds003768):** explicitly change the estimand to a predeclared reduced-budget contrast, with N6 as a separate declared sensitivity, on a candidate that passes a future P7-A1 payload/timing gate. This is **not** exact B1440/N3 replication and must not be titled or interpreted as such.

## 2. Proposed reduced-budget protocol for ds003768 v1.0.13 (proposal only)

### 2.1 Cohort identity and provenance

- **Dataset:** OpenNeuro ds003768 v1.0.13, snapshot commit `a3b1ccbc491ab764618bda8611311eb710ebbe38`, DOI `10.18112/openneuro.ds003768.v1.0.13`, CC0. Symbolic checkouts are insufficient; transfer must pin exact public manifest and fresh per-object checksums.
- **Expected participants/runs:** 33 nominal participants, each with two 10-min rest runs (66 rest runs total; one pre- and one post-visual-motor adaptation task). Sleep runs are excluded (non-rest and <480 frames).
- **Deterministic run selection (metadata-only, pre-outcome):** predeclare **rest run 1 (pre-adaptation)** as the primary run for every participant; do not choose run 2 by outcome. A predeclared sensitivity on run 2 may be reported separately only if its analysis plan is frozen before any outcomes; never pick whichever run improves results.
- **Role split:** require ≥20 eligible participants (10 training-core + ≥10 untouched evaluation). Freeze role assignment with a documented metadata-only seed/rule before any external target access; training/evaluation participants disjoint; evaluation targets never used for normalization, alpha selection, complexity mapping, role selection or fitting. If fewer than 20 participants pass pre-outcome payload QC with the required support, **stop and seek protocol review**; do not shrink evaluation to <10 or concatenate runs.

### 2.2 Preprocessing and observation support (subject to P7-A1 gate)

- Preserve exact 19-channel order (`Fp1, Fp2, F7, F3, Fz, F4, F8, T7, C3, Cz, C4, T8, P7, P3, Pz, P4, P8, O1, O2`); no interpolation/renaming/re-referencing beyond a predeclared documented track.
- Preserve 16-s pre-trigger interval `[t−16 s,t)` at 200 Hz (3200 samples); ds003768 native 5000 Hz must be deterministically anti-alias resampled with endpoint/unit checks; verify channel names, µV scale, finite values and no out-of-window leakage.
- Raw ds003768 EEG requires own gradient/BCG/ocular artifact correction and QC. The payload gate must freeze a prospective artifact-correction/QC pipeline (not tuned to outcomes), document all deviations from historical release preprocessing, and fail closed on non-finite/bad channels. No extra data-dependent filtering tuned on evaluation outcomes.
- Target: ordered DiFuMo-64 ROI series extracted from raw BOLD after pinned fMRI preprocessing (motion correction/slice timing/registration/confounding as frozen in the authorized protocol), using the pinned official NeuroBOLT/nilearn extraction convention; verify atlas label order, finite ROI coverage, TR 2.1 s and trigger↔volume parity. No target decode in P7-A0.

### 2.3 Proposed budgets and primary contrast

Because ds003768 has 286 R128 triggers per rest run (realized 283–286 valid frames after 16-s history; conservative floor 278), the metadata-only feasible reduced budgets are:

| Role of contrast | Budget | N3 frames/participant | N6 frames/participant | N9 frames/participant | Exact sums | Duration at TR 2.1 s (N3/N6/N9) | Feasibility |
|---|---|---:|---:|---:|---|---|---|
| **Proposed primary reduced-budget** | **B720** | **240** | **120** | **80** | 720 each | 504 / 252 / 168 s | Metadata-qualified after payload gate if ≥20 participants retain ≥240 valid frames (43–46 frame margin realized; 38 conservative) |
| **Proposed supporting bridge** | **B360** | **120** | **60** | **40** | 360 each | 252 / 126 / 84 s | Large metadata margin; preserve P4-B0 B360 attention caveat |
| **Not available as exact primary** | **B1440** | **480** | **240** | **160** | 1440 each | 1008 / 504 / 336 s | N3=480 impossible (max 286 triggers); N6/N9 arms fit arithmetically but cannot restore missing N3 arm |

- Primary contrast (only if researcher approves reduced-budget protocol): B720 `N3=240` vs `N9=80` at TR 2.1 s using the same fixed-budget representation × allocation interaction logic as historical P3/P5 (`I = [NMSE_BP(N9) − NMSE_PT(N9)] − [NMSE_BP(N3) − NMSE_PT(N3)]`, common-reference NMSE, participant-macro/ROI-macro, paired inference over untouched evaluation participants). This is a **new reduced-budget estimand**, not a confirmatory test of the exact historical B1440 effect.
- N6 sensitivity: B720 N6=120 frames/participant; B360 N6=60; B1440 N6=240 only if separately listed as sensitivity and never substituted for N3. Because B1440 N3 is impossible, any N6 arm at B1440 cannot be called exact B1440 primary replication.
- Placement/nesting: preserve participant-grouped inner validation, pair-balanced allocation blocks, nested smaller-budget segments inside participant's full-support interval, deterministic metadata-only seeds and pre-outcome role/eligibility freeze. No concatenation, no outcome-based temporal selection, no participant selection by outcomes.
- Qualified representation/inventory: only P6-A1 accepted contracts C1/C2/F1/F2/M1/M2 with exact dimensions and preprocessing tracks preserved; F3/F4 excluded and blocked. Do not change historical 26-channel P5-B1 result or retroactively reinterpret it.

### 2.4 Proposed redefined evaluation criterion (proposal only, not frozen science)

A future protocol freeze must predeclare a redefined minimum effect/practical criterion for the reduced-budget contrast rather than importing historical B1440 thresholds unexamined. At minimum it must require: directional negative interaction with predeclared magnitude floor; negative paired interaction in ≥75% of untouched evaluation participants; two-sided 95% participant-level paired bootstrap CI upper bound <0; and full reporting of per-participant/per-universe/per-draw rankings, absolute N3/N9 benefits, boundary alpha/effective-df rates, and failure categories. Any threshold change must be explicit in a future protocol document and cannot be applied retrospectively to P5-B1.

## 3. Conditional fragmented/quasi-rest extension (ds007216) — not primary

ds007216 v1.2.0 is not proposed as primary. It could only be considered under a future explicitly authorized fragmented/quasi-rest extension if the researcher accepts intermittent experience-sampling probes and resolves marker anomalies (one -2 ES run, one -32 GradCPT run referencing absent raw EEG object, one session with zero raw Tr markers requiring derivative event files, two sessions lacking reports, no fMRI derivatives). Its maximum valid frames (280–398 per participant) still make exact B1440/N3 impossible; B720/B360 and N6/N9 sensitivity are only metadata-arithmetic plausible. It must not be pooled with ds003768 as independent participants.

## 4. What remains unauthorized

- **P7-A1 payload gate / any dataset transfer:** not authorized until explicit researcher approval with exact object allowlist, byte cap, role/exposure verification, fresh manifest/hash receipt, and fresh audit.
- **P7-B / scientific replication execution:** not authorized; P7-A0 does not freeze a scientific protocol or acquisition.
- **Existing blocks:** do not run P6-A1b, P6-B0, P6-B1, P6-C, P6-D, no new neural training/fine-tuning, no BOLD target decode, no feature extraction, no scientific Ridge fitting/scoring, no ACM MM modification, no development/exposed-test access, no reopening NATVIEW freeze or ds006040 sealed splits.
