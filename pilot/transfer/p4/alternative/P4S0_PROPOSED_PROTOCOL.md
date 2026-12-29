# P4-S0 — Proposed Compatibility Contract and Revised External Protocol

Status: **PROPOSED ONLY — NOT AUTHORIZED, NOT EXECUTED.** No ds006040
acquisition, signal/target/feature extraction, role assignment, fitting or
outcome scoring was performed. This document is a compatibility contract for a
potential future reviewer-approved stage; it preserves the central ICME/ICML
question and all frozen thresholds. Under current authorization/exposure the
recommendation remains **NO-GO** ([P4S0_SCIENTIFIC_DECISION.md](P4S0_SCIENTIFIC_DECISION.md)).

## 1. Preserved scientific contract (unchanged from P4/P4-R)

- **Question/design:** at fixed total paired-supervision budget, compare
  participant-diversity (`N=9`) versus within-participant observations (`N=3`)
  for conventional band-power versus frozen pretrained pooled CBraMod features
  and their prespecified controls, without changing the central estimand or
  lowering thresholds.
- **Budget/frames/design:** duration-scaled `B_ext=360` target frames per
  condition, `N=3` = 120 frames/participant and `N=9` = 40 frames/participant
  (`3×120 = 9×40 = 360`), ratio 3:1; centered 120-frame participant support from
  one uninterrupted valid run (ties earliest; no concatenation across gaps, runs
  or sessions); nested 40-frame N=9 placement using the frozen quantile payload
  `p4-start|20261220|u|d|p`; 12-block affine-plane `AG(2,3)` BIBD; 10 training
  core participants, 12 evaluation target (10–12 if 20–21 eligible), 10
  leave-one-training-core-out 9-participant universes, 12 draws; target
  `10 × 4 families × 2 N × 12 draws = 960` unique fit units.
- **Feature families:** primary `band_power` and `pretrained_cbramod`; secondary
  controls `random_cbramod` (seed 12345 state hash recorded) and
  `pretrained_labram`; no new checkpoints; no model training/fine-tuning.
- **Arms:** Arm A matched three-fold participant-grouped alpha selection
  (11-point normalized grid; inner fit/validation frame budgets 240/120
  matched; outer `alpha_actual=alpha_norm*n_fit`) is primary; Arm C-fixed
  `rho=0.01` robustness control solves effective df `Σ s_i²/(s_i²+t)` by
  bisection on fitting-partition singular values only. At B=360, C-fixed target
  effective df is **3.6 outer / 2.4 inner** (versus 14.4 at B=1440); absolute
  effective df must be reported and no causal supervision-budget claim is
  licensed.
- **Primary endpoint/criterion:** participant-macro, ROI-macro common-reference
  NMSE; primary interaction
  `I_ext = [NMSE_BP(9) − NMSE_PT(9)] − [NMSE_BP(3) − NMSE_PT(3)]`;
  confirmatory criterion unchanged and not lowered: (1) `I_ext < 0`;
  (2) `|I_ext| ≥ 0.01`; (3) ≥75% evaluation participants negative; (4)
  two-sided 95% conditional evaluation-participant bootstrap CI upper bound
  `<0`. Conditions 1–3 alone are descriptive screen only. Secondary metrics,
  ranking reversal, random/LaBraM controls, hierarchical sensitivity bootstrap
  and predeclared failure categories remain as in
  [P4_STATISTICAL_ANALYSIS_PLAN.md](../P4_STATISTICAL_ANALYSIS_PLAN.md).
- **Minimum gate:** require **≥20 eligible participants** and **≥10 untouched
  evaluation participants** before any role assignment or external outcome
  access. Never fabricate, rename, zero-fill/interpolate channels, drop
  electrodes progressively to reach 20, lower thresholds, concatenate, or
  substitute cohorts after outcomes.

## 2. Candidate-specific deviations (explicit, not silent)

If a future reviewer ever authorizes ds006040 v1.0.2 qualification, the
following facts make it a **transportability test with documented deviations**,
not exact replication of discovery or NATVIEW:

| Dimension | Discovery/NATVIEW contract | ds006040 v1.0.2 actual or nominal | Required handling |
|---|---|---|---|
| Cohort/tasks | NeuroBOLT discovery caches (12 training participants/15 scans); NATVIEW eyes-open rest | OpenNeuro ds006040 v1.0.2, CC0, 28 released adults; primary fixed **EOON** eyes-open rest paired with `EO` BOLD | New versioned protocol only; no reuse of NATVIEW/P4-B0 as external result; no cohort substitution. |
| TR / frame duration | Discovery TR 2.1 s; NATVIEW TR 2.1 s; 120 frames=252 s | Native TR **2.0 s**; 120 frames=**240 s**; B360 allocated target time 720 s | Use native TR 2.0 s; report 5% frame-duration change and non-identical temporal sampling/HRF sampling; do not interpolate TR to 2.1 s. |
| EEG source/preprocessing | NeuroBOLT release processed `.set`; NATVIEW author-preprocessed 250 Hz pipeline | Author derivative `desc-anc0qrsrm` (FASTR gradient + median-PAS QRS, `ANC=0`, ECG channel excluded; sidecar 5000 Hz, 63 EEG+1 ECG, FCz, 60 Hz; paper says bandpass 0.5–100 Hz; no notch/ASR details in repo script) | Use provider derivative as-is; do not rerun MATLAB or add data-dependent filtering/normalization. Record FASTR/PAS/paper-filter/reference lineage as deviation and verify actual released filter/unit/event state from acquired derivative before any feature extraction. |
| Montage/features | Verified 26-channel discovery contract; P4-R recommended standard 10–20 19-channel canonical order | Released cap nominal 63 EEG channels; actual rest 19-channel availability **UNKNOWN** | Fixed canonical standard 10–20 19-channel order `Fp1, Fp2, F7, F3, Fz, F4, F8, T7, C3, Cz, C4, T8, P7, P3, Pz, P4, P8, O1, O2`; all 19 exact labels required per included run; **fresh** band-power and frozen CBraMod/LaBraM feature extraction on 19 channels; cached 26-channel features cannot be converted. **Matched NeuroBOLT discovery bridge mandatory before external outcome scoring (§5).** |
| Resampling/window | 250→200 Hz (NATVIEW); MNE event mapping/inclusive 16-s 3200-sample window | 5000→200 Hz native derivative if verified; units unspecified in JSON | Verify units once, use exact verified mapping/window functions with synthetic+real parity; inclusive endpoint `[end-3200,end]` at 200 Hz; re-derive 5000→200 Hz event rounding and filter/resampling edge margin from pinned MNE semantics; 3.358 s is only a conservative NATVIEW figure, not independently established for this lineage. |
| Timing/dummy-volume | Strict reconstructed boundary-residual enforcement; resolved dummy policy | Rest trigger table absent from README; paper "every 4 seconds" conflicts with TR 2.0 s; no rest events/scans TSV; dummy policy undocumented | Identify actual rest scanner trigger markers in `.set`/`.urevent` plus any provider evidence; require exact constant marker spacing consistent with BOLD TR 2.0 s, marker↔volume parity, unique/monotonic retained markers, ordered in-range boundaries, constant boundary-restored residual up to single session offset (exact tolerance predeclared in qualification receipt), and explicitly established dummy/start-volume provenance. Count consistency alone is insufficient; unresolved dummy policy blocks fitting. |
| Target/fMRIPrep | Official NeuroBOLT DiFuMo-64 extractor; NATVIEW MNI BOLD + motion `.1D` | fMRIPrep-23.0.1 `space-MNI152NLin2009cAsym_desc-preproc_bold` 3.5 mm, confounds TSV; actual geometry/mask/volumes unverified | Pin nilearn/atlas label-order digest, verify affine/qform/sform/resampling, finite target/mask coverage, and freeze exact motion-confound columns from confounds TSV before extraction; no target/data-dependent filtering; common-reference variance computed only from each training universe's 9 participants' training supports. |

## 3. Eligibility and pre-outcome qualification gates (all must pass)

For every candidate participant, inspect only primary fixed `EOON` paired `EO`
run metadata/signals before outcomes:

1. **Version/identity:** pinned ds006040 v1.0.2 commit and allowlist match;
   exact object sizes/SHA-256; no missing/extra objects; single deterministic
   run per participant; no outcome-based run/task selection.
2. **Montage:** actual `.set` chanlocs labels/order contain all 19 canonical
   standard 10–20 labels exactly once, with matching sidecar/channels
   declarations; no fabrication/renaming/interpolation. Missing any required
   electrode makes the run ineligible.
3. **Units/finite signal:** verify provider/EEG units and convert V→µV once per
   verified sidecar/contract; all retained samples/windowed values finite; no
   silent clipping, imputation or concatenation.
4. **Strict timing/events:** validate trigger marker identity, regular spacing
   consistent with TR 2.0 s, mapping to BOLD volumes, duplicate/non-monotonic
   rejection, boundary duration ordering, constant reconstructed timing residual
   up to one session-level crop offset, and explicitly established dummy-volume
   policy. Unresolved provenance = gate fail/stop, not a sensitivity workaround.
5. **Temporal support:** exact 16-s inclusive window `[end-3200,end]` at 200 Hz
   with history; require bounds `end≥3200`, `end≤n200−1`; enforce no boundary
   cut/recording-edge crossing inside the extended window plus timing tolerance
   and the re-derived preprocessing/resampling edge margin (conservative
   NATVIEW-derived 3.358 s may be used only as an initial bound pending exact
   re-derivation for the 5000-Hz lineage); require **≥120 contiguous valid target
   frames in one uninterrupted run** for Design A. Fragmented supervision is
   not silently permitted; it would require a separately approved estimand
   amendment and matched discovery bridge (P4-R Design B rule).
6. **Target/atlas:** verify actual BOLD volume count/geometry/affine/mask,
   finite values, ordered DiFuMo-64 label digest, motion-confound handling and
   no NaN target frames in the selected support; common training-only
   reference variance computed from the 9-universe training participants only.
7. **Independence:** fresh participant-level cross-project exposure/overlap
   audit must first establish an authorized pool satisfying ≥20 eligible and
   ≥10 untouched evaluation participants; 16/28 established ACM-exposed
   participants cannot be claimed untouched, and 12 sealed participants require
   separate explicit authorization. If this gate fails, stop before acquisition
   or outcomes.
8. **Role/freeze gates:** only after all above pass and a separate execution
   authorization is granted: metadata-only participant role split (seed
   `20261220`; first 10 training core, remainder untouched evaluation), frozen
   role/seed manifest, fresh readiness receipt binding code/config/atlas/
   checkpoints/checkpoints hashes/source data hashes, evaluation isolation
   (evaluation targets never in scaling/selection/fitting), independent
   post-verification replay.

If fewer than 20 participants are eligible or fewer than 10 untouched evaluation
participants remain, **stop and return to reviewer**; do not shrink the design,
lower thresholds, drop electrodes, fabricate/interpolate, switch to ECON/task
post hoc, or substitute another cohort without new explicit authorization.

## 4. Why ds006040 cannot currently be treated as a fresh independent cohort

The qualification/exposure audits found: (i) actual technical eligibility of all
28 nominal participants is `UNKNOWN` from metadata alone (montage, rest
triggers/volume parity, dummy provenance, strict timing/edges, contiguous support
and target geometry unverified); (ii) exact B1440/N3 is nominally impossible
(190 TR×2 s=380 s vs 960 s needed for 480 frames), so only B360 could be
considered; (iii) committed ACM MM documentation establishes prior exposure of
16/28 participants and records 12 sealed/unavailable participants. Therefore
P4-S0 recommends **NO-GO** now; this protocol is conditional documentation only.

## 5. Mandatory matched NeuroBOLT discovery bridge before external outcome scoring

Because ds006040 revives a **changed 19-channel montage** (versus the frozen
26-channel discovery contract), native 5000-Hz/FASTR+PAS/FCz preprocessing
lineage, and TR 2.0 s temporal contract, any future authorization that proceeds
to external testing must first execute a minimal matched discovery-cohort bridge
on the **existing verified NeuroBOLT training-role caches only** (12 training
participants/15 scans; zero new data access, zero training, zero new
checkpoints):

- same fixed standard 10–20 19-channel canonical order and exact same
  preprocessing/resampling/window/feature formulas used for ds006040;
- **fresh frozen extraction** for CBraMod/LaBraM on the reduced montage;
  pooled 26-channel features cannot be sliced or converted because both model
  families mix channel tokens/positions;
- same support/fragmentation rule (Design A contiguous primary), budgets
  `B=360` (`N3=120`, `N9=40`), 12-block BIBD, Arm A selected-alpha/C-fixed
  controls, common-reference invariant and minimal predeclared matched units;
  report bridge results descriptively and preserve the existing P4-B0 B360
  bridge as historical descriptive evidence, not causal budget proof;
- the bridge is **required before any external outcome scoring** and does not
  by itself establish external validation; if any future protocol change
  involves fragmentation or further temporal-support change, the same matched
  bridge requirement applies. No bridge execution is authorized in P4-S0.

## 6. P4-R reviewer qualifications preserved (explicit corrections, not rewrites)

Recorded here and in [P4S0_VERIFICATION_REPORT.md](P4S0_VERIFICATION_REPORT.md)
without altering original P4-R receipts or the preserved NATVIEW verdict:

1. **Boundary reconstruction inconsistency** in NATVIEW does not prove physical
   EEG–BOLD misalignment; it establishes failure of the enforced reconstruction
   rule/timing provenance, not a physical offset.
2. The **3.358-s preprocessing margin** is a conservative derived bound for
   NATVIEW's 250-Hz lineage, not independent proof that complete resampling-edge
   safety was established for every possible pipeline/cohort; margins must be
   re-derived for ds006040's 5000-Hz lineage.
3. **Whole-recording versus block-local resampling grids may differ**; support
   geometry depends on where filtering/resampling are applied relative to
   blocks/gaps, so a global-grid count cannot be assumed identical to a
   block-local valid-frame count.
4. The NATVIEW **montage infeasibility applies only to the three tested
   candidates** (frozen 26, standard 19, standard 19+Oz), not to all possible
   caps/montages; ds006040's own actual rest channel availability remains
   `UNKNOWN` and must be verified from `.set` chanlocs.
5. A **changed montage requires a matched NeuroBOLT discovery bridge even with
   contiguous support**; contiguous support alone does not license reuse of
   26-channel cached features or external scoring.
6. Original **NATVIEW P4-B1 `BLOCKED_ELIGIBILITY_GATE` and P4-R
   `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY` remain preserved**; do not rerun
   NATVIEW or revise its NO-GO.

## 7. Authorization stop

P4-S0 stops before any acquisition, extraction, role assignment, fitting or
outcome scoring. Only a new explicit researcher authorization resolving
cross-project independence/access and approving exact bounded resources could
start a future stage; no automatic progression is licensed by this draft.
