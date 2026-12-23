# ICME-R11C Technical Protocol V1 — Final ds002725 Cohort Feasibility (FROZEN)

**Status:** `FROZEN_BEFORE_ADDITIONAL_PARTICIPANT_SIGNAL_ACCESS` (2026-12-23). Base HEAD `6949de14f43adffb7ada70abf6e8baae59bde843` on `codex/t0-transfer-r11b`.
**Purpose:** Separately authorized prospective cohort feasibility assessment for OpenNeuro `ds002725` v1.0.0 ClassicalMusic after R11B Pilot B failed individual mandatory gates.
**Historical decision preserved:** R11B `NO ADDITIONAL DATASET QUALIFIED` is not rewritten; R11B protocol/config/amendments/pilot results/receipts remain byte-identical. R11C reconsiders only the progression rule: Pilot B is permanently excluded; verified Pilot A is retained for training only; all remaining 19 participants must pass identical gates for 20 eligible participants.

## 1. Frozen participants, order and eligibility
- Nominal 21; **Pilot B permanently excluded**; **Pilot A retained training-only** (never evaluation).
- Remaining **19 participants** ordered deterministically by `SHA256("icme-r11c-order|20261223|" + participant_id)` ascending, frozen privately before signal access; public aliases `ds002725_screen_01..19`; no outcome/quality-based reordering.
- Sequential screening in frozen order: acquire/screen one participant at a time; **at the first confirmed mandatory participant-level failure**, independently reproduce the failure from raw/cached evidence and **STOP all further acquisition** because 20 eligible participants are then impossible. No replacement participants, no alternate task, no channel substitution/interpolation, no threshold relaxation.
- **Eligibility requirement:** 20 eligible = retained Pilot A + all 19 remaining participants passing all gates. If all pass: training-core 10 including Pilot A + untouched evaluation ≥10 by frozen R11B role hash; roles frozen only after eligibility.

## 2. Inherited technical contract (unchanged verbatim from R11B)
All preprocessing, alignment, artifact, QC, support and threshold definitions are inherited verbatim from `../icme_r11b/R11B_FROZEN_CONFIG.json`, `R11B_TECHNICAL_PROTOCOL_V1.md`, and Amendments V1/V2 as referenced/hashed in the R11C manifest:
- OpenNeuro ds002725 v1.0.0 ClassicalMusic; raw EDF 1000 Hz 47 signals; standard-19 zero-based EDF indices `[0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]`; units µV; reference FCz preserved.
- Alignment: code-10 scanner TTL exact 2 s; R11B Amendment V2 edge-dummy rule determines leading artifact-bearing dummy count `m`; `trigger k ↔ BOLD volume m+k`; `d=BOLD_nvol−nTTL∈[0,5]`; unique alignment required.
- Gradient AAS: MNE 1.13.2 `GradientRemover` window=(32,32), `tr_tol=1`, all 46 non-Status channels, crop `[trigger[32], trigger[nTTL−32])`, resample 200 Hz; gate cleaned standard19 1–15 Hz template residual ratio ≤0.10.
- ECG/QRS: winsorized ECG, MNE `find_ecg_events` 5–35 Hz auto threshold 10 s; refractory <0.25 s; gates retained≥2, mean 40–160 bpm, min RR≥0.25 s.
- BCG: MNE `compute_proj_ecg` SSP rank-2 frozen params; gates matched-domain QRS template residual ratio ≤0.30 and INPS harmonic power ratio ≥4.0.
- Channel/neural QC: cleaned standard19 1–15 Hz finite, std>1e-9, RMS≤median+6×IQR; any required-19 bad channel fails; no interpolation; median std 1–500 µV; all five 1–45 Hz bands finite >0.
- Contamination/support: R11B exact frame RMS threshold on standard19 1–15 Hz targets, direct outlier + SPM HRF (TR 2.0 s, 32 s) propagation, 16-s history/target non-overlap; mandatory valid contiguous **B360 N3≥120 frames**; B720/B1440 reported. No concatenation.

## 3. Task 2 low-cost sequential EEG screening
- Selective acquisition per remaining participant: full ClassicalMusic EDF + `channels.tsv`, `eeg.json`, `events.tsv`, `events.json`, `bold.json`, and **only first 16384 compressed bytes of BOLD NIfTI for gzip header volume count**; no full BOLD/T1w until all 19 pass screening.
- Run the frozen EEG screening wrapper (same R11B code path/inputs/thresholds) and verify: source integrity, EDF/channels/units, TTL alignment V2, gradient gate, QRS gate, BCG matched-domain/INPS gates, required-19 channel/neural QC, artifact contamination and contiguous B360 support.
- Verify wrapper equivalence on existing verified Pilot A payload before any new participant signal acquisition: reproduced metrics must match R11B Pilot A private metrics (including support longest 334 frames).
- At the first failed participant: classify error (download/source/dependency vs participant QC); implementation/download failures may be repaired only after root-cause verification; a genuine participant-level QC failure triggers an independent reproducer from raw/cached evidence and stops acquisition.
- Save private screening caches (cleaned standard19 200 Hz/eeg15, pre-BCG standard19, triggers, QRS times, metrics) and public alias-only results; preserve all attempts/failures.

## 4. Task 3 conditional cohort preparation (only if all 19 remaining pass)
- Acquire full ClassicalMusic BOLD + T1w + sidecars for all 19 remaining; run frozen R11B spatial pipeline (motion correction, direct EPI→MNI registration, DiFuMo-64 extraction with independent LS replay, contamination/support, task-conditioned nuisance: trial HRF+derivative, behavioral FEELTRACE channels, motion+derivatives, trend) and independent verification.
- Freeze valid supports, participant-disjoint roles (10 training-core incl Pilot A + 10 untouched evaluation) and stimulus-related nuisance/temporal-specificity controls; produce private analysis-ready caches; no fitting/prediction/outcome inspection.

## 5. Resources and stop
- Caps: additional payload ≤10 GB; private storage ≤40 GB; CPU ≤50 core-hours; ≤8 workers; RAM ≤48 GB; GPU 0. R11 concurrent never modified.
- Public-safe aggregate/alias records only; no participant identifiers/signals/private paths/hashes/caches. Commit/push verified public-safe milestones; clean worktree; local HEAD = remote HEAD. **Explicit STOP after ICME-R11C; no R12/further dataset searches.**
