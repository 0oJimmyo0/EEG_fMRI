# ICME-R11C — Final ds002725 Cohort Feasibility Report

**Decision:** **`NO_ADDITIONAL_DATASET_QUALIFIED_STOP_AFTER_FIRST_CONFIRMED_FAILURE`**
**Stage:** ICME-R11C complete; explicit **STOP after ICME-R11C; no R12 or further dataset searches.**
**Historical record:** R11B `NO ADDITIONAL DATASET QUALIFIED` and all R11B frozen artifacts/results/receipts are preserved byte-identically. R11C is a separately authorized prospective cohort assessment reconsidering only the two-pilot progression rule.

## 1. Task 1 freeze and wrapper qualification
- Frozen configuration `R11C_FROZEN_CONFIG.json`, protocol `R11C_TECHNICAL_PROTOCOL_V1.md`, manifest `R11C_FREEZE_MANIFEST.json` committed/pushed before any additional participant signal acquisition (freeze commit `1ecaec2`).
- Pilot B permanently excluded; verified Pilot A retained training-only (never evaluation); 19 remaining participants given deterministic frozen order by `SHA256("icme-r11c-order|20261223|" + participant_id)` independent of signal quality (private map; public aliases `ds002725_screen_01..19`).
- All R11B participant-level preprocessing/timing/threshold/support rules inherited verbatim: MNE 1.13.2 AAS window(32,32), Amendment V2 alignment/dummy rule, QRS/BCG SSP rank2 gates (BCG ratio ≤0.30, INPS ≥4.0), required-19 channel/neural QC, contamination/support B360 N3≥120; no interpolation/substitution/alternate task/threshold relaxation.
- Wrapper equivalence verified on existing R11B Pilot A payload before new participant access: reproduced gradient ratio 0.0028095, BCG ratio 0.258965, INPS 7.14982, QRS 1897 retained, channel QC identical, support longest **334** frames, valid 802, contaminated 24, outliers 4 — all exact matches (`R11C_WRAPPER_VERIFICATION_RECEIPT.json` PASS).
- One pre-payload implementation repair documented (`R11C_REPAIR_RECORD.md`): acquisition selector had counted functional `events.tsv`; fixed to restrict EEG suffixes to `/eeg/` before any participant payload downloaded; original script preserved.

## 2. Task 2 sequential screening outcome
- Selective acquisition proceeded in frozen order to **position 01 only** (`ds002725_screen_01`, public alias): full ClassicalMusic EDF + 6 primary metadata files + 16,384-byte partial BOLD header (for header volume count), total **177,081,517 B**, size/ETag-MD5/SHA256 verified. No full BOLD/T1w and no other participant EDF acquired.
- **Screen_01 result: `FAIL_EEG_SCREEN`** — mandatory BCG suppression gates failed:
  - Matched-domain QRS template residual ratio **0.53240 > 0.30 (FAIL)**
  - INPS harmonic power ratio **2.01164 < 4.0 (FAIL)**
  - All other mandatory checks passed: TTL alignment V2 (`m_leading=3, d_trailing=1, d=4`), gradient 1–15 Hz template ratio **0.00805 ≤0.10**, QRS gate (1850 retained after refractory, 73.6 bpm, min RR 0.25 s), required-19 channel/neural QC (0 bad channels), artifact contamination + contiguous support (**longest 201 frames ≥120 B360 N3**; B720 N3 optional not reached; B1440 optional not reached).
  - Alpha-overlap report ratio 0.559 (<0.75 flagged, report-only). No threshold/gate changes.
- **Independent failure reproduction:** separate scipy implementation on private raw/cached evidence (`R11C_FAILURE_REPRODUCTION_DS002725_SCREEN_01.json`) confirmed **CONFIRMED_PARTICIPANT_LEVEL_FAILURE**:
  - source acquisition hashes verified; no runtime/download defect;
  - independent filtered 1–35 Hz BCG template residual ratio **0.47816 >0.30**; unfiltered **0.55526 >0.30**;
  - independent filtered INPS harmonic ratio **2.00792 <4.0**; unfiltered **1.92952 <4.0**;
  - alignment/gradient/QRS/channel/support gates all independently consistent; failure is genuine participant-level BCG suppression/noise failure.
- **Automatic stop:** because all 19 remaining had to pass to reach 20 eligible with retained Pilot A, the first confirmed failure caps eligible participants at at most **19** (Pilot A + 18 unattempted), below required **20** and below 10 training-core + ≥10 untouched evaluation. Acquisition stopped immediately; **18 remaining participants unattempted**, no replacement, no alternate task.

## 3. Task 3 conditional cohort preparation
**Not triggered.** Task 3 required all 19 remaining participants to pass screening; screening stopped after first confirmed failure. No full BOLD/T1w acquisition, no spatial processing, no eligibility/role manifests, no analysis-ready cohort caches produced. Qualified eligible count **0**; untouched evaluation participant count **0**.

## 4. Resource ledger and public safety
- Additional payload (R11C): **177,081,517 B (~0.177 GB)** (<10 GB cap).
- Incremental private storage (full R11B+R11C private root): **1,911,086,180 B (~1.91 GB)** (<40 GB R11C cap).
- CPU: ~0.05 core-hours (wrapper check + one screen + independent reproduction), ≤1 worker, RAM <2 GB, GPU 0.
- Failed attempts preserved: acquisition selector pre-download repair, V1/V2 historical R11B alignment; R11C no new threshold/method changes.
- Public artifacts contain aggregate/alias/source metrics only; no participant identifiers, raw signals, private paths, caches or credentials committed.
