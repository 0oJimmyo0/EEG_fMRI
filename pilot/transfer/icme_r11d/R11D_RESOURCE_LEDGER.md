# ICME-R11D Resource Ledger

**R11D caps:** payload ≤20 GB; incremental private storage ≤45 GB; CPU ≤100 core-hours; ≤8 workers; RAM ≤48 GB; GPU 0.
Preserve all R11B/R11C artifacts; no author contact, restricted access, scientific feature extraction, prediction, model fitting, outcome inspection, or R12 experiments.

## Final status (ICME-R11D complete; XP2 not qualified; ds002158 metadata-only fallback)
- **XP2 signal payload acquired:** **691,869,000 B (~0.69 GB)** = two pilot payloads only (10 selective files per pilot: raw/derivative/BOLD/T1w plus root metadata). **Zero non-pilot/cohort XP2 payload** acquired (Task 4 not triggered after Pilot B failure/Pilot A spatial failure).
- **Metadata-only downloads:** official paper/tags/commit metadata (~0.15 MB) + ds002158 public metadata/header/sidecar files **28,147,796 B** (no signal-extension files; inventory listing only). Total network bytes including metadata ~0.72 GB (<20 GB).
- **Incremental R11D private storage:** **767,695,438 B (~0.77 GB)** under private R11D root (payload, metadata, caches, receipts/attempts); prior R11B private root ~2.4 GB remains untouched; total <45 GB.
- **CPU:** ~0.1 core-hours conservative (two EEG stages ~80 s wall; Pilot A spatial attempt ~115 s wall; independent failure reproducer <2 min; synthetic qualification ~20 s; verification/download parsing <1 min); below 100 core-hours.
- **Workers:** ≤8 network threads during metadata-only listing/fetch; 1 CPU worker for signal stages; no concurrent R11 jobs/worktrees modified.
- **RAM:** <6 GB observed conservative; below 48 GB. **GPU:** 0.
- **Failed attempts/repairs preserved:** Repair 001 VHDR section parser (pre-cohort, discovered at Pilot A first EEG run; Task 1 re-audited 36/36, synthetic re-run PASS, Pilot A re-run); Repair 002 spatial B-spline Jacobian key typo (Pilot A spatial T1 QC; method/threshold unchanged; re-run); Pilot A initial failed header result retained in git history/repair record; simple `pip install SimpleITK==2.5.7` into Python 3.11 was unavailable on index (no package added; used existing task-local Python 3.9 SimpleITK 2.5.7 environment, zero payload byte additions beyond metadata). Pilot B genuine failure and Pilot A spatial QC failure preserved. No threshold or methodology relaxation.
- **Public artifacts:** aggregate/alias metrics only; no participant identifiers, raw signals, private paths/hashes/caches, predictions or credentials committed. Explicit STOP after ICME-R11D.
