# ICME-R2A — Resource Ledger

Status: public-safe resource accounting for ICME-R2A only (all failed/superseded attempts counted; no failed qualification attempt omitted). Private absolute paths, participant identifiers and raw data values are excluded.

## 1. Caps vs measured use

| Resource | Authorized cap | Measured / conservative accounting | Status |
|---|---:|---|---|
| Payload transfer (neural/imaging/physio payload) | ≤ 2,000,000,000 B decimal | **387,783,761 B** decimal (60/60 frozen allowlist objects; 24 EEG/EEG-sidecar/header/data files across 3 pilots, 12 anat, 12 func, 9 root metadata, 3 subject scans metadata; exact SHA-256/MD5/size verified) | PASS (19.4% of cap) |
| Public source/metadata downloads | ≤ 500,000,000 B decimal | ~0.61 MB private metadata scratch (GitHub API tree, raw root/selected small metadata, OpenNeuro GraphQL snapshot metadata, S3 ListObjectsV2 listing, official docs/tool reference checks); conservative estimate <5 MB including interactive metadata reads; no papers/repositories/containers downloaded | PASS |
| Incremental private storage | ≤ 8,000,000,000 B decimal | **388,804,121 B** apparent private-root bytes (`raw` 387,783,761 B + metadata ~0.6 MB + receipts/attempt preserves/logs/tmp; `du -sh` 470 MB allocated) | PASS (4.9% apparent / 5.9% block of cap) |
| New public-safe Git artifacts | Task cap ≤2 GB new storage | ~0.26 MB public-safe text/CSV/JSON/scripts (+ verification receipt) | PASS |
| CPU (all scripts, including failures/iterations) | ≤ 12 CPU-hours, ≤8 cores | single-thread scripts (1 core; no parallel CPU jobs): synthetic tests/iterations ~10 CPU-s, acquisition 3.33 CPU-s, qualification attempt 1 9.05 CPU-s, attempt 2 6.15 CPU-s, final attempt 3 7.09 CPU-s, repair regression tests 0.99 CPU-s, independent verifier recorded in receipt (<~15 CPU-s); measured script total ~47.6 CPU-s (~0.013 CPU-h); conservative session accounting including metadata/exploration/verification **<0.5 CPU-hours** | PASS |
| RAM | ≤ 32 GB | max RSS ~1,098 MB (qualification loaded one 72×300000 EEG raw at a time; well below 32 GB); acquisition max RSS 27.5 MB; synthetic tests max RSS 249 MB | PASS |
| GPU | 0 | **0 GPU-hours** | PASS |
| Containers | 0 | **0** container downloads/executions | PASS |
| Checkpoints | 0 | **0** new checkpoints; no checkpoint download | PASS |
| Model extraction/fitting/scoring/outcomes | 0 | **0** model fitting/scoring, feature extraction, BOLD signal analysis/ROI extraction, EEG–BOLD association, private/historical outcome access, literature review, manuscript work | PASS |
| Shared environment modification | 0 | **0**; reused existing read-only isolated MNE 1.13.2 task-local env with `PYTHONDONTWRITEBYTECODE=1`, threads=1 | PASS |

## 2. Event ledger (including failed attempts)

| Event | Attempt/status | Wall (s) | CPU (s) | Max RSS (KB) | Notes |
|---|---|---:|---:|---:|---|
| Metadata inspection / allowlist construction | succeeded | ~n/a | small (<10) | small | 607 KB private metadata scratch; 60-object allowlist frozen before payload |
| Synthetic test development/verification | several failed synthetic attempts then PASS 43/0 | ~1–2 s/attempt | ~1–2 s/attempt | ~250 MB | pre-acquisition; final frozen report 43 checks/0 failures; failed synthetic attempts counted conservatively |
| Real acquisition (`icme_r2a_acquire.py`) | PASS_ACQUISITION_ALLOWLIST_ONLY | 16.111 | 3.325 | 27,476 | 60/60 objects; 387,783,761 B; no failed downloads/retries |
| Qualification attempt 1 (`lib v1`) | FAILED implementation defects (Unicode micro units, physio embedded header) | 9.225 | 9.052 | 1,091,616 | preserved privately in `attempts/failed_qualification_attempt_1/` |
| Qualification attempt 2 (`lib v2`) | PARTIAL implementation diagnosis (physio structural fail) | 6.235 | 6.145 | 1,091,272 | preserved privately in `attempts/qualification_attempt_2_lib_v2/` |
| Qualification attempt 3 (`lib v3`, final) | completed public outputs | 7.176 | 7.085 | 1,097,776 | per-pilot wall 2.64/2.32/2.17 s; CPU 2.60/2.31/2.16 s |
| Repair regression tests (`v3`) | PASS 12/0 | 1.08 | 0.99 | 104,332 | validates repairs; no real data |
| Independent verification (`icme_r2a_independent_verify.py`) | PASS 106 checks/0 failures | 8.16 | 7.91 | 1,059,704 | CPU-only, no network/real-payload writes; reads private files only to recompute integrity/QC/gates |
| **Conservative total including failures/iterations/verification** | — | — | **<0.5 CPU-hours** | **≤~1.10 GB** | within ≤12 CPU-h, ≤32 GB |

## 3. Storage/quota snapshots (read-only)

- Before acquisition/at pre-access: `accre_storage`: Home 53.7G/186.3G soft/232.8G hard, files 304,897/3,000,000 soft; group storage volume 24.3T/25.5T quota/25.9T limit (last reported 2026-12-21 17:43:06); PanFS 5.8P total / 4.0P used / 1.8P free.
- After acquisition/qualification: Home 53.7G/186.3G soft/232.8G hard, files 305,182/3,000,000 soft; group storage volume 24.3T/25.5T quota/25.9T limit (unchanged rounded snapshot; shared storage ~95% utilized). Private ICME-R2A root 388,804,121 B apparent / 470 MB block; no historical artifacts modified/deleted.

## 4. Notes

- No payload/raw data were committed to Git; public artifacts contain only public-safe aggregate/QC information, frozen config/receipts, scripts and synthetic test reports.
- No failed qualification attempt was deleted or hidden; failed attempts/resources are preserved privately and counted above. Implementation repairs were versioned and regression-tested; no threshold/methodology change occurred.
- The independent verifier's own measured CPU/wall/RSS and public-safety/storage checks are in `ICME_R2A_INDEPENDENT_VERIFICATION_RECEIPT.json`. STOP after ICME-R2A; no further stage or resource use is authorized.
