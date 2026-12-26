# P7-A1a — Resource Ledger

Status: **resource caps respected; independent verification PASS.** All work is bounded to three metadata-selected participants, one rest run each, task-local isolated environment, no GPU, no checkpoints, no shared-environment edits and no scientific fitting/model extraction. Failed processing/synthetic attempts and logs are preserved privately and accounted below.

## 1. Caps vs measured resources

| Resource | Authorized cap | Measured / conservative accounting | Status |
|---|---:|---|---|
| Participants / runs | exactly 3 participants, max 1 rest run each | 3 participants, 1 rest run each, 3 BOLD/EEG runs | PASS |
| Payload transfer | ≤2,000,000,000 B decimal | **836,738,141 B** decimal (31/31 allowlist objects verified pre/post) | PASS |
| Additional source/dependency transfer | ≤2,000,000,000 B decimal | task-local env **456,437,695 B** apparent (du 1.3 GiB) + private source **4,007,007 B** apparent (du 5.7 MiB) = **460,444,702 B** apparent; under either accounting <2 GB | PASS |
| Peak new private storage | ≤20,000,000,000 B decimal | **1,338,560,312 B** apparent (raw 836,738,141 + env 456,437,695 + source 4,007,007 + results 41,336,606 + receipts 20,858 + logs 20,005 + tmp 0) = ~1.34 GB; du block allocation **2.3 GiB** | PASS |
| Allocated CPU including failed attempts | ≤24 core-hours | **1.20 core-hours conservative allocation** (measured/subtotal below ~0.39 core-h + untimed interactive/env/source/acquisition/verification conservative reserve 0.81 core-h); final V2 rerun measured 338.02 CPU-s = 0.0939 core-h | PASS |
| GPU-hours | 0 | **0** | PASS |
| Model checkpoints | 0 | **0** | PASS |
| Shared environment modification | 0 | none; isolated task-local venv only | PASS |
| Scientific fitting/scoring/model extraction/real DiMo target | 0 | none executed | PASS |

Storage/bytes were measured from the private task-local root; no participant identifiers, raw signals, private paths or object checksums are included here. Pre-acquisition read-only quota snapshot recorded: home `52.7G/186.3G soft/232.8G hard`, `298,864` files; group `/data/neurogroup` `24.2T/25.5T quota/25.9T limit` (2026-12-19 20:43:10); global panfs `4.0/5.8 PiB (69%)`; unrelated active jobs were not touched.

## 2. CPU breakdown including failed attempts

| Work item | Measured evidence | CPU core-hours accounting |
|---|---|---:|
| Final V2 pilot processing rerun (3 runs, `processing_v13_time.log`, unit-corrected cleaned staging) | User 316.09 + Sys 21.93 = 338.02 s; wall mm:ss or m:ss): 5:41.10; max RSS 5257644; `process_cpu_seconds_total` 336.73 s | 0.0939 (conservative 0.095) |
| v12 V2 processing attempt (failed verification: cleaned private `.npz` stored SI volts instead of required µV; fixed and rerun; logs/arrays preserved) | `processing_v12_time.log`: User 314.01 + Sys 26.95 = 340.96 s; wall mm:ss or m:ss): 5:48.61 | 0.0947 (conservative 0.095) |
| V1 PCA-OBS partial processing attempt (failed/incomplete; logs preserved) | `processing_v11.log` processed pilot_A wall 229.8 s and pilot_B wall 122.7 s before termination; 1 core allocation | 0.11 |
| Earlier failed processing attempts (wrapper bugs / `apply_pca_obs` boundary) | `processing.log` preserved; `processing_time.log` records failed attempt User 234.66 + Sys 26.64 = 261.3 s; earlier attempt recorded 24.24 + 16.80 = 41.04 s plus negligible first attempt | 0.09 |
| Synthetic fixtures v1 (failed fixture run) + v2 (pass) | `synthetic_time.log` User 4.28 + Sys 0.57; `synthetic_v2_time.log` User 4.87 + Sys 5.38; total 15.10 s | 0.004 |
| Acquisition/source/env creation/interactive analysis/quota checks/verifier/untimed overhead reserve | Not all pieces individually timer-instrumented; acquisition elapsed 21.03 s; environment venv creation and source/docs reads; conservative reserve | 0.806 |
| **Total conservative CPU** | includes all failed attempts and unmeasured overhead | **1.20 core-hours (≤24)** |

GPU-hours: **0** (no CUDA job/device used). Checkpoint downloads: **0**. Maximum resident memory of final process ~5.0 GiB (private measurement), single CPU process/no parallel job. No Slurm job was submitted for P7-A1a. Isolated environment: Python 3.11.5, MNE 1.13.2, NumPy 2.4.2, SciPy 1.17.1, scikit-learn 1.8.0, nibabel 5.5.0, nilearn 0.12.1, joblib 1.6.0, matplotlib 3.11.1, pandas 3.0.5, created under the private task-local root; no shared environment modifications.

## 3. Boundary and cleanup statement

Private raw payload, private allowlist/freeze/acquisition receipts, detailed per-run JSON, cleaned 200-Hz arrays, logs and failed-attempt evidence remain outside Git under the task-local private root and are never committed. Public deliverables contain only public-safe aggregates, synthetic fixtures, scripts and receipts. No historical P1–P7-A0 artifacts were modified; no full cohort, sleep/eye/full-derivative acquisition, GPU work, checkpoint or scientific fitting occurred. Final stage decision is `TECHNICAL_NO_GO`; stop after P7-A1a closeout.
