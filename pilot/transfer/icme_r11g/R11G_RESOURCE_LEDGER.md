# ICME-R11G Resource Ledger

| Resource | Measured Usage | Authorized Cap | Utilization | Status |
|---|---:|---:|---:|---|
| Combined additional payload | **11,989,180,225 B** (~11.99 GB) | 25,000,000,000 B (25 GB) | 48.0% | PASS |
| — `ds002725` EEG-only (18) | 3,227,085,688 B (~3.23 GB) | — | — | VERIFIED |
| — `ds002725` selective BOLD+T1w (11 of 18) | 2,029,635,210 B (~2.03 GB) | — | — | VERIFIED (~1.29 GB saved) |
| — `ds003768` remaining-24 run-2 allowlist (220 obj) | 6,732,459,327 B (~6.73 GB) | — | — | VERIFIED |
| Incremental private storage (R11G root) | **18,659,585,825 B** (~18.66 GB) | 50,000,000,000 B (50 GB) | 37.3% | PASS |
| CPU (Slurm `AllocCPUS × Elapsed` upper bound) | **~4.78 core-hours** | 150.0 core-hours | 3.2% | PASS |
| Max concurrent CPU workers | **8** (`4 + 4` overlapping Slurm jobs) | 8 | 100% | PASS |
| Max concurrent requested RAM | **44 GB** (`28G + 16G` overlap) | 48 GB | 91.7% | PASS |
| GPU | **0** | 0 | 0% | PASS |

## Slurm CPU Jobs
| Job ID | Name | State | CPUs | ReqMem | Elapsed | Alloc Core-h |
|---|---|---|---:|---:|---:|---:|
| `15494545` | `r11g_pA_eq` | COMPLETED | 2 | 16G | 00:03:21 | 0.11 |
| `15494624` | `r11g_ds25_eeg` | COMPLETED | 4 | 28G | 00:18:13 | 1.21 |
| `15494630` | `r11g_ds68_all` | COMPLETED | 4 | 16G | 00:26:41 | 1.78 |
| `15494807` | `r11g_ds25_sp` | COMPLETED | 4 | 20G | 00:25:09 | 1.68 |

## Failed / Superseded Attempts Preserved
- Wrapper equivalence attempt 1 (`task-103`) OOM killed (exit 137) concurrently inside 4 GB interactive cgroup; attempt 2 (`task-113`) solo OOM killed at ~4.27 GB RSS; resolved by Slurm CPU batch `15494545` (16 GB).
- `r11g_ds002725_acquire.py` v1 `T1w.json` count assertion repaired before any bytes downloaded (`R11G_REPAIR_RECORD.md`, archived in `attempts/`).
- Single-threaded `r11f_fetch_payload.py` fetch cancelled after 5 min (223 MB); replaced with resumable 8-worker `r11g_fetch_ds003768_parallel.py` (identical pinned snapshot/checksum checks).
- `r11g_verify_final.py` v1 self-matched its own regex literal (`37/38`); pattern tokenized and reused-cache replays added (`40/40 PASS`).
