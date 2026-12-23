# ICME-R13A Resource Ledger

| Resource | Measured Usage | Authorized Cap | Utilization | Status |
|---|---:|---:|---:|---|
| Incremental private storage (`icme-r13a-internal`) | **155,779,711 B** (~0.156 GB) | 25,000,000,000 B (25 GB) | 0.6% | PASS |
| GPU (1 × NVIDIA RTX A6000) | **~0.046 A6000-hours** (`2m45s` Slurm) | 6.0 A6000-hours | 0.8% | PASS |
| Max concurrent GPUs | **1** | 2 | 50% | PASS |
| CPU (conservative wall + Slurm) | **~0.15 core-hours** | 120.0 core-hours | 0.1% | PASS |
| Max concurrent CPU workers | **2** | 8 | 25% | PASS |
| Max RAM (measured / requested) | **1.12 GB** RSS / **32 GB** req | 48 GB | 2.3% / 66.7% | PASS |
| New participant/checkpoint downloads | **0** | 0 | 0% | PASS |

## Slurm GPU Jobs
| Job ID | Name | State | GPUs | CPUs | ReqMem | Elapsed | Peak GPU Alloc |
|---|---|---|---|---:|---:|---:|---:|
| `15496747` | `r13a_gpu_ext` | COMPLETED | 1 × A6000 | 2 | 32G | 00:02:39 | 97.1 MB |
| `15496774` | `r13a_b1_fp32` | COMPLETED | 1 × A6000 | 1 | 16G | 00:00:06 | <100 MB |

## Feature Extraction Timing
- `conventional` (`C1`, `C2` × 33 participants = 66 caches): `85.72 s` CPU wall, `0.0` GPU s.
- `f1f2` (`F1`, `F2` × 33 participants = 66 caches + repeat + batch-1 parity): `63.25 s` A6000 wall.
- `r1` (`R1` × 5 seeds × 33 participants = 165 caches): `26.05 s` A6000 wall.
- `r2` (`R2` × 5 seeds × 33 participants = 165 caches): `32.28 s` A6000 wall.
- **Total:** **`462 / 462`** verified caches.
