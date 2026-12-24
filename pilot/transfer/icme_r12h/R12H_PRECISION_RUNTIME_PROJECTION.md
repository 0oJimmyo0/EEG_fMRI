# ICME-R12H Precision, Runtime and Resource Projection (pre-freeze)
- Projected conservative CPU: **16.94 core-hours** (cap 150); 8 workers wall ~**2.12 h**.
- Projected incremental private storage: **2.02 GB** (cap 12 GB); conservative peak RAM ~12 GB for 8 workers (<48 GB); GPU 0; downloads 0.
- Primary grids: D=500 (MC SE ~1/sqrt(D)=0.045 for condition means; paired differences lower). Sensitivity grids: D=100 (predeclared lower precision); reference expected-risk grids: D=200.
| Measured microbenchmark (one allocation) | seconds |
|---|---:|
| Heavy precompute | 0.796 |
| Light precompute | 0.783 |
| Per draw active10 | 0.074 |
| Per draw active19 | 0.108 |
| Per draw iid19 | 0.107 |

| Projected task | seconds | count |
|---|---:|---:|
| Heavy representation | 66.5 | 720 |
| Light representation | 8.2 | 720 |

Frozen grids, seeds, conditions and thresholds are in `R12H_FROZEN_CONFIG.json` and `R12H_PROTOCOL.md`; no full simulation outcomes existed at projection/freeze time.
