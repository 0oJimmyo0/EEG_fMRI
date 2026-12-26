# ICME-R6 — Resource Ledger

Status: public-safe accounting for ICME-R6 only. Counts failed attempts, repeated qualification after pre-production repair, and independent verification.

## Caps vs measured use
| Resource | Cap | Measured / conservative accounting | Status |
|---|---:|---|---|
| CPU | ≤16 cores, ≤32 CPU-hours | Existing analyses ~4.3 CPU-s; freeze/tests ~1.5s; qualification final 24.0 CPU-s (repeated after pre-production repair); R6.6 production final parent+children CPU 33.2 s (8 workers ≤16 cores); failed production attempt2 counted ~1171.1 CPU-s (~0.325 CPU-h); independent replay 1133.6 CPU-s (8 workers); failed production attempt1 ~11.5 CPU-s; figures/reports/verifier small. Total measured/conservative **<0.5 CPU-hours** (<<32) | PASS |
| RAM | ≤32 GB | Production/replay max RSS (parent+children max field) 320508 KB (~0.31 GB); feature caches shared via fork; <32 GB | PASS |
| Incremental storage | ≤5 GB | New private root `icme-r6-internal`: 1286053078 B apparent (2920 files) including 1440 record npz/meta, private arrays, preserved failed attempt partial records; public `pilot/transfer/icme_r6/`: 2781594 B apparent; <5 GB | PASS |
| GPU / downloads / checkpoints / neural training / new feature extraction / containers | 0 | 0 GPU-hours; 0 downloads; 0 new checkpoints; 0 neural training; 0 feature extraction (existing verified P6-C caches only); 0 containers | PASS |

## Event ledger
| Event | Status | Wall (s) | CPU (s) | Notes |
|---|---|---:|---:|---|
| Task 0 freeze | PASS | small | small | FROZEN_R6_SPEC, manifest 1440 states, config |
| R6.6 synthetic tests | PASS 25/0 | ~1.3 | ~0.9 | synthetic only |
| R6.6 production attempt 1 (failed) | preserved privately | 6.8 | 11.5 | historical scan_metrics key mapping KeyError after partial records; no public outputs; moved privately and counted |
| Pre-production repair / re-freeze | PASS | <1 | <1 | config hash updated; manifest unchanged; repair documented |
| R6.6 synthetic rerun | PASS 25/0 | ~1.3 | ~0.9 | after repair |
| R6.6 qualification attempt1 | PASS 164/0 | 31.6 | 23.3 | superseded after pre-production config repair |
| R6.6 qualification final | PASS 164/0 | 24.3 | 24.0 | historical P6-C condition-A parity all 10 encoders + sklearn parity + independent inner selection |
| R6.6 production attempt 2 (failed aggregation) | all 1440 fits completed; CSV duplicate-kwarg TypeError; preserved privately | 411.2 | 1171.1 | ~0.325 CPU-hours counted; valid private fit records retained and resumed |
| R6.6 production final (resumed aggregation, full matrix) | complete pending replay -> replay PASS | 14.0 | 33.2 | 1440 states, 2880 arm configs, 8 workers; resumed=1440 records verified |
| R6.6 independent replay v1 (failed input-root arg) | preserved privately | 0.1 | 0.07 | versioned repair v2; no public result effect |
| R6.6 independent replay v2 | PASS 1971/0 | 373.8 | 1133.6 | independent re-fit all 1440 states and all public CSV rows |
| R6.1-R6.5 analyses | PASS 75/0 | 12.4 | 4.3 | independent reconstructions from existing artifacts |
| Figures / reports / final verifier | PASS | small | small | vector PDF/SVG and final receipt |

## Preservation
- Frozen `icme_internal` and `icme_r5` artifacts preserved unchanged; R6 outputs additive under `pilot/transfer/icme_r6/`.
- No private data, predictions, targets, identifiers, private paths/hashes or credentials committed.
