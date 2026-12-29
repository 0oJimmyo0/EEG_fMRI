# ICME-R5 — Resource Ledger

Status: public-safe resource accounting for ICME-R5 only. No new scientific fitting, feature extraction, GPU, external acquisition, datasets, containers or restricted outcome access; existing discovery-only verification calculations authorized. Failed/iteration verification script assertions were corrected before final pass and are counted conservatively below.

| Resource | Cap | Measured/conservative accounting | Status |
|---|---:|---|---|
| CPU | ≤16 CPU-hours, ≤8 cores | Single-core verification scripts (BLAS/OpenMP pinned to 1): Task1 ~0.1s; Task2 ~1.2s; Task3 ~3.8s; Task4 ~23.7s (~11 CPU-s); Task5 ~1.5s; independent verifier ~0.2s; failed verifier assertion iterations and package/commit overhead small; total measured/tasked CPU **<0.02 CPU-hours** (conservative <0.1 CPU-hours) | PASS |
| RAM | ≤32 GB | Max observed process RSS well below 1 GB (task scripts read bounded arrays/shards); <<32 GB | PASS |
| Incremental storage | ≤2 GB | `pilot/transfer/icme_r5/` ~539213 B apparent including scripts/docs/CSVs/figures/tables/receipts; no new private payload storage | PASS |
| GPU / downloads / new fitting / feature extraction | 0 | 0 GPU-hours; 0 downloads; 0 new scientific fitting; 0 new feature extraction; 0 containers/checkpoints | PASS |

## Verification events (including corrected verifier assertions)
- Task 1 independent metric/closure audit: 9 checks / 0 failures.
- Task 2 independent primary-interaction audit: 63 checks / 0 failures.
- Task 3 E4 adversarial audit: initial static-audit assertion string mismatch (1 check), corrected check only (no data/methodology change), final 125 checks / 0 failures.
- Task 4 error-decomposition independent audit: 390 checks / 0 failures.
- Task 5 artifacts: 151 verified rows; corrected figures/tables generated.
- Independent verification script: initial CSV-boolean/text-precision assertion issues (2 checks), corrected verifier assertions only, final **93 checks / 0 failures** (`ICME_R5_COMPLETE_INDEPENDENTLY_VERIFIED`).

## Preservation
Frozen `pilot/transfer/icme_internal/` originals and receipts are preserved unchanged; all corrections and reports are additive under `pilot/transfer/icme_r5/`. No private paths, predictions, identifiers or targets were committed.
