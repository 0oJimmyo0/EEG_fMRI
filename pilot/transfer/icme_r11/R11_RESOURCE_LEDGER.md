# ICME-R11 Resource Ledger

**Stage:** ICME-R11 (retrospective exploratory audit; CPU-only; STOP after R11).  
**Source:** public-safe projection of `R11_RESOURCE_LEDGER.json` and `R11_INDEPENDENT_VERIFICATION_RECEIPT.json`.

| Resource | R11 used / recorded | Cap | Status |
|---|---|---|---|
| Private R11 additional storage | 8.449 GB (8,448,998,341 B) | ≤15 GB (15,000,000,000 B) | PASS |
| CPU (conservative core-hours) | 22.782 core-h (worker CPU sum 25,546 s + wall×workers upper estimate 56,470 s) | ≤100 core-hours | PASS |
| Max recorded single-process RSS | 0.183 GB | ≤48 GB | PASS |
| Max concurrent CPU workers | 8 | ≤8 | PASS |
| GPU hours | 0.000 | ≤1 A6000-hour (not needed/used) | PASS |
| New participant payload / downloads / datasets / checkpoints / architectures | 0 B / 0 / 0 / 0 / 0 | none allowed | PASS |
| ACM MM access | none | prohibited | PASS |

## Accounting and preservation

- Receipts counted: 6 (sweep + five control modes), plus frozen protocol/audit/pre-diagnostic receipts.
- Frozen R10 caches/predictions/artifacts preserved byte-unchanged; R11 private arrays/shards outside Git only.
- Public R11 tree contains aggregate tables, figures, decisions, receipts and scripts only; public-safety scan passed in the independent verifier.
- Failed/debug attempts preserved in technical notes and private `attempts/` record (4 pre-freeze synthetic-test debugging failures; 12 post-freeze additive analysis/verifier script debugging failures; no frozen script or diagnostic output changed after freeze).
- No R12, manuscript drafting, outcome-driven optimization, new participant data, GPU work or ACM MM access occurred.
