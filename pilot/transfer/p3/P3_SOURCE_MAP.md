# P3 Source Map

P3 is a new, isolated explanatory analysis under `pilot/transfer/p3/`. It
imports verified T1 metric/fitting primitives and reads P2 artifacts read-only;
it does not edit P1, P2 or T1 files. Public-safe tests use synthetic placeholder
IDs only.

| P3 file | Role |
|---|---|
| `p3_config.py` | Frozen P3 seeds, budgets, families, alpha/complexity grids, 2×2 sampling constants, BIBD parameters, endpoints, tolerances |
| `p3_common.py` | P3 private paths, verified T1 loader, read-only P2 audit module loader, hashing/receipt helpers |
| `p3_sampling.py` | Anchor/full-support quantile placement, seeded distinct random triples, affine-plane BIBD, exact-budget allocations, canonical deduplication into 960 unique units, design/nesting/dedup verification |
| `p3_fitting.py` | Participant-set-only inner partitions, shared-SVD Ridge predictions, effective-DF formula/inversion, four readout arms, outer metrics |
| `p3_runner.py` | Readiness receipt enforcement, design re-verification, idempotent unique-unit matrix execution, immutable float32 archives, execution receipt |
| `p3_audit.py` | Pre-fit critical self-audit of all 864 P2-C results: allocation replay, archive hashes, triple/pair structure, temporal coverage, alpha boundary and effective-DF diagnostics; writes `P3_AUDIT.json` |
| `p3_aggregate.py` | Public-safe anonymized and private aggregation of 32 cells, decomposition effects, absolute N improvements, diagnostics, historical anchors |
| `p3_verify.py` | Pre-execution unit/compile/design/parity/profile gates and `P3_READINESS_RECEIPT.json`; independent post-execution replay/refit/selection/DF verification and `P3_POSTVERIFY.json` |
| `test_p3.py` | Synthetic-only regression tests for BIBD, random triples, quantiles/nesting, budgets/roles, deduplication, effective-DF mapping, Ridge parity, inner partitions, four-arm fit and archive roundtrip |
| `P3_CONFIG.json`, `P3_FROZEN_PROTOCOL.md`, `P3_SOURCE_MAP.md` | Frozen machine-readable configuration, protocol and source map bound by the readiness receipt |
| `P3_AUDIT.json`, `P3_P2_SAMPLING_AUDIT.md` | Pre-fit audit evidence for the P2-C sampling/complexity limitation (public-safe) |

Reused verified sources (unchanged; hashes bound in the P3 readiness receipt):
- `pilot/transfer/t1/core.py`, `pilot/transfer/t1/data.py`: outer folds,
  training-role cache loading, training-only scaling, Ridge metric primitives.
- `pilot/transfer/p2/p2_config.py`, `pilot/transfer/p2/p2_sampling.py`,
  `pilot/transfer/p2/P2_RESULTS.json`: read-only reconstruction/audit of P2-C
  and historical P2 anchors.
- `pilot/transfer/p1/P1_RESULTS.json`: historical P1 anchor for comparison.
- Read-only private P2 artifacts under `.work/runs/p2-allocation-robustness/`
  are read by `p3_audit.py` (allocation/alpha/effective-df audit) but never
  modified or rescored.

Prespecified P3 deviations from P1/P2 (documented, not silent):
1. P3 sampling uses 12 draws per fold per allocation policy with a new seed
   `20261219`, replacing repeated P2-C triples with seeded distinct triples and
   the 12-block pair-balanced BIBD; N=9 uses all nine outer-fit participants.
2. Full-support placement uses `floor(q * (501 - L + 1))` (all valid start
   slots inclusive), fixing the one-slot boundary omission of P2-C's
   `floor(q * (501 - L))`; anchor placement uses the same common quantile
   `floor(q * 22) + (480 - L)//2`.
3. Inner three-fold partitions depend only on the sorted allocated participant
   set (not on fold/draw/budget/family), guaranteeing identical partitions when
   participants match across placement, budget, policy or family.
4. Fixed-alpha sensitivity uses the single prespecified `alpha=10`; the new
   effective-DF complexity arms C/C-fixed are added with a six-point frozen
   fraction grid and a prespecified fixed fraction `rho=0.01`.
5. Identical canonical data configurations are fitted once and reused across
   labels; P3 fits only the two primary families (`band_power`,
   `pretrained_cbramod`).
