# P5-B0 — Resource Ledger

Status: **completed P5-B0 CPU-only implementation/freeze; all caps satisfied;
no GPU, new data transfer, new checkpoints or neural training.** Measurements
below cover implementation verification, synthetic/regression tests, all
preserved fitting attempts and independent refit attempts through final PASS.

## 1. Frozen resource caps

| Resource | Cap | Observed / conservative accounting | Status |
|---|---:|---:|---|
| Allocated CPU-core-hours (including implementation verification, fitting and independent refitting) | ≤ 8.0 | ≤ **1.45** allocated-equivalent CPU-core-h (conservative; see §2–§3) | PASS |
| Measured process CPU hours | (deductive) | ~**0.72** measured CPU-core-h (conservative) | PASS |
| Peak private storage | ≤ 5,000,000,000 B | **829,421,413 B** current/peak observed retained tree (all attempts preserved) | PASS |
| GPU hours | 0 | 0 | PASS |
| New data transfer bytes | 0 | 0 | PASS |
| New checkpoints | 0 | 0 | PASS |
| Neural training | false | false (Ridge/classical fitting only) | PASS |

Pre-execution frozen storage upper bound was `308,880,617` B (exact model-array
calculation `271,958,016` B plus conservative metadata/temporary/report
bounds), below the 5 GB cap; every Stage A run checked the projected cap before
writing and checked actual private tree bytes after fitting. The larger current
retained size is due to preserving all prior attempts and their reports, not to
an underestimated single-run estimate.

## 2. Measured execution attempts (all preserved, none deleted)

| Attempt | Purpose/status | Workers | Wall s | Measured CPU h | Allocated-equiv CPU-core-h* | Parent max RSS KB | Private tree after fit (B) |
|---|---|---:|---:|---:|---:|---:|---:|
| Stage A `run_01` | Attempt failed before data load due storage-estimate check mismatch (empty private dir preserved) | 8 | not separately metered | <0.001 conservative | <0.001 conservative | — | 0 (with empty dir) |
| Stage A `run_02` | Completed 768 fits under earlier readiness; superseded after independent-verification code update | 8 | 112.080 | 0.113120 | 0.249067 | 459,524 | 276,340,991 |
| Stage A `run_03` | Completed 768 fits under earlier readiness; used as source for failed Stage B precision attempt | 8 | 110.205 | 0.109570 | 0.244899 | 459,552 | 552,577,686 |
| Stage B `run_03` | Completed all 384 tasks then FAILED 53 inner-curve precision checks (eigen solver; preserved report) | 8 | 126.797 | 0.133563 | 0.281771 | 248,328 | — |
| Stage A `run_04` | **Final PASS** 768 fits / 1,152 inner partitions; 272,956,416 artifact bytes | 8 | 103.007 | 0.106119 | 0.228905 | 459,644 | 829,121,482 |
| Stage B `run_04` | **Final PASS** 768 outer refits / 1,152 inner partitions / 384 curves; 0 failures | 8 | 140.525 | 0.148032 | 0.312279 | 248,268 | — |

\*Allocated-equivalent CPU-core-hours = wall seconds × workers / 3600, as
recorded by the execution scripts; measured CPU h = (parent + worker measured
CPU seconds)/3600. `run_04` Stage B report hash:
`450cc92a6fd506a3888bcdb5c5ff317b9dc95526482d85dd1bbbfcd4a74acbf7`.

Official fitting/verification attempt totals (including preserved failed and
superseded attempts): measured CPU **0.610405 h**, allocated-equivalent
**1.316921 h** (wall sums × 8 workers). Includes failed Stage B `run_03`
because it consumed compute and its receipt is preserved.

## 3. Implementation/readiness verification overhead

- Four successful fresh-readiness verifier harness runs (`p5b0_verify.py`)
  recorded parent CPU seconds `5.145 + 5.271 + 4.911 + 4.843 = 20.170` s
  (0.0056 h) and parent wall `87.678` s; unit tests/compile run as single-thread
  subprocesses and are conservatively counted at one allocated core for the
  parent wall (`0.0244` core-h), plus an explicit conservative allowance of
  **0.10 CPU-core-h** for interactive unittest/compile/diagnostic/source-audit
  commands and the immediate failed `run_01` preflight. Combined verifier/harness
  overhead conservatively ≤ **0.13** allocated-equivalent core-h.
- Conservative total across all attempts and verification:
  allocated-equivalent **≤ 1.45 CPU-core-h** and measured **≤ 0.72 CPU-core-h**,
  both far below the 8.0 CPU-core-hour cap. Environment threads were pinned to
  `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` throughout.

## 4. Private storage accounting (all preserved attempts)

Private root `.work/runs/p5b0-confirmatory/` measured at finalization:

| Path | Bytes | Files | Notes |
|---|---:|---:|---|
| Readiness receipts/preflight manifests | 286,808 | 9 | private; includes hashes/counts only in receipts |
| `run_01/` | 0 | 0 | preserved failed preflight attempt directory |
| `run_02/` | 276,177,591 | 775 | preserved superseded completed fit (768 artifacts + metadata) |
| `run_03/` | 276,484,693 | 776 | preserved earlier fit + failed independent report |
| `run_04/` | 276,472,321 | 776 | final fit + PASS independent report + metadata |
| **Total** | **829,421,413** | **2,336** | **≤ 5,000,000,000 B cap** |

Final `run_04` includes 768 raw `.npz` artifacts totaling `272,956,416` B plus
private allocations, reference variances, fit manifest, storage estimate,
training manifest and independent refit report. All private files remain
owner-only/outside Git; public deliverables contain only aggregate counts,
hashes and resource summaries.

## 5. Scope / resource boundary statement

Zero GPU allocation/jobs, zero new network/data transfer, zero new model
checkpoints, zero neural training/fine-tuning and zero Slurm jobs occurred.
Locked-test and development NeuroBOLT payload/manifests were not accessed;
ds006040/ds003768 payloads and ACM MM private/sealed data were not accessed;
P5-B1 was not executed. Preserved historical private roots/artifacts were not
modified or deleted. The remaining 8 CPU-core-hour figure in P5-B1 future
planning is separate and not consumed by P5-B0; any future P5-B1 stage requires
fresh authorization and its own resource ledger.
