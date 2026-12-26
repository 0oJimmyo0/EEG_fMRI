# ICME-R2B-R4 Repair Record (Pre-Analysis / Pre-Production)

All failed attempts are preserved privately under the authorized task-local private root and counted in the resource ledger. No experimental threshold, allocation rule, tolerance, or methodology was changed by these repairs.

| Attempt | Stage | Failure | Repair | Method change |
|---|---|---|---|---|
| 1 | Task 0 freeze | Condition C balanced-rotation sanity check expected 4 uses per slot across draws but loop covered all 4 universes (expected 16) | Correct expected count to `(DRAWS//3)*UNIVERSES`; rotation formula unchanged | None |
| 2 | Synthetic tests | Test report summary referenced `self.rows` instead of local checker `c.rows` | Corrected local variable | None |
| 3 | Synthetic tests | Two synthetic geometry expectations miscounted frame difference (expected 88 instead of 9; overlap threshold off by one) | Corrected test expectations only; production history-overlap formula unchanged (`ceil(3200/420)=8` minimum frame difference) | None |
| 4 | E4 qualification attempt 1 | Default multi-threaded BLAS caused severe oversubscription; killed after 22.4 min wall (~4230 CPU-s) with no output | Pinned BLAS/OpenMP/MKL threads=1 for all ICME-R2B-R4 CPU scripts; removed redundant in-sample sklearn Ridge fit | None (coverage/tolerances unchanged) |
| 5 | E4 qualification attempt 2 | Historical Arm C alpha compared with exact equality instead of frozen `alpha_normalized_max_rel=1e-7`; independent inner selection was passed public manifest instead of P6-B0 inner partitions | Arm A exact equality / Arm C relative tolerance per frozen P6-B1 contract; use `load_p6b0_manifest()` for inner partitions | None |

Final E4 synthetic tests: 49 checks / 0 failures. Final E4 qualification: 178 checks / 0 failures (`E4_QUALIFICATION_PASS`). Frozen manifest SHA-256 `17184cc752cac0f672ed276eb2448e1511d8db7371a5ad29a942199331ec8264` was unchanged across all attempts.
| 6 | E4 production attempt 1 (replay-detected) | Private E4 record `.npz` saved per-arm prediction dictionaries as object arrays (allow_pickle required); public metrics computed in memory were unaffected, but stored predictions could not be independently replayed | Stack predictions in frozen `held_scan_aliases` order into float32 `(n_held,501,64)` arrays before `np.savez_compressed`; strengthen resume shape/dtype validation; preserve old records/results privately and rerun complete frozen matrix before replay | None (serialization only; public results recomputed identically) |

Failed production attempt 1 consumed 507.5 s wall / 436.0 s CPU (~0.121 CPU-h) and 514 MB private storage; preserved privately and counted. The frozen public allocation manifest SHA-256 remained unchanged.
