# A3-9E Failure Log

**Status:** Final artifacts verified. All issues below were detected and corrected before final receipts/commit; the frozen protocol was not modified after `908b3d5...` and no outcomes were selected or tuned post hoc.

| # | Stage | Issue | Resolution / final evidence |
|---:|---|---|---|
| 1 | Analysis pre-run compile | Missing closing parentheses in two `runs.get(...)` calls for q=0 parity; caught by `py_compile` before analysis. | Corrected syntax before running analysis; no result produced from faulty code. |
| 2 | Analysis first execution | Direction/pooled tables added dictionary `A_seed_mean` entries instead of numeric arrays (`TypeError: dict + dict`). | Kept dictionary form for receipt serialization and used an explicit `A_seed_mean_arr` numeric array for direction/pooling; rerun completed `A3_9E_ANALYSIS_VERIFIED`. |
| 3 | Analysis exact sign-flip p | All-identity sign pattern in `signs @ d / n` differed from `np.mean(d)` at floating rounding (~1e-16), so `fm >= mean` excluded the identity pattern and reported H1 exact sign-flip p as `0.0` instead of `1/1024`. | Added `1e-12` comparison slack (same in independent verifier); final exact sign-flip p: H1 `0.0009765625`, H2 `0.0009765625`, H3 `0.001953125`; parametric/Holm decisions unchanged. |
| 4 | Independent verifier first run | Primary contrast receipt contains `ci95_low`/`ci95_high`, while verifier's independent `contrast()` returned only `ci95` list, causing `KeyError: ci95_low`. | Added both scalar CI keys to verifier helper; rerun `A3_9E_VERIFY_VERIFIED` with 16/16 checks, 872 comparisons, 0 errors, 3 representative replays exact `0.0`. |
| 5 | Training execution | Original background training shell was terminated by the harness 10-minute tool limit after 74/150 runs; all completed runs were atomically written and valid. | Resumed with the same resumable sharded script/batches (shards complete skipped); final 150/150 runs present, all hashes verified; 140 ordinary + 10 swapped controls. No run was altered or selected by outcome. |
| 6 | Analysis reporting | Initial q-response CSV lacked per-state accuracy columns needed for the state table. | Added four `state_acc_*` columns before final analysis/report; final state table generated from verified receipt/CSV. |

**Preserved limitations/discrepancies:** exact unweighted q across all 35 A3-9D supports; explicit weighted-q conflicts on 25 interior supports (max gap `3.16e-5`) due shape-equal weights retained and documented; primary inference limited to 10 shape-level paired clusters (df=9); cached features historically exposed; no literature review, publication verdict, redesign, ICME or Paper B.
