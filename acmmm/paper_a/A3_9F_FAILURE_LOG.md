# A3-9F Failure Log

**Status:** Final artifacts verified. All issues below were detected and corrected before final receipts/commits; the frozen protocol (`5c57627`, SHA `8da8d4e17b4a6bd472c3423fcfdf1f08fc6fdffc298941f75201b0ea3f41af30`) and historical artifacts were not modified after freeze, and no outcome-based selection or post-hoc tuning occurred.

| # | Stage | Issue | Resolution / final evidence |
|---:|---|---|---|
| 1 | Preflight endpoint parity check | Expected endpoint-parity count was coded as `5*2*2=20`, omitting the 3 assignments that share endpoint supports; actual 60 parity entries all showed `support_exact_equal=true`. | Corrected expected count to `5 seeds × 2 directions × 3 assignments × 2 endpoints = 60`; rerun `A3_9F_PROTOCOL_FROZEN_VERIFIED` with all 60 exact. |
| 2 | Preflight numeric additive representative | Used nonexistent `math.logaddexp`. | Replaced with `np.logaddexp`; rerun numeric additive representative diff from ln2 passed (`<=1e-8`). |
| 3 | Analysis first execution | Eval metadata used key `weights` while metrics expected `w`, raising `KeyError: 'w'` before any result. | Standardized key to `w`; rerun `A3_9F_ANALYSIS_VERIFIED`. |
| 4 | Analysis coverage denominators | Initially used row counts as evaluation block denominators for coverage table. | Corrected to unique evaluation-block counts per shape (with row counts separately); rerun verified; coverage CSV has 72 rows. |
| 5 | Verifier first execution | Preserved-artifact hashes were read from freeze receipt key `preserved_artifacts`, which lives in the protocol JSON; also threshold-crossing comparison needed float cast of CSV string. | Read preserved hashes from protocol; cast threshold to float before first full verifier run; final verifier `A3_9F_VERIFY_VERIFIED`, 0 errors, endpoint forward max diff `0.0`, 3 training replays exact `0.0`. |
| 6 | Report tooling | Report script path typo briefly wrote to a sibling non-worktree directory. | Moved the script into the correct worktree path and removed the stray directory before report generation; no public artifact or historical file was affected. |

**Preserved limitations:** unweighted q exact at all 270 support specs; weighted-q conflicts explicit under shape-equal weights (240/270 specs, max gap `9.71e-5`, including endpoint assignment duplicates); low-k distinguishing-block coverage/imbalance reported descriptively; primary inference has only 10 shape clusters (df=9); cached features/blocks historically exposed; no literature review, publication verdict, redesign, ICME or Paper B.
