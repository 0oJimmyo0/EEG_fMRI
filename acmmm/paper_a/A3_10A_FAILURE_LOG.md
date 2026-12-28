# A3-10A Failure Log

All pre-final failures preserved and disclosed; no historical artifacts were modified.

| # | Stage | Failure | Fix / verification |
|---:|---|---|---|
| 1 | A3-10A freeze | `KeyError: 'pins'` reading `A3_9F_ANALYSIS_RECEIPT.json` during historical pin check | Read pins from `A3_9F_FREEZE_RECEIPT.json` (historical analysis receipt has no pins key); rerun freeze verified (`67cfb60d...`). |
| 2 | A3-10A construction first run | `A3_10A_CONSTRUCTION_FAILED`; only `distinguishing_unique_ordered_rows_and_zero_bg_overlap=False` because direction-down distinguishing q0 pairs were compared against a q0 background pair set instead of direction-down q1 background pairs | Background ordered pairs keyed by direction (`up=q0`, `down=q1`), both unique and disjoint; rerun all 17 construction checks true; historical failure retained here. |
| 3 | A3-10A independent verifier first run | `A3_10A_VERIFY_FAILED`: inventory background shape-pattern validator expected patterns omitted duplicate-shape counts; two hash tamper sentinels compared a value to itself and were false | Fixed background pattern classification (162 full, 5 missing9, 3 missing4 with one duplicated 171-shape) and hash tamper sentinels; rerun all 15 checks true, 14/14 tampers rejected. |
| 4 | A3-10A freeze pre-construction | Initial freeze snapshot listed governance docs (`AGENTS.md`, `MEMORY.md`, planning files) among preserved experiment artifacts, which would conflict with the required end-of-stage governance updates | Excluded governance-only docs from the frozen preserved experiment artifact list; superseded pre-correction private/public freeze artifacts retained outside Git; reran freeze → construction → synthetic → verification → reports → resource. |
