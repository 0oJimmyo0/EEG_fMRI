# ICME-R13B Exposure & Governance Register

| Item | Status | Evidence |
|---|---|---|
| Pre-outcome freeze committed & pushed BEFORE real target access | **VERIFIED** | Freeze commit `3bf8b2347f6fe49b82335025016abe02d307c1ad` (`local == remote`) |
| Append-only first-access receipt | **VERIFIED** | Private `logs/outcome_access_log.jsonl`: every access matches `freeze_commit`, `22` `ds003768` aliases + `11` `ds002725` aliases |
| Role isolation & zero cross-budget role crossing | **VERIFIED** | `ds003768`: `10` train (`4` dev-only) / `12` untouched eval; `ds002725`: `6` train (`1` Pilot A dev-only) / `5` untouched eval |
| Historical R11G manifest preservation | **VERIFIED** | Byte-identical SHA-256 confirmed by `r13b_verify_final_v2.py` |
| No `ds003768 B360` scientific expansion | **VERIFIED** | No `ds003768_B360_summary.json` produced |
| No heterogeneous cohort pooling | **VERIFIED** | Separate runners, checkpoints, summaries, CSVs |
| R12G read-only & unbound | **VERIFIED** | Read commit `f2b946698dbbae72943090e103f6dae51f090f07` only; `R12GDiagnosticInterface` remains abstract/unbound |
| Public-safety scan (no participant IDs / private paths / raw arrays) | **VERIFIED** | `0` hits in `r13b_verify_final_v2.py` |
| Explicit STOP after ICME-R13B | **ENFORCED** | No R14, manuscript drafting, or new datasets |
