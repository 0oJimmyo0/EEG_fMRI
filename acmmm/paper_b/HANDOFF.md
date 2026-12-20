# HANDOFF.md — ACM MM Paper B CMST (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified CMST-0 Start / OOG-0 Closeout HEAD:** `3d5fc51ca66af2a0c1390373bf7bc182fee2d796`
**Current Stage:** **CMST-0 COMPLETE (0A/0B/0C/0D VERIFIED AND REPORTED); STOP FOR RESEARCHER REVIEW.**
**Exact Final Decision (one of three):** **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`**
**Scope:** bounded CMST-0 synthetic qualification only; OOG-1 and `TIL-2` remain blocked; no literature review/research directions/new architectures/real-data scoring/CMST-1. Historical B0/B1A/OOG-0 preserved.

## Start Here

1. Read repository-root `MEMORY.md` for current complete state and stop instruction.
2. Read frozen protocol `acmmm/paper_b/cmst/CMST_0_PROTOCOL_FREEZE.md` (`32,075 B`; commit `fcd20dfa043cb356eb1cd2efae2422656ab50b7a`; SHA-256 `7b8e8c46611adee8513d4dffd3403156e1cc53a31b68f1a4bba6d674e9fa5d75`).
3. Read CMST-0 deliverables under `acmmm/paper_b/cmst/`: `CMST_0_IMPLEMENTATION_AUDIT.md`, `CMST_0_SYNTHETIC_RESULTS.md`, `CMST_0_INDEPENDENT_REPLAY.md`, `CMST_0_FINAL_REPORT.md`.
4. Read branch planning `DECISION_LOG.md` (PB-D-023..027), `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md`. Historical B0/B1A/OOG-0 artifacts remain under `acmmm/paper_b/`; do not modify them.

## Final Verified State

- **CMST-0A complete:** protocol freeze committed before any frozen-seed screen scoring; private read-only reference clones `cmst0/refs/wsbounds` (`0f540b7f...`) and `refs/LogME` (`56551ca9...`) narrowly inspected for provenance only; methods not forced into contract.
- **CMST-0B complete:** public-safe `acmmm/cmst/__init__.py`, `cmst0_core.py`, `acmmm/tests/test_cmst0.py`, `CMST_0_IMPLEMENTATION_AUDIT.md`; all analytical/fixture/trust-region/exhaustive/hidden-isolation tests pass; pre-screen `H_j` matrix-order implementation bug fixed/preserved; no screen scoring before fix.
- **CMST-0C complete:** private freeze receipt binds protocol hash/commit and pre-screen HEAD `0a86eac...`; frozen 30-seed screen executed on CPU only (720 cells) + 32 small exhaustive cells (86,414 binary completions). Technical verification PASS: zero incorrect deterministic certificates, zero containment violations, dense/low-rank parity pass (max endpoint diff `3.9968e-15`, witness-objective diff `1.0880e-14`, 0 cert mismatches), KKT/primal/witness pass, small exhaustive pass, hidden isolation pass. Primary cell `informative_view1_better|partial_train_partial_test|b2`: `R_joint` dense=lowrank=`0.000` (0/30), `R_sep=0.000` (0/30), improvement `0.0 pp`; mean widths direct `1.9017`, separate `2.0507`, joint `1.7593`; G1 FAIL, G2 FAIL, G3 PASS. All `b≥2` cells had certificate rate 0/30; `b=1` fully identified controls had cert rate 30/30, width 0, zero errors.
- **CMST-0D complete:** independent replay (`acmmm/cmst/cmst0_replay.py`, no production scoring imports; AST guard pass) status `VERIFIED`, `failure_count: 0`; 720/720 screen cells, 24/24 aggregates, 32/32 small records, 86,414 completions, 345,656 completion-method containment checks, 540 hidden mutation cells (0 failures, 180 unique skipped), replay-vs-production intervals `≤1.02e-14`, witness objectives `≤9.77e-15`, KKT maxima stationarity `1.6556e-16`/dual violation `6.9604e-17`/complementarity `2.9742e-16`; exact final decision confirmed `TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`. Two implementation-only failed replay receipts preserved privately under `failed_runs/` and repaired; screen artifacts unchanged.
- **Deliverables:** `CMST_0_PROTOCOL_FREEZE.md`, `CMST_0_IMPLEMENTATION_AUDIT.md`, `CMST_0_SYNTHETIC_RESULTS.md`, `CMST_0_INDEPENDENT_REPLAY.md`, `CMST_0_FINAL_REPORT.md`; versioned code/tests under `acmmm/cmst/` and `acmmm/tests/test_cmst0.py`; final unit tests `19/19 pass`.
- **Resources:** 0 GPU-hours; zero dataset/checkpoint downloads; screen CPU `0.06905 coreh` (`248.59 s`), verified replay CPU `0.15372 coreh` (`553.39 s`); exact combined screen+verified replay `0.22277 coreh` (cap `2.0`), conservatively including failed replay attempt `<~0.4 coreh`; private root ~`22.66 MB` apparent (`~33 MB` disk; cap `500 MB`); no full hidden label tensors persisted; no CMST-1 launched.
- **Git:** code/freeze commits `fcd20dfa...` (0A), `6216aef9...` (0B), `0a86eac2...` (pre-screen runner/replay), `d14a1e28...` (replay fixes); final reports/planning docs milestone committed/pushed on top with remote HEAD verified equal after push.

## Caps / Stop Instruction

CPU only ≤2 CPU-core-hours; ≤500 MB additional private storage; 0 GPU; zero new dataset/checkpoint downloads; no changes to historical worktrees; no CMST-1/OOG-1/real-data scoring/literature expansion; `TIL-2` blocked. **Stop after CMST-0 for researcher review; next action is researcher review/decision only, not computational work.**
