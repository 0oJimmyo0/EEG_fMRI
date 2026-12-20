# HANDOFF.md — ACM MM Paper B CMST (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified CMST-0 Start / OOG-0 Closeout HEAD:** `3d5fc51ca66af2a0c1390373bf7bc182fee2d796`
**Current Stage:** **CMST-0A PROTOCOL FREEZE + CMST-0B IMPLEMENTATION/TESTS COMPLETE (17/17 PASS); CMST-0C FROZEN SCREEN EXECUTION NEXT.**
**Scope:** CMST-0 bounded synthetic only; OOG-1 and `TIL-2` remain blocked; no literature review/research directions/new architectures/real-data scoring/CMST-1. Historical B0/B1A/OOG-0 preserved.

## Start Here

1. Read repository-root `MEMORY.md` for current state and exact next action.
2. Read frozen CMST-0 protocol: `acmmm/paper_b/cmst/CMST_0_PROTOCOL_FREEZE.md` (`32,075 B`).
3. Read branch planning: `acmmm/paper_b/DECISION_LOG.md` (PB-D-023 onward for CMST), `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md`.
4. Historical B0/B1A/OOG-0 artifacts remain under `acmmm/paper_b/` and `acmmm/paper_b/oog/`; do not modify them.

## Current Verified State

- **CMST-0A complete:** worktree/branch/start HEAD verified (clean, remote synchronized); AGENTS/MEMORY/planning/OOG-0 final artifacts read; mandatory skills activated/read; scope/protocol frozen in `CMST_0_PROTOCOL_FREEZE.md`; official reference repos cloned read-only in private `cmst0/refs/` (`wsbounds` `0f540b7f...`, `LogME` `56551ca9...`) and narrowly inspected for provenance only; protocol freeze + redirection milestone committed/pushed to `origin/codex/acmmm-robust-fusion` with remote HEAD verified (hash recorded in `PROGRESS_TRACKER.md`/`DECISION_LOG.md`).
- **CMST-0B complete:** `acmmm/cmst/__init__.py`, `cmst0_core.py`, `acmmm/tests/test_cmst0.py`, `CMST_0_IMPLEMENTATION_AUDIT.md`; 17/17 tests PASS (~1.17s single-thread) covering all 10 required fixture groups incl. exact `[0.15,1.35]`, reversal/ambiguous, singular/heterogeneous/inconsistent rejection, dense/lowrank/KKT parity, all 8 small exhaustive cases (86,414 completions), hidden isolation; pre-screen H_j matrix-order bug fixed/documented; no screen executed yet; CMST-0B milestone committed/pushed with remote verified (hash in PROGRESS_TRACKER/DECISION_LOG).
- **Pending CMST-0C/0D:** execute frozen 30-seed screen after freeze receipt with private artifacts under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/` (hidden labels isolated/not persisted/committed); independent replay without production imports; write `CMST_0_SYNTHETIC_RESULTS.md`, `CMST_0_INDEPENDENT_REPLAY.md`, `CMST_0_FINAL_REPORT.md`; update memory/planning; commit/push each verified milestone; stop after CMST-0 for researcher review.
- **Caps:** CPU only ≤2 CPU-core-hours; ≤500 MB additional private storage; 0 GPU; zero new dataset/checkpoint downloads; no changes to historical worktrees; no CMST-1/OOG-1/real-data scoring; `TIL-2` blocked.

## Exact Next Action

Execute **CMST-0C** frozen 30-seed screen under committed `CMST_0_PROTOCOL_FREEZE.md` and CMST-0B-verified code: create/validate private freeze receipt, run screen, store private artifacts under designated `cmst0/` dir without persisting/committing full hidden labels; then run CMST-0D independent replay and reporting; commit/push verified milestones with remote HEAD verification; stop for researcher review after CMST-0 final report. Do not initiate CMST-1/OOG-1 or alter `TIL-2`.
