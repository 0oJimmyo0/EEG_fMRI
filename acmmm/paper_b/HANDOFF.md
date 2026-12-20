# HANDOFF.md — ACM MM Paper B CMST (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified CMST-0 Start / OOG-0 Closeout HEAD:** `3d5fc51ca66af2a0c1390373bf7bc182fee2d796`
**Current Stage:** **CMST-0A PROTOCOL FREEZE COMMITTED; CMST-0B ANALYTICAL/IMPLEMENTATION VERIFICATION NEXT.**
**Scope:** CMST-0 bounded synthetic only; OOG-1 and `TIL-2` remain blocked; no literature review/research directions/new architectures/real-data scoring/CMST-1. Historical B0/B1A/OOG-0 preserved.

## Start Here

1. Read repository-root `MEMORY.md` for current state and exact next action.
2. Read frozen CMST-0 protocol: `acmmm/paper_b/cmst/CMST_0_PROTOCOL_FREEZE.md` (`32,075 B`).
3. Read branch planning: `acmmm/paper_b/DECISION_LOG.md` (PB-D-023 onward for CMST), `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md`.
4. Historical B0/B1A/OOG-0 artifacts remain under `acmmm/paper_b/` and `acmmm/paper_b/oog/`; do not modify them.

## Current Verified State

- **CMST-0A complete:** worktree/branch/start HEAD verified (clean, remote synchronized); AGENTS/MEMORY/planning/OOG-0 final artifacts read; mandatory skills activated/read; scope/protocol frozen in `CMST_0_PROTOCOL_FREEZE.md`; official reference repos cloned read-only in private `cmst0/refs/` (`wsbounds` `0f540b7f...`, `LogME` `56551ca9...`) and narrowly inspected for provenance only; protocol freeze + redirection milestone committed/pushed to `origin/codex/acmmm-robust-fusion` with remote HEAD verified (hash recorded in `PROGRESS_TRACKER.md`/`DECISION_LOG.md`).
- **Pending CMST-0B/0C/0D:** implement/test exact contract and analytical fixtures (incl. exact `[0.15,1.35]` positive fixture, reversal/ambiguous, singular/heterogeneous/inconsistent rejection, dense/lowrank trust-region + KKT/witness parity, hard cases, exhaustive binary containment, hidden-label isolation); create `CMST_0_IMPLEMENTATION_AUDIT.md`; execute frozen 30-seed screen after freeze with private artifacts under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/` (hidden labels isolated/not persisted/committed); independent replay without production imports; write `CMST_0_SYNTHETIC_RESULTS.md`, `CMST_0_INDEPENDENT_REPLAY.md`, `CMST_0_FINAL_REPORT.md`; update memory/planning; commit/push each verified milestone; stop after CMST-0 for researcher review.
- **Caps:** CPU only ≤2 CPU-core-hours; ≤500 MB additional private storage; 0 GPU; zero new dataset/checkpoint downloads; no changes to historical worktrees; no CMST-1/OOG-1/real-data scoring; `TIL-2` blocked.

## Exact Next Action

Implement **CMST-0B** under committed `CMST_0_PROTOCOL_FREEZE.md`, run all analytical/implementation fixtures and hidden-isolation tests, document implementation audit, commit/push verified milestone and verify remote HEAD. Do not execute the frozen 30-seed screen until CMST-0B fixtures pass and freeze remains committed. Stop for researcher review after CMST-0 final report.
