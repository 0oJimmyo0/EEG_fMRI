# PROGRESS_TRACKER.md — ACM MM Paper B OOG-0 (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified B1A Closeout / OOG-0 Start HEAD:** `e0888ebd3b183e2124159753059134249cc3cfe4`
**Current Stage:** **OOG-0A PROTOCOL FREEZE + OOG-0B IMPLEMENTATION/TESTS COMMITTED; OOG-0C/0D PENDING.**
**Researcher-approved redirection:** robust complementary fusion retired; B0/B1A preserved; Paper B now OOG; novelty provisional; `TIL-2` remains blocked.

| OOG-0 task | Status | Deliverable / evidence |
|---|---|---|
| 0. Verify worktree/branch/HEAD; read rules/skills/B1A/historical reports; record redirection | **COMPLETE** | Isolated worktree/branch verified at `e0888eb...`; AGENTS/MEMORY/FAST_TRACK/SELF_AUDIT/BASELINE_FIDELITY_GATE read; `$source-driven-development`, `$verification-before-completion`, `$systematic-debugging` activated/read; B1A final report and relevant GT/TIL reports read; redirection recorded in `DECISION_LOG.md` PB-D-014 |
| OOG-0A. Protocol freeze (operators, noise, splits, seeds, grids, metrics, gates) | **COMPLETE** | `acmmm/paper_b/oog/OOG_0_PROTOCOL_FREEZE.md` (frozen before assessment scoring); reference formulation provenance inspected; freeze + redirection milestone committed/pushed with remote HEAD verified |
| OOG-0B. Baseline implementation and fidelity verification | **COMPLETE** | Public-safe `acmmm/oog/oog0_core.py`, `oog0_runner.py`, `oog0_replay.py`, `acmmm/tests/test_oog0.py`; analytical objectives derived incl. exact aggregate `H` normal operator; independent NumPy/SciPy parity and fail-closed tests **13/13 PASS** (pre-score errata 1–2 recorded); `acmmm/paper_b/oog/OOG_0_IMPLEMENTATION_FIDELITY.md`; no assessment scoring yet |
| OOG-0C. Synthetic execution | **PENDING** | Run frozen 6 regimes × repeated/independent × noiseless/noisy × N 128/512/2048 × seeds 0–4 + metadata mismatch/nullspace controls; private artifacts under `acmmm-data/paper-b/oog0/`; `OOG_0_SYNTHETIC_RESULTS.md`; explicit equivalence determination for observation-consistent vs joint aggregate |
| OOG-0D. Independent verification | **PENDING** | Independent replay without production imports; fail-closed tests (incorrect operators, target leakage, rank misclassification, unequal budgets); relevant historical regression tests; `OOG_0_INDEPENDENT_VERIFICATION.md` |
| Final report / closeout | **PENDING** | `OOG_0_FINAL_REPORT.md` with exact final decision (`OOG PHENOMENON QUALIFIED — METHODOLOGICAL GAP UNRESOLVED`, `OOG PHENOMENON NOT QUALIFIED`, or `IMPLEMENTATION OR PROTOCOL BLOCKED`), numerical evidence, receipts, equivalence, resources, commits, limitations; stop for researcher review; no OOG-1 |
| Persistent memory / planning / GitHub sync | **IN PROGRESS** | Root `MEMORY.md`, branch `HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md` updated at each milestone; verified public-safe commits pushed with remote HEAD verification after every push |

## Historical B0/B1A state preserved

- B0/B1A reports and decisions preserved; B1A final decision `NOVELTY OR BENCHMARK REVISION REQUIRED` remains historical for retired formulation; `TIL-2` blocked; historical worktrees/main/ICME/Paper A untouched.
- No OOG-1, real datasets/checkpoints, new neural architecture, GPU work, or sealed-partition access.

## OOG-0 resource accounting (to update after each milestone)

- GPU-hours: `0` (cap `0`).
- CPU-core-hours: active, cap `4` core-hours (read-only inspection/protocol work so far far below cap).
- Additional persistent storage: active, cap `500 MB` (public-safe docs + private refs/artifacts; actuals in `DATA_STORAGE_LEDGER.md`).
- Reference source-code transfer: active, cap `50 MB` (private PDFs + shallow MOI clone; well below cap).
- Dataset/checkpoint acquisition: `0`; sealed access: `0`; OOG-1 launched: `No`.
