# PROGRESS_TRACKER.md — ACM MM Paper B CMST-0 / CMST-0V (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified CMST-0V Start / CMST-0 Closeout HEAD:** `679a8b51b8495d75ee88c579d20e19cad6f89d25`
**CMST-0 preserved decision:** **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`**
**Current Stage:** **CMST-0V PROTOCOL FREEZE + IMPLEMENTATION/TESTS + ERRATUM VERIFIED (27/27 TESTS PASS); EXECUTION/RECEIPT/REPLAY/REPORTING PENDING.**
**Scope:** bounded CMST-0V synthetic follow-up only; OOG-1/`TIL-2` remain blocked; no literature review/research directions/new architectures/real-data scoring/CMST-1.

| CMST-0V task | Status | Deliverable / evidence |
|---|---|---|
| 0. Verify worktree/branch/HEAD/remote/clean; read AGENTS/pilot rules/MEMORY/CMST-0 artifacts; activate skills | **COMPLETE** | Clean branch at expected `679a8b51...` = remote; rules/planning/CMST-0 docs read; skills activated via skill tool; start state recorded |
| Freeze CMST-0V search/analysis protocol before execution | **COMPLETE** | `acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md` committed/pushed (Task A 270 cells; Task B 30 primary cells 16 init/seed + exact conditional test optimization + up to 3 deterministic swap sweeps + no hidden-label guidance; Task C erratum/replay; caps + exact decision precedence); planning/memory/ledger updated |
| Task A. Exact binary-support bounds on 270 `full_train_partial_test` b≥2 cells | **PENDING EXECUTION** | Reuse historical H/observed c read-only; block-sorted extrema; verify block exhaustive + 16 applicable historical full-train small fixtures; compare historical energy-ball bounds: cert rates, genuine opposite-sign ambiguity, width/endpoint gaps, ties; private results + public analytical findings |
| Task B. Constructive non-identifiability search on 30 primary cells | **PENDING EXECUTION** | Frozen 16 initializations/seed incl deterministic + seeded-random; exact conditional test-label optimization; ≤3 deterministic feasible swap sweeps/init; preserve all searches; no hidden-label guidance; mark `PROVABLY AMBIGUOUS` vs `UNRESOLVED`; verify every witness binary/Az=c/direct refitted risk/opposite signs; store private witnesses; 25/30 criterion/G1 unattainability |
| Task C. Erratum, tests, independent replay, reports, Git sync | **IN PROGRESS (code/tests/erratum verified 27/27; replay/reports pending)** | Separate Kronecker erratum (`L_obs⊗I_T` vs historical freeze notation) verifying production/replay already correct; new tests + independent replay (no production cmst0v imports) covering A/B/witnesses/small fixtures/decision/resources; preserve failures; analytical findings + replay + final report with exact one conclusion (precedence fundamental ambiguity → relaxation failure → mixed/unresolved); commit/push milestones, verify remote; stop after CMST-0V |

## CMST-0 Historical State (Preserved)

- CMST-0 complete at start HEAD `679a8b51b8495d75ee88c579d20e19cad6f89d25`; final decision `TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`; protocol freeze `fcd20dfa...`; code/audit `6216aef9...`; runner/replay `0a86eac2...`; fixes `d14a1e28...`; reports under `acmmm/paper_b/cmst/`. Historical `cmst0/` private artifacts read-only and preserved. OOG-0 preserved; OOG-1 and `TIL-2` blocked.

## CMST-0V Resource Accounting (to update)

- GPU-hours: `0` (cap `0`); new dataset/checkpoint downloads: `0`; CMST-1: No.
- CPU-core-hours: pending execution, cap `1.0`.
- New private storage under `.../paper-b/cmst0v/`: pending, cap `100 MB`.
