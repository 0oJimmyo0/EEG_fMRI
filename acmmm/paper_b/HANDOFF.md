# HANDOFF.md — ACM MM Paper B CMST-0 / CMST-0V (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified CMST-0V Start / CMST-0 Closeout HEAD:** `679a8b51b8495d75ee88c579d20e19cad6f89d25`
**Current Stage:** **CMST-0V PROTOCOL FREEZE COMMITTED; IMPLEMENTATION, VERIFICATION, EXECUTION AND REPORTS NEXT.**
**CMST-0 preserved final decision:** **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`** (unchanged).
**Scope:** bounded CMST-0V synthetic follow-up only; OOG-1 and `TIL-2` remain blocked; no literature review/research directions/new architectures/real-data scoring/CMST-1. Historical B0/B1A/OOG-0/CMST-0 artifacts preserved.

## Start Here

1. Read repository-root `MEMORY.md` (current concise state/next action).
2. Read `acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md` (frozen Task A/B/C procedure, caps, decision mapping).
3. Read CMST-0 preserved artifacts under `acmmm/paper_b/cmst/` and historical private artifacts read-only under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/`.
4. **Separate CMST-0V private artifact root:** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0v/` (do not write to historical `cmst0/`).

## Current Verified State

- **CMST-0 complete/preserved:** commit `679a8b51b8495d75ee88c579d20e19cad6f89d25` remote synchronized; decision `TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`; old protocol `CMST_0_PROTOCOL_FREEZE.md` not to be rewritten. Historical code/tests/docs/private artifacts untouched. Note historical protocol notation erratum for Kronecker ordering will be recorded separately without rewriting freeze.
- **CMST-0V start verified:** clean worktree/branch at expected HEAD `679a8b51...` = remote; AGENTS/pilot self-audit/baseline fidelity/FAST_TRACK/MEMORY/CMST-0 artifacts read; mandatory skills explicitly activated via skill tool (`$source-driven-development`, `$verification-before-completion`, `$systematic-debugging`).
- **CMST-0V protocol freeze:** `acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md` written/committed at this milestone before Task A/B execution. Caps: CPU only ≤1 CPU-core-hour; ≤100 MB new private storage; 0 GPU; zero downloads; no real-data/architecture/literature/CMST-1. Separate private root `cmst0v/`.
- **Next:** implement public-safe `acmmm/cmst/cmst0v_core.py`, `cmst0v_runner.py`, `cmst0v_replay.py`, `acmmm/tests/test_cmst0v.py`, separate erratum `acmmm/paper_b/cmst/CMST_0_ERRATUM_KRONECKER_ORDERING.md`; run unit/analytical tests and Kronecker ordering verification; create private CMST-0V freeze receipt before execution; run Task A (270 full-train b≥2 exact support bounds + 16 applicable small fixtures), Task B (30 primary cells, frozen 16-init/exact conditional test optimization/3-sweep search, no hidden-label guidance), preserve all searches; run independent replay on stored H/c, witnesses, exact bounds, classifications, decision mapping, erratum; produce analytical findings/independent replay/final report with exactly one required conclusion (precedence fundamental ambiguity ≥25/30 → relaxation failure exact test-only → mixed/unresolved); update MEMORY/planning/ledger, commit/push verified milestones and verify remote HEAD; **stop after CMST-0V for researcher review**.

## Stop Instruction

Do not launch CMST-1/OOG-1, real-data scoring, architecture development, literature review, or modify `TIL-2`; preserve historical results/failures; stop after CMST-0V final report.
