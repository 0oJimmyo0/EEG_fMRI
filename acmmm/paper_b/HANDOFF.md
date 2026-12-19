# HANDOFF.md — ACM MM Paper B OOG (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified B1A Closeout / OOG-0 Start HEAD:** `e0888ebd3b183e2124159753059134249cc3cfe4`
**Current Stage:** **OOG-0A PROTOCOL FREEZE PREPARED/COMMITTED — OOG-0B NEXT (UNDER FROZEN PROTOCOL).**
**Researcher-approved redirection:** previous robust complementary fusion formulation retired; B0/B1A preserved; Paper B now **Observation-Operator Generalization (OOG)**; novelty provisional; `TIL-2` remains blocked.

## Start Here

1. Read repository-root `MEMORY.md` for current state and exact next action.
2. Read frozen OOG-0 protocol: `acmmm/paper_b/oog/OOG_0_PROTOCOL_FREEZE.md`.
3. Read branch planning: `acmmm/paper_b/DECISION_LOG.md` (PB-D-014 onward for OOG), `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md`.
4. Preserve B0/B1A historical reports under `acmmm/paper_b/` (`B0_*.md`, `B1A_*.md`); B0/B1A decisions/artifacts/worktrees untouched. Historical B1A final decision remains `NOVELTY OR BENCHMARK REVISION REQUIRED` for the retired formulation.

## Current Verified State

- **OOG-0A complete:** worktree/branch/start HEAD verified; AGENTS/MEMORY/FAST_TRACK/SELF_AUDIT/BASELINE_FIDELITY_GATE, mandatory skills, B1A report, and relevant historical GT/TIL reports read; redirection recorded; protocol freeze created; reference formulations inspected (NeurIPS 2020 Aggregate Observations PDF; NeurIPS 2022 MOI PDF and official repo `edongdongchen/MOI` commit `b90c219d...`; independent analytical adaptation, not official reproduction). Protocol freeze + redirection milestone committed/pushed to `origin/codex/acmmm-robust-fusion`; remote HEAD verified equal to local HEAD (hash recorded in `PROGRESS_TRACKER.md`/`DECISION_LOG.md`/closeout update).
- **OOG-0 pending:** OOG-0B baseline implementation/fidelity; OOG-0C frozen synthetic execution (seeds 0–4; N_train 128/512/2048; six regimes; repeated vs independent; noiseless/noisy; metadata mismatch; nullspace invariance; oracle/analytical references); OOG-0D independent replay without production imports; fail-closed tests; relevant historical regression tests; four remaining reports; memory/planning updates; verified commits/pushes.
- **Resources:** 0 GPU-hours; CPU ≤4 core-hours (active); additional persistent storage ≤500 MB; reference source transfer ≤50 MB; no real dataset/checkpoint acquisition; no sealed access; no new neural architecture; no OOG-1. Private artifacts under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0/`.
- **Hard stop rules:** no frozen-protocol amendments after assessment scoring without researcher approval; non-oracle methods must never see fine `z`; do not claim new method if observation-consistent linear predictor equals joint aggregate regression; stop after OOG-0 final report for researcher review.

## Exact Next Action

Execute **OOG-0B** under the committed `OOG_0_PROTOCOL_FREEZE.md`: implement/verify baselines and analytical objectives (with independent NumPy/SciPy checks), add fail-closed tests, then proceed OOG-0C/OOG-0D and reports. Do not initiate OOG-1 or alter historical worktrees/TIL-2. Stop for researcher review after OOG-0 final report.
