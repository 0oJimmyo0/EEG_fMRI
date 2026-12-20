# HANDOFF.md — ACM MM Paper B CMJ-0P (`codex/acmmm-robust-fusion`)

## Current Stage — CMJ-0P Technical Preparation (Start Recovery)
- **Verified start HEAD:** `74c38ea343bd9b32e861be5b2eaf27b34fe54a3b` (local = `origin/codex/acmmm-robust-fusion`; clean worktree).
- **Active research candidate:** Cross-Modal JEPA Test-Time Adaptation (CM-JEPA-TTA) for synchronous EEG/EOG/EMG/ECG. CMST direction closed; HMS deferred; all historical results/retired directions preserved. No CMJ-1, training, real-data scoring, dataset/checkpoint downloads, or sealed-test access.
- **CMJ-0P deliverables:** see `acmmm/paper_b/cmj0p/` (HMC technical contract, official reference implementation audit, source-provenance manifest, implementation readiness report, independent verification report, resource consumption receipt).
- **Skills:** explicitly activated via skill loader (`source-driven-development`, `verification-before-completion`, `systematic-debugging`); paths recorded in root `MEMORY.md`.
- **Resources inspected:** one unrelated user Slurm job `15455151` (`paper-a-e1a-video`) remains running and untouched; no CMJ-0P Slurm jobs launched; 0 GPU used; PANFS 5.8 P total / 1.9 P free. Caps remain CPU ≤1 core-hour, new storage ≤100 MB, network ≤100 MB.
- **Stop for researcher review after CMJ-0P.** See historical CMST-0/CMST-0V closeout below (preserved).

---

# HANDOFF.md — Historical ACM MM Paper B CMST-0 / CMST-0V (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified CMST-0V Start / CMST-0 Closeout HEAD:** `679a8b51b8495d75ee88c579d20e19cad6f89d25`
**Current Stage:** **CMST-0V COMPLETE (TASKS A/B/C EXECUTED, INDEPENDENT REPLAY VERIFIED, REPORTS COMPLETE); STOP FOR RESEARCHER REVIEW.**
**Exact Final Conclusion:** **`FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED`**
**CMST-0 Preserved Decision:** **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`** (unchanged)
**Scope:** bounded CMST-0V follow-up complete; OOG-1 and `TIL-2` remain blocked; no CMST-1, literature review, research directions, new architectures, real-data scoring, or further extension authorized. Historical B0/B1A/OOG-0/CMST-0 artifacts preserved.

## Start Here

1. Read repository-root `MEMORY.md` (complete concise state/stop instruction).
2. Read CMST-0V protocol `acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md` (commit `84d99d13...`; SHA-256 `c301d3e9...`).
3. Read CMST-0V deliverables under `acmmm/paper_b/cmstv/`: `CMST_0V_ANALYTICAL_FINDINGS.md`, `CMST_0V_INDEPENDENT_REPLAY.md`, `CMST_0V_FINAL_REPORT.md`; historical protocol erratum `acmmm/paper_b/cmst/CMST_0_ERRATUM_KRONECKER_ORDERING.md`.
4. Read planning: `DECISION_LOG.md` (PB-D-028..030), `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md`. Historical CMST-0 artifacts under `acmmm/paper_b/cmst/` and read-only private root `.../paper-b/cmst0/` remain untouched.

## Final Verified State

- **CMST-0V Task A (270 `full_train_partial_test`, b≥2 cells):** exact support bounds via frozen formula/per-block sorted coefficients; 183,241 block patterns exhausted/0 mismatches; all 16 applicable full-train small fixtures pass (206 completions); exact certificates **1/270 (0.3704%; negative seed 30012 informative b2)**, genuine opposite-sign ambiguity **269/270 (99.6296%)**, numerical ties **0**; historical energy-ball methods all **0/270** certs (all abstained), 0 containment violations, all recover **1** exact certificate; exact width mean `0.312687` vs historical joint `0.469914` (width gap mean `0.157227`; direct `0.157227`; separate `0.518226`).
- **CMST-0V Task B (30 primary cells, frozen search, no hidden-label guidance):** 16 feasible initializations/seed (480 total), exact conditional test optimization, up to 3 swap sweeps/init), **168,384** candidates, **106,082** accepted swaps, **1,440** sweeps; **`PROVABLY AMBIGUOUS` 30/30 (100%)**, **`UNRESOLVED` 0/30**; best-min Δ range `[-0.285479,-0.160470]`, best-max `[+0.075130,+0.244961]`; all **60 constructed witnesses** verified binary, `Az=c` parity `0.0`, direct risk/formula parity `≤1.110e-16`, opposite signs/classification 0 violations. **25/30 criterion passes; max possible certificate rate 0/30=0% <20% → original G1 gate mathematically unattainable on these primary cohorts.**
- **CMST-0V Task C:** erratum `CMST_0_ERRATUM_KRONECKER_ORDERING.md` records `L_j=I_T⊗L_{j,obs}` → `L_{j,obs}⊗I_T` for observation-major stacking without rewriting historical freeze (SHA unchanged); new tests verify historical production `cmst0_core` and historical replay `cmst0_replay` already use correct ordering; fresh tests **27/27 pass** (~1.08 s). Independent replay `cmst0v_replay.py` (no production `cmst0v` imports; AST guard pass) receipt **`VERIFIED`, failure_count 0**: 90/90 H1/H2 combos max diff `5.759e-16`; 270/270 Task A bounds diff `0.0`; 16/16 small fixtures/206 completions; 30/30 Task B seeds re-searched, 60/60 witnesses verified, candidate/accepted/sweep totals exact matches, best-min/max diff `0.0`; erratum 2/2; decision matches; all max diffs `≤5.76e-16` / formula `≤1.67e-16`. Frozen precedence: criterion 1 (30/30≥25/30) wins over criterion 2 (Task A also recovers 1) → **`FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED`**.
- **Preserved failure:** first runner attempt failed in-memory at aggregate key (`historical_width` vs `width`) before any Task B execution/results; failed receipt + pre-fix freeze receipt preserved privately under `failed_runs/attempt1_failed_aggregation_keyerror/`; fixed in commit `d9ce4f9f...`; accepted fresh run after new receipt bound to `d9ce4f9f...`; no protocol/data/method changes.
- **Deliverables:** `acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md`, `CMST_0V_ANALYTICAL_FINDINGS.md`, `CMST_0V_INDEPENDENT_REPLAY.md`, `CMST_0V_FINAL_REPORT.md`; `acmmm/paper_b/cmst/CMST_0_ERRATUM_KRONECKER_ORDERING.md`; code `acmmm/cmst/cmst0v_core.py`, `cmst0v_runner.py`, `cmst0v_replay.py`; tests `acmmm/tests/test_cmst0v.py`.
- **Resources:** production CPU `6.9947 s` (`0.001943 coreh`), wall `7.10 s`, peak RSS `112,972 KB`; replay CPU `6.5189 s` (`0.001811 coreh`), wall `6.57 s`, peak RSS `113,000 KB`; combined `0.003754 coreh` (cap `1.0`); 0 GPU; 0 downloads; new private storage `1,245,286 B` (~`1.19 MiB`; cap `100 MB`); no raw hidden fine labels read/stored/committed by CMST-0V Task A/B.
- **Git:** protocol freeze `84d99d137f7bbf62bfbae455134b36c579175bfb`; implementation/erratum/tests `603a33d34b98b9b91d9be230219669ba5b5093ec`; aggregation-key fix `d9ce4f9fa851be48241d727e4fcb03455a2fb5d1`; final findings/replay/report/planning docs milestone committed/pushed on top with remote HEAD verified equal after push.

## Caps / Stop Instruction

CPU only ≤1 CPU-core-hour, ≤100 MB new private storage, 0 GPU, zero downloads; historical `cmst0/` read-only; no CMST-1/OOG-1/TIL-2/real-data/architecture/literature work. **Stop after CMST-0V for researcher review; next action is researcher review only, not computational work.** Preserve CMST-0 decision `TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`.
