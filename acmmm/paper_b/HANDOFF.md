# HANDOFF.md — ACM MM Paper B CMJ-0A (`codex/acmmm-robust-fusion`)

## Current Stage — CMJ-0A HMC Data and Environment Qualification (Tasks 0–2 Complete; Acquisition Pending)
- **Verified start HEAD = remote:** `0ebaf8a07cda9b31ed8988cf42b5e834af2bac07` (clean worktree); Task-0 milestone commit `5ab4c5f99c44f8087c9697bb4eaea183ba729c2a`. **CMJ-0P accepted as completed technical audit; original `BLOCKED — TECHNICAL ISSUES UNRESOLVED` classification and all CMJ-0P receipts preserved unchanged.**
- **Active direction:** CM-JEPA-TTA for synchronous EEG/EOG/EMG/ECG; CMST closed; HMS deferred. CMJ-0A scope: bounded HMC acquisition (130 nonsealed subjects only), data QA, environment qualification, reproducibility repairs; **no training/adaptation object/predictive evaluation; no sealed-subject access**.
- **Caps:** CPU 8 core-hours; GPU 0.25 GPU-hours smoke only; network 20 GB; new persistent storage 20 GB; no full archive/duplicated caches.
- **Task 0 complete:** persistent private hash-verified reference store at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/refs/cmj0p/` (79 artifacts, 462,480 B); portable replay `acmmm/paper_b/cmj0a/verify_cmj0p_portable.py` verified **64/64 checks** (`VERIFIED`, failure_count 0, 0.000533 CPU-coreh, peak RSS 608,472 KB); original CMJ-0P files hash-preserved; receipt `acmmm/paper_b/cmj0a/CMJ_0P_PORTABILITY_REPAIR_RECEIPT.json`; no unresolved-license code committed.
- **Task 1 complete:** environment qualified on Slurm CPU/GPU nodes; `env_probe.py`, `CMJ_0A_ENVIRONMENT_QUALIFICATION_REPORT.md`; preferred Python 3.11.4 stack verified; EDF synthetic parse, deterministic CPU, A6000 GPU forward/backward exact repeat pass; CPU so far `0.0144 coreh`, GPU `0.0164 GPUh`.
- **Task 2 frozen before acquisition:** `HMC_FROZEN_PARTITION_MANIFEST.json` (`8,151 B`, SHA `d530c490...`, payload SHA `936543aa0c3e3d780c2cd7f1923d8ef5198ebf6f426970acc64ec2153a487b94`), PCG64(2027), 90/20/20/21; independent replay **17/17 VERIFIED**; sealed guard unit tests **6/6 pass** (130 authorized/390 files, 21 sealed rejected) before any download; private mirror under `.../paper-b/cmj0a/partition/`.
- **Pending:** Task 3 bounded acquisition (130 nonsealed subjects only, allowlist/checksums/resumable); Task 4 recording/annotation QA; Task 5 independent verification; completion-gate deliverables under `acmmm/paper_b/cmj0a/`.
- **Stop for researcher review after CMJ-0A.** Do not initiate CMJ-0B, source training, TTA experiments, hyperparameter selection or sealed-test access. Historical CMJ-0P/CMST records below preserved.

---

# HANDOFF.md — Historical ACM MM Paper B CMJ-0P (`codex/acmmm-robust-fusion`)

## Historical Stage — CMJ-0P Technical Preparation (COMPLETE, BLOCKED AT TECHNICAL GATES)
- **Verified start HEAD:** `74c38ea343bd9b32e861be5b2eaf27b34fe54a3b` (local = `origin/codex/acmmm-robust-fusion`; clean worktree). Task-0 record commit `a59200103d16c45ae538f28904b44792e93e63d5`.
- **Active research candidate:** Cross-Modal JEPA Test-Time Adaptation (CM-JEPA-TTA) for synchronous EEG/EOG/EMG/ECG. CMST direction closed (CMST-0/CMST-0V decisions preserved); HMS deferred; historical results/retired directions preserved.
- **Final classification (exactly one):** **`BLOCKED — TECHNICAL ISSUES UNRESOLVED`**. CMJ-0P deliverables are complete and independently verified (`59/59` checks, `status=VERIFIED`), but the following technical gates remain open for researcher review: HMC header/unit/annotation/per-recording QA + explicit unique-subject confirmation (no recordings accessed); license gaps (LeJEPA CC BY-NC vs MIT declaration, ATTA no license, READ no LICENSE file); missing/legacy dependencies and conda `libze_loader` environment issue; ATTA external `utils`/normalization/checkpoint reproducibility gap; CM-JEPA-TTA objective/protocol not approved.
- **CMJ-0P deliverables:** `acmmm/paper_b/cmj0p/` (7 public-safe files, `107,988 B`): `CMJ_0P_HMC_TECHNICAL_CONTRACT.md`, `CMJ_0P_OFFICIAL_REFERENCE_IMPLEMENTATION_AUDIT.md`, `CMJ_0P_SOURCE_PROVENANCE_MANIFEST.json`, `CMJ_0P_IMPLEMENTATION_READINESS_REPORT.md`, `CMJ_0P_INDEPENDENT_VERIFICATION_REPORT.md`, `CMJ_0P_RESOURCE_CONSUMPTION_RECEIPT.json`, `verify_cmj0p.py`.
- **Skills:** explicitly activated via skill loader (`source-driven-development`, `verification-before-completion`, `systematic-debugging`); paths recorded in root `MEMORY.md`.
- **Resources:** 0 GPU-hours; no CMJ-0P Slurm jobs submitted (unrelated job `15455151` `paper-a-e1a-video` preserved untouched); CPU `<0.01 coreh` cap 1.0; measured payload `12,011 B` HMC metadata + `407,249 B` reference source/licenses; transient cache `590,021 B`; no physiological recordings/checkpoints downloaded; public-safe stage dir `107,988 B`. Verification run: wall `2.42 s`, CPU `3.60 s = 0.0010 coreh`, peak RSS `607,840 KB`.
- **Stop for researcher review.** Next action is researcher review only; do not launch CMJ-1, acquire HMC recordings, finalize unapproved preprocessing/split membership, implement an unapproved adaptation objective, or access sealed final-test data. See historical CMST-0/CMST-0V closeout below (preserved).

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
