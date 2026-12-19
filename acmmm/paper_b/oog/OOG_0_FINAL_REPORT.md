# OOG-0 Final Report — Synthetic Problem Qualification

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Starting HEAD:** `e0888ebd3b183e2124159753059134249cc3cfe4` (B1A closeout)
**Stage:** **OOG-0 COMPLETE — STOPPED FOR RESEARCHER REVIEW.**
**Redirected scope preserved:** previous robust complementary fusion formulation retired; B0/B1A reports/decisions preserved; Paper B investigates Observation-Operator Generalization (OOG); novelty provisional; **`TIL-2` remains blocked**; **OOG-1 NOT INITIATED**.

---

## FINAL DECISION (EXACTLY ONE)

> ## **OOG PHENOMENON QUALIFIED — METHODOLOGICAL GAP UNRESOLVED**

Technical gates T1–T4 and frozen scientific gates S1–S4 all pass on the clean frozen execution and independent replay. Because the shared observation-consistent linear predictor is mathematically equivalent to joint aggregate-supervision regression and the conventional aggregate baseline explains the entire benefit, the phenomenon is qualified but **no new methodological contribution is established**.

---

## 1. What Was Completed

1. **OOG-0A protocol freeze:** `acmmm/paper_b/oog/OOG_0_PROTOCOL_FREEZE.md` froze operators, conditional-mean mapping, noise levels, splits/seeds, matched budgets, baseline suite, analytical oracles, metrics, controls, gates, and decision mapping before frozen-seed assessment scoring. Pre-Score Erratum 1 (slot weight normalization typo) and Erratum 2 (exact aggregate normal operator `H` replacing invalid `S W X` factorization) were recorded before any scoring, with no changes to operators/data/noise/splits/grids/metrics/gates. Reference formulations were inspected from official PDFs; official `edongdongchen/MOI` code was inspected at commit `b90c219d...`, and no official code was located for NeurIPS 2020 Aggregate Observations; all implemented baselines are independently derived analytical linear methods, not official deep reproductions.
2. **OOG-0B implementation/fidelity:** public-safe `acmmm/oog/__init__.py`, `oog0_core.py`, `oog0_runner.py`, `oog0_replay.py`, `acmmm/tests/test_oog0.py`; analytical objectives derived and verified against independent NumPy/SciPy augmented least squares; fail-closed guards for incorrect operators, target leakage, rank misclassification, unequal budgets, and replay provenance; report `OOG_0_IMPLEMENTATION_FIDELITY.md`.
3. **OOG-0C synthetic execution:** final clean 540-config matrix (6 regimes × repeated/independent × noisy/noiseless × N_train 128/512/2048 × seeds 0–4 correct metadata =360 configs, plus noisy metadata-mismatch control =180 configs) completed with private configs/seeds/operator matrices/oracle outputs/weights/primary predictions/resource receipt under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0/`. Initial failed/pre-fix runs preserved separately with `SHA256SUMS.txt`; implementation-only fixes documented in `DECISION_LOG.md` PB-D-019/020 and implementation fidelity report.
4. **OOG-0D independent verification:** independent replay (no production training/scoring imports) re-derived operators/data/solutions/metrics/gates and produced `VERIFIED` receipt; OOG unit/fail-closed tests **13/13 PASS**; selected historical regression tests **47/47 PASS** (including 34 historical TIL/GT tests plus 13 OOG); reports `OOG_0_SYNTHETIC_RESULTS.md`, `OOG_0_INDEPENDENT_VERIFICATION.md`.
5. **Memory/planning/Git:** root `MEMORY.md`, branch `HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md` updated; verified public-safe milestones committed/pushed with remote HEAD verification after every push.

---

## 2. Numerical Evidence Summary

### 2.1 Design, budgets, and conditioning

- Frozen `p=16`, `q=32`, known DCT-II conditional-mean `M` (`M^T M=I_16`), `σ_η=0.5`, noisy `σ_obs=0.5`, noiseless `σ_obs=0.0`, seeds 0–4, validation 256, assessment 1024, group size 16.
- Every individual operator has rank 8 and eight singular values `1.0`. Joint design ranks/null dimensions: single/redundant `8/24`, full complementary `32/0` (nonzero singular values `8×1.366, 16×1.0, 8×0.366`; nonzero condition `3.732`), partial/heldout `24/8` (nonzero singular values `8×1.414, 16×1.0`; condition `1.414`). Matched scalar supervision budgets: repeated `32N` (`4,096/16,384/65,536` at N=128/512/2048), independent `8N` (`1,024/4,096/16,384`), 12/12 budget checks passed.
- Analytical conditional-mean oracle `E[z|x]=Mx`: population target energy 24, residual trace `8`, oracle fine MSE `8`, NMSE `1/3`.

### 2.2 Main results (aggregate ridge, noisy primary, 5-seed means)

- **Complementary full vs matched-budget redundant:** repeated N512 fine/identifiable NMSE `0.368 vs 0.690` (46.7% improvement, 5/5 seeds ≥10%); repeated N2048 `0.343 vs 0.687` (50.1%, 5/5); independent N512 `0.473 vs 0.692` (31.7%, 5/5); independent N2048 `0.382 vs 0.688` (44.5%, 5/5). All pass S1.
- **Held-out identifiable operator (`A_held_in`):** regime5 vs matched-budget single regime1 NMSE repeated N512 `0.243 vs 0.569` (5/5), N2048 `0.232 vs 0.565` (5/5); independent N512 `0.286 vs 0.570` (5/5), N2048 `0.242 vs 0.566` (5/5). All pass S2.
- **Non-identifiable components not recovered:** partial/heldout-unidentified non-oracle nullspace NMSE `1.000`, nullspace recovery fraction range `[-2.22e-16, 1.11e-16]` over 40 cells (S3 threshold ≤0.05); privileged fine-oracle contrast recovery ~`0.38–0.39`. Held-out `A_held_out` (contains null component) NMSE ~`0.457–0.464` vs held-in ~`0.232–0.243`; single/redundant nullspace NMSE `1.000` and no recovery. All pass S3.
- **Sample size / conditioning sensitivity:** fine NMSE decreases with N; full repeated `0.442 → 0.368 → 0.343` (N128→512→2048), full independent `0.627 → 0.473 → 0.382`; single/redundant remain structurally limited near `0.69` because 24 unobserved dimensions cannot be learned. Full-rank/partial/single-redundant conditioning is reported separately (stacked nonzero condition 3.732/1.414/1.0).
- **Baseline comparison (N512 noisy means):** on complementary-full, aggregate/obs-consistent fine NMSE `0.368` repeated /`0.473` independent vs direct coarse ridge `0.692/0.701`, operator-conditioned and per-operator+pinv `0.695/0.715`; privileged fine-target ridge oracle `0.345`. On single/redundant all methods near structural limit ~`0.69`. `operator_conditioned_ridge` and `per_operator_pred_pinv` agree to metric max diff `4.44e-16` under frozen orthonormal-row operators. Detailed observed/identifiable/nullspace/heldout/excess metrics in `OOG_0_SYNTHETIC_RESULTS.md` and private results JSON.
- **Controls:** all 72 noisy-vs-noiseless mean comparisons satisfy noisy ≥ noiseless (full repeated N512 `0.346 → 0.368`); all 24 metadata-mismatch cells at N=512/2048 show mismatched worse (e.g. full repeated `0.368 → 3.053`); nullspace perturbation control (300 configs) shows training/val/identifiable/partial held-in invariance `≤4.32e-16` while nullspace/fine/outside predictions change `0.839–1.402`; individual latent reconstruction diagnostic noiseless MSE `~4.3e-31` vs conditional-mean oracle MSE `8.0`, noisy individual MSE `~20.0` (noise amplification) vs conditional-mean `8.0`—explicitly distinct from conditional-mean prediction.

### 2.3 Conventional aggregate-supervision equivalence (S4 pass)

Observation-consistent shared linear prediction and joint aggregate-supervision regression minimize the same objective `J(W;λ)=Σ_r||A_r W x_r-y_r||²+λ||W||_F²`; both use exact normal system `(H+λI)vec(W)=vec(C)` with `H=Σ_r(x_r x_r^T⊗A_r^T A_r)`. Across 540 configs: selected λ equal **540/540**; selected max abs W diff `1.17e-14` / relative `1.30e-14`; selected metric max abs diff `2.13e-13`; all-λ max relative diff `2.26e-14`; replay normal residual max `9.01e-15`. **Reported as equivalence, not a new method; conventional aggregate regression explains the entire benefit.**

---

## 3. Verification Receipts and Frozen Gate Outcomes

| Verification item | Status / receipt |
|---|---|
| Protocol freeze receipt | Private `oog0_freeze_receipt_v1.json` (protocol SHA-256 `ae15c7c8e57c6ce879426f10c33a815110673dce3e240679c27e91613edfb44a`; created before scoring at protocol commit `7986e721...`); protocol freeze/errata committed before OOG-0C |
| Independent replay | **`VERIFIED`** (`oog0_replay_receipt_v1.json`, SHA-256 `4a0f335d...`): 540 configs; 16 operator checks max diff `5.55e-17`; **110,700 metric checks** max diff `2.84e-14`; **3,240 parameter checks** max rel Frobenius `2.87e-15`/abs `1.53e-15`; normal residual `9.01e-15`; 13/13 gate checks match; expected non-identifiability controls pass; no production imports |
| OOG fail-closed/unit tests | **13/13 PASS** (`acmmm/tests/test_oog0.py`); covers incorrect operators, target leakage, rank misclassification, unequal budgets, objective/solver parity, equivalence, nullspace invariance, replay AST |
| Relevant historical regression tests | **47/47 PASS** total selected tests: OOG 13, TIL-1P synthetic replay 17, TIL-1P baselines 5, GT-0 4, GT-1 5, GT-2-V 3; private log `oog0_historical_regression_tests_v1.log`; no skips/failures |
| Technical gates T1–T4 | **ALL PASS** (analytical/control correctness; independent numerical verification; no leakage/budget violation; tests/regression pass) |
| Scientific gates S1–S4 | **ALL PASS** (S1 complementary improvement; S2 held-out identifiable advantage; S3 non-identifiability not falsely recovered; S4 matched budgets/equivalence/conventional baseline explanation) |

**Preserved initial failed/pre-fix runs:** `initial_run_v1/` (`65,914,319 B`, first run at `7986e72` failed technical/equivalence prechecks due tiny-λ numerical nullspace amplification and a control-summary aggregation bug) and `run_v2_before_metric_fix/` (`61,042,788 B`, fixed solver run before full-rank nullspace metric correction), each with `SHA256SUMS.txt`; both documented in `DECISION_LOG.md` and not accepted as final evidence. Final clean run is deterministic and independently replayed.

---

## 4. Resource Usage

| Resource | Actual | Cap |
|---|---:|---:|
| GPU-hours | **0** | 0 |
| CPU-core-hours (documented final execution + replay + selected tests) | **~0.0614** (execution `92.59 s` CPU = `0.02572`; replay `97.38 s` CPU = `0.02705`; tests `~31.2 s` CPU = `0.00867`; unlogged interactive development/debugging commands were short single-thread commands, conservatively far below cap) | ≤4 |
| Additional persistent storage (private root total, including preserved runs/refs/clean artifacts) | **192,111,152 B** (~`183.2 MiB`) | ≤500 MB |
| Reference source-code transfer | ~`5.8 MB` downloads (official PDFs `3,930,228 B`; shallow MOI clone; local refs files `4,102,551 B`) | ≤50 MB |
| Real-dataset / checkpoint acquisition | **0** | 0 |
| Sealed-partition access | **0** | 0 |
| New neural architecture | **None** (linear closed-form only) | None |
| OOG-1 initiated | **No** | No |

No raw/private data, predictions, checkpoints, credentials, or private caches committed to Git; all private artifacts remain under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0/`. Clean execution log: `oog0_execution_v1.log` (wall `93.26 s`, peak RSS `286 MB`); replay log: `oog0_replay_v1.log` (wall `99.04 s`, peak RSS `195 MB`).

---

## 5. Commit SHAs and Sync State

- **Starting HEAD (B1A closeout):** `e0888ebd3b183e2124159753059134249cc3cfe4`.
- **OOG-0A protocol freeze + redirection:** `4dc64d02dd1404c2e909b1978a69711da68cc42b` (pushed; remote verified).
- **OOG-0B implementation/tests + pre-score errata:** `7986e7219098b80fc2445a978ea344deb4a27075` (pushed; remote verified).
- **Solver/control verification fix:** `91170f20476305036a8e0107caf60a45a69ef446` (pushed; remote verified).
- **Full-rank nullspace metric/replay selection fix:** `c1dd5594c81e07b5cbfedb61c431cb0e83061d80` (pushed; remote verified; final clean OOG-0C artifacts run at this commit).
- **OOG-0 results/verification/final-report closeout milestone:** committed and pushed to `origin/codex/acmmm-robust-fusion`; remote HEAD verified equal to local HEAD after each push. See `HANDOFF.md`/`PROGRESS_TRACKER.md`/`DECISION_LOG.md` for the exact content-milestone hash and closeout HEAD verification state; the final closeout documentation commit sits on top and is verified against remote.

All changes are public-safe code/tests/docs/planning/memory; no raw/private artifacts staged. Worktree clean at closeout; historical worktrees/main/ICME/Paper A untouched.

---

## 6. Remaining Limitations and Stop State

- **Scope:** synthetic controlled linear-Gaussian OOG-0 only; 16-d source, 32-d DCT-II conditional mean, block-structured linear operators, known noise, linear predictors; no real dataset, no neural architecture, no OOG-1.
- **Methodological status:** phenomenon qualified under frozen synthetic design, but **methodological gap unresolved** because conventional joint aggregate-supervision regression already attains the entire benefit and observation-consistent shared linear prediction is mathematically equivalent; no new method may be claimed from OOG-0.
- **Statistical scope:** 5 fixed seeds; synthetic known population oracles; results are not a claim about arbitrary multimodal/real-world systems or novelty.
- **Implementation history:** pre-score errata 1–2 and implementation-only solver/metric/control fixes documented; initial failed/pre-fix runs preserved privately; independent replay verifies final clean results; report clearly distinguishes implementation corrections from protocol/scientific gate changes.
- **Stop state:** **OOG-0 complete; stop for researcher review.** Do not initiate OOG-1, acquire real datasets/checkpoints, implement a new neural architecture, alter historical worktrees, or change `TIL-2` status without explicit researcher approval. Novelty remains provisional.
