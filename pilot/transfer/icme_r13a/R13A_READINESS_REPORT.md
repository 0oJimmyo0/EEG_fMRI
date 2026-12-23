# ICME-R13A Readiness Report — Prospective Four-Dataset Study Preparation & Outcome-Blind Feature Qualification

**Status:** **`READY_FOR_SEPARATE_R13B_AUTHORIZATION`** (`17/17 PASS`, `R13A_FINAL_INDEPENDENT_VERIFICATION_RECEIPT.json`).
**Hard boundary honored:** **ZERO** scientific fMRI target access, **ZERO** EEG-to-fMRI fitting on real targets, **ZERO** real predictions/scoring/diagnostic outcomes, **ZERO** R12G modifications/merges/dependencies, **ZERO** new downloads, **ZERO** manuscript drafting, and **ZERO** R13B execution.

---

## 1. Task 1 — Exposure & Participant-Role Isolation
Original R11G private role manifests remain **preserved byte-identically** (SHA-256 pinned in private R13A manifest). Auditing those original R11G manifests quantified the cross-budget role switches caused by hashing `budget` into R11G's role key:
- **`ds003768` R11G:** `B360` vs `B270` had `4` train→eval / `2` eval→train switches; `B270` vs `B180` had `3` train→eval / `3` eval→train switches (despite identical 22-participant pools).
- **`ds002725` R11G:** `B360` vs `B270` had `3` / `3`; `B270` vs `B180` had `2` / `2`; `B360` vs `B180` had `2` / `2`.

**Frozen additive R13A locked primary roles (zero role crossing):**
- **`ds003768` (`B270` primary, `B180` sensitivity):** **`10` train** (incl all 4 R11F dev-only: `02, 04, 05, 06`) + **`12` untouched eval**; exact same `10/12` partition across both `B270` and `B180` (all 22 verified eligible, `longest` `94–257`). Within these locked roles, secondary `B360` coverage is `7` train / `10` eval (`17` total). Prior 3 P7A1A pilots + `01, 03` + 6 new sig-fail permanently excluded.
- **`ds002725` (`B360` primary, `B180` sensitivity):** **`6` train** (incl Pilot A dev-only) + **`5` untouched eval**; exact same `6/5` partition across `B360` and `B180` (all 11 verified eligible, `longest` `189–858`). `Pilot B`, `screen_01`, `screen_04` (motion), and 7 EEG sig-fail permanently excluded.

## 2. Task 2 — Deterministic Outcome-Independent Allocations
- **`ds003768` (`B270` `S=90`, `B180` `S=60` nested inside `B270`):** Exact R9B/R10 **`AG(2,3)` affine-plane BIBD** (`12` blocks × `10` LOO 9-participant universes = **`360` allocations/budget**; pair balance = **exactly 1** for all 36 pairs in every universe; `N6 = U \ N3`; `N9 = U`). Observations per participant: `B270` `90/45/30`, `B180` `60/30/20`. Minimum exact two-sided sign-flip `p = 2/2^12 = 0.000488`.
- **`ds002725` (`B360` `S=120`, `B180` `S=60` nested inside `B360`):** **ALL `C(6,3)=20`** `N3` subsets paired with **2 prospectively frozen disjoint temporal-block `N6` canonical fits** (`block0`: early half, `block1`: late half). Canonical deduplication IDs (`N6-canon-block{0,1}`) ensure each unique `N6` fit is computed **once per block** and never replicated 20× to inflate effective sample size. `N9` infeasible. Observations per participant: `B360` `120/60`, `B180` `60/30`. **Exploratory role:** minimum exact two-sided sign-flip `p = 2/2^5 = 0.0625`.
- Shared participant IDs, support windows, draws, 3-fold participant-grouped inner CV folds, and normalization conventions verified across all representations; zero contamination; exact TR spacing (`420` samples for `ds003768`, `400` for `ds002725`).

## 3. Task 3 — Outcome-Blind EEG-Only Feature Qualification (**462 / 462** caches)
All **14 representations** (`C1`, `C2`, `F1` CBraMod, `F2` LaBraM, `R1` × 5 historical seeds, `R2` × 5 historical seeds) extracted on all **33** locked participants (`22` `ds003768` × `90` frames; `11` `ds002725` × `120` frames; `B180` `60`-frame sensitivity verified as exact contiguous slice of primary — zero redundant forward passes):
- Exact P6-A1 full-record 0.5-Hz FIR high-pass, inclusive 3201-sample centering retaining `[t-3200, t)` 16-s histories, standard-19 order, pinned source/checkpoint SHA-256 and exact state fingerprints (`F1`, `F2`, all 5 `R1`, all 5 `R2` match R10/P6-C verbatim; zero checkpoint loaded for random encoders).
- **Repeat determinism:** `max_abs_diff = 0.0` for `C1`, `C2`, `F1`, `F2`, `R1`, and `R2` across both datasets.
- **Batch-1 vs batched parity (independent FP32 diagnostic, Slurm job `15496774`, `R13A_TASK3_BATCH1_FP32_PARITY.json`):**
  - `F1` (CBraMod) `fp32` `batch1 vs batch8`: `max_abs = 1.19e-7`, `max_rel = 3.00e-7` (exact cross-sample independence).
  - `F2` (LaBraM) `fp32` `batch1 vs batch8`: `max_abs = 6.68e-6`, `max_rel = 6.63e-7` (exact cross-sample independence).
  - Observed `fp16` autocast `batch1 vs batch` differences (`F1`: `1.9e-4`; `F2`: `0.016–0.017` at `std=2.49`) match `fp16 vs fp32` rounding (`max_rel = 9.1e-4` for `F1`, `2.05e-3` for `F2`), matching R10's exact extraction precision.

## 4. Task 4 — Future Control & R12G Plug-In Interfaces (**13/13 PASS** synthetic)
Synthetic-verified (`R13A_TASK4_CONTROLS_SYNTHETIC.json`, zero real targets): Adaptive Ridge Arm A, historical Arm H, matched effective df `rho=0.01` (Arm C), fixed normalized Ridge `alpha=100.0`, zero & training-mean nulls, exact prediction energy/alignment decomposition (`closure <= 1e-10`), cyclic within-support temporal-shift bijection, deterministic participant-mismatch derangements (`n=5, 12`), `ds002725` shared-stimulus control spec (stimulus-locked vs shifted, cross-participant alignment, leave-one-segment/trial, preserved 55-col/rank-53 nuisance contract), and abstract unbound `R12GDiagnosticInterface` (`NotImplementedError`, no invention or approximation of R12G).

## 5. Task 5 — Verification, Resources, and Explicit STOP
- **Independent verification:** **`17/17 PASS`** (`R13A_FINAL_INDEPENDENT_VERIFICATION_RECEIPT.json`), including byte-identical R11G manifest preservation, role/allocation replays, `462/462` cache SHA-256/shape/B180-slice replays, static zero-target-access scan, and public-safety scan.
- **Proposed frozen R13B analysis contract:** [R13A_PROPOSED_R13B_ANALYSIS_CONTRACT.md](R13A_PROPOSED_R13B_ANALYSIS_CONTRACT.md) — **requires separate explicit researcher authorization before any evaluation target access.**
- **Explicit STOP after ICME-R13A.** No R13B execution, no fMRI target access, no R12G edits, no manuscript drafting.
