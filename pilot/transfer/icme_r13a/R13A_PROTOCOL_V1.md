# ICME-R13A Technical Protocol V1 — Prospective Four-Dataset Study Preparation & Outcome-Blind Feature Qualification (FROZEN)

**Status:** `FROZEN_OUTCOME_BLIND_PREPARATION` (2026-12-23).
**Branch / starting HEAD:** `codex/t0-transfer-r11b` / `212c9d2e74aa8d444fa9670cf3e33ba4311030b6`.
**Authorization:** Explicit researcher prompt authorizing ICME-R13A — **outcome-blind allocation preparation, EEG-only feature extraction, control interface preparation, and synthetic verification ONLY**.
**Hard boundary:** **NO** scientific fMRI outcome access, **NO** EEG-to-fMRI fitting on real targets, **NO** real predictions/scoring/diagnostic outcomes, **NO** performance-dependent decisions, **NO** R12G modifications/merges/dependencies, **NO** new participant/checkpoint downloads, **NO** manuscript drafting, and **NO** R13B execution.

## 1. Historical Preservation & Four-Dataset Framing

Every R11B–R11G decision, failure, exposure, protocol, amendment, manifest, and receipt remains preserved byte-identically. The four-dataset prospective study context (historical NeuroBOLT discovery + external `ds007216` R10 completed + newly prepared `ds003768` & `ds002725` in R13A) keeps each dataset's framing, limitations, and exposure history explicit and separate:
- **`ds003768` v1.0.13 (resting run-2, `SSP2+ICA` only; `OBS3+ICA` disqualified):**
  - Prior 3 `P7A1A` pilots permanently excluded; R11F 6 audited participants (`4` eligible at `B270`/`B180`, `2` at `B360`; `2` sig-fail excluded) strictly **development/training-only** (never evaluation).
  - Primary budget **`B270`** (`10` train incl 4 dev + `12` untouched eval; `10` LOO 9-participant universes; `N3=90, N6=45, N9=30`).
  - Sensitivity budget **`B180`** (`N3=60, N6=30, N9=20`) uses the **exact same** `10` train / `12` eval role partition and a nested `60`-frame contiguous window inside each participant's primary `90`-frame window.
  - Secondary diagnostic `B360` coverage is reported strictly within the locked primary train/eval boundary (zero role crossing).
- **`ds002725` v1.0.0 (ClassicalMusic, task-conditioned shared-stimulus):**
  - `Pilot B` and `ds002725_screen_01` permanently excluded; `ds002725_screen_04` excluded (head motion); 7 EEG sig-fail excluded; `Pilot A` strictly **development/training-only** (never evaluation).
  - Primary budget **`B360`** (`6` train incl Pilot A + `5` untouched eval; `N3=120, N6=60`; `N9` infeasible; **exploratory role**: exact 2-sided sign-flip `p_min = 2/2^5 = 0.0625`).
  - Sensitivity budget **`B180`** (`N3=60, N6=30`, plus `B270` check) uses the **exact same** `6` train / `5` eval role partition and a nested `60`-frame contiguous window inside each participant's primary `120`-frame window.

## 2. Task 1 — Exposure & Participant-Role Isolation

Original R11G private role manifests hashed `budget` into the role sort key, causing cross-budget role switches (e.g., `ds003768` `B270` vs `B180`: 3 train→eval, 3 eval→train; `ds002725` `B360` vs `B180`: 2 train→eval, 2 eval→train). R13A preserves those original R11G manifests **byte-identically** and freezes additive, budget-invariant primary role partitions copied verbatim from each dataset's primary R11G budget (`ds003768`: `B270`; `ds002725`: `B360`), then verifies eligibility of those exact same roles at `B180` (and `B270`/`B360` cross-checks). Zero role crossings permitted.

## 3. Task 2 — Allocation & Inference Contract

- **`ds003768` (`B270` primary `S=90`, `B180` sensitivity `S=60`):**
  - Reproduces exact R9B/R10 **`AG(2,3)` affine-plane BIBD** (`12` blocks of size `3` on `9` points; every pair of points co-occurs in **exactly 1** `N3` block) across **10 LOO 9-participant universes** (`10 × 12 × 3 = 360` allocations per budget).
  - Exact complement `N6 = universe \ N3`; `N9 = universe`.
  - Deterministic segment offsets via `SHA256("r13a-start|20261223|ds003768|<budget>|<u>|<d>|<pid>")` inside each participant's frozen support window (`N3` uses full `S`).
  - Deterministic 3-fold participant-grouped inner CV splits shared identically across all representations.
- **`ds002725` (`B360` primary `S=120`, `B180` sensitivity `S=60`):**
  - Evaluates **ALL `C(6,3) = 20`** 3-participant subsets of the 6 training participants (`N3` uses full `S=120` at `B360`, `S=60` at `B180`).
  - Paired **`N6`** uses all 6 training participants (`L=60` at `B360`, `L=30` at `B180`) on **two prospectively frozen disjoint temporal blocks**:
    - `block_0` (early half: offset `0`, length `S/2`).
    - `block_1` (late half: offset `S/2`, length `S/2`).
  - **Deduplication rule (prevents inflating `n_eff`):** Because all 20 draws share the same 6-participant `N6` set, `N6` models are marked with a canonical deduplication ID (`N6-canon-block{0,1}`). Each unique `N6` fit/prediction is evaluated **once per temporal block** (averaged over the 2 blocks within evaluation participant) and NEVER replicated 20× as independent evidence.
  - **Evaluation unit:** Evaluation participant (`ds003768`: `n=12`; `ds002725`: `n=5`, exploratory `p_min=0.0625`). Universes, draws, subsets, temporal blocks, frames, ROIs, and random seeds never inflate `n`.

## 4. Task 3 — Outcome-Blind EEG-Only Feature Qualification

- **Zero fMRI target access:** Extraction and validation scripts read **only** EEG 200-Hz microvolt arrays (`eeg200_uv` / `clean19_200_uv`), `triggers200`, and `valid_mask` / `support_masks_private.npz`.
- **Exact P6-A1 / R10 preprocessing contract:**
  - Standard-19 channel order (`Fp1,Fp2,F7,F3,Fz,F4,F8,T7,C3,Cz,C4,T8,P7,P3,Pz,P4,P8,O1,O2`).
  - Full-record 0.5-Hz FIR high-pass (`p6a1_data.highpass_release_full_record`).
  - Inclusive 3201-sample mean centering retaining `[end-3200, end)` 16-s pre-trigger histories (`p6a1_data.centered_windows`).
  - `ds003768`: `TR = 2.1 s`, `420` samples/TR; `ds002725`: `TR = 2.0 s`, `400` samples/TR.
- **Representations (priority order: core first, then random controls):**
  - Core: `C1` (380-d), `C2` (1140-d), `F1` frozen pretrained CBraMod (800-d), `F2` frozen pretrained LaBraM (800-d).
  - Random controls (if within resource caps): `R1` (CBraMod × 5 seeds `11,23,47,89,137`), `R2` (LaBraM × 5 seeds `11,23,47,89,137`).
- **Verification gates:** Official source revision/SHA-256, checkpoint SHA-256, loaded-state & random-seed fingerprints, `eval()`/`requires_grad=False`, batch-1 vs batched inference numerical parity, repeat determinism, finite outputs, exact shapes, and exact `B180` nested-slice identity. No representation adaptation, target-dependent selection, PCA128 at `B180`, fine-tuning, or new downloads.

## 5. Task 4 — Future Control & R12G Interface Preparation (Synthetic-Only)

Synthetic-tested, zero-real-outcome interfaces prepared for:
- Adaptive Ridge **Arm A** (13-point grid), historical **Arm H** (11-point grid), matched effective df **`rho=0.01`** (**Arm C**), fixed normalized Ridge **`alpha=100.0`**, **zero** and **training-mean** null predictors.
- Prediction energy / alignment decomposition (`bias² + scale + corr = MSE`, shrinkage slope/intercept, variance ratio).
- Cyclic within-support temporal-shift (bijection/wrap verified) and cross-participant mismatch controls.
- `ds002725` shared-stimulus controls: stimulus-locked vs shifted-stimulus, cross-participant alignment, leave-one-segment/trial sensitivity, and preserved 55-column (rank 53) task nuisance contract.
- **R12G diagnostic plug-in interface:** Documented abstract signature only (`NotImplementedError`); does **not** invent or approximate R12G's final method.

## 6. Resource Limits & Explicit STOP

- CPU `<= 120 core-hours`, max `8` workers, RAM `<= 48 GB`, GPU `<= 6 A6000-hours`, max `2` GPUs, incremental private storage `<= 25 GB`, **0** new participant/checkpoint downloads.
- **Explicit STOP after ICME-R13A.** R13B scientific evaluation requires separate explicit researcher authorization and a committed pre-outcome analysis freeze.
