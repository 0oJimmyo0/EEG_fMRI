# A3-11A-R4 Report — Joint Nuisance-Constrained GRID Construction

**Date:** 2026-12-29 · **Status:** `A3_11A_R4_BUILD_VERIFIED` / `A3_11A_R4_VERIFY_VERIFIED` (`joint_pass_03=True`, **`G5: PASS`**, `zero_production_imports=True`, **`24/24` schedules verified**, **`8/8` full-bundle mutations rejected for exact intended reasons**)  
**Historical A3-11A / R / R2 / R3:** preserved unmodified. Cached metadata only (zero media/checkpoint downloads, installs, extraction, or training).

## 1. Exact Integer Formulation & Denominator Verification
Each recording-disjoint `2×2×2` block contributes **`8` directed rows = `4` unordered pairs per state** (`00, 01, 10, 11`), with symmetric pair matching (`directed_matches == 2 * unordered_matches` asserted per block, state, and attribute):
- **`k20` (20 blocks → `80` unordered pairs / `160` directed rows per state):**
  - `prep` (`0.25`): `[18, 22] / 80` (`[0.2250, 0.2750]`)
  - `let` (`0.04`): `[1, 5] / 80` (`[0.0125, 0.0625]`)
  - `dig` (`0.10`): `[6, 10] / 80` (`[0.0750, 0.1250]`)
  - `adv` (`0.25`): `[18, 22] / 80` (`[0.2250, 0.2750]`)
- **`k200` (200 blocks → `800` unordered pairs / `1,600` directed rows per state):**
  - `prep` (`0.25`): `[176, 224] / 800` (`[0.2200, 0.2800]`)
  - `let` (`0.04`): `[8, 56] / 800` (`[0.0100, 0.0700]`)
  - `dig` (`0.10`): `[56, 104] / 800` (`[0.0700, 0.1300]`)
  - `adv` (`0.25`): `[176, 224] / 800` (`[0.2200, 0.2800]`)

All 3 assignments enforce `x20[j] <= x200[j]`, `1/10` blocks per fit speaker, exact `10/100` command and color incidence balance, strict recording disjointness, and all `32` exact integer nuisance constraints (`4 attrs × 4 states × 2 budgets`) simultaneously in `scipy.optimize.milp` (HiGHS; [official docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html)).

## 2. Feasibility, Solver Evidence & Assignment Distinctness

| Assignment | Pool Size | Vars / Constrs | HiGHS Status | Nodes | MIP Gap | Objective / Dual | Solve Time | Fallback Used | `k20` Max Dev | `k200` Max Dev | Joint `.03` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`assign0`** (`seed=42`) | `2,463` | `4,926 / 2,551` | **`0` (Status 7: Optimal)** | `563` | `0.00e+00` | `0.011357 / 0.011357` | `26.83 s` | `False` | **`0.02750`** | **`0.03000`** | **PASS** |
| **`assign1`** (`seed=1027`) | `2,459` | `4,918 / 2,547` | **`0` (Status 7: Optimal)** | `57` | `9.13e-05` | `0.011717 / 0.011715` | `10.45 s` | `False` | **`0.02500`** | **`0.03000`** | **PASS** |
| **`assign2`** (`seed=3407`) | `2,460` | `4,920 / 2,548` | **`0` (Status 7: Optimal)** | `1,095` | `8.64e-05` | `0.011672 / 0.011671` | `28.85 s` | `False` | **`0.02750`** | **`0.03000`** | **PASS** |

- **Achieved unordered integer match ranges (`k20` `/80`, `k200` `/800`):**
  - `assign0`: `k20` `prep [18,22]`, `let [1,5]`, `dig [6,9]`, `adv [18,21]`; `k200` `prep [176,213]`, `let [8,56]`, `dig [69,83]`, `adv [186,202]`.
  - `assign1`: `k20` `prep [19,22]`, `let [3,4]`, `dig [6,8]`, `adv [18,22]`; `k200` `prep [177,206]`, `let [11,56]`, `dig [71,81]`, `adv [191,202]`.
  - `assign2`: `k20` `prep [19,22]`, `let [1,5]`, `dig [6,10]`, `adv [18,22]`; `k200` `prep [190,217]`, `let [8,56]`, `dig [71,83]`, `adv [184,210]`.
- **Distinctness across the 3 assignments:** `0` shared `k200` blocks for all 3 pairs (`assign0 vs assign1`: `112` shared recs, Jaccard `0.0363`; `assign0 vs assign2`: `136`, Jaccard `0.0444`; `assign1 vs assign2`: `105`, Jaccard `0.0339`).

## 3. Gate Table (Updated from R3)

| Gate | Status | Verified Finding |
|---|---|---|
| G1 — Official metadata & checksums | **PASS** | Zenodo `3625687` (`CC-BY-4.0`, exact MD5, `19.23 MiB`). |
| G2 — Speaker availability (`33/34`) | **PARTIAL** | `34` alignment speakers / `34,000` real utterances (`74,500` samples = `2.98 s @ 25 kHz`); **`s21.zip` missing on Zenodo** (`20/3/10`). |
| G3 — 3 nested assignments × 8 schedules (`24/24`) | **PASS** | All `24/24` reconstructed & verified from raw `alignments.zip` (`max_p_err=1.105e-13`, singleton `{0011}`/`{0101}`, fixed `20×10` bg, exact speaker parity). |
| G4 — Convexity-derived additive `NLL >= ln(2)` (`24/24`) | **PASS** | Both slots & both targets verified across all `24/24`: **`max |grad| at s=0 = 0.000e+00`**. |
| G5 — Joint `.03` nuisance feasibility (`k20` & `k200`) | **PASS** *(resolved from R3 FAIL)* | **All 3 distinct assignments pass unrelaxed `.03` simultaneously across all 4 attrs × 4 states × both budgets** (HiGHS Status 7 Optimal, zero fallback, zero threshold relaxation). *Caveat:* see §4 on IEEE-754 boundary (`56/800 = 0.07`, `0.07 - 0.04 = 0.03`) and residual conditional label associations. |
| G6 — Timestamp units & zero-pad crop | **PASS** | `median gap col_end → prep_onset = 0.0 s`; strict `0 ms` right-pad required (`99.44%` overlap at `20 ms`). |
| G7 — Encoder qualification (zero downloads) | **PASS_WITH_CAVEATS** | `wav2vec2-base-960h` (`22aad52d…`) & `auto_avsr` `vsr_trlrs3_base.pth` (`182b6283…`; LRS3 terms, Drive host, mouth-crop deps unresolved). |

## 4. Conditional Nuisance Associations & Exposure Concentration
- **IEEE-754 note on reused R3 CSV helper:** `56/800 - 0.04 = 0.030000000000000006` evaluates `<= 0.03` as `False` without `1e-12` tolerance in `r3.audit_nuisances_stream` (exact rational deviation is `3/100 = 0.03`, passing in exact integer arithmetic and `a3_11a_r4_verify.py`).
- **Zero constant indicators** across all `480` audit rows (`any_constant = 0`).
- **Residual conditional label associations (`assign0`, `up`, `dist`):** because opposite-signed `±0.03` deviations are allowed across states `01` and `10`, `|E[match|y=1] - E[match|y=0]|` can still be nonzero (`k200`: `let -0.0563/+0.0563`, `prep +0.0462/-0.0462`, `adv -0.0200/+0.0200`, `dig +0.0050/-0.0050`; `k20`: `prep ±0.0500`, `let ±0.0375`, `dig ±0.0250`, `adv ±0.0250`). A metadata nuisance probe control remains advisable in any future training pilot.
- **Exposure (`assign0`, `k20` vs `k200`):** identical structure to R3 (`k200`: `3,200` unique dist pairs, `4/rec`, `count_gini=0.0`, `weight_gini=0.0`; `k20`: `320` unique dist pairs, `40/rec`, comb `40–80`, `count_gini=0.0818`, `α=0.10` `weight_gini=0.0900`, top-10% share `0.1900`).

## 5. Independent Verification (`A3_11A_R4_VERIFY_VERIFIED`)
- **Zero production imports**, raw `alignments.zip` + manifest + build receipt only (`6.3 s` wall).
- **`24/24` schedules verified** (`max_p_err=1.105e-13`, `max_grad=0.000e+00`, `joint_03=True` enforced).
- **`8/8` actual corrupted manifest/schedule/receipt injections through `verify_bundle(...)` rejected for exact intended reasons:** `corrupted_schedule_parity → schedule_speaker_parity_mismatch`, `corrupted_background → background_coverage_error`, `corrupted_nesting → nesting_violation`, `corrupted_self_pair → self_pair_error`, `corrupted_bool_risk → boolean_risk_mismatch`, `corrupted_convexity_receipt → convexity_certificate_mismatch`, `corrupted_nuisance_receipt → nuisance_report_mismatch`, **`corrupted_nuisance_selection → nuisance_bound_violation`**.

## 6. Remaining Pilot Blockers
1. **`s21` missing video archive** on Zenodo (excluded from `20/3/10` split).
2. **Residual conditional label associations** (`let ±0.0563`, `prep ±0.0462` within `±0.03` per-state chance bounds) — recommend adding a metadata nuisance-probe control in any future training stage.
3. **`auto_avsr` (`vsr_trlrs3_base.pth`) operational route:** LRS3 weight terms, Google Drive host acquisition, and mouth-crop/dependency setup (`pytorch-lightning`, `sentencepiece`, `av`).
4. **Separate explicit authorization** required before any GRID media download, encoder checkpoint download, install, feature extraction, or training.

## 7. Resources & Artifacts
- **Resources:** CPU `~87 s` total (`<< 8.0` core-h cap), GPU `0`, private `< 50 MiB / 2.0 GiB` cap, `0` downloads/installs/training.
- **Public artifacts:** [A3_11A_R4_FROZEN_SPEC.json](A3_11A_R4_FROZEN_SPEC.json), [a3_11a_r4_build.py](a3_11a_r4_build.py), [a3_11a_r4_verify.py](a3_11a_r4_verify.py), [A3_11A_R4_NUISANCE_AUDIT.csv](A3_11A_R4_NUISANCE_AUDIT.csv), [A3_11A_R4_BUILD_RECEIPT.json](receipts/A3_11A_R4_BUILD_RECEIPT.json), [A3_11A_R4_VERIFY_RECEIPT.json](receipts/A3_11A_R4_VERIFY_RECEIPT.json).

**STOP after A3-11A-R4.** No media/checkpoint downloads, installs, extraction, training, literature review, redesign, or publication verdict.
