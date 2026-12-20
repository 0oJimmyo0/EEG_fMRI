# A1-E1C C1 Matched-Support Predictive Disagreement Report

**Date:** 2026-12-20  
**Base HEAD:** `acaf116df11f904b7211ff14ed2ae184316fc9c6`  
**Final Valid Pre-Score Freeze Receipt SHA-256:** `be73ff22deb09ade11197739426a08aa031ddf6c1d9823820aee1a49307bbd47`  
**C1 Public Receipt:** `acmmm/paper_a/receipts/A1E1C_MATCHED_DISAGREEMENT_RECEIPT.json` SHA-256 `ef75202eebc16979f6f3ed189db29b87f5fee31df1de5a44ddcbe959092d1d23`  
**Status:** **`MATCHED_SUPPORT_PREDICTIVE_DISAGREEMENT_COMPLETED`**; direct-use E1B logits/subsets/temperatures only; no new model fitting, calibration fitting, or model selection.

## 1. Contract Actually Executed

For each frozen seed `0..4` and both assessment roles (`source_assess` primary, `development_assess` secondary), on the identical saved E1B EMAP matched subset (`max_n=300`, deterministic group-stratified subset per seed/role) and identical rows for EMAP projection, interactive original, and selected additive logits:

- `E = R(EMAP projection) - R(interactive int_erm)`
- `I = R(selected_add) - R(interactive int_erm)`
- `D = E - I = R(EMAP projection) - R(selected_add)`

Primary weighting is equal-weight group-macro unclipped NLL over groups present in the matched subset; micro unclipped NLL on the identical rows is reported as a secondary weighting sensitivity. Raw and source_select-calibrated results are both reported: calibrated projection and interactive terms use the interactive `int_erm` frozen temperature; `selected_add` uses its own frozen source_select temperature; `micro` is primary and `group_macro` sensitivity. Separate projection-temperature calibration was **not approved and not fitted**. Every replay/consistency identity passed with maximum absolute error **`0.0 <= 1e-12`**.

## 2. Matched-Support Raw and Calibrated Disagreement

### `source_assess` (primary; matched subset `n=300` each seed)

| Seed | selected_add | Raw `E` | Raw `I` | Raw `D` | Micro-cal `E` | Micro-cal `I` | Micro-cal `D` | Group-macro-cal `E` | Group-macro-cal `I` | Group-macro-cal `D` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `add_indep` | 0.04641 | -0.02924 | 0.07565 | 0.06247 | -0.05085 | 0.11332 | 0.06355 | -0.05334 | 0.11690 |
| 1 | `add_joint` | 0.02210 | -0.03723 | 0.05933 | 0.02627 | -0.04209 | 0.06835 | 0.02719 | -0.04338 | 0.07058 |
| 2 | `add_cap` | 0.05662 | 0.00143 | 0.05519 | 0.06665 | 0.00919 | 0.05746 | 0.06752 | 0.00760 | 0.05992 |
| 3 | `add_joint` | 0.07588 | 0.07950 | -0.00361 | 0.07583 | 0.06783 | 0.00800 | 0.07657 | 0.06452 | 0.01205 |
| 4 | `add_joint` | 0.05777 | -0.01782 | 0.07560 | 0.06140 | -0.02903 | 0.09043 | 0.06273 | -0.03063 | 0.09336 |
| **mean** | — | **0.05176** | **-0.00067** | **0.05243** | **0.05852** | **-0.00899** | **0.06751** | **0.05951** | **-0.01105** | **0.07056** |
| **range** | — | 0.02210–0.07588 | -0.03723–0.07950 | -0.00361–0.07565 | 0.02627–0.07583 | -0.05085–0.06783 | 0.00800–0.11332 | 0.02719–0.07657 | -0.05334–0.06452 | 0.01205–0.11690 |
| **positive seeds** | — | 5/5 | 2/5 | 4/5 | 5/5 | 2/5 | 5/5 | 5/5 | 2/5 | 5/5 |

### `development_assess` (secondary; matched subset `n=300` each seed)

| Seed | selected_add | Raw `E` | Raw `I` | Raw `D` | Micro-cal `E` | Micro-cal `I` | Micro-cal `D` | Group-macro-cal `E` | Group-macro-cal `I` | Group-macro-cal `D` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `add_indep` | 0.03998 | 0.10765 | -0.06767 | 0.05843 | 0.05818 | 0.00025 | 0.05964 | 0.05347 | 0.00617 |
| 1 | `add_joint` | 0.02429 | 0.02422 | 0.00007 | 0.02818 | 0.01954 | 0.00863 | 0.02903 | 0.01825 | 0.01078 |
| 2 | `add_cap` | 0.01261 | -0.01734 | 0.02994 | 0.02724 | -0.00831 | 0.03556 | 0.02851 | -0.01021 | 0.03872 |
| 3 | `add_joint` | 0.04850 | 0.03800 | 0.01050 | 0.04842 | 0.03491 | 0.01351 | 0.04939 | 0.03395 | 0.01545 |
| 4 | `add_joint` | 0.04284 | 0.09232 | -0.04948 | 0.04596 | 0.07783 | -0.03187 | 0.04709 | 0.07455 | -0.02746 |
| **mean** | — | **0.03364** | **0.04897** | **-0.01533** | **0.04165** | **0.03643** | **0.00521** | **0.04273** | **0.03400** | **0.00874** |
| **range** | — | 0.01261–0.04850 | -0.01734–0.10765 | -0.06767–0.02994 | 0.02724–0.05843 | -0.00831–0.07783 | -0.03187–0.03556 | 0.02851–0.05964 | -0.01021–0.07455 | -0.02746–0.03872 |
| **positive seeds** | — | 5/5 | 4/5 | 3/5 | 5/5 | 4/5 | 4/5 | 5/5 | 4/5 | 4/5 |

**Observations (descriptive only):** `E` is positive in all seeds/roles and stable under both temperature objectives, while `I` and `D` vary across seeds and change signs/metrics across roles and calibration objectives; on `source_assess` micro/group-macro calibrated `I` is negative in mean (`-0.00899`/`-0.01105`) and positive in only 2/5 seeds. All raw/calibrated component risks and extended metrics (per-class and SAR/irony class) are in the public receipt. No independent-speaker significance claims are made.

## 3. Matched-Support Variability and Secondary Weighting

- Subset size is exactly `300` in every seed/role; subset SHA-256 hashes are recorded in the public receipt and private indices remain external. Pairwise Jaccard overlap:
  - `source_assess`: min `0.2632`, mean `0.2852`, max `0.2959`.
  - `development_assess`: min `0.1788`, mean `0.2128`, max `0.2371`.
- Micro weighting sensitivity identities also hold at `0.0 <= 1e-12`; matched-support values are not full-role values and are labelled separately in C4.

## 4. Paired CC/GC Donor-Intervention Risk Changes (Selected Additive vs Interactive)

All 5 seeds × 2 assessment roles × 2 modes (`CC`, `GC`) had frozen E1B donor arrays verified as global role-closed permutations with identity outside the role, nonzero changed pairs/actual changed audio features, donor verified/effective status, and exact video-only `unimodal_a` invariance (`max abs logit difference = 0.0`). Paired group-macro risk changes (repaired − original) are reported in the public receipt for canonical full-role support and matched-subset sensitivity, raw and micro/group-macro calibrated.

Primary canonical group-macro paired contrasts (`int_erm` minus `selected_add` risk shift; positive means intervention degrades `int_erm` more than `selected_add`) are descriptive only:

- `source_assess`: CC raw mean `+0.05119` (`+0.03012..+0.07250`), micro `+0.04466` (`+0.00784..+0.07272`), group-macro `+0.04367` (`+0.00766..+0.07098`); GC raw mean `+0.02221` (`+0.00355..+0.04308`), micro `+0.01743` (`+0.00291..+0.02806`), group-macro `+0.01698` (`+0.00269..+0.02734`). Full-role selected_add shifts are positive in most seeds (CC raw mean `+0.06141`; GC raw mean `+0.01075`).
- `development_assess`: CC raw mean `+0.01307` (`-0.00525..+0.04584`), micro `+0.01098`, group-macro `+0.01078`; GC raw mean `+0.01014` (`-0.00420..+0.03687`), micro `+0.00763`, group-macro `+0.00743`. Matched-subset sensitivities vary in sign (e.g., CC matched raw mean `-0.00225`; GC `+0.01399`).

**Interpretation boundary:** these are paired intervention risk shifts for `selected_add` vs `int_erm`; additive-model pairing sensitivity is **never** interpreted as non-additive interaction. No group-inferential/significance claims are made because each role has one donor-connected speaker component. No new model was fitted, selected, or calibrated in C1; historical E1B artifacts and Gate I outcome remain unchanged.
