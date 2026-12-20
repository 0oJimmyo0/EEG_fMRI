# A1-E1B Predictive Interaction Diagnostic Report — Raw/Calibrated U/I/M, Comparator Families, EMAP, Subsets, and Gate I Outcome

**Date:** 2026-12-20  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Pre-score freeze:** `A1E1B_PRE_SCORE_FREEZE_RECEIPT.json` SHA `7d5f8e1a99c1ff8c966d45dd69105d70bd57e8f24b202b4e18734dcc377c3b39`  
**Diagnostics receipt:** `A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json` SHA `24ba4c0e8998eb046d71d1a4ac86c94cb17b93ae94fcda643078b7034a2a116e` (private results SHA `4ddd036c30f250f20474c9e74cb8fc0b2b25ff9d55ed710bb6cd0de8b8b43dab`)  
**Status:** **PREDICTIVE DIAGNOSTICS COMPLETED; GATE I DESCRIPTIVE SCREENING NOT MET (`GATE_I_DESCRIPTIVE_SCREENING_NOT_MET`).** All 63 structural/comparator/provenance/leakage/capacity checks passed; all result-estimation criteria are reported without alteration, including negative/seed-varying interaction estimates. No PID/LSMI, backbone training, downloads, confirmation access, E1C, or TIL-2 occurred. This is descriptive screening, not statistical confirmation.

## 1. Frozen Evaluation Context

- Frozen A1-E1A 512-D features with `modality_a = video-only`, `modality_b = audio-only (donor-source)`; source_train `2,753` / source_select `628` / source_assess `661` (primary) / development_assess `878` (secondary); 7 classes including SAR irony class index 6; source_assess support per class `NEU/HAP/SAD/FEA/DIS/ANG/SAR = 98/116/78/83/79/97/110`; development `127/155/95/119/116/120/146`.
- All eight approved A1-P families fit on source_train with seeds `0..4`, source_train-only standardization, checkpoint chosen by source_select micro NLL, comparators `selected_uni`/`selected_add` selected by source_select group-macro unclipped NLL only. Full per-seed raw/calibrated metrics, per-class metrics, temperatures, capacities, and decompositions are in the public predictive receipt (aggregate-only; no row/speaker IDs or private arrays committed); private model states/logits/selection predictions/calibration/EMAP subsets/donor indices are under external `acmmm-data/paper_a-a1e1b/diagnostics_v1/`.

## 2. Gate I Outcome (Descriptive Screening, Primary `source_assess`)

| Criterion | Frozen threshold | Observed | Pass |
|---|---|---:|---|
| C1 mean raw `I` | `>= 0.02` nats | **`0.009950`** nats | **No** |
| C2 positive raw `I` seeds | `>= 4/5` | **`3/5`** (`seed1 +0.01359`, `seed3 +0.04925`, `seed4 +0.01766`; `seed0 -0.00979`, `seed2 -0.02096`) | **No** |
| C3 mean calibrated `I` both objectives | `> 0` under both | micro **`+0.000936`**; group-macro **`-0.001340`** | **No** |
| C4 comparator/provenance/leakage/capacity checks | all pass | **all 63 checks true** | **Yes** |
| C5 no unresolved material shortcut confounding | (a) selected_add not beaten by best shortcut by `>=0.02` nats; (b) residualized mean raw `I >= 0.02` with `>=4/5` positive | (a) passes: mean selected_add `1.15854` vs best shortcut `1.74654` (`advantage = -0.58800`); (b) fails: residualized mean `0.015250 < 0.02`, positives `4/5` | **No** |

**Outcome:** **`GATE_I_DESCRIPTIVE_SCREENING_NOT_MET`.** The frozen descriptive screening criteria are not satisfied. Development_assess secondary raw `I` mean is `0.025258` (seed0 `+0.09821`, seed1 `-0.00236`, seed2 `-0.00695`, seed3 `-0.01318`, seed4 `+0.05057`), but development cannot establish a positive control and was not a Gate I criterion. No claim of positive interaction control, confirmation, or PID synergy is made. Gate D remains incomplete pending E1C.

## 3. Comparator Selection and Per-Seed Raw/Calibrated Decompositions

Selected comparators (source_select group-macro NLL only): seed0 `unimodal_b`/`add_indep`; seed1 `unimodal_a`/`add_joint`; seed2 `unimodal_b`/`add_cap`; seed3 `unimodal_a`/`add_joint`; seed4 `unimodal_a`/`add_joint`. Seeds 0 and 2 select different additive comparators and produce slightly negative raw `I`; seed 3 produces the largest positive raw/calibrated `I`; seeds 1 and 4 are small positive raw values that shrink after calibration. This readout-seed variability is reported separately from paired group effects and is not treated as group uncertainty.

| Seed | Role | Raw U / I / M (source_assess) | Cal micro I | Cal group-macro I | Raw U / I / M (development_assess) |
|---:|---|---|---:|---:|---|
| 0 | selected_uni `unimodal_b`; add `add_indep` | `+0.36860 / -0.00979 / +0.35881` | `-0.03585` | `-0.03870` | `+0.12588 / +0.09821 / +0.22409` |
| 1 | `unimodal_a`; `add_joint` | `+0.45410 / +0.01359 / +0.46768` | `+0.00648` | `+0.00444` | `+0.49782 / -0.00236 / +0.49545` |
| 2 | `unimodal_b`; `add_cap` | `+0.39213 / -0.02096 / +0.37117` | `-0.00700` | `-0.00857` | `+0.23836 / -0.00695 / +0.23141` |
| 3 | `unimodal_a`; `add_joint` | `+0.42537 / +0.04925 / +0.47462` | `+0.03852` | `+0.03581` | `+0.65788 / -0.01318 / +0.64470` |
| 4 | `unimodal_a`; `add_joint` | `+0.42691 / +0.01766 / +0.44457` | `+0.00254` | `+0.00033` | `+0.53061 / +0.05057 / +0.58117` |

All decomposition identity checks hold to `<=1e-12`. Calibrated temperatures are source_select-only finite positive scalars within `logT ∈ [-3,3]`; for selected_add/int_erm, micro temperatures range `0.999–1.246` and group-macro `1.017–1.271`, with no boundary hits (`|logT| >= 2.99`) or near-flat flags recorded in the receipt.

## 4. All Approved Families: Across-Seed Mean Raw Metrics

Full per-seed and calibrated metrics, per-class precision/recall/F1/support/NLL, and SAR-class metrics are in the public receipt; table below summarizes raw mean±SD across seeds `0..4` on primary `source_assess` (rows `661`; SAR support `110`).

| Model | Group-macro NLL | Micro NLL | Balanced acc | Macro-F1 | Brier micro | Accuracy | SAR P / R / F1 |
|---|---:|---:|---:|---:|---:|---:|---|
| `unimodal_a` (video) | `1.6044 ± 0.0065` | `1.5844` | `0.4643 ± 0.0220` | `0.4263 ± 0.0278` | `0.7095` | `0.4729` | `0.133 / 0.031 / 0.049` |
| `unimodal_b` (audio) | `1.5827 ± 0.0874` | `1.5793` | `0.4653 ± 0.0069` | `0.4206 ± 0.0086` | `0.7086` | `0.4502` | `0.114 / 0.042 / 0.055` |
| `add_indep` | `1.2322 ± 0.0773` | `1.2269` | `0.5836 ± 0.0263` | `0.5507 ± 0.0322` | `0.5558` | `0.5876` | `0.353 / 0.138 / 0.188` |
| `add_joint` | `1.1701 ± 0.0186` | `1.1629` | `0.5946 ± 0.0044` | `0.5757 ± 0.0062` | `0.5426` | `0.5964` | `0.509 / 0.205 / 0.291` |
| `add_cap` | `1.1666 ± 0.0169` | `1.1571` | `0.6007 ± 0.0126` | `0.5873 ± 0.0125` | `0.5392` | `0.6045` | `0.514 / 0.245 / 0.331` |
| `int_erm` | `1.1486 ± 0.0161` | `1.1433` | `0.6226 ± 0.0088` | `0.6010 ± 0.0086` | `0.5252` | `0.6215` | `0.577 / 0.193 / 0.286` |
| `lowrank_bilinear` | `1.1910 ± 0.0070` | `1.1845` | `0.6145 ± 0.0107` | `0.5839 ± 0.0083` | `0.5431` | `0.6121` | `0.602 / 0.125 / 0.207` |
| `frozen_selected_add_plus_res` | `1.1538 ± 0.0156` | `1.1455` | `0.6094 ± 0.0074` | `0.5986 ± 0.0122` | `0.5340` | `0.6124` | `0.482 / 0.267 / 0.339` |

Secondary `development_assess` raw mean results (all seeds/models full in receipt) show similar ranking qualitatively but different interaction signs: `int_erm` group-macro NLL `1.1745 ± 0.0136`, macro-F1 `0.5856 ± 0.0051`, balanced acc `0.6046 ± 0.0028`, SAR F1 `0.245`; `add_cap` `1.1722 ± 0.0218`, macro-F1 `0.5814 ± 0.0134`; raw `I` mean `+0.025258` but sign varies by seed. Source-train class-prior baseline source_assess: group-macro NLL `1.9358`, accuracy `0.1755`, macro-F1 `0.0427`, Brier `0.8542` (development NLL `1.9352`, accuracy `0.1765`).

## 5. Adapted Frozen-Feature SynIB Vanilla Reference (Separate, Not Selected)

Pinned official `FusionIBModel_Mask` with `l=0` penalty off, official config architecture/heads/trunk, frozen-feature identity adapters, source_train-only z-score, Adam `lr=1e-3`, `wd=1e-3`, 80 epochs, source_select micro-NLL selection; explicitly **not** official end-to-end training and reported separately without performance selection. Mean raw source_assess across seeds: group-macro NLL `1.2018`, accuracy `0.6033`, macro-F1 `0.5835`, SAR F1 `0.238`; calibrated micro NLL `1.2071`; development raw group-macro NLL `1.2201`, accuracy `0.5945`. Per-seed best epochs `5/5/4/5/4`; full per-seed metrics/temperature objectives in predictive receipt and private state/logits persisted externally.

## 6. Matched-Support Official EMAP (`int_erm`, subset `max_n=300`, identical original/projected rows)

| Role | Raw gap mean [min,max] | Cal micro gap mean | Cal group-macro gap mean | Subset Jaccard min/mean/max |
|---|---:|---:|---:|---|
| `source_assess` | `+0.05176 [+0.02210,+0.07588]` | `+0.05852` | `+0.05951` | `0.2632 / 0.2852 / 0.2959` |
| `development_assess` | `+0.03364 [+0.01261,+0.04850]` | `+0.04165` | `+0.04273` | `0.1788 / 0.2128 / 0.2371` |

Positive gap means the projected/decomposed predictor has higher group-macro NLL than the original interaction model on the same matched rows; all raw and calibrated gaps were positive across all seeds (seed-level values in receipt). Subset size is `300` (limited support vs full roles); pairwise seed subset Jaccards are low-to-moderate (`0.18–0.30`), reported as subset variability, not group uncertainty. Official `emap.py` hash and independent projection replay verified.

## 7. Fixed Unimodal-Error Subsets (Evaluation-Only Assignment)

Primary all-ten-unimodal-predictors-wrong support: `source_assess 148` rows / `10` groups (group size min/max `8/23`), `development_assess 196` / `14` (`7/27`); none suppressed (`support >=20`, groups `>=5`). On primary all-wrong rows, accuracy remains low for all models: `unimodal_a`/`unimodal_b` `0.000` by construction, `add_indep` `0.0486`, `add_joint` `0.0486`, `add_cap` `0.0811`, `int_erm` `0.0851`, `lowrank_bilinear` `0.0500`, `frozen_selected_add_plus_res` `0.0878`, SynIB reference `0.0946`. Sensitivity majority-wrong subsets (`source_assess`: unimodal_a-wrong `344/10`, unimodal_b-wrong `370/10`, both-majority-wrong `212/10`; development `552/14`, `444/14`, `316/14`) are in the receipt with all-model per-seed metrics and `suppressed=False` flags where support/groups met thresholds. These subsets never replace whole-role primary group-macro NLL.

## 8. Dependence-Aware Uncertainty and Summary

Every Protocol R role has one donor-connected speaker component (`source_train 43`, `source_select 10`, `source_assess 10`, `development_assess 14` speakers), so independent-speaker bootstrap significance is invalid and was not claimed; no inferential bootstrap p-values/CIs were computed. Readout-seed variability for source_assess raw `I`: list `[-0.00979, +0.01359, -0.02096, +0.04925, +0.01766]`, mean `+0.00995`, readout-seed SD `0.02434`, min `-0.02096`, max `+0.04925`. Paired descriptive video-speaker group effects across 10 source_assess groups: mean of group means `+0.00995`, median `-0.02885`, min `-0.12642`, max `+0.35560`, group-positive fraction `0.40`; per-seed group-positive fractions in receipt. Development_assess (14 groups): readout-seed mean `+0.02526`, SD `0.04299`, median group mean `+0.01556`, min `-0.12013`, max `+0.15015`, group-positive fraction `0.5714`. Seed SD is reported separately and is never group uncertainty.

## 9. Interpretation and Boundary

- **Gate I descriptive outcome: NOT MET.** Negative/seed-varying interaction estimates, negative calibrated group-macro mean `I`, and residualized failure are preserved as substantive results, not repaired or dropped. Failed screening does not prove absence of interaction information in nature; it only means the frozen readout screening criteria were not met on this development evidence.
- `I`, `U`, `M`, EMAP gaps, and SAR/fixed-subset diagnostics are model-dependent finite-sample predictive quantities under the frozen readout/calibration/feature pipeline; they are **not** Shannon mutual information, PID synergy, causal interaction, or an intrinsic dataset property. Similarly, positive/negative EMAP gap is a matched-support model diagnostic and is not equated with PID/LSMI or Gate D.
- **No real-data PID/LSMI was executed; confirmation remains unsealed/unacquired; Gate D remains incomplete pending E1C; stop after A1-E1B.** See `A1E1B_FINAL_HANDOFF.md` for proposed E1C scope.
