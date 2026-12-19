# B0 Failure-Mode Evidence: HAC and HUST

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Verified Base Commit:** `bcc0ae0ac1db98952f973b640fbc15230576ea3e`
**Status:** **B0 evidence consolidation complete.** Historical decisions preserved; TIL-2 remains blocked. No new training, assessment rescoring, downloads, checkpoints, sealed-partition access, or architecture design was performed.

---

## 1. Scope, Sources, and Verification Bindings

This document recovers and consolidates **already verified** results from the repository's frozen TIL protocols. It does not recompute assessment scores from raw predictions. All tables below are either copied from verified public-safe aggregates or are arithmetic summaries of already persisted per-seed metric fields in the private read-only result files (means, standard deviations, and sign counts over the saved 5 seeds). Paths under `acmmm-data/` are private, read-only research artifacts and are never committed.

| Evidence block | Protocol / role | Verified source artifact | Verified receipt / status |
|---|---|---|---|
| HUST TIL-1D | 4 LODO speed folds, 5 seeds, 8 model families, pre-score role split | `acmmm-data/til1-results/til1d_results.json` (`10abf713...`, 663,399 B); `til1d_preds_private.npz` (`e577233d...`) | `til1_replay_receipt.json`: `VERIFIED`, `6,500` metric checks, `max_abs_diff=2.66e-15` |
| HUST TIL-1V | Exact seeded refit, source-only calibration, time-matched target block, full unclipped/Brier metrics | `acmmm-data/til1v-results/til1v_results.json` (`22a8a385...`, 1,206,509 B); `til1v_private.npz` (`5d9e33ef...`) | `til1v_replay_receipt.json`: `VERIFIED`, `19,480` metric checks, `max_abs_diff=1.42e-14`; refit parity `max_refit_parity_diff=0.0` for all 4 HUST configs |
| HAC TIL-1H | Frozen-feature R00 protocol, 3 LODO configs, 5 seeds, 7 approved families | `acmmm-data/til1h-results/hac_interaction_results_v1.json` (`033d951e...`, 71,650 B); private `h3h4_results_private_v1.json` (`0345c8a9...`, 4,814,361 B) | H5 metric/gate replay `31,563` checks `max_abs_diff=6.99e-07`; provenance replay `32,307` checks `max_abs_diff=3.82e-06`, 15/15 states verified |
| HAC TIL-1P | Frozen factorial interfaces `R00/R10/R01/R11`, 3 LODO configs, 5 seeds, 8 approved families | Private `til1p_hac_assessment_private_v1.json` (`38707de2...`, 15,122,402 B); public `til1p_hac_assessment_public_v1.json` (`2b93c827...`, 3,734,270 B) | P4 replay receipt: `VERIFIED`, `96,767` value checks (`96,239` core exact `0.0`; `528` provenance `7.63e-06`), `61` gate checks, `representation_screen=false`, `readout_screen=false`, decision `MIXED OR INCONCLUSIVE EVIDENCE` |
| HAC official MMDG ERM reference | Pinned `MMDG_Benchmark/Action recognition/train_ERM.py`; official combined target protocol; single-seed default recipe | `hac_official_erm_baseline_completion_v1.json` (`c674f669...`, 14,229 B) | `gate_h2_passed=true`; per-config eval/checkpoint/log checks all passed; distinct from frozen-feature TIL |
| HUST official-model control | Pinned `MMDG_Benchmark/HUSTmotor/models/ERM_Model.py` CNN class inside project control loop, seed 0, `HUST_LODO_30HZ` only | `til1c_gate_c.json` (`4e9cc8a5...`, 7,800 B) | Historical Gate C record; **not** an exact official `train_HUST_EMR.py` recipe reproduction (see `B0_IMPLEMENTATION_AUDIT.md`) |

---

## 2. Definitions and Separated Phenomena

All primary risks are **unclipped group-macro negative log-likelihood (NLL)**, lower is better, computed in float64 from stored logits. For each configuration and role `e ∈ {source_assess, target_assess}`, with fixed source-selected predictors `f_uni` (best of `UNI_POOL={unimodal_a, unimodal_b}` by `source_select`), `f_add` (best of `ADD_POOL={add_indep, add_joint, add_cap}` by `source_select`), and `f_int = int_erm`:

- **Additive benefit / harm:** `U_e = R_e(f_uni) - R_e(f_add)`. Positive `U_e` means additive fusion improves over the source-selected strong unimodal reference; negative `U_e` means additive fusion is worse than that unimodal reference.
- **Incremental interaction benefit / harm:** `I_e = R_e(f_add) - R_e(f_int)`. Positive `I_e` means the interaction model improves over the source-selected additive reference; negative means it hurts.
- **Total multimodal benefit / harm relative to unimodal:** `M_e = R_e(f_uni) - R_e(f_int) = U_e + I_e`. Positive `M_e` means the interaction-capable multimodal model beats the selected unimodal reference; negative means it is worse.
- **Interaction transport loss:** `L_I = I_src - I_tgt` (descriptive unless source interaction `I_src` is established).
- **Absolute marginal degradation of a model:** `D(f) = R_tgt(f) - R_src(f)`. This is a different phenomenon from the candidate failure mode: a model can degrade absolutely on target while still remaining better than the unimodal reference.

**Operational definitions used in this B0 report (source-selected predictors fixed; 5-seed means):**

1. **Source additive benefit:** `U_src > 0`. This says the source-selected additive predictor has lower source assessment NLL than the source-selected strong unimodal predictor.
2. **Target additive deterioration:** `U_tgt < 0`. This is the candidate failure mode applied to additive fusion itself: the fixed source-selected additive predictor has higher target assessment NLL than the fixed source-selected unimodal predictor.
3. **Total multimodal deterioration:** `M_tgt < 0`. This is about the interaction predictor (`int_erm`) relative to the selected unimodal predictor, and is **not** equivalent to target additive deterioration:
   - If `U_tgt < 0` but `I_tgt > 0`, additive harm may be partly offset by interaction benefit, so `M_tgt` can still be negative or even positive.
   - If `U_tgt > 0` but `I_tgt < 0` is large enough, additive fusion can still improve over unimodal while total multimodal `int_erm` deteriorates (`M_tgt < 0`).

A positive absolute `D(f)` for every model on target (which is common in both HAC and HUST) is **not** by itself evidence that additive or multimodal fusion deteriorates relative to a strong unimodal predictor. Also, `I_src` / `L_I` claims are separate from the candidate failure mode: the historical TIL-1H and TIL-1P interaction screens remain negative/inconclusive and are not reinterpreted here.

---

## 3. HAC Evidence

### 3.1 HAC TIL-1H Historical Frozen-Feature R00 Protocol (5 Seeds)

Source-selected comparator counts across 15 folds: `selected_uni = unimodal_a` in 15/15; `selected_add` = `add_indep` 4/5 `AC_TO_HUMAN`, 4/5 `HC_TO_ANIMAL`, and 3 `add_joint` + 1 `add_cap` + 1 `add_indep` for `HA_TO_CARTOON`. The selected additive risk `R_add` below is the seed-averaged risk of the per-seed `source_select`-selected additive predictor (not a single fixed family).

| Config | Role | `R_uni` | `R_add` | `R_int` | `U` | `I` | `M` |
|---|---|---:|---:|---:|---:|---:|---:|
| `HAC_LODO_AC_TO_HUMAN` (animal+cartoon → human) | source | 0.5844 | 0.5155 | 0.5214 | **+0.0689** | -0.0059 | +0.0630 |
| `HAC_LODO_AC_TO_HUMAN` | target | 0.6692 | 0.7494 | 0.7205 | **-0.0802** | +0.0289 | **-0.0513** |
| `HAC_LODO_HC_TO_ANIMAL` (human+cartoon → animal) | source | 0.5745 | 0.5141 | 0.5218 | **+0.0604** | -0.0077 | +0.0528 |
| `HAC_LODO_HC_TO_ANIMAL` | target | 1.1318 | 1.0930 | 1.0739 | **+0.0388** | +0.0191 | +0.0579 |
| `HAC_LODO_HA_TO_CARTOON` (human+animal → cartoon) | source | 0.3441 | 0.3260 | 0.3114 | **+0.0181** | +0.0146 | +0.0327 |
| `HAC_LODO_HA_TO_CARTOON` | target | 3.0413 | 2.7240 | 2.6792 | **+0.3173** | +0.0448 | +0.3620 |

Seed-level sign consistency (5 seeds):

| Config | `U_src` positive seeds | `U_tgt` positive seeds | `I_src` positive seeds | `I_tgt` positive seeds | `M_tgt` positive seeds | `U_src` SD / `U_tgt` SD | Candidate pattern `U_src>0 & U_tgt<0 & M_tgt<0`? |
|---|---:|---:|---:|---:|---:|---:|---|
| `AC_TO_HUMAN` | 5/5 | 1/5 | 1/5 | 4/5 | 2/5 | 0.0133 / 0.0620 | **Yes** |
| `HC_TO_ANIMAL` | 5/5 | 5/5 | 2/5 | 4/5 | 4/5 | 0.0070 / 0.0405 | No (target additive and total multimodal benefit) |
| `HA_TO_CARTOON` | 4/5 | 4/5 | 4/5 | 4/5 | 3/5 | 0.0207 / 0.4903 | No on means; high target variability |

**Historical TIL-1H interpretation:** `AC_TO_HUMAN` exhibits the candidate pattern on means: additive fusion helps on source but is worse than the strong unimodal predictor on target, and `int_erm` also remains worse than unimodal on target. In `AC_TO_HUMAN`, positive target interaction `I_tgt=+0.0289` partially offsets the additive harm (`U_tgt=-0.0802`), illustrating why additive deterioration and total multimodal deterioration must be reported separately. `HC_TO_ANIMAL` and `HA_TO_CARTOON` do **not** show target additive deterioration on means; their multimodal predictors also beat the selected unimodal reference on target NLL, although `HA_TO_CARTOON` has large target variability and only 3/5 seeds positive for `M_tgt` (seed range `[-0.3014, +1.2737]`). All families show positive **absolute** source-to-target risk degradation in HAC (e.g., target NLL far above source NLL in `HA_TO_CARTOON`; see §5), which is the separate domain-shift phenomenon.

Temperature-scaled decomposition (`T` fitted only on `source_select` with `logT ∈ [-3,3]`):

| Config | `U_src` temp | `U_tgt` temp | `I_src` temp | `I_tgt` temp | `M_tgt` temp | All 105 temps in bounds? |
|---|---:|---:|---:|---:|---:|---|
| `AC_TO_HUMAN` | +0.0816 | -0.0364 | -0.0192 | -0.0086 | -0.0450 | Yes, 1.073–1.362; 0 boundary/near-flat |
| `HC_TO_ANIMAL` | +0.0640 | +0.0723 | -0.0229 | -0.0414 | +0.0309 | Yes, 1.185–1.544; 0 boundary/near-flat |
| `HA_TO_CARTOON` | +0.0241 | +0.2996 | +0.0040 | -0.0419 | +0.2577 | Yes, 1.118–1.603; 0 boundary/near-flat |

Source-only temperature scaling reduces HAC NLL and ECE but does **not** remove the target additive deterioration sign in `AC_TO_HUMAN` (`U_tgt` remains negative, `-0.0364`). Target temperature-scaled interaction means are slightly negative in all three configs, while target `U_temp` remains positive in `HC_TO_ANIMAL` and `HA_TO_CARTOON`; calibration scaling alone is not an explanation that erases the additive-risk sign pattern.

### 3.2 HAC TIL-1P Factorial Representation Interfaces (5 Seeds)

TIL-1P refit all 3 LODO configs across four interfaces with the versioned approved-only fitter (`models_v3p.py`, unclipped source-select micro NLL for epoch selection, no MRO model, residual base fixed to the actual source-selected additive predictor). `R_uni` is `unimodal_a` (selected in 60/60 folds); `R_add` and `R_int` are seed-averaged selected-additive and `int_erm` risks. `R_add = R_uni - mean(U)` and `R_int = R_add - mean(I)` by exact per-seed decomposition arithmetic.

**Source assessment (`source_assess`):**

| Config | Interface | `R_uni` | `R_add` | `R_int` | `U` | `I` | `M` | `U_temp` | `I_temp` | `M_temp` | `U_src` pos seeds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `AC_TO_HUMAN` | R00 | 0.5844 | 0.5167 | 0.5214 | +0.0677 | -0.0047 | +0.0630 | +0.0809 | -0.0185 | +0.0624 | 5/5 |
| `AC_TO_HUMAN` | R10 | 0.6960 | 0.6118 | 0.6384 | +0.0842 | -0.0266 | +0.0576 | +0.0944 | -0.0459 | +0.0485 | 5/5 |
| `AC_TO_HUMAN` | R01 | 0.5844 | 0.5321 | 0.5292 | +0.0523 | +0.0029 | +0.0552 | +0.0662 | -0.0073 | +0.0589 | 5/5 |
| `AC_TO_HUMAN` | R11 | 0.6960 | 0.6169 | 0.6346 | +0.0791 | -0.0177 | +0.0614 | +0.0800 | -0.0311 | +0.0488 | 5/5 |
| `HC_TO_ANIMAL` | R00 | 0.5746 | 0.5132 | 0.5218 | +0.0614 | -0.0086 | +0.0528 | +0.0629 | -0.0221 | +0.0408 | 5/5 |
| `HC_TO_ANIMAL` | R10 | 0.6360 | 0.5862 | 0.6095 | +0.0498 | -0.0232 | +0.0266 | +0.0482 | -0.0327 | +0.0156 | 5/5 |
| `HC_TO_ANIMAL` | R01 | 0.5746 | 0.5310 | 0.5274 | +0.0436 | +0.0036 | +0.0472 | +0.0574 | -0.0181 | +0.0393 | 5/5 |
| `HC_TO_ANIMAL` | R11 | 0.6360 | 0.6097 | 0.5976 | +0.0263 | +0.0120 | +0.0384 | +0.0330 | -0.0040 | +0.0290 | 4/5 |
| `HA_TO_CARTOON` | R00 | 0.3441 | 0.3157 | 0.3114 | +0.0285 | +0.0043 | +0.0328 | +0.0301 | -0.0020 | +0.0281 | 4/5 |
| `HA_TO_CARTOON` | R10 | 0.3761 | 0.3527 | 0.3749 | +0.0234 | -0.0222 | +0.0012 | +0.0206 | -0.0301 | -0.0095 | 4/5 |
| `HA_TO_CARTOON` | R01 | 0.3441 | 0.3245 | 0.3110 | +0.0197 | +0.0135 | +0.0331 | +0.0285 | +0.0004 | +0.0289 | 4/5 |
| `HA_TO_CARTOON` | R11 | 0.3761 | 0.3605 | 0.3864 | +0.0156 | -0.0259 | -0.0103 | +0.0102 | -0.0330 | -0.0228 | 4/5 |

**Target assessment (`target_assess`):**

| Config | Interface | `R_uni` | `R_add` | `R_int` | `U` | `I` | `M` | `U_temp` | `I_temp` | `M_temp` | `U_tgt` pos seeds | `M_tgt` pos seeds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `AC_TO_HUMAN` | R00 | 0.6691 | 0.7616 | 0.7209 | **-0.0925** | +0.0407 | **-0.0518** | -0.0470 | +0.0015 | -0.0454 | 0/5 | 2/5 |
| `AC_TO_HUMAN` | R10 | 0.9074 | 1.1209 | 1.0363 | **-0.2135** | +0.0845 | **-0.1289** | -0.1302 | -0.0086 | -0.1388 | 0/5 | 0/5 |
| `AC_TO_HUMAN` | R01 | 0.6691 | 0.7486 | 0.7145 | **-0.0795** | +0.0341 | **-0.0454** | -0.0415 | +0.0111 | -0.0304 | 0/5 | 1/5 |
| `AC_TO_HUMAN` | R11 | 0.9074 | 1.0803 | 1.0530 | **-0.1729** | +0.0273 | **-0.1456** | -0.1337 | -0.0326 | -0.1663 | 0/5 | 0/5 |
| `HC_TO_ANIMAL` | R00 | 1.1323 | 1.1050 | 1.0740 | +0.0273 | +0.0310 | +0.0583 | +0.0585 | -0.0283 | +0.0301 | 5/5 | 4/5 |
| `HC_TO_ANIMAL` | R10 | 1.0486 | 1.0411 | 1.1182 | +0.0075 | -0.0771 | **-0.0696** | +0.0182 | -0.0864 | -0.0682 | 2/5 | 1/5 |
| `HC_TO_ANIMAL` | R01 | 1.1323 | 1.0593 | 1.0702 | +0.0730 | -0.0109 | +0.0621 | +0.1054 | -0.0700 | +0.0355 | 5/5 | 4/5 |
| `HC_TO_ANIMAL` | R11 | 1.0486 | 1.0504 | 1.1075 | **-0.0019** | -0.0571 | **-0.0590** | +0.0195 | -0.0760 | -0.0565 | 3/5 | 2/5 |
| `HA_TO_CARTOON` | R00 | 3.0404 | 2.7819 | 2.6794 | +0.2585 | +0.1025 | +0.3610 | +0.2423 | +0.0147 | +0.2570 | 3/5 | 3/5 |
| `HA_TO_CARTOON` | R10 | 2.4611 | 1.8182 | 1.6180 | +0.6429 | +0.2003 | +0.8432 | +0.5490 | +0.1023 | +0.6513 | 5/5 | 5/5 |
| `HA_TO_CARTOON` | R01 | 3.0404 | 2.7685 | 2.7052 | +0.2718 | +0.0633 | +0.3351 | +0.3214 | -0.0887 | +0.2328 | 4/5 | 3/5 |
| `HA_TO_CARTOON` | R11 | 2.4611 | 1.8080 | 1.6298 | +0.6531 | +0.1782 | +0.8314 | +0.5350 | +0.0584 | +0.5934 | 5/5 | 5/5 |

**TIL-1P pattern:** All 12 config-interface rows have positive mean `U_src` (source additive benefit; seed consistency ranges 4/5–5/5). The full candidate failure-mode pattern `U_src>0 & U_tgt<0 & M_tgt<0` appears in **5/12 rows on means**: all four `AC_TO_HUMAN` interfaces plus `HC_TO_ANIMAL` R11 (where `U_tgt=-0.0019` is tiny and seed-inconsistent: 3/5 positive seeds, while `M_tgt=-0.0590` is driven by negative interaction `I_tgt=-0.0571`). `HC_TO_ANIMAL` R10 is a clean counterexample separating the two failure notions: additive fusion still has slight target benefit (`U_tgt=+0.0075`), yet total multimodal `int_erm` deteriorates (`M_tgt=-0.0696`) because `I_tgt=-0.0771`. `HA_TO_CARTOON` shows target additive and total multimodal benefit on means across all four interfaces, despite high seed dispersion (e.g., R00 `U_tgt` 3/5 positive seeds, `M_tgt` 3/5). All 12 source/target `R_uni`/`R_add`/`R_int` values above are from the public aggregate; raw per-model R00 metrics are in §5.3.

The R00 TIL-1P values are close to but not numerically identical to TIL-1H R00 because TIL-1P used versioned `models_v3p.py` with unclipped source-select checkpoint selection and approved-only fitting, whereas historical TIL-1H/TIL-1D used `models_v2.py`/`models.py::_train_model` per-epoch selection based on `per_observation_nll` (which applies `EPS=1e-7` clipping). Both protocols are preserved and independently replayed; they must not be silently merged.

### 3.3 HAC Official MMDG-Benchmark ERM Reference Baseline

The official pinned `MMDG_Benchmark/Action recognition/train_ERM.py` (`dd0fdb99...`) with official `dataloader_HAC.py` (`dd844436...`) was executed for all three LODO configs through a runtime compatibility shim; this is a **separate official end-to-end protocol**, not the frozen-feature TIL protocol. Preflight/eval verified strict SlowFast `1254/1254` and AVENet `122/122` checkpoint loads, `31,302,677` optimizer params, exact final-checkpoint/log parity (`abs_diff=0.0`), and official source-val checkpoint selection (not target selection).

| Config | Official target combined (official test+train) top-1 acc at best source-val epoch | TIL-compatible final-epoch target-test-only top-1 acc / bAcc / CE loss | Published Table 1 reference (multi-trial/3-seed context) |
|---|---:|---:|---:|
| `AC_TO_HUMAN` | 0.702235 | 0.677536 / 0.677535 / 1.381434 (`N=276`) | 75.91% |
| `HC_TO_ANIMAL` | 0.771523 | 0.715909 / 0.696981 / 1.274752 (`N=176`) | 77.48% |
| `HA_TO_CARTOON` | 0.494485 | 0.495413 / 0.464878 / 1.931183 (`N=218`) | 53.40% |
| **Mean** | **0.656081** | **0.629619** | **68.93%** |

This is a single-seed default-recipe official-protocol execution (plus runtime shims and `num_workers=16`), not a multi-trial exact reproduction; its target combined protocol includes target official train rows (`source=False`), unlike the frozen TIL protocols. It is not used as a TIL comparator or as evidence for/against the TIL additive-risk decomposition.

---

## 4. HUST Evidence

### 4.1 HUST TIL-1V Exact Refit / Calibration Protocol (5 Seeds)

HUST has four speed-domain LODO folds (`5HZ`, `10HZ`, `20HZ`, `30HZ`), modality A = triaxial-vibration fused 512-D FFT features, modality B = acoustic 512-D FFT features, 6 classes. Source roles are chronological non-overlapping blocks `[0,88)`, `[89,110)`, `[111,135)` of the **same 18 source physical recordings**; historical target assessment is block `[136,160)`. `til1v_results.json` shows exact seeded refit parity (`max_refit_parity_diff=0.0` for all 4 folds, all 8 model families). Selected comparator counts: `5HZ` selected add `add_indep` 5/5, selected uni `unimodal_a` 5/5; `10HZ` selected add `add_indep` 4/5 + `add_joint` 1/5, selected uni `unimodal_a` 3/5 + `unimodal_b` 2/5; `20HZ` selected add `add_indep` 4/5 + `add_joint` 1/5, selected uni `unimodal_a` 5/5; `30HZ` selected add `add_indep` 5/5, selected uni `unimodal_a` 5/5. In the decomposition tables below, `R_uni`, `R_add`, and `R_int` are seed-averaged risks of the per-seed `source_select`-selected predictors, so they are not a single fixed family when selection varies across seeds (notably `10HZ` `selected_uni`).

**Source assessment (`sa`):**

| Config | `R_uni` | `R_add` | `R_int` | `U` | `I` | `M` | `U_temp` | `I_temp` | `M_temp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HUST_LODO_5HZ` | 0.0718 | 0.0213 | 0.0376 | **+0.0505** | -0.0163 | +0.0342 | +0.0006 | -0.0022 | -0.0017 |
| `HUST_LODO_10HZ` | 0.3272 | 0.2307 | 0.2365 | **+0.0965** | -0.0059 | +0.0906 | -1.5728 | +1.0728 | -0.5000 |
| `HUST_LODO_20HZ` | 0.2344 | 0.1538 | 0.1722 | **+0.0807** | -0.0185 | +0.0622 | -0.2240 | +0.0963 | -0.1277 |
| `HUST_LODO_30HZ` | 0.1602 | 0.1107 | 0.1797 | **+0.0495** | -0.0690 | -0.0195 | -0.7622 | +0.4128 | -0.3494 |

**Target assessment (`ta`):**

| Config | `R_uni` | `R_add` | `R_int` | `U` | `I` | `M` | `U_temp` | `I_temp` | `M_temp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HUST_LODO_5HZ` | 2.6986 | 3.3178 | 2.8449 | **-0.6192** | +0.4730 | **-0.1462** | +13.7791 | -30.8845 | -17.1053 |
| `HUST_LODO_10HZ` | 0.9102 | 0.5656 | 0.7576 | **+0.3447** | -0.1921 | +0.1526 | -2.8248 | +1.6007 | -1.2241 |
| `HUST_LODO_20HZ` | 0.6959 | 0.6082 | 0.5073 | **+0.0878** | +0.1009 | +0.1887 | -0.2562 | +1.2858 | +1.0296 |
| `HUST_LODO_30HZ` | 4.6045 | 2.8955 | 3.2536 | **+1.7090** | -0.3581 | +1.3509 | -13.6229 | +19.7283 | +6.1054 |

Seed sign counts (5 seeds): `U_src` positive 5/5 on all four configs. `U_tgt` positive seeds: `5HZ` 0/5, `10HZ` 5/5, `20HZ` 4/5, `30HZ` 5/5. `M_tgt` positive seeds: `5HZ` 1/5, `10HZ` 4/5, `20HZ` 4/5, `30HZ` 5/5. `I_src` positive seeds: `5HZ` 0/5, `10HZ` 1/5, `20HZ` 1/5, `30HZ` 1/5. `I_tgt` positive seeds: `5HZ` 5/5, `10HZ` 0/5, `20HZ` 2/5, `30HZ` 1/5.

**HUST interpretation:** Only `HUST_LODO_5HZ` shows the full mean candidate pattern: strong source additive benefit (`U_src=+0.0505`, 5/5 seeds) and target additive deterioration (`U_tgt=-0.6192`, 0/5 positive seeds). Total multimodal `int_erm` also deteriorates relative to unimodal on target (`M_tgt=-0.1462`, only 1/5 seeding positive), but positive target interaction `I_tgt=+0.4730` offsets much of the additive harm. On `10HZ`, `20HZ`, and `30HZ`, additive fusion still beats the selected unimodal reference on target NLL on 4/5–5/5 seeds; total multimodal `int_erm` is also better than unimodal on target means, even where interaction `I_tgt` is negative (`10HZ` `I_tgt=-0.1921`, `30HZ` `I_tgt=-0.3581`) because additive benefit is larger. All models show large absolute source-to-target degradation on `5HZ` and `30HZ` (and smaller on `10HZ`/`20HZ`); that is separate from the relative failure mode.

**Time-matched target-block audit (TIL-1V Task C):** Historical target assessment used `[136,160)` while `source_assess` used `[111,135)`, creating an avoidable temporal-position difference. Using target windows `[111,135)` (same positions as source assessment) gives selected-predictor decomposition means:

| Config | `U_tgt` `[111,135)` | `I_tgt` `[111,135)` | `M_tgt` `[111,135)` |
|---|---:|---:|---:|
| `HUST_LODO_5HZ` | -0.6380 (0/5 pos) | +0.6752 (5/5 pos) | +0.0373 (3/5 pos) |
| `HUST_LODO_10HZ` | +0.3127 (5/5 pos) | -0.1925 (0/5 pos) | +0.1202 (4/5 pos) |
| `HUST_LODO_20HZ` | +0.1151 (4/5 pos) | +0.0306 (2/5 pos) | +0.1457 (3/5 pos) |
| `HUST_LODO_30HZ` | +1.4219 (5/5 pos) | -0.4271 (1/5 pos) | +0.9949 (5/5 pos) |

The `5HZ` target additive deterioration is robust to this temporal-block sensitivity (`U_tgt=-0.6380`, 0/5 positive). However, the `5HZ` total multimodal deterioration `M_tgt=-0.1462` is **not** robust to the time block: on `[111,135)`, `M_tgt=+0.0373` with 3/5 positive seeds. This is a direct empirical reason to distinguish additive deterioration from total multimodal deterioration and to audit temporal block alignment before generalizing.

### 4.2 HUST Official-Model Positive Control (Historical Gate C)

`til1c_gate_c.json` records a seed-0 30-epoch project-loop control using the pinned official `ERM_Model.py::CNN` class on `HUST_LODO_30HZ` from `source_assess` and `target_assess`: source group-macro NLL `0.1059` (`bAcc=0.9699`), target group-macro NLL `2.7368` (`bAcc=0.5069`). This confirms only that the official CNN architecture can be instantiated and trained under the project protocol; it is **not** an exact execution of official `train_HUST_EMR.py` (official defaults: 10,000 iterations, per-iteration step-decayed learning rate, `l2_decay=5e-4`, `seed=8`, random 800/200 windows per class/domain, `ERM` wrapper; the control used 30 epochs, `wd=1e-4`, project source_select checkpointing, and the project chronological split). Its fidelity classification is **architecture-only/partial** and it is not used as a quantitative baseline for the failure-mode conclusions. See `B0_IMPLEMENTATION_AUDIT.md` §5.2.

---

## 5. Consolidated Calibration Evidence

### 5.1 What Is Actually Available

| Metric / calibration control | HAC TIL-1H (private saved fields) | HAC TIL-1P (public aggregate / private fields) | HUST TIL-1V (persisted results) |
|---|---|---|---|
| Primary unclipped group-macro NLL | Yes (all 7 families, source/target) | Yes (all 8 families, source/target, 4 interfaces) | Yes (all 8 families, source/target, 4 folds) |
| Micro / class-balanced / clipped NLL sensitivities | Yes in private `role_metrics`; clipped compatibility in `metrics.py` | Yes in private `metrics_raw`; public aggregate includes micro | Yes (`nll_unclipped_micro/group/class_balanced`, clipped variants) |
| Multi-class Brier (group-macro) | Yes (private `role_metrics`) | Yes (public aggregate `metric_brier_group_macro`) | Yes (persisted `brier_group_macro/micro`) |
| Balanced accuracy (bAcc) & macro-F1 | Yes | Yes | Yes |
| 15-bin ECE raw / temp-scaled | **Yes, for selected `unimodal_a`, selected additive, and `int_erm` only** (saved per seed; source/target) | **Not persisted** in saved TIL-1P metrics (`metrics_raw` has 10 NLL/Brier/bAcc/F1 keys; no ECE) | **Not persisted** in saved TIL-1V metrics (10 keys; no ECE) |
| Source-only temperature scaling | Yes: 105 temps (3 configs × 5 seeds × 7 families), saved per model/metrics; bounded `logT∈[-3,3]` | Yes: 480 temps (3×4×5×8 families), saved per model/metrics; bounded `logT∈[-3,3]` | Yes: 160 persisted temps for HUST (4×5×8 families; 140 for 7 approved plus 20 MRO), bounded `logT∈[-3,3]`; 30/160 hit lower bound `T≈0.049787` |

Because B0 explicitly prohibits assessment rescoring, ECE is **not** computed for TIL-1P or HUST from saved predictions. It is reported where it already exists (HAC TIL-1H selected predictors); the absence in the other artifacts is recorded as an evidence limitation for future protocol runs.

### 5.2 HAC TIL-1H Calibration Tables (5-Seed Means; Primary Unclipped Group-Macro NLL)

`source_assess` (source; lower NLL/Brier better; bAcc higher better):

| Config | Model | NLL raw | Brier | bAcc | NLL temp (`source_assess_temp`) | T mean [min,max] |
|---|---|---:|---:|---:|---:|---:|
| `AC_TO_HUMAN` | `unimodal_a` | 0.5844 | 0.2814 | 0.8047 | 0.5786 | 1.177 [1.113,1.249] |
| `AC_TO_HUMAN` | `unimodal_b` | 1.3942 | 0.6392 | 0.4996 | 1.3834 | 1.166 [1.105,1.217] |
| `AC_TO_HUMAN` | `add_indep` | 0.5120 | 0.2491 | 0.8176 | 0.4924 | 1.318 [1.268,1.362] |
| `AC_TO_HUMAN` | `add_joint` | 0.5243 | 0.2601 | 0.8168 | 0.5177 | 1.176 [1.100,1.210] |
| `AC_TO_HUMAN` | `add_cap` | 0.5263 | 0.2584 | 0.8198 | 0.5230 | 1.146 [1.119,1.183] |
| `AC_TO_HUMAN` | `int_erm` | 0.5214 | 0.2566 | 0.8266 | 0.5162 | 1.166 [1.073,1.203] |
| `AC_TO_HUMAN` | `frozen_add_plus_res` | 0.5257 | 0.2585 | 0.8182 | 0.5216 | 1.148 [1.119,1.179] |
| `HC_TO_ANIMAL` | `unimodal_a` | 0.5745 | 0.2670 | 0.8176 | 0.5421 | 1.372 [1.338,1.403] |
| `HC_TO_ANIMAL` | `unimodal_b` | 1.5538 | 0.7063 | 0.4374 | 1.5294 | 1.222 [1.185,1.252] |
| `HC_TO_ANIMAL` | `add_indep` | 0.5142 | 0.2438 | 0.8309 | 0.4740 | 1.502 [1.461,1.544] |
| `HC_TO_ANIMAL` | `add_joint` | 0.5223 | 0.2498 | 0.8218 | 0.5043 | 1.310 [1.216,1.371] |
| `HC_TO_ANIMAL` | `add_cap` | 0.5217 | 0.2524 | 0.8226 | 0.5026 | 1.305 [1.223,1.356] |
| `HC_TO_ANIMAL` | `int_erm` | 0.5218 | 0.2560 | 0.8130 | 0.5010 | 1.320 [1.244,1.394] |
| `HC_TO_ANIMAL` | `frozen_add_plus_res` | 0.5214 | 0.2519 | 0.8236 | 0.5004 | 1.319 [1.262,1.360] |
| `HA_TO_CARTOON` | `unimodal_a` | 0.3441 | 0.1623 | 0.8971 | 0.3221 | 1.282 [1.169,1.439] |
| `HA_TO_CARTOON` | `unimodal_b` | 1.4375 | 0.6498 | 0.4813 | 1.4119 | 1.185 [1.118,1.246] |
| `HA_TO_CARTOON` | `add_indep` | 0.3079 | 0.1471 | 0.9025 | 0.2798 | 1.442 [1.254,1.603] |
| `HA_TO_CARTOON` | `add_joint` | 0.3352 | 0.1542 | 0.8999 | 0.3029 | 1.370 [1.303,1.430] |
| `HA_TO_CARTOON` | `add_cap` | 0.3245 | 0.1563 | 0.8974 | 0.3006 | 1.336 [1.188,1.423] |
| `HA_TO_CARTOON` | `int_erm` | 0.3114 | 0.1534 | 0.9007 | 0.2939 | 1.279 [1.163,1.468] |
| `HA_TO_CARTOON` | `frozen_add_plus_res` | 0.3241 | 0.1559 | 0.8952 | 0.2986 | 1.356 [1.232,1.432] |

`target_assess`:

| Config | Model | NLL raw | Brier | bAcc | NLL temp (`target_assess_temp`) | T mean [min,max] |
|---|---|---:|---:|---:|---:|---:|
| `AC_TO_HUMAN` | `unimodal_a` | 0.6692 | 0.3073 | 0.7952 | 0.6200 | 1.177 [1.113,1.249] |
| `AC_TO_HUMAN` | `unimodal_b` | 2.0882 | 0.8993 | 0.2760 | 1.9872 | 1.166 [1.105,1.217] |
| `AC_TO_HUMAN` | `add_indep` | 0.7864 | 0.3444 | 0.7699 | 0.6803 | 1.318 [1.268,1.362] |
| `AC_TO_HUMAN` | `add_joint` | 0.7338 | 0.3281 | 0.7798 | 0.6741 | 1.176 [1.100,1.210] |
| `AC_TO_HUMAN` | `add_cap` | 0.6925 | 0.3047 | 0.7997 | 0.6470 | 1.146 [1.119,1.183] |
| `AC_TO_HUMAN` | `int_erm` | 0.7205 | 0.3206 | 0.7793 | 0.6650 | 1.166 [1.073,1.203] |
| `AC_TO_HUMAN` | `frozen_add_plus_res` | 0.6947 | 0.3049 | 0.8019 | 0.6483 | 1.148 [1.119,1.179] |
| `HC_TO_ANIMAL` | `unimodal_a` | 1.1318 | 0.5400 | 0.6620 | 0.9969 | 1.372 [1.338,1.403] |
| `HC_TO_ANIMAL` | `unimodal_b` | 1.5752 | 0.7044 | 0.4381 | 1.5473 | 1.222 [1.185,1.252] |
| `HC_TO_ANIMAL` | `add_indep` | 1.1031 | 0.5003 | 0.6926 | 0.9180 | 1.502 [1.461,1.544] |
| `HC_TO_ANIMAL` | `add_joint` | 1.0690 | 0.5182 | 0.6726 | 0.9632 | 1.310 [1.216,1.371] |
| `HC_TO_ANIMAL` | `add_cap` | 1.1091 | 0.5332 | 0.6747 | 0.9905 | 1.305 [1.223,1.356] |
| `HC_TO_ANIMAL` | `int_erm` | 1.0739 | 0.5189 | 0.6740 | 0.9660 | 1.320 [1.244,1.394] |
| `HC_TO_ANIMAL` | `frozen_add_plus_res` | 1.1284 | 0.5306 | 0.6681 | 1.0017 | 1.319 [1.262,1.360] |
| `HA_TO_CARTOON` | `unimodal_a` | 3.0413 | 1.0846 | 0.3266 | 2.4973 | 1.282 [1.169,1.439] |
| `HA_TO_CARTOON` | `unimodal_b` | 2.1709 | 0.9202 | 0.2868 | 2.0453 | 1.185 [1.118,1.246] |
| `HA_TO_CARTOON` | `add_indep` | 2.4507 | 0.8950 | 0.4116 | 1.9129 | 1.442 [1.254,1.603] |
| `HA_TO_CARTOON` | `add_joint` | 2.9118 | 1.0602 | 0.3303 | 2.2996 | 1.370 [1.303,1.430] |
| `HA_TO_CARTOON` | `add_cap` | 2.6969 | 1.0272 | 0.3352 | 2.1805 | 1.336 [1.188,1.423] |
| `HA_TO_CARTOON` | `int_erm` | 2.6792 | 1.0221 | 0.3257 | 2.2396 | 1.279 [1.163,1.468] |
| `HA_TO_CARTOON` | `frozen_add_plus_res` | 2.7089 | 1.0310 | 0.3388 | 2.1704 | 1.356 [1.232,1.432] |

**HAC TIL-1H ECE availability (saved 15-bin ECE, 5-seed means; raw → temp-scaled):**

| Config | Role | `unimodal_a` ECE raw → temp | selected additive ECE raw → temp | `int_erm` ECE raw → temp |
|---|---|---|---:|---:|
| `AC_TO_HUMAN` | source | 0.0377 → 0.0377 | 0.0511 → 0.0366 | 0.0486 → 0.0450 |
| `AC_TO_HUMAN` | target | 0.1138 → 0.0884 | 0.1322 → 0.0980 | 0.1241 → 0.1043 |
| `HC_TO_ANIMAL` | source | 0.0577 → 0.0441 | 0.0599 → 0.0393 | 0.0598 → 0.0306 |
| `HC_TO_ANIMAL` | target | 0.1786 → 0.1253 | 0.1752 → 0.1226 | 0.1684 → 0.1231 |
| `HA_TO_CARTOON` | source | 0.0448 → 0.0418 | 0.0490 → 0.0383 | 0.0426 → 0.0311 |
| `HA_TO_CARTOON` | target | 0.4790 → 0.4165 | 0.4425 → 0.3693 | 0.4533 → 0.3917 |

`selected additive` is the per-seed source-selected additive comparator (`add_indep`/`add_joint`/`add_cap`); its ECE is averaged over the selected comparator per seed, not a single fixed family. All 105 TIL-1H temperatures were finite/positive inside bounds (`min 1.0728`, `max 1.6034`; `0` boundary hits, `0` near-flat). Target calibration is worst on `HA_TO_CARTOON` (selected-additive ECE `0.4425` raw / `0.3693` temp; `int_erm` `0.4533` raw / `0.3917` temp) and target ECE is higher than source ECE for every model/config, consistent with the large absolute target risk degradation. Raw vs temp NLL and bAcc show that temperature scaling improves calibration/NLL without correcting target relative-ranking failure signs (see §3.1).

### 5.3 HAC TIL-1P R00 Per-Model Metrics and Temperature Summary

For compactness, R00 (the historical interface) raw metrics are consolidated here; all four interfaces and all eight families are persisted in `til1p_hac_assessment_public_v1.json` with Brier/bAcc and in the private JSON with full per-seed metrics. `source_assess` (S) and `target_assess` (T):

| Config | Model | S NLL | S Brier | S bAcc | T NLL | T Brier | T bAcc |
|---|---|---:|---:|---:|---:|---:|---:|
| `AC_TO_HUMAN` | `unimodal_a` | 0.5844 | 0.2814 | 0.8047 | 0.6691 | 0.3073 | 0.7952 |
| `AC_TO_HUMAN` | `unimodal_b` | 1.3942 | 0.6392 | 0.4996 | 2.0882 | 0.8993 | 0.2760 |
| `AC_TO_HUMAN` | `add_indep` | 0.5120 | 0.2491 | 0.8179 | 0.7863 | 0.3443 | 0.7699 |
| `AC_TO_HUMAN` | `add_joint` | 0.5244 | 0.2602 | 0.8168 | 0.7336 | 0.3280 | 0.7798 |
| `AC_TO_HUMAN` | `add_cap` | 0.5260 | 0.2585 | 0.8224 | 0.7037 | 0.3211 | 0.7836 |
| `AC_TO_HUMAN` | `int_erm` | 0.5214 | 0.2566 | 0.8261 | 0.7209 | 0.3208 | 0.7793 |
| `AC_TO_HUMAN` | `lowrank_bilinear` | 0.5131 | 0.2561 | 0.8255 | 0.7179 | 0.3182 | 0.7858 |
| `AC_TO_HUMAN` | `frozen_selected_add_plus_res` | 0.5171 | 0.2507 | 0.8210 | 0.7652 | 0.3410 | 0.7712 |
| `HC_TO_ANIMAL` | `unimodal_a` | 0.5746 | 0.2668 | 0.8177 | 1.1323 | 0.5402 | 0.6620 |
| `HC_TO_ANIMAL` | `unimodal_b` | 1.5538 | 0.7063 | 0.4378 | 1.5751 | 0.7044 | 0.4381 |
| `HC_TO_ANIMAL` | `add_indep` | 0.5143 | 0.2436 | 0.8314 | 1.1029 | 0.5000 | 0.6939 |
| `HC_TO_ANIMAL` | `add_joint` | 0.5223 | 0.2498 | 0.8218 | 1.0690 | 0.5182 | 0.6726 |
| `HC_TO_ANIMAL` | `add_cap` | 0.5300 | 0.2538 | 0.8200 | 1.1008 | 0.5326 | 0.6652 |
| `HC_TO_ANIMAL` | `int_erm` | 0.5218 | 0.2560 | 0.8126 | 1.0740 | 0.5189 | 0.6740 |
| `HC_TO_ANIMAL` | `lowrank_bilinear` | 0.5171 | 0.2548 | 0.8171 | 1.0687 | 0.5205 | 0.6717 |
| `HC_TO_ANIMAL` | `frozen_selected_add_plus_res` | 0.5143 | 0.2440 | 0.8298 | 1.0953 | 0.4989 | 0.6905 |
| `HA_TO_CARTOON` | `unimodal_a` | 0.3441 | 0.1623 | 0.8971 | 3.0404 | 1.0844 | 0.3266 |
| `HA_TO_CARTOON` | `unimodal_b` | 1.4378 | 0.6497 | 0.4822 | 2.1729 | 0.9207 | 0.2868 |
| `HA_TO_CARTOON` | `add_indep` | 0.3081 | 0.1471 | 0.9025 | 2.4507 | 0.8947 | 0.4124 |
| `HA_TO_CARTOON` | `add_joint` | 0.3352 | 0.1542 | 0.8999 | 2.9126 | 1.0603 | 0.3303 |
| `HA_TO_CARTOON` | `add_cap` | 0.3274 | 0.1553 | 0.9004 | 2.8129 | 1.0442 | 0.3345 |
| `HA_TO_CARTOON` | `int_erm` | 0.3114 | 0.1534 | 0.9007 | 2.6794 | 1.0221 | 0.3257 |
| `HA_TO_CARTOON` | `lowrank_bilinear` | 0.3251 | 0.1575 | 0.8996 | 2.6221 | 0.9953 | 0.3419 |
| `HA_TO_CARTOON` | `frozen_selected_add_plus_res` | 0.3132 | 0.1497 | 0.9024 | 2.7814 | 1.0333 | 0.3398 |

All `480` TIL-1P temperatures (3 configs × 4 interfaces × 5 seeds × 8 families) were finite and positive inside the frozen `logT ∈ [-3,3]` bounds (`T` range `0.955246..2.558969`; `0` boundary hits; `0` near-flat). The `U_temp/I_temp/M_temp` decomposition values across all 4 interfaces are in §3.2. ECE is not persisted for TIL-1P; Brier and bAcc are persisted and show the same target-risk pattern as NLL (e.g., `AC_TO_HUMAN` target selected additive Brier is higher than target unimodal; `HA_TO_CARTOON` target all models have high Brier/low bAcc while additive still improves over unimodal on average).

### 5.4 HUST TIL-1V Per-Model Metrics and Temperature Scaling

All values are 5-seed means from `til1v_results.json` already persisted metrics (no rescoring). `T range; bound` gives min–max of the five source-select temperatures for that model/fold and the number of seeds at the frozen lower bound (`logT ≲ -3`, `T≈0.049787`).

**`HUST_LODO_5HZ`:**

| Role | Model | NLL raw | Brier | bAcc | NLL temp | T range; bound |
|---|---|---:|---:|---:|---:|---|
| source | `unimodal_a` | 0.0718 | 0.0241 | 0.9991 | 0.0042 | 0.04979–0.2049; 2/5 |
| source | `unimodal_b` | 0.1167 | 0.0499 | 0.9829 | 0.0486 | 0.2017–0.3318; 0/5 |
| source | `add_indep` | 0.0213 | 0.0076 | 0.9986 | 0.0037 | 0.1531–0.4252; 0/5 |
| source | `add_joint` | 0.0342 | 0.0097 | 0.9995 | 0.0010 | 0.04979–0.1784; 3/5 |
| source | `add_cap` | 0.0366 | 0.0105 | 0.9991 | 0.0011 | 0.04979–0.04979; 5/5 |
| source | `int_erm` | 0.0376 | 0.0114 | 0.9991 | 0.0059 | 0.04979–0.1237; 4/5 |
| source | `mro_adapted` | 0.7724 | 0.4027 | 0.6269 | 0.7470 | 0.4638–0.8987; 0/5 |
| source | `frozen_add_plus_res` | 0.0088 | 0.0008 | 1.0000 | 0.0000 | 0.05094–0.06867; 0/5 |
| target | `unimodal_a` | 2.6986 | 0.9263 | 0.3403 | 26.0500 | 0.04979–0.2049; 2/5 |
| target | `unimodal_b` | 2.8006 | 1.0173 | 0.2792 | 8.6690 | 0.2017–0.3318; 0/5 |
| target | `add_indep` | 3.3178 | 1.0314 | 0.3403 | 12.2708 | 0.1531–0.4252; 0/5 |
| target | `add_joint` | 2.4985 | 1.0573 | 0.3153 | 30.3454 | 0.04979–0.1784; 3/5 |
| target | `add_cap` | 2.6216 | 1.0651 | 0.3222 | 45.4729 | 0.04979–0.04979; 5/5 |
| target | `int_erm` | 2.8449 | 1.0173 | 0.3333 | 43.1553 | 0.04979–0.1237; 4/5 |
| target | `mro_adapted` | 2.4590 | 0.9340 | 0.2917 | 3.4650 | 0.4638–0.8987; 0/5 |
| target | `frozen_add_plus_res` | 2.5344 | 1.0404 | 0.3389 | 37.8518 | 0.05094–0.06867; 0/5 |

**`HUST_LODO_10HZ`:**

| Role | Model | NLL raw | Brier | bAcc | NLL temp | T range; bound |
|---|---|---:|---:|---:|---:|---|
| source | `unimodal_a` | 0.2701 | 0.1297 | 0.9463 | 0.1360 | 0.1298–0.1828; 0/5 |
| source | `unimodal_b` | 0.4489 | 0.1756 | 0.9259 | 0.8103 | 0.1968–0.2977; 0/5 |
| source | `add_indep` | 0.2197 | 0.0816 | 0.9625 | 2.0483 | 0.04979–0.09767; 2/5 |
| source | `add_joint` | 0.2826 | 0.0935 | 0.9583 | 1.9576 | 0.04979–0.141; 1/5 |
| source | `add_cap` | 0.3174 | 0.1080 | 0.9528 | 1.5708 | 0.1095–0.158; 0/5 |
| source | `int_erm` | 0.2365 | 0.0875 | 0.9611 | 0.8351 | 0.1507–0.1976; 0/5 |
| source | `mro_adapted` | 0.8677 | 0.4395 | 0.6106 | 0.8756 | 0.04979–0.6206; 1/5 |
| source | `frozen_add_plus_res` | 0.2484 | 0.0746 | 0.9556 | 2.6823 | 0.04979–0.4346; 3/5 |
| target | `unimodal_a` | 0.8174 | 0.4349 | 0.7764 | 1.5732 | 0.1298–0.1828; 0/5 |
| target | `unimodal_b` | 1.0393 | 0.4809 | 0.6708 | 2.2258 | 0.1968–0.2977; 0/5 |
| target | `add_indep` | 0.5410 | 0.2820 | 0.7819 | 5.1243 | 0.04979–0.09767; 2/5 |
| target | `add_joint` | 0.8269 | 0.3310 | 0.7861 | 6.6801 | 0.04979–0.141; 1/5 |
| target | `add_cap` | 0.8913 | 0.3472 | 0.7653 | 4.8885 | 0.1095–0.158; 0/5 |
| target | `int_erm` | 0.7576 | 0.3111 | 0.8069 | 3.0528 | 0.1507–0.1976; 0/5 |
| target | `mro_adapted` | 1.2640 | 0.6202 | 0.5000 | 1.3710 | 0.04979–0.6206; 1/5 |
| target | `frozen_add_plus_res` | 0.7163 | 0.2713 | 0.8167 | 6.3936 | 0.04979–0.4346; 3/5 |

**`HUST_LODO_20HZ`:**

| Role | Model | NLL raw | Brier | bAcc | NLL temp | T range; bound |
|---|---|---:|---:|---:|---:|---|
| source | `unimodal_a` | 0.2344 | 0.1140 | 0.9579 | 0.1112 | 0.1962–0.2267; 0/5 |
| source | `unimodal_b` | 0.4741 | 0.2178 | 0.8954 | 0.5950 | 0.2386–0.2700; 0/5 |
| source | `add_indep` | 0.1502 | 0.0692 | 0.9620 | 0.2484 | 0.2046–0.2695; 0/5 |
| source | `add_joint` | 0.2085 | 0.0821 | 0.9574 | 1.0284 | 0.04979–0.262; 1/5 |
| source | `add_cap` | 0.2403 | 0.0985 | 0.9505 | 0.6427 | 0.1467–0.2286; 0/5 |
| source | `int_erm` | 0.1722 | 0.0822 | 0.9606 | 0.2389 | 0.1956–0.3266; 0/5 |
| source | `mro_adapted` | 0.9080 | 0.4610 | 0.5926 | 0.9216 | 0.04979–0.5425; 1/5 |
| source | `frozen_add_plus_res` | 0.1630 | 0.0639 | 0.9579 | 0.9785 | 0.04979–0.447; 2/5 |
| target | `unimodal_a` | 0.6959 | 0.2839 | 0.8028 | 2.3237 | 0.1962–0.2267; 0/5 |
| target | `unimodal_b` | 0.8155 | 0.4691 | 0.6375 | 2.1399 | 0.2386–0.2700; 0/5 |
| target | `add_indep` | 0.5966 | 0.3106 | 0.7847 | 2.0184 | 0.2046–0.2695; 0/5 |
| target | `add_joint` | 0.7753 | 0.3918 | 0.7167 | 6.0486 | 0.04979–0.262; 1/5 |
| target | `add_cap` | 0.9058 | 0.4072 | 0.7278 | 3.8722 | 0.1467–0.2286; 0/5 |
| target | `int_erm` | 0.5073 | 0.2627 | 0.8278 | 1.2941 | 0.1956–0.3266; 0/5 |
| target | `mro_adapted` | 1.3307 | 0.6267 | 0.4431 | 3.6114 | 0.04979–0.5425; 1/5 |
| target | `frozen_add_plus_res` | 0.7488 | 0.3275 | 0.7875 | 5.5200 | 0.04979–0.447; 2/5 |

**`HUST_LODO_30HZ`:**

| Role | Model | NLL raw | Brier | bAcc | NLL temp | T range; bound |
|---|---|---:|---:|---:|---:|---|
| source | `unimodal_a` | 0.1602 | 0.0702 | 0.9750 | 0.0775 | 0.2379–0.3286; 0/5 |
| source | `unimodal_b` | 0.3011 | 0.1122 | 0.9435 | 0.3805 | 0.2960–0.4736; 0/5 |
| source | `add_indep` | 0.1107 | 0.0411 | 0.9741 | 0.8396 | 0.04979–0.4244; 2/5 |
| source | `add_joint` | 0.1963 | 0.0614 | 0.9671 | 1.0553 | 0.04979–0.3122; 1/5 |
| source | `add_cap` | 0.1998 | 0.0648 | 0.9657 | 0.9465 | 0.04979–0.3351; 1/5 |
| source | `int_erm` | 0.1797 | 0.0650 | 0.9634 | 0.4268 | 0.1881–0.3707; 0/5 |
| source | `mro_adapted` | 0.9462 | 0.4823 | 0.6028 | 0.9545 | 0.5023–0.7251; 0/5 |
| source | `frozen_add_plus_res` | 0.1669 | 0.0520 | 0.9671 | 0.7970 | 0.04979–0.537; 1/5 |
| target | `unimodal_a` | 4.6045 | 0.8912 | 0.4847 | 16.2875 | 0.2379–0.3286; 0/5 |
| target | `unimodal_b` | 1.5036 | 0.5427 | 0.6569 | 3.6583 | 0.2960–0.4736; 0/5 |
| target | `add_indep` | 2.8955 | 0.5514 | 0.6681 | 29.9103 | 0.04979–0.4244; 2/5 |
| target | `add_joint` | 2.9508 | 0.6494 | 0.6014 | 20.6179 | 0.04979–0.3122; 1/5 |
| target | `add_cap` | 3.0624 | 0.6895 | 0.5847 | 22.7914 | 0.04979–0.3351; 1/5 |
| target | `int_erm` | 3.2536 | 0.5629 | 0.6514 | 10.1820 | 0.1881–0.3707; 0/5 |
| target | `mro_adapted` | 5.5004 | 0.7919 | 0.3556 | 8.5854 | 0.5023–0.7251; 0/5 |
| target | `frozen_add_plus_res` | 2.9466 | 0.6398 | 0.6097 | 16.8433 | 0.04979–0.537; 1/5 |

**Calibration caveat for HUST:** source-select accuracies are near ceiling on several folds (`5HZ` source `unimodal_a` bAcc `0.9991`; many source losses near zero), and the fitted temperatures are often far below 1 (sharpening) with `30/160` saved HUST temperatures at the frozen lower bound `T≈0.049787` (approved 7 families: same 30 boundary hits; `mro_adapted` has 0). Applying these source-select temperatures to target logits makes target NLL/Brier substantially worse and can flip the sign/magnitude of `U/I/M` (e.g., `5HZ` target `U_temp=+13.78`, `I_temp=-30.88`; `30HZ` target `I_temp=+19.73`). Therefore source-only temperature scaling is **not** a stable calibration control on HUST near-ceiling source_select splits; report boundary hits and raw/temp results separately, and do not interpret a temperature-induced sign change as evidence about the failure mode. ECE is not persisted for HUST in the verified artifacts, so it cannot be consolidated without violating B0's no-rescoring restriction.

---

## 6. Failure-Mode Identification Matrix (Source-Selected Predictors, 5-Seed Means)

Flags: **SAB** = source additive benefit (`U_src>0`); **TAD** = target additive deterioration (`U_tgt<0`); **TMD** = total multimodal deterioration (`M_tgt<0`, `int_erm` vs selected unimodal). Positive seed counts are in parentheses where relevant.

| Evidence block | Config | Interface / protocol | SAB | TAD | TMD | Seed/target note |
|---|---|---|---|---|---|---|
| HAC TIL-1H | `AC_TO_HUMAN` | R00 | **Yes** | **Yes** | **Yes** | `U_src` 5/5; `U_tgt` 1/5; `M_tgt` 2/5 |
| HAC TIL-1H | `HC_TO_ANIMAL` | R00 | **Yes** | No | No | `U_tgt` 5/5; `M_tgt` 4/5 |
| HAC TIL-1H | `HA_TO_CARTOON` | R00 | **Yes** | No | No | `U_src` 4/5; `U_tgt` 4/5; `M_tgt` 3/5 |
| HAC TIL-1P | `AC_TO_HUMAN` | R00 | **Yes** | **Yes** | **Yes** | `U_src` 5/5; `U_tgt` 0/5; `M_tgt` 2/5 |
| HAC TIL-1P | `AC_TO_HUMAN` | R10 | **Yes** | **Yes** | **Yes** | `U_src` 5/5; `U_tgt` 0/5; `M_tgt` 0/5 |
| HAC TIL-1P | `AC_TO_HUMAN` | R01 | **Yes** | **Yes** | **Yes** | `U_src` 5/5; `U_tgt` 0/5; `M_tgt` 1/5 |
| HAC TIL-1P | `AC_TO_HUMAN` | R11 | **Yes** | **Yes** | **Yes** | `U_src` 5/5; `U_tgt` 0/5; `M_tgt` 0/5 |
| HAC TIL-1P | `HC_TO_ANIMAL` | R00 | **Yes** | No | No | `U_src` 5/5; `U_tgt` 5/5; `M_tgt` 4/5 |
| HAC TIL-1P | `HC_TO_ANIMAL` | R10 | **Yes** | No | **Yes** | `U_tgt=+0.0075` (2/5); `I_tgt=-0.0771`; `M_tgt=-0.0696` (1/5) |
| HAC TIL-1P | `HC_TO_ANIMAL` | R01 | **Yes** | No | No | `U_src` 5/5; `U_tgt` 5/5; `M_tgt` 4/5 |
| HAC TIL-1P | `HC_TO_ANIMAL` | R11 | **Yes** | **Yes** | **Yes** | `U_src` 4/5; `U_tgt=-0.0019` (3/5); `I_tgt=-0.0571`; `M_tgt=-0.0590` (2/5) |
| HAC TIL-1P | `HA_TO_CARTOON` | R00 | **Yes** | No | No | `U_src` 4/5; `U_tgt` 3/5; `M_tgt` 3/5 |
| HAC TIL-1P | `HA_TO_CARTOON` | R10 | **Yes** | No | No | `U_src` 4/5; `U_tgt` 5/5; `M_tgt` 5/5 |
| HAC TIL-1P | `HA_TO_CARTOON` | R01 | **Yes** | No | No | `U_src` 4/5; `U_tgt` 4/5; `M_tgt` 3/5 |
| HAC TIL-1P | `HA_TO_CARTOON` | R11 | **Yes** | No | No | `U_src` 4/5; `U_tgt` 5/5; `M_tgt` 5/5 |
| HUST TIL-1V | `5HZ` | historical target `[136,160)` | **Yes** | **Yes** | **Yes** | `U_src` 5/5; `U_tgt` 0/5; `M_tgt` 1/5 |
| HUST TIL-1V | `10HZ` | historical target `[136,160)` | **Yes** | No | No | `U_src` 5/5; `U_tgt` 5/5; `M_tgt` 4/5 |
| HUST TIL-1V | `20HZ` | historical target `[136,160)` | **Yes** | No | No | `U_src` 5/5; `U_tgt` 4/5; `M_tgt` 4/5 |
| HUST TIL-1V | `30HZ` | historical target `[136,160)` | **Yes** | No | No | `U_src` 5/5; `U_tgt` 5/5; `M_tgt` 5/5 |
| HUST TIL-1V sensitivity | `5HZ` | time-matched target `[111,135)` | **Yes** | **Yes** | No | `U_tgt=-0.6380` (0/5); `I_tgt=+0.6752`; `M_tgt=+0.0373` (3/5) |

### 6.1 Key Distinctions and Counting

- **Source additive benefit is widespread, not universal in sign at seed level:** all 19 config/interface rows above have positive mean `U_src` (HAC TIL-1H 3/3; HAC TIL-1P 12/12; HUST 4/4), with positive seed counts `4/5–5/5`. This confirms that the additive predictors are genuinely strong on source assessment; it does **not** imply they generalize relatively better on target.
- **Target additive deterioration is configuration- and model/protocol-dependent:** on means it appears in HAC TIL-1H only `AC_TO_HUMAN` (1/3); in HAC TIL-1P in the four `AC_TO_HUMAN` interfaces plus marginally `HC_TO_ANIMAL` R11 (5/12); in HUST only `5HZ` (1/4). Across the 19 rows, 7 show TAD on means. Seed-level target harm also appears in some rows whose mean is positive (e.g., HAC TIL-1P `HC_TO_ANIMAL` R10 has only 2/5 positive `U_tgt`; `HA_TO_CARTOON` R00 has only 3/5 positive).
- **Total multimodal deterioration is distinct from additive deterioration:**
  - It occurs without target additive deterioration in HAC TIL-1P `HC_TO_ANIMAL` R10 (`U_tgt=+0.0075`, `I_tgt=-0.0771`, `M_tgt=-0.0696`), showing interaction harm can dominate even when additive fusion still helps.
  - It is attenuated by positive interaction under additive deterioration in HAC `AC_TO_HUMAN` (`U_tgt=-0.0802`, `I_tgt=+0.0289`, `M_tgt=-0.0513`; TIL-1P R00 `-0.0925`, `+0.0407`, `-0.0518`) and HUST `5HZ` (`-0.6192`, `+0.4730`, `-0.1462`).
  - In HUST `5HZ`, time-matched target block `[111,135)` keeps TAD (`U_tgt=-0.6380`) but removes mean TMD (`M_tgt=+0.0373`), so even the total multimodal sign is block-sensitive.
- **The candidate failure mode is not universal:** HAC `HC_TO_ANIMAL` (except R10/R11 TMD/case), HAC `HA_TO_CARTOON`, and HUST `10HZ/20HZ/30HZ` show additive fusion remains better than the strong unimodal reference on target NLL on average (and usually `int_erm` too), despite absolute source-to-target risk degradation. This supports treating reliability weighting as a hypothesis to be qualified, not as a universal necessity.
- **No causal mechanism claim is made here.** These are predictive-risk decompositions under frozen source-only selection; they do not by themselves establish modality reliability change, calibration failure, prior shift, representation incompatibility, or finite-sample causality. `B0_PROBLEM_QUALIFICATION_SPEC.md` defines the evidence needed to separate those explanations.

---

## 7. Limitations and Evidence Boundaries

- **HAC benchmark limitations:** development qualification with rotating LODO target domains (not untouched independent dataset families); approximate physical group independence (source-video/exact-video clusters; mixed-label animal groups; exact audio duplicates); official 24-fps timing assumption violated for most clips (`297/3357` exact 24 fps; corrected timing differs in `3,053/3,357` clips); native temporal features have no established cross-modal bin-level correspondence; 3,357 clips, finite groups (`source_assess` 376/494/434 groups; target 276/158/218). Group-level seed variability is large; no population/causal claims.
- **HUST benchmark limitations:** source roles are chronological blocks from the same 18 physical recordings, not independent recordings; historical target `[136,160)` differed from source assessment positions `[111,135)` (audited/time-matched sensitivity provided above); only one physical recording per class/speed and 6 target groups; feature provenance from official preprocessing functions but project chronological windowing rather than official random overlapping 800/200 sampling; blocked/weak official baseline fidelity (architecture-only control).
- **Calibration limitations:** ECE is only saved for HAC TIL-1H selected predictors; TIL-1P/HUST ECE and reliability diagrams were not persisted and are not recomputed under B0 restrictions. HUST source-select temperatures are near-ceiling and boundary unstable; target temperature scaling is not a trustworthy explanation or correction. Accuracy metrics (bAcc/macro-F1) are invariant to temperature scaling; NLL/Brier/ECE respond to it, so conclusions must report both.
- **No new experimental claims:** B0 does not rescue interaction qualification: TIL-1H remains `HAC INTERACTION NOT ESTABLISHED`; TIL-1P remains `MIXED OR INCONCLUSIVE EVIDENCE`; MMSA remains excluded from this B0 evidence due unresolved feature provenance; TIL-2 remains blocked. Stop after B0 and await researcher approval.
