# ICME-R11G Final Report — Partial-Coverage External Dataset Qualification

**Status:** **`COMPLETE_INDEPENDENTLY_VERIFIED`** (`40/40 PASS`, `R11G_FINAL_INDEPENDENT_VERIFICATION_RECEIPT.json`).
**Decision summary:** **Both external datasets achieved scientifically defensible partial-coverage qualification under unchanged signal-integrity, synchronization, contamination, spatial, and exposure-isolation gates.**
- **`ds003768` Resting Run-2 (`SSP2+ICA` only; `OBS3+ICA` remains disqualified):** **Tier A at `B180` & `B270`** (`K=22`: `train=10`, `untouched_eval=12`; full `N3/N6/N9`), **Tier B at `B360`** (`K=17`: `train=9`, `untouched_eval=8`; full `N3/N6/N9`).
- **`ds002725` ClassicalMusic (R11B/R11C verbatim):** **Tier C at `B360`, `B270`, and `B180`** (`K=11`: `train=6` incl Pilot A, `untouched_eval=5`; `N3/N6` nested + readout-mechanism validation; `N9` infeasible; `n_eval=5` cannot reach exact two-sided sign-flip `p<0.05`).

**Historical preservation:** Every ICME-R11B–R11F decision, failure, exposure, protocol, amendment, and receipt remains preserved byte-identically (R11B/R11C `ds002725` 20-participant NO-GO; R11F `ds003768` `3/6 B360` Task 2 screen NO-GO; R11F `OBS3+ICA` synthetic neural-retention failure).

**Pre-acquisition freeze:** Committed and pushed at `642a4c3ebb6f0ff6bfc51073bd0abc32b59d4950` before any new signal download (`R11G_TECHNICAL_PROTOCOL_V1.md`, `R11G_FROZEN_CONFIG.json`, `R11G_FREEZE_MANIFEST.json`, synthetic math `48/48 PASS`, R11F6 audit, wrapper equivalence on both existing caches to machine precision). Pre-download Repair 001 (`T1w.json` count assertion) preserved in `attempts/` and `R11G_REPAIR_RECORD.md`.

---

## 1. Per-Dataset & Per-Budget Qualification Summary

### A. `ds003768` v1.0.13 Resting Run-2 (`SSP2+ICA` only)
- **Prior exclusions:** All 3 historical P7A1A pilots permanently excluded. `OBS3+ICA` remains disqualified (R11F synthetic neural-retention failure) and was NOT executed.
- **R11F 6 audited (dev/training-only if qualified; never eval):** 6/6 spatial core pass; **2 excluded on signal-integrity** (`run2_01` BCG ratio `0.357>0.30`; `run2_03` bad `Fp1,Fp2`); **2 support-only below B360** (`run2_04` longest `110`; `run2_05` longest `94`); **2 pass all budgets** (`run2_02` longest `187`; `run2_06` longest `254`). Dev-only eligible: **`B180=4`, `B270=4`, `B360=2`**.
- **24 newly screened untouched run-2 recordings:** **6/24** signal-integrity failures (strictly excluded: `run2_14, 21, 23, 26` `channel_neural`; `run2_15, 30` `bcg`); **18/24** passed EEG signal integrity + `>=B180` support (`15/24` also passed `B360`; `3/24` support-only `B180/B270`: `run2_11=100`, `run2_20=95`, `run2_25=105`); **18/18** passed spatial core QC (motion, direct mean-EPI→MNI152 registration, DiFuMo-64 LS, nuisance rank 27). Note: 1 non-fatal sklearn FastICA `ConvergenceWarning` occurred across the 24 fits; `removed_indices=[]` for all 24 under frozen `|r|>=0.80` cardiac / `>=0.85` ocular thresholds.

| Budget | Screened (6+24) | EEG Qual (dev+new) | Spatial Qual (dev+new) | Dev-Only | Untouched Eval Pool | Assigned Role Split | Tier | Feasible Allocation & Readouts | Min 2-Sided Sign-Flip `p` |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| **B360** (120/60/40) | 30 | 17 (2+15) | **17** | 2 | 15 | `train=9`, **`eval=8`** (1 univ) | **B** | `N3, N6, N9` (disjoint `N6=U\N3`), Arms `A/H/C`, energy/null | `0.00781` (`n=8`) |
| **B270** (90/45/30) | 30 | 22 (4+18) | **22** | 4 | 18 | `train=10`, **`eval=12`** (10 LOO univ) | **A** | `N3, N6, N9` (disjoint `N6=U\N3`), Arms `A/H/C`, energy/null | `0.00049` (`n=12`) |
| **B180** (60/30/20) | 30 | 22 (4+18) | **22** | 4 | 18 | `train=10`, **`eval=12`** (10 LOO univ) | **A** | `N3, N6, N9` (disjoint `N6=U\N3`), Arms `A/H/C`, energy/null (`PCA128` infeasible) | `0.00049` (`n=12`) |

- **Primary designated budget:** `B270` (highest tier A, tie-break `B270 > B180`), with `B180` as the common reduced cross-dataset design (also Tier A) and `B360` as Tier B full-budget replication (`n_eval=8`, single 9-participant training universe — note no LOO training-universe stability check inside Tier B).
- **Combined 30-participant yield Wilson 95% CIs:** `B360`: `17/30 = 0.567` `[0.392, 0.726]`; `B270`/`B180`: `22/30 = 0.733` `[0.556, 0.858]`. (The earlier R11F 6-participant `B360` yield `2/6 = 0.333` had Wilson 95% CI `[0.097, 0.700]`, consistent with `0.567`.)
- **Disclosed limitations & required future controls:** Direct mean-EPI→MNI registration (no SDC because fieldmap is EchoNumber-2 only without phase/units; no slice-timing interpolation); resting nuisance `motion24+trend3` lacks WM/CSF/global/physiological regressors; `SSP2+ICA` only (FastICA removed 0 components across 24 new runs). Future outcome studies MUST include temporal-shift/mismatch controls, zero/train-mean null baselines, and explicit reporting of single-universe dependence at `B360`.

### B. `ds002725` v1.0.0 ClassicalMusic (R11B/R11C verbatim)
- **Prior exclusions / retention:** `Pilot B` and `ds002725_screen_01` permanently excluded; `Pilot A` retained strictly dev/training-only (`longest=334`, B360/B270/B180 pass).
- **18 newly screened unattempted participants (frozen R11C order):**
  - **7/18** EEG signal-integrity failures (strictly excluded; NO BOLD/T1w acquired): `screen_02, 11, 13, 18` (`channel_neural`, 1 bad required-19 ch); `screen_06` (`bcg` INPS `1.617` + 2 bad ch); `screen_15` (`bcg` ratio `0.629`/INPS `1.129` + 1 bad ch); `screen_16` (`bcg` ratio `0.432`/INPS `3.152`).
  - **11/18** passed ALL EEG signal-integrity gates AND full `B360` support (`longest` `189–858` frames); selective BOLD+T1w acquired for these 11 only (saved `~1.29 GB`).
  - **1/11** failed spatial core QC: `screen_04` head motion (`max_rot=12.15°>=10°`, `max_trans=15.30 mm>=10 mm`; registration passed `NMI=0.277, Dice=0.949`), strictly excluded.
  - **10/11** passed spatial core QC (`NMI=0.249–0.271`, `Dice=0.936–0.953`, nuisance rank `53/55` finite/closure-verified).

| Budget | Screened (new) | EEG Qual (dev+new) | Spatial Qual (dev+new) | Dev-Only | Untouched Eval Pool | Assigned Role Split | Tier | Feasible Allocation & Readouts | Min 2-Sided Sign-Flip `p` |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| **B360** (120/60/40) | 18 | 12 (1+11) | **11** | 1 | 10 | `train=6` (incl Pilot A), **`eval=5`** (1 univ) | **C** | `N3, N6` (nested `N3 ⊂ N6`), Arms `A/H/C`, readout/energy/null (**`N9` infeasible**) | **`0.0625`** (`n=5`) |
| **B270** (90/45/30) | 18 | 12 (1+11) | **11** | 1 | 10 | `train=6` (incl Pilot A), **`eval=5`** (1 univ) | **C** | `N3, N6` (nested `N3 ⊂ N6`), Arms `A/H/C`, readout/energy/null (**`N9` infeasible**) | **`0.0625`** (`n=5`) |
| **B180** (60/30/20) | 18 | 12 (1+11) | **11** | 1 | 10 | `train=6` (incl Pilot A), **`eval=5`** (1 univ) | **C** | `N3, N6` (nested `N3 ⊂ N6`), Arms `A/H/C`, readout/energy/null (**`N9`, `PCA128` infeasible**) | **`0.0625`** (`n=5`) |

- **Primary designated budget:** `B360` (all three budgets reach Tier C; tie-break `B360 > B270 > B180`). `B180` serves as the common reduced cross-dataset comparison budget.
- **New-18 spatial yield Wilson 95% CI:** `10/18 = 0.556` `[0.337, 0.754]` (identical across `B360/B270/B180`).
- **Disclosed limitations & required future controls:**
  - **Statistical power / dependence:** `n_eval = 5` implies minimum attainable two-sided exact sign-flip `p = 2/32 = 0.0625` (cannot reach `alpha = 0.05` confirmatory significance); single 6-participant training universe with nested (non-disjoint) `N3 ⊂ N6`. Permitted claims are **readout-mechanism, prediction-energy, calibration, and directional `N3` vs `N6` external evidence only** — NOT confirmatory `N3` vs `N9` allocation validation!
  - **Task-conditioned shared stimulus:** All participants share identical classical music stimulus timing. Future outcome studies MUST include stimulus-locked vs shifted-stimulus/cross-participant temporal-specificity controls, leave-one-trial/segment checks alongside the 55-column (rank 53) trial HRF+TD + FEELTRACE + motion + trend nuisance residualization, and explicit task-conditioned framing.

---

## 2. Private Deliverables Prepared (Zero Outcomes Accessed)

- Verified private analysis-ready caches under isolated R11G private root (plus reused verified Pilot A & R11F 4 dev-only caches replayed by `r11g_verify_final.py`).
- Private frozen eligibility & participant-disjoint role manifests (`ds002725_roles_and_eligibility_private.json`, `ds003768_roles_and_eligibility_private.json`) strictly outside Git.
- **Zero** predictive feature extraction, **zero** real model fitting, **zero** scientific scoring/outcome access, **zero** R12 changes, **zero** manuscript drafting.

## 3. Verification, Resources, and Explicit STOP

- Independent verification receipt `R11G_FINAL_INDEPENDENT_VERIFICATION_RECEIPT.json`: **`40/40 PASS`** (0 failures).
- Payload **`11,989,180,225 B` (~11.99 GB)** / `25 GB` cap (**48.0%**); private storage **`18,659,585,825 B` (~18.66 GB)** / `50 GB` cap (**37.3%**); CPU **`~4.78` allocated core-h** / `150` cap (**3.2%**); max workers **8** (`<=8`); max concurrent requested RAM **44 GB** (`<=48 GB`); GPU **0**.
- **Explicit STOP after ICME-R11G.** No R13 outcome access, no further dataset acquisition, no R12 modifications.
