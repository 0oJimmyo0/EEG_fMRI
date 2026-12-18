# TIL-1R Final Report — Verification Closure and Revised Interaction Qualification

**Date:** 2026-12-18  
**Branch / Starting Commit:** `codex/acmmm-mm11` (`239f728b330cea3be4d4f705e1be049c08ebb4e0`)  
**Recommendation:** **`READY FOR HAC QUALIFICATION`** *(under the revised `TIL-1R` mathematical contract `v2`, conditional on researcher approval of the proposed `TIL-1-H` manifest and progression gates; no new TIL-2 architecture authorized yet)* (`D-089`).  
**Preserved Decisions:** `D-071`–`D-088` preserved (`D-088` remains valid for the original TIL formulation).

---

## 1. Comprehensive Synthesis Matrix

| Category | Status | Evidence & Artifact Reference |
|---|---|---|
| **Verified Historical Results** | **VERIFIED** (`max_abs_diff = 1.421e-14`) | [TIL_1R_A_VERIFICATION_CLOSURE.md](TIL_1R_A_VERIFICATION_CLOSURE.md): `19,480` independent metric checks (`til1v_replay.py`), `10/10` fail-closed negative tests (`test_til1v.py`), group-level paired diffs (`til1r_group_paired_diffs.json`), independent `source_select` temperature verification (`max_obj_diff = 6.880e-09`, `31` boundary hits), reproducible MMSA audit (`til1v_mmsa_audit.py`). |
| **Remaining Historical Limitations** | **DOCUMENTED** | (1) `HUST` apparent `add_cap` gain is **comparator-sensitive** (`G_add_sel <= 0` vs `add_indep` on all 4 LODO folds; fusion gain is additive) and uses same-18-recording chronological blocks; (2) `MMSA` is **`FEATURE PROVENANCE UNRESOLVED`** (English vs Mandarin, `38.64%` `|z|>10` audio shift); (3) historical `til1d_preds_private.npz` did not persist intervention donor arrays (`UNVERIFIABLE FROM HISTORICAL ARTIFACTS`, though `unimodal_a` invariance is `0.0`); (4) `eps=1e-7` NLL clipping distorted large target losses. |
| **Synthetic Diagnostic Correctness** | **PASS (`7/7` regimes)** | [TIL_1R_SYNTHETIC_QUALIFICATION_REPORT.md](TIL_1R_SYNTHETIC_QUALIFICATION_REPORT.md): Exact identity `M_e = U_e + I_e` (`< 1e-12`), analytic oracles verified across unimodal, additive, stable XOR, reversal, marginal degradation, class-prior shift, and `5x` logit miscalibration. |
| **Learned-Model Positive Control** | **PASS (`7/7` regimes)** | `models_v2` cleanly recovers `U>0, I≈0` on additive (`+0.147`/`-0.001`), `I_src=+0.262, EMAP=+0.289` on stable XOR, `L_I=+1.243` on reversal, `L_I=+0.417` on marginal degradation, `I≈0` under prior shift, and `bAcc`-invariant NLL/Brier shift under miscalibration. |
| **HAC Technical Readiness** | **TECHNICALLY READY** | [TIL_1R_HAC_PREFLIGHT_REPORT.md](TIL_1R_HAC_PREFLIGHT_REPORT.md): Isolated `hac-mmdg-py310` (`Py3.10.13 + torch 2.0.1+cu118 + mmcv 1.2.7 + mmaction2 0.13.0 + opencv-python-headless 4.10.0.84 + soundfile + imageio`) + both official checkpoints (`slowfast_r101...0dd54025.pth` & `vggsound_avgpool.pth.tar`) verified with deterministic `0.0` batch-one forwards. |
| **Proposed Prospective Progression Criteria** | **FROZEN FOR REVIEW** | [TIL_1R_REVISED_MATHEMATICAL_CONTRACT.md](TIL_1R_REVISED_MATHEMATICAL_CONTRACT.md): Unclipped log-sum-exp NLL primary; `source_select`-only `ADD_POOL={add_indep, add_joint, add_cap}` & `UNI_POOL`; `I_src >= 0.02` over `f_add_selected` in `>= 2` verified datasets; `L_I >= 0.02` (conditional on `I_src >= 0.02`) + stable-interaction positive control + EMAP/intervention evidence. |

---

## 2. Recommendation & Next Gate

- **Recommendation:** **`READY FOR HAC QUALIFICATION`** under the revised `TIL-1R` mathematical contract (`TIL_1R_REVISED_MATHEMATICAL_CONTRACT.md`) and bounded manifest (`TIL_1R_HAC_ACQUISITION_MANIFEST.md`, `10.04 GiB` RGB+Audio only, `0` optical flow).
- **Why not `TIL-2` yet:** Neither `HUST` (additive fusion) nor `MMSA` (`FEATURE PROVENANCE UNRESOLVED`) currently provides a clean real-world benchmark where `int_erm` beats `add_selected` (`I_src >= 0.02`). Qualifying `HAC` (`Human-Animal-Cartoon`, RGB + Audio) under the revised contract is the necessary empirical test before any `TIL-2` architecture development.
- **Stop for researcher review** before downloading `human.zip`, `animal.zip`, `cartoon.zip` or launching GPU feature extraction.

---

## 3. Resource Accounting (TIL-1R)
- **GPU-hours:** `0.0` (`<= 0.25` cap; encoder smoke verified deterministically on CPU).
- **CPU-core-hours:** `~0.25` (`<= 8` cap).
- **Package & Checkpoint Transfer:** `~2.75 GB` (`<= 5 GB` cap).
- **HAC Recording Transfer:** `0` B (`<= 0` B cap).
- **Additional Persistent Storage:** `~4.86 GiB` (`4.49 GiB` `hac-mmdg-py310` + `370.4 MiB` `til1r-hac-preflight` + `~4.5 MiB` `til1v-results`; `<= 12 GB` cap).
