# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **MM-5C-R (`Controlled NeuroPlatonic Re-evaluation`) COMPLETE — `KEEP NO-GO`.**
- **Preserved Decisions:**
  - `D-071` / `D-078`: Original NeuroPlatonic formulation (`MM-5C` & corrected `MM-5C-R`) is **`KEEP NO-GO`**.
  - `D-072`: Practical EV calibrated correction (`Step 4B`) is **`NO-GO`**; EV `Step 5` (`RAVDESS`) is **`NOT RUN`**.
  - `D-074` / `D-076`: `NC-0` / `NC-0R` (`NeuroComplement`) is **`NEGATIVE`**.
  - `D-077`: `RA-0` retrospective audit complete.

## 2. Key MM-5C-R Results & Verification
- **Pre-Score Gate (`PASS`):** `140` tests in `acmmm/tests` passed (`50.074s`). Built `mm5cr_roi_psc_detrended_v1_private.npz` (`943 KB`, all `32` runs / `269` windows, `raw_parity_max_diff = 1.160e-04`).
- **Key Discovery (`C1`):** Correcting `ROI_raw` (`P1=0.7743`) to `ROI_clean` (`%SC` + DCT + 6-DOF motion) collapsed `C1` `GRAD` vs `IMGRAD` `bAcc` to chance (`P1=0.5065`, `P2=0.5029`), showing historical `ROI_raw` task accuracy was run-intensity/drift artifact.
- **Controlled Ablations (`R0`–`R6`, `pooled_36` MRR, `ch=0.1241`, `perm_null_200` mean `0.1265`, `p95=0.1397`):**
  - `R0_hist=0.1351`, `R1_clean_roi=0.1194`, `R2_exact_rrr4=0.1299`, `R3_tuned_ridge=0.1433` (unclean ROI), `R4_cap32` (`global=0.1374` vs `bins=0.1280`), `R5_eeg_hrf` (`0.1273`/`0.1289`).
  - `R6` combined: `EEG_bp_cov -> ROI_clean` `0.1236` (RRR-4 `0.1146`), `CB_pre_enc -> ROI_clean` `0.1211`, `CB_pre_enc -> SwiFT_pre` `0.1164` (`Rand` `0.1210`).
- **`C2` ROI Prediction (`R6_clean_nested_alpha`):** `n1_r=+0.0670`, `eeg_r=+0.0537`, `both_r=+0.0644` (`delta_r=-0.0026`, `delta_mse=+0.0005`).
- **`C4` Calibration (`R6`, `B=1..7`):** Flat at chance (`0.1210..0.1377 -> 0.1164..0.1236`).
- **Replay:** `replay_max_diff = 0.000e+00`.

## 3. Artifact & Storage Locations
- **Code & Tests:** `acmmm/qa/ra0_synthetic_checks.py`, `acmmm/qa/mm5cr_roi_prep.py`, `acmmm/qa/mm5cr_eval.py`, `acmmm/tests/test_mm5cr.py`.
- **Audits:** `acmmm/audits/MM_5CR_PRE_SCORE_PROTOCOL_FREEZE.md`, `acmmm/audits/MM_5CR_EXECUTION_REPORT.md`, `acmmm/audits/RA_0_RETROSPECTIVE_FIDELITY_AUDIT.md`.
- **Private Derived Store (`/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo/derived/`):**
  - New `MM-5C-R` (`1.03 MB`): `mm5cr_roi_psc_detrended_v1_private.npz` (`943 KB`), `mm5cr_results_private.json` (`85 KB`).

## 4. Exact Next Action & Prohibited Actions
- **Next Action:** Stop after `MM-5C-R` closeout and await researcher direction on overall ACM MM 2027 pivot (all 3 prior lines — NeuroPlatonic, EV calibrated correction, and NeuroComplement — are now cleanly verified `NO-GO` / `NEGATIVE`).
- **Prohibited:** Do not implement new architectures, start training, or open untouched/sealed participants (`ds006040` `sub-010..029`, reserved NATVIEW, `ds002725`, NeuroBOLT).
