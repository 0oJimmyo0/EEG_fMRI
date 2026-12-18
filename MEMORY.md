# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **TIL-1R (`Verification Closure and Revised Interaction Qualification`) COMPLETE — `READY FOR HAC QUALIFICATION` (`D-089`).**
- **Preserved Decisions:** `D-071`–`D-088` preserved (`D-088` remains valid for original TIL formulation); **`D-089` (`TIL-1R` verification closed, revised contract `v2` & `7/7` synthetic regimes qualified, `hac-mmdg-py310` & encoders verified)**.

## 2. Key TIL-1R Deliverables & Verification
- **Task A (`TIL_1R_A_VERIFICATION_CLOSURE.md`, `til1v_replay.py`, `test_til1v.py` `10/10`):** Closed all TIL-1-V gaps: `19,480` independent checks (`max_abs_diff=1.421e-14`), group-level paired diffs persisted (`til1r_group_paired_diffs.json`), independent `source_select` temperature verification (`max_obj_diff=6.880e-09`, `31` boundary hits), SHA-256 receipts, reproducible MMSA audit (`til1v_mmsa_audit.py`), historical donor arrays explicitly marked `UNVERIFIABLE FROM HISTORICAL ARTIFACTS`.
- **Task B (`TIL_1R_REVISED_MATHEMATICAL_CONTRACT.md`):** Revised `v2` contract decomposing $M_e = U_e + I_e$ with unclipped log-sum-exp NLL primary, `source_select`-only `ADD_POOL={add_indep, add_joint, add_cap}` & `UNI_POOL`, and proposed Gate R1–R4 thresholds.
- **Task C (`TIL_1R_SYNTHETIC_QUALIFICATION_REPORT.md`, `til1r_synthetic_qual.py`, `276.4s`):** `7/7` synthetic regimes pass for both analytic oracles and learned `models_v2` (`M_e = U_e + I_e` exact, XOR `I_src=+0.262`, reversal `L_I=+1.243`, marginal degradation `L_I=+0.417`).
- **Task D (`TIL_1R_HAC_PREFLIGHT_REPORT.md`, `TIL_1R_HAC_ACQUISITION_MANIFEST.md`):** Created isolated `hac-mmdg-py310` (`4.49 GiB`), acquired official SlowFast R101 RGB (`252.4 MB`, SHA-256 `0dd54025...`) & VGGSound `AVENet` (`136.0 MB`, SHA-256 `6d89897c...`) checkpoints (`0` B HAC videos), verified deterministic `0.0` batch-one forwards (`til1r_hac_encoder_smoke.py`), and prepared exact `10.04 GiB` RGB+Audio manifest (`sha: 799cccce...`).
- **Resources (TIL-1R):** `0.0` GPUh (`<= 0.25`), `~0.25` CPUh (`<= 8`), `~2.75 GB` pkg+ckpt transfer (`<= 5 GB`), `0` B HAC videos (`<= 0`), `~4.86 GiB` storage (`<= 12 GB`).

## 3. Exact Next Action & Prohibited Actions
- **Next Action:** Stop for researcher review (`TIL_1R_FINAL_REPORT.md`, `D-089`); await authorization of `TIL-1-H` HAC acquisition (`10.04 GiB` RGB+Audio) and revised contract `v2`.
- **Prohibited:** Do not download HAC videos, start `TIL-2`, or open sealed splits (`mosi.pkl['valid']`/`['test']`, `mosi_raw['test']`, `sims.pkl['train']`/`['valid']`, `ds006040 sub-010..029`).
