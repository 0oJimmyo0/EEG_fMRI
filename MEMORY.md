# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **GT-2-V (`Implementation Fidelity & Transfer Observability Audit`) COMPLETE — `CLOSE CURRENT FORMULATION` (`D-085`).**
- **Preserved Decisions:** `D-071`/`D-078` (pooled NeuroPlatonic `KEEP NO-GO`), `D-072` (`EV Step 4B` `NO-GO`), `D-074`/`D-076` (`NC-0`/`NC-0R` `NEGATIVE`), `D-081` (`MM-5D` `NEGATIVE`), `D-082` (`GT-0`), `D-083` (`GT-1` synthetic `SUPPORTED`), `D-084` (`GT-2` CMU-MOSI `NEGATIVE`), **`D-085` (`GT-2-V` `CLOSE CURRENT FORMULATION`)**.

## 2. Key GT-2-V Findings
- **Task A Audit:** Identified `2` confirmed defects (`gt2_runner.py` hard-unlabeled vs soft-all aux mask mismatch; silent fallback on empty `conf_unlab`, `0/5` triggered in `wd=1e-2`), `1` protocol deviation (`wd=1e-2` vs `1e-4`), `2` design limitations (text-derived audio support; instance-weighted loss), `1` insufficient verification (gate replay), `3` passes.
- **Task B Repairs (`test_gt2v.py` `3/3` pass):** Restored `wd=1e-4`, matched `~lab_mask`, disabled aux on empty mask, added label-isolation checks, and replayed all 4 historical GT-2 gates (`max_diff < 1e-12`).
- **Task C Observability (`dev_diag` & unlabeled `student_train`):** Teacher `inst_bacc = 0.5468` (`dev_diag`) / `0.5381` (unlabeled `student_train`), `seg_bacc = 0.6738` / `0.7158` (class-0 error `0.5581`); Student `seg_mlp = 0.5759` vs `inst_mlp = 0.4924`; Teacher–Student agreement `0.4029`.
- **Task D Corrected Comparison (`dev_diag`, `20%` budget, `5` seeds):** `strongest_student` (`0.5168`) beat `event_level_soft` (`0.5053`, `-0.0115 ± 0.0246`, `3/5` wins), `exact_pair_soft` (`0.5028`), `event_level_hard` (`0.4988`), and `seg_pooled_event_soft` (`0.4900`).
- **Resources:** `0` GPUh, `0.0522` CPUh (`<= 2` CPUh), `152 KB` (`<= 200 MB`).

## 3. Artifact & Storage Locations
- **Code & Tests:** `acmmm/qa/gt2v_repair.py`, `acmmm/qa/gt2v_diag.py`, `acmmm/tests/test_gt2v.py`.
- **Report & Results:** `acmmm/audits/GT2V_EXECUTION_REPORT.md`, `acmmm-data/gt2v-results/gt2v_results.json` (`152K`).

## 4. Exact Next Action & Prohibited Actions
- **Next Action:** Stop for researcher review; do not initiate GT-3.
- **Prohibited:** Do not open `mosi_raw['test']`, rescore `mosi_raw['valid']`, or open `ds006040 sub-018..sub-029`.
