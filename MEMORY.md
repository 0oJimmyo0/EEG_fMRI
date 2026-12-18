# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **TIL-1 (`Multi-Dataset Characterization of Multimodal Interaction Transportability`) COMPLETE — `PARTIAL SUPPORT — RESEARCHER REVIEW REQUIRED` (`D-087`).**
- **Preserved Decisions:** `D-071`..`D-086` preserved (`NeuroPlatonic`, `NC-0R`, `GT-2` remain closed; `TIL-0` qualified); **`D-087` (`TIL-1` partial support; stop for researcher review before `TIL-2`)**.

## 2. Key TIL-1 Deliverables & Verification
- **TIL-1A (`5905346`, `test_til1a.py` `2/2`):** 4-way group-disjoint `TILDatasetBundleV2`, `fit_and_predict_til_v2` (9 baselines + `FrozenAdditivePlusResidual`, `capacity_tol<=0.05`, `<=300` EMAP), `evaluate_predictions_v2` (micro/group-macro/class-balanced NLL).
- **TIL-1B/C (`3a2099f`, `04e83b7`, `test_til1bc.py` `2/2`, `til1c_gate_c.py`):** Qualified `HUST Motor` (chronological 1024-pt FFT-512 blocks with 1-window margins + `MMDG_Benchmark` 1D CNN control) and `MMSA (MOSI train -> CH-SIMS test)`. **`HAC` is `BLOCKED`** (`mmcv`, `soundfile`, `imageio` missing; `0` B downloaded).
- **TIL-1D/E (`til1d_runner.py`, `til1_replay.py`):** 5-seed evaluation across 4 HUST LODO configs + MMSA (`408.1s`). Independent replay: `6,500` checks, `max_abs_diff=2.66e-15`, `unimodal_a` shift `0.0`.
  - **Findings:** `HUST` shows `G_source >= 0.02` in `10HZ` (`+0.0809`), `20HZ` (`+0.0680`), `30HZ` (`+0.0201`), EMAP gap (`+0.0537..+0.2568`), stable control (`10HZ`/`20HZ` `G_tgt > 0`), and high-variance transport loss on `5HZ`/`30HZ` (`+0.2223`/`+0.1175`). `MMSA` shows weak `G_source` (`+0.0075`) and severe target audio scale shift (`ta=7.3562`). Criteria 4 & 5 MET; Criteria 1 (`2/3`), 2 (`1/2`), 3 (`1/2`) NOT MET.
- **Resources:** `0.0` GPUh (`<= 16`), `~0.42` CPUh (`<= 40`), `2.89 GiB` transfer (`<= 50 GB`), `4.18 GiB` storage (`<= 100 GB`).

## 3. Exact Next Action & Prohibited Actions
- **Next Action:** Stop for researcher review (`TIL_1_FINAL_REPORT.md`); await decision on `HAC` environment dependencies / 3rd benchmark family before `TIL-2`.
- **Prohibited:** Do not initiate `TIL-2`, acquire `HAC` without environment fix, or open sealed splits (`mosi.pkl['valid']`/`['test']`, `mosi_raw['test']`, `ds006040 sub-010..029`).
