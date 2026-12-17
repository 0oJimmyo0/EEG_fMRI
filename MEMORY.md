# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **MM-5D (`Prospective Task-Conditioned Correspondence Qualification`) COMPLETE — `NEGATIVE` (`D-081`).**
- **Preserved Decisions:** `D-071`/`D-078` (pooled NeuroPlatonic `KEEP NO-GO`), `D-072` (`EV Step 4B` `NO-GO`), `D-074`/`D-076` (`NC-0`/`NC-0R` `NEGATIVE`), `D-079` (`MM-5C-Q` `SUPPORTED FOR FURTHER QUALIFICATION` on dev), `D-080` (`MM-5D-P`), **`D-081` (`MM-5D` prospective qualification `NEGATIVE`)**.

## 2. Key MM-5D Prospective Findings (`sub-010..sub-017`)
- **Cohort & QA:** Acquired `352/352` objects (`19,284,683,415` B = `17.96 GiB`); `sub-018..sub-029` remain sealed. Excluded `sub-014 GRAD run-1` at run level (`n_tp=188 != 190`); retained `279` qual windows (`K_GRAD=[18,18,18,18,9,18,18,18]`, `K_IMGRAD=[18]*8`).
- **Frozen Zero-Shot Results (`GRAD` `N1_y_only`, `chance=0.2092`):**
  - `CB_pre_enc`: **`0.2052`** vs 3-seed `CB_rand_enc` mean `0.2111` (`-0.0059 ± 0.0119` SE, `5/8` wins) — **Gate 1 FAIL**.
  - vs `chance + 0.03` (`0.2392`): `-0.0040` below chance — **Gate 2 FAIL**.
  - vs controls: `Timing_2D = 0.2235` (`-0.0183 ± 0.0236` SE, `3/8` wins), `EEG_bp_cov = 0.2074` (`-0.0023 ± 0.0148` SE, `5/8` wins), `N1_tech_25D = 0.1169` (`+0.0883`, `8/8`) — **Gate 3 FAIL**.
  - Matched-gallery `GRAD–IMGRAD` interaction: `GRAD (0.2052 vs 0.2111)` vs `IMGRAD (0.2049 vs 0.2174)` = **`+0.0065 ± 0.0245` SE** (`4/8` wins) — **Gate 4 FAIL**.
- **Verification & Replay:** `MM5D_INDEPENDENT_REPLAY_PASS max_abs_diff=0.000e+00`.
- **Resources:** `17.96 GiB` transfer (`<= 22 GB`), `~19.31 GiB` additional storage (`<= 45 GB`), `0.4259` CPUh (`<= 8` CPUh), `0.0183` A6000 GPUh across jobs `15419459`/`15419480`/`15419485` (`<= 0.5` GPUh), `0` new checkpoints.

## 3. Artifact & Storage Locations
- **Code & Tests:** `acmmm/qa/mm5d_{manifest,cpu_prep,gpu_extract,runner,independent_replay,prospective}.py`, `acmmm/tests/test_mm5dp.py`.
- **Reports:** `acmmm/audits/MM_5D_PROSPECTIVE_PROTOCOL_FREEZE.md`, `acmmm/audits/MM_5D_EXECUTION_REPORT.md`.
- **Private Caches (`ds006040-mm5bo`):** `derived/mm5d_qual_cpu_features_private.npz` (`154M`), `derived/mm5d_cb_tokens_private.npz` (`1.2G`), `derived/mm5d_results_private.json` (`96K`), `receipts/mm5d_*_private.json`.

## 4. Exact Next Action & Prohibited Actions
- **Next Action:** Stop after MM-5D closeout; await researcher decision on ACM MM 2027 research direction.
- **Prohibited:** Do not open sealed `sub-018..sub-029`, train NeuroPlatonic, or commit raw data/private caches/checkpoints.
