# MM-5C Execution Report — Expanded Active-Task Scientific Diagnostics & Final Method Decision

**Date:** 2026-12-15 / 2026-12-16 (America/Chicago)  
**Branch / Worktree:** `codex/acmmm-mm11` (`.work/acmmm-mm11`)  
**Primary Decision:** **`NO-GO` — Current NeuroPlatonic Formulation** (substantive research reframing recommended; no NeuroPlatonic training triggered)

---

## A. Recovered Repository & Scope State
- Recovered `codex/acmmm-mm11` at `1a7e52e46fb47c77c3ad03c1bc63782a6fc49aa8` (`MM-5B-O` verified commit).
- All historical findings (`MM-3A`, `MM-4A`, `MM-4B`, `MM-4C`, `MM-5A`, `MM-5B`, `MM-5B-O`), ATR `DEFERRED / ACCESS BLOCKED`, `ds007216` reserve, 20 untouched `ds006040` subjects (`sub-010..sub-029`), reserved NATVIEW, untouched `ds002725`, locked NeuroBOLT, ICME, and ICML remain intact and untouched.

## B. MM-5B-O Implementation & Evaluation Audit (Task A)
1. **A1 (Native token cache scope):** Inspected `mm5bo_gpu_native_tokens_private.npz` — contains separate per-participant arrays (`sub_001_*`, `sub_002_*`), `K=36` per subject (`72` total), CBraMod `[36,19,30,200]`, SwiFT `[36,288,2,2,2,20]`.
2. **A2 (`within_run_disjoint_bacc`):** Inspected `run_mm5bo_eval.py:60-70` — splits `run-1` (`{0,2}`) vs `run-2` (`{1,3}`), which is **complete-run-disjoint within-participant (`P1`)**, not same-run window splitting. Preserved historically and renamed clearly to `p1_run_disjoint` in MM-5C, plus added `RunOrder_1D` from `AcquisitionTime` (`4 vs 4` counterbalanced across the 8 subjects).
3. **A3 (`loso_task_map`):** `rel = task_ev[:, None] == task_ev[None, :]` has `18` positives out of `36` gallery items. Uniform random-ranking `mAP` / `P@5` is **`0.5466` / `0.5018`** (`uniform_random_task_map_p5`), NOT `chance_mrr = 0.1160`.
4. **A4 (Historical verification):** `mm5bo_independent_verify.py` covered `2` checks; `mm5c_independent_verify.py` expands independent NumPy replay to **`16` checks** across C1–C4.

## C. Acquisition, Storage & Compute Receipts (Task B)
- **Manifest:** `mm5c_manifest_private.json` (`sub-004..sub-009`, `252` objects, `14,638,309,536` B = `14.638 GB`, SHA-256 `51a59ed5c32cf78a70882143766742b823405dcc46670ca39400084049b1f861`, `4/4` HEAD checks, `<= 20 GB` cap).
- **Acquisition:** `252/252` objects downloaded directly to ACCRE (`mm5c_acquisition_receipt_private.json`, `14,638,309,536` B).
- **Storage (`ds006040-mm5bo` combined `N=8`):** `29,924,864,309` B apparent (`du -sb`), `35 GiB` allocated (`du -sh`, `+26 GiB` over MM-5B-O `9.0 GiB`, within `+40 GB` cap). `accre_storage` (2026-12-15 18:43:06): `/data/neurogroup` `24.0 / 25.5 TiB`, Home `44.2 / 186.3 GiB`, Nobackup `32.0 KiB / 186.3 GiB`.
- **Slurm compute (all jobs counted):**
  - `15400332` (`MM5C_CPU`, `FAILED`, `00:07:59`, `2` CPUs, `06:07.995` CPU, `11,427,672K` MaxRSS) — `sub-006 GRAD_run-1` NaN interval (`77,977` samples, `15.60 s`) propagated by whole-array `filtfilt`.
  - `15400355` (`MM5C_CPU`, `COMPLETED`, `00:20:30`, `2` CPUs, `16:58.849` CPU, `19,768,604K` MaxRSS) — contiguous-segment filtering + zero-NaN window selection (`269` windows).
  - `15400690` (`MM5C_GPU`, `COMPLETED`, `00:01:08` alloc / `59.68 s` active, `2` CPUs, `00:44.225` CPU, `9,539,832K` MaxRSS, `651,648,000` B GPU peak, `546,511,931` B token cache `sha256: d8e6ed9d...fbf41`).
  - **Totals:** `((479 + 1230 + 68) * 2) / 3600 = 0.9872` CPU-core-hours (`<= 12` cap); `68 / 3600 = 0.0189` A6000 GPU-hours (`<= 0.5` cap); `0` new checkpoints.

## D. Actual Participant/Run Eligibility & Spatial Contract (Task C)
- All `8` subjects × `4` runs = `32` runs passed `190` `TR` = `190` BOLD volumes (`dt = 2.000 s`), `5000 Hz` 64-ch EEG (`19` canonical CBraMod electrodes + `ECG` ch 32).
- **EEG NaN-boundary audit:** `sub-001, sub-002, sub-004, sub-005, sub-009` have `36/36` zero-NaN 42-s windows; `sub-006` has `34/36`; `sub-008` has `33/36`; `sub-007` has `22/36` (`GRAD_run-1: 2/9`, `GRAD_run-2: 4/9`, `IMGRAD_run-1/2: 8/9`). Total = **`269` zero-NaN paired windows** (filtered per contiguous finite segment; zero NaN interpolation).
- **Common-support ROI contract:** `common_roi_count = 445`, excluding 5 EPI-dropout Schaefer parcels (`[163, 164, 166, 366, 369]`) without zero-filling.

## E. Frozen Evaluation Protocol (Task D)
- Frozen in [MM_5C_PRE_SCORE_PROTOCOL_FREEZE.md](file:///data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/audits/MM_5C_PRE_SCORE_PROTOCOL_FREEZE.md): `P1` (`run-1` vs `run-2`), `P2` (8-fold LOSO), `P3` (`GRAD_only` / `IMGRAD_only`), `N0` vs `N1_y_only`, `R0..R3` readouts, nested `C4` budgets `B in {1, 2, 4, 7}`, and pure-noise + real-`N1` null audit (`y_only_pooled_36 = 0.1302`, `y_only_grad_18 = 0.2221` vs chance `0.1241` / `0.2265`).

## F–G. Experiment C1 — Functional Retention (`P1` & `P2`, `GRAD` vs `IMGRAD`, `N = 8`)
| Representation | `P1` Run-Disjoint (`mean ± sem`) | `P2` LOSO (`mean ± sem`) |
|---|---|---|
| `ROI_common` (`445-D`) | **0.7743 ± 0.0898** | 0.5208 ± 0.0645 |
| `SwiFT_pre_bins16` | **0.7222 ± 0.0902** | 0.5826 ± 0.0610 |
| `SwiFT_pre_hamming` | **0.7209 ± 0.0865** | 0.5687 ± 0.0619 |
| `SwiFT_pre_global` | **0.7179 ± 0.0884** | 0.5687 ± 0.0619 |
| `SwiFT_pre_hrf` | **0.6862 ± 0.0809** | 0.5757 ± 0.0612 |
| `CB_pre_enc_global` | **0.6988 ± 0.0844** | 0.5906 ± 0.0547 |
| `CB_pre_enc_hrf` | **0.6940 ± 0.0729** | 0.5572 ± 0.0505 |
| `CB_pre_proj_global` | **0.6819 ± 0.0611** | **0.6464 ± 0.0339** |
| `CB_pre_enc_hamming` | **0.6797 ± 0.0832** | 0.6002 ± 0.0352 |
| `CB_pre_enc_bins16` | **0.6654 ± 0.0820** | 0.5878 ± 0.0350 |
| `EEG_log_bp` | 0.6623 ± 0.0837 | 0.5740 ± 0.0535 |
| `EEG_bp_cov` | 0.6476 ± 0.0926 | 0.5433 ± 0.0162 |
| `SwiFT_rand_global` | 0.6246 ± 0.0804 | 0.5167 ± 0.0167 |
| `CB_rand_enc_global` | 0.6155 ± 0.0790 | 0.5156 ± 0.0296 |
| `N1_tech_25D` | 0.6567 ± 0.0713 | 0.4174 ± 0.0310 |
| `Motion_18D` / `ECG_7D` | 0.6311 / 0.5742 | 0.4343 / 0.5312 |
| `RunOrder_1D` / `WithinRunPos_1D` | 0.6250 / 0.5347 | 0.7562 / 0.5403 |

## H–J. Experiments C2 & C3 — Cross-Modal Correspondence, Continuous ROI Prediction & Native Temporal Readouts
- **Continuous ROI prediction (`EEG_bp_cov` + `N1_tech_25D` -> `ROI_common`):** `n1_r = 0.1222 ± 0.0904`, `eeg_r = 0.0510 ± 0.0828`, `both_r = 0.0710 ± 0.0566` -> **`delta_r = -0.0512 ± 0.1029`** (`n1_mse = 2.8210`, `both_mse = 2.6844`).
- **Cross-modal retrieval (`pooled_36` chance `0.1241`, `GRAD_18` chance `0.2265`, `IMGRAD_18` chance `0.1963`; uniform random `task_map = 0.5466`, `p5 = 0.5018`):**
  - `N1_tech_25D__ROI_common` (`N0`): `0.1319 ± 0.0144` (`map=0.6201, p5=0.5367`).
  - `EEG_bp_cov__ROI_common` (`N0` / `N1_y_only` ridge): `0.1351 ± 0.0083` / `0.1364 ± 0.0098` (`GRAD_18: 0.2449 / 0.2425`, `IMGRAD_18: 0.1987 / 0.2096`, `map=0.6106 / 0.5899`).
  - `EEG_bp_cov__SwiFT_pre_global` (`N0` / `N1_y_only` ridge): `0.1377 ± 0.0145` / `0.1371 ± 0.0102` (`map=0.6410 / 0.6076`).
  - `CB_pre_enc_global__SwiFT_pre_global` (`N0` / `N1_y_only` ridge): `0.1250 ± 0.0064` / `0.1191 ± 0.0053` (`GRAD_18: 0.1953 / 0.2228`, `IMGRAD_18: 0.1965 / 0.1996`, `map=0.6048 / 0.5854`).
  - `CB_rand_enc_global__SwiFT_rand_global` (`N0` / `N1_y_only` ridge): `0.1220 ± 0.0145` / `0.1172 ± 0.0115`.
  - **C3 Readouts (`N0` / `N1_y_only`):** `bins16` (`0.1196 / 0.1097`), `hrf` (`0.1247 / 0.1194`), `hamming` (`0.1284 / 0.1191`) all fail to beat `global` (`0.1250 / 0.1191`) or `CB_rand_enc_bins16__SwiFT_rand_bins16` (`0.1427 / 0.1209`). `rrr4` matches or trails `ridge`.

## K–L. Experiment C4 — Paired-Calibration-Budget Curves (`B in {1, 2, 4, 7}`)
- `EEG_bp_cov__ROI_common` (`N1_y_only`, `pooled_36` MRR): `B=1: 0.1271`, `B=2: 0.1272`, `B=4: 0.1275`, `B=7: 0.1364`.
- `CB_pre_enc_global__SwiFT_pre_global` (`N1_y_only`, `pooled_36` MRR): `B=1: 0.1190`, `B=2: 0.1226`, `B=4: 0.1303`, `B=7: 0.1191`.
- `CB_rand_enc_global__SwiFT_rand_global` (`N1_y_only`, `pooled_36` MRR): `B=1: 0.1190`, `B=2: 0.1194`, `B=4: 0.1260`, `B=7: 0.1172`.
- All curves remain flat at or near chance (`0.1241`) across `36..252` training pairs.

## M–O. Final Decision & Next Research Reframing
- **Decision: `NO-GO — Current NeuroPlatonic Formulation`.**
  - Although `N=8` active-task recordings show genuine within-subject task retention (`P1` `ROI_common=0.7743`, `SwiFT_pre_bins16=0.7222`, `CB_pre_enc_global=0.6988`), cross-participant (`P2`) artifact-controlled instance correspondence, continuous ROI prediction (`delta_r = -0.0512`), temporal-readout differentiation (`R0..R3`), and paired calibration scaling (`B=1..7`) are all null/near-chance.
  - **Next step / substantive reframing:** Stop the current frozen-backbone linear/low-rank cross-modal retrieval line (`MM-5C` mandatory stop). Any future ACM MM direction should reframe around **within-participant / participant-adapted task-state observability** or **subject-level physiological-to-neural decoupling** rather than cross-subject 40-s frozen foundation-model instance retrieval.

## P–Q. Verification & Synchronization
- **Independent replay (`mm5c_independent_verify.py`):** **`MM5C_INDEPENDENT_REPLAY_PASS: checks=16, max_abs_error=1.110e-16`**.
- **Unit tests (`venv-nifti/bin/python -m unittest discover -s acmmm/tests`):** Verified after final edit (recorded below).
- **Git:** Committed locally on `codex/acmmm-mm11`; 20 `ds006040` subjects (`sub-010..sub-029`) and all reserve/locked datasets remain untouched.

## R. Reconciled Methodological Limitations (Recorded in NC-0 Task A)
1. Continuous ROI prediction showed mixed results: adding EEG reduced MSE (`2.8210 -> 2.6844`) while reducing correlation (`0.1222 -> 0.0710`).
2. Acquisition order predicts task identity (`RunOrder_1D` `P2` LOSO `0.7562`) because the first and third recording positions have fixed conditions (`GRAD_run-1` first, `IMGRAD_run-1` third in 4/8 and second in 4/8).
3. Gallery sizes and fitting counts vary across subjects after EEG NaN exclusions (`36/36` for 5 subjects; `34`, `33`, `22` for `sub-006`, `sub-008`, `sub-007`).
4. Conventional 42-second EEG supports (`[-1.035 s, +40.965 s]`) overlap slightly at 40-second (`20`-TR) spacing.
5. Retained-window ordinal position (`WithinRunPos_1D`) can differ from original acquisition position when NaN windows are dropped.
6. The 16-check independent replay did not cover every experimental row in `mm5c_eval_results_private.json`.
7. The one-seed pure-noise + real-`N1` audit is a sanity check, not a calibrated null distribution.
