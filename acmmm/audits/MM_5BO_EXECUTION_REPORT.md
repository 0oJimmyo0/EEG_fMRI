# MM-5B-O Execution Report — Open-Access Active-Task Substitution (`ds006040` v1.0.2)

**Date:** 2026-12-15 (America/Chicago)  
**Branch / Worktree:** `codex/acmmm-mm11` (`.work/acmmm-mm11`)  
**Status:** **EXECUTED & NUMERICALLY VERIFIED** (`N=2` technical pilot; conditional MM-5C expansion proposed)

---

## 1. Dataset Substitution & Scope Isolation

- **ATR `atr-EfP-2025` status:** Recorded as **DEFERRED / ACCESS BLOCKED** (not scientifically rejected) due to unresolved local authenticated download session on ACCRE.
- **Primary replacement:** OpenNeuro `ds006040` v1.0.2 (`CC0`, commit `70db5b19189043462a46772e814d70d252e8844d`, 28 participants; `sub-003` absent in release).
- **Selected pilot cohort:** `sub-001` and `sub-002` (`GRAD` run-1/2 and `IMGRAD` run-1/2 = 8 paired runs). Remaining 26 `ds006040` participants, `ds007216` reserve, reserved NATVIEW participants, untouched `ds002725` participants, locked NeuroBOLT participants, ICME, and ICML remain untouched.
- **No NeuroPlatonic training, no foundation-model training, and zero new checkpoints.**

---

## 2. Acquisition, Storage & Compute Accounting

### 2.1 Transfer & Storage (`accre_storage` & `du`)
- **Manifest:** `mm5bo_manifest_private.json` (`92` objects, SHA-256 `f56646f2d1cec42809bc0a4169e80c3e75a4fcb76fbe7b0686810c1fb1b4e213`).
- **Actual transfer:** `4,915,980,672` B (`4.916 GB`: `sub-001` 46 objects `2,470,068,804` B; `sub-002` 46 objects `2,445,911,868` B) — within `6,000,000,000` B cap.
- **Steady `ds006040-mm5bo` storage:** `7,643,705,188` B apparent (`du -sb`), `9.0 GiB` allocated (`du -sh`: `5.8G` raw, `3.2G` derived, `452K` receipts, `200K` logs) — within `12,000,000,000` B cap.
- **`accre_storage` (2026-12-15 16:43:07):** `/data/neurogroup` `24.0 TiB / 25.5 TiB` (`25.9 TiB` limit); User Home `44.2 / 186.3 GiB`; User Nobackup `32.0 KiB / 186.3 GiB`.

### 2.2 Slurm & Local Compute Accounting (All Attempts Counted)
| Job / Run | State | Elapsed | Alloc CPUs | TotalCPU | MaxRSS | Notes |
|---|---|---|---|---|---|---|
| `15399657` (`MM5BO_CPU`) | `FAILED` | `00:01:24` | `2` | `00:51.672` | `4,373,184K` | `conventional_eeg_features` 42-s assertion |
| `15399663` (`MM5BO_CPU`) | `FAILED` | `00:05:12` | `2` | `03:45.980` | `8,124,204K` | `sub-002` run-2 Schaefer parcel `317` empty EPI coverage |
| `15399682` (`MM5BO_CPU`) | `COMPLETED` | `00:07:46` | `2` | `05:38.505` | `10,318,424K` | CPU preprocessing + 449-ROI + SwiFT float16 inputs |
| `15399745` (`MM5BO_GPU`) | `FAILED` | `00:00:20` | `2` | `00:04.149` | `1,665,304K` | `--swift-source` path (`ModuleNotFoundError: project`) |
| `15399760` (`MM5BO_GPU`) | `COMPLETED` | `00:00:40` | `2` | `00:17.292` | `4,278,432K` | Active GPU `33.89 s`, peak `651,648,000` B on RTX A6000 |

- **Aggregate allocated CPU-core-hours:** `((84 + 312 + 466 + 20 + 40) * 2) / 3600 = 0.5122` CPU-core-hours (cap `16.0` CPU-core-hours).
- **Aggregate allocated A6000 GPU-hours:** `(20 + 40) / 3600 = 0.0167` GPU-hours (cap `0.5` GPU-hours).
- **Local CPU evaluation + replay (`run_mm5bo_eval.py` + `mm5bo_independent_verify.py`):** `5.44 s` eval + independent replay (`12 s` wall).

---

## 3. Source-Backed Derivative, Synchronization & Spatial QA (Tasks C, D, E)

- **Official code provenance (`MoonBrainLab/GradCPT-Simultaneous-EEG-fMRI-DTI-Data`):**
  - `desc-anc0gradrm_eeg`: FASTR gradient-artifact removal (`ANC=0`, channel 32 `ECG` excluded).
  - `desc-anc0qrsrm_eeg`: FASTR GA + median-PAS QRS pulse-artifact removal (`ANC=0`, avoiding adaptive noise cancellation to preserve neural signal).
  - `scripts/fmri/run_fmriprep.sh`: standard `fmriprep-23.0.1` into `MNI152NLin2009cAsym`, with no smoothing, nuisance regression, or frame censoring in the released derivative.
- **EEG QA (`mm5bo_gate_qa_private.json`):** `5000 Hz`, `64` channels (`63` EEG + ch 32 `ECG`, `FCz` reference, `60 Hz` mains), all 19 canonical CBraMod 10-20 electrodes (`Fp1..Pz`, `T7/T8/P7/P8`) present in Volts (`fp1_std = 1.709e-4 V`), resampled to `200 Hz` with `/100.0` CBraMod scaling applied exactly once.
- **fMRI & Synchronization QA:** All 8 runs have `(56, 67, 56, 190)` BOLD (`3.5 mm` isotropic, `TR = 2.0 s`, `SliceTimingCorrected = True`, `StartTime = 0.965 s`, `DelayTime = 0.02 s`) and **exact `190` EEG `TR` triggers** at `dt = 2.0 s` (`boundary` at `0.0 s` only; `non_steady_state_outlier00` only in `sub-001 GRAD_run-1` frame `0`).
- **Spatial / ROI QA (`mm5bo_spatial_qa_private.json`):** `sub-002` `GRAD_run-2` and `IMGRAD_run-2` exhibit EPI dropout leaving Schaefer parcel `317` (ROI index `366`) with `0` in-mask voxels even after `A3` nonlinear warp (`mm2f_schaefer_to_A4_private.nii.gz`). Handled via a frozen **common-support `449`-ROI mask** (excluding ROI index `366` across all runs without zero-filling).
- **Behavioral metadata:** `beh/` contains `GRADON` `run-1/2` (`552–603` rows), while `IMGRADON` `_beh.tsv` is absent in `derivatives/beh/`.

---

## 4. Frozen Protocol & Native Unpooled Token Extraction

- **Pre-score freeze (`MM_5BO_PRE_SCORE_PROTOCOL_FREEZE.md`):** `starts = (5, 25, 45, 65, 85, 105, 125, 145, 165)` TRs -> `9` disjoint 40-s windows per run, `K = 36` windows per subject (`18 GRAD + 18 IMGRAD`).
- **GPU token cache (`mm5bo_gpu_native_tokens_private.npz`, `146,280,745` B, SHA-256 `cb9e057c...19eb`):**
  - Native CBraMod tokens `[36, 19, 30, 200]` (`cb_enc_vs_identity_max_diff = 0.0`, `cb_proj_vs_full_max_diff = 0.0`, `cb_repeat_max_diff = 0.0`).
  - Native SwiFT tokens `[36, 288, 2, 2, 2, 20]` (`swift_repeat_max_diff = 0.0`).
  - Temporal readouts (`global`, `bins16`, `hrf`, `hamming`) derived via `acmmm/qa/mm5a_token_contract.py`.

---

## 5. Results (`mm5bo_eval_results_private.json`)

### 5.1 Task Classification (`GRAD` vs `IMGRAD`, chance = `0.5000`)
| Representation | Within-Run Disjoint `bAcc` | LOSO `bAcc` |
|---|---|---|
| `ROI_common_449` | **0.7639** | 0.5000 |
| `N1_tech_25D` | **0.7361** | 0.5139 |
| `ECG_7D` | **0.7222** | 0.3889 |
| `CB_pre_proj_global` | **0.6667** | 0.5000 |
| `CB_pre_enc_hrf` | **0.6111** | 0.5000 |
| `Motion_18D` | 0.5972 | 0.5417 |
| `EEG_bp_cov` | 0.5833 | 0.5000 |
| `CB_rand_enc_global` | 0.5833 | 0.5417 |
| `EEG_log_bp` | 0.5694 | 0.5000 |
| `CB_pre_enc_global` | 0.5694 | 0.5000 |
| `SwiFT_pre_hamming` | 0.5556 | 0.5000 |
| `CB_pre_enc_bins16` | 0.5417 | 0.4861 |
| `SwiFT_pre_global` | 0.5417 | 0.5000 |
| `SwiFT_pre_bins16` | 0.5417 | 0.5000 |
| `SwiFT_pre_hrf` | 0.5417 | 0.5556 |
| `CB_pre_enc_hamming` | 0.5278 | 0.5000 |
| `WithinRunPos_1D` | **0.5000** | 0.5000 |
| `SwiFT_rand_global` | 0.3889 | 0.5000 |

### 5.2 Cross-Modal Retrieval (2-Subject LOSO, `K=36` pooled chance `0.1160`, `K=18` within-task chance `0.1942`)
| Pair | Nuisance | `pooled_36` MRR | `GRAD_only_18` MRR | `IMGRAD_only_18` MRR | `loso_task_map` | `loso_task_p5` |
|---|---|---|---|---|---|---|
| `EEG_bp_cov__ROI_common` | `N0` | 0.1241 | 0.1935 | 0.1915 | **0.6398** | 0.5222 |
| `EEG_bp_cov__ROI_common` | `N1_y_only` | 0.1198 | 0.1740 | 0.1940 | **0.6038** | 0.5278 |
| `EEG_bp_cov__SwiFT_pre_global` | `N0` | 0.1195 | 0.1982 | 0.1997 | 0.5862 | 0.4972 |
| `EEG_bp_cov__SwiFT_pre_global` | `N1_y_only` | 0.1191 | 0.1994 | 0.2072 | 0.5846 | 0.5236 |
| `CB_pre_enc_global__ROI_common` | `N0` | 0.1182 | 0.1959 | 0.2000 | 0.6089 | 0.4958 |
| `CB_pre_enc_global__ROI_common` | `N1_y_only` | 0.1181 | 0.1909 | 0.1788 | 0.5977 | 0.5042 |
| `CB_pre_enc_global__SwiFT_pre_global` | `N0` | 0.1099 | 0.1965 | 0.1801 | 0.5837 | 0.5083 |
| `CB_pre_enc_global__SwiFT_pre_global` | `N1_y_only` | 0.1044 | 0.1858 | 0.2076 | 0.5510 | 0.4972 |
| `CB_pre_proj_global__SwiFT_pre_global` | `N0` | 0.1274 | 0.2061 | 0.1909 | 0.5912 | 0.5361 |
| `CB_pre_proj_global__SwiFT_pre_global` | `N1_y_only` | 0.1215 | 0.1945 | 0.1993 | 0.5792 | 0.5250 |
| `CB_rand_enc_global__SwiFT_rand_global` | `N0` | 0.1188 | 0.2118 | 0.2068 | 0.5979 | 0.5389 |
| `CB_rand_enc_global__SwiFT_rand_global` | `N1_y_only` | 0.1043 | 0.1891 | 0.1961 | 0.5580 | 0.5111 |
| `CB_pre_enc_bins16__SwiFT_pre_bins16` | `N0` | 0.1185 | 0.1915 | 0.1835 | 0.5972 | 0.5222 |
| `CB_pre_enc_bins16__SwiFT_pre_bins16` | `N1_y_only` | 0.1147 | 0.1932 | 0.2056 | 0.5920 | 0.5528 |
| `CB_pre_enc_hrf__SwiFT_pre_hrf` | `N0` | 0.1119 | 0.1827 | 0.1797 | 0.5755 | 0.4931 |
| `CB_pre_enc_hrf__SwiFT_pre_hrf` | `N1_y_only` | 0.1106 | 0.1926 | 0.2025 | 0.5867 | 0.4931 |
| `CB_pre_enc_hamming__SwiFT_pre_hamming` | `N0` | 0.1128 | 0.2146 | 0.1847 | 0.5740 | 0.4986 |
| `CB_pre_enc_hamming__SwiFT_pre_hamming` | `N1_y_only` | 0.1192 | 0.2028 | 0.1974 | 0.5612 | 0.4889 |

### 5.3 Independent Replay & Regression Tests
- `mm5bo_independent_verify.py`: **`MM5BO_INDEPENDENT_REPLAY_PASS: checks=2, max_abs_error=0.000e+00`**.

---

## 6. Scientific Interpretation & Conditional MM-5C Proposal

1. **Technical qualification PASSED:** `ds006040` v1.0.2 provides exact `190`-trigger/`190`-volume synchronization, verified `desc-anc0qrsrm` EEG, verified `MNI152NLin2009cAsym` fMRIPrep BOLD, `449`-ROI common-support extraction, native unpooled CBraMod & SwiFT tokens, and clean `WithinRunPos_1D = 0.5000` timing control.
2. **Active-task signal exists within-subject (`ROI_common_449 = 0.7639`, `CB_pre_proj_global = 0.6667`, `CB_pre_enc_hrf = 0.6111`),** alongside strong physiological task modulation (`N1_tech_25D = 0.7361`, `ECG_7D = 0.7222`).
3. **2-subject LOSO is underpowered (`1` training subject):** `loso_bacc` (`0.3889–0.5556`) and exact temporal retrieval (`0.1043–0.1274` vs `0.1160` chance) cannot generalize from `N=1` training participant, and unpooled temporal readouts (`bins16`, `hrf`, `hamming`) cannot be adjudicated at `N=2` LOSO.
4. **Recommendation — Conditional `GO` to MM-5C (`6–8` `ds006040` development subjects):**
   - Acquire `6` additional deterministically selected `ds006040` subjects (`8` total dev subjects, keeping `>= 18` untouched for independent confirmation; `~15 GB` new transfer, `~28 GB` additional storage, `~8` CPU-core-hours, `~0.3` A6000 GPU-hours, `0` new checkpoints, no NeuroPlatonic training).
   - Run `N=8` LOSO + within-subject + `N1` incremental EEG controls + native unpooled temporal readout comparisons (`global` vs `bins16` vs `hrf` vs `hamming`) before deciding on Direction A method implementation (`GO-A` / `NO-GO`).
