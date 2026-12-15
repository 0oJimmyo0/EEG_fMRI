# MM-4A Execution Report — OpenNeuro `ds002725` Acquisition and Root-Cause Diagnostics

**Date:** 2026-12-15 (America/Chicago)  
**Worktree & Branch:** `.work/acmmm-mm11`, branch `codex/acmmm-mm11`  
**Status:** EXECUTED (Technical Gates 1–5 PASS; Diagnostics A–C executed and independently verified; progression to NeuroPlatonic training NOT triggered)

---

## A. Repository and Authorization State
- Approved working directory: `.work/acmmm-mm11` on branch `codex/acmmm-mm11` (starting HEAD `d1277c0c8b1fe8c7c0ecd908586ce898ae9d18f8`).
- Governing policy files (`AGENTS.md`, `pilot/SELF_AUDIT_PROTOCOL.md`, `pilot/BASELINE_FIDELITY_GATE.md`) and permanent records (`RESEARCH_DIRECTION_CHECKLIST.md`, `DATA_STORAGE_LEDGER.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`, `HANDOFF.md`) updated for MM-4A.
- Scope boundaries respected: no main-worktree, ICME, ICML, locked NeuroBOLT, or reserved NATVIEW participant access; no CineBrain/`ds003768` acquisition; no new pretrained checkpoints; no NeuroPlatonic training; 18 remaining `ds002725` participants preserved untouched.
- Environment: verified `venv-nifti` Python 3.11.4 (NumPy 2.4.2, SciPy 1.17.0, nibabel 5.3.2, MNE 1.12.1, PyTorch 2.12.1) + cluster `fsl/6.0.7.20` and `ants/2.6.5` (invoked with `--export=NONE` to bypass cluster Lmod `check_vm` login-env conflict).

## B. Acquisition Receipt and File Identities
- Dataset: OpenNeuro `ds002725` v1.0.0 (`classicalMusic`), private allowlist SHA-256 `dd1809d9eea1995a27da5d42b4d198ee007d33426b8c9f6fe1c976f026195fac`.
- Participants: `sub-01`, `sub-02`, `sub-04` (deterministic metadata selection).
- Exact objects acquired directly on ACCRE over TLS: **27/27 objects**, **`1,070,814,953` apparent bytes** (`1.3 GiB` allocated), `27/27` `etag_md5_match=True`, all local SHA-256 digests recorded in private receipt `mm4a_acquisition_receipt_private.json`.

## C. Actual Synchronization Decision for Each Run (Gate 1)
- Event sidecars (`eeg/*_events.tsv` and `func/*_events.tsv` identical per run) separate `trial_type == 10` (direct scanner `TTL`, `n = 930`, exact `2.000 s` spacing, `1,858 s` first-to-last timestamp span, `1,860 s` scan duration) from `trial_type == 47` (`TTL-relay`, free-running paradigm timer starting at `0.001 s` with `958 / 950 / 952` events) and `768` (music trial markers, `12` per run).
- Physical steady-state reconciliation (via single-modality MR physics + EEG gradient-burst envelope; zero cross-modal similarity tuning):
  - `sub-01`: BOLD `[64, 64, 37, 930]`, `TR = 2.0 s`, `TTL10` `30.675–1888.675 s`, initial RMS diffs `[17.113, 19.872, 20.542, 20.482]` -> **`dummy_offset = 0`** (`vol[j] <-> ttl10[j]`).
  - `sub-02`: BOLD `[64, 64, 37, 934]`, `TR = 2.0 s`, `TTL10` `15.680–1873.680 s`, initial RMS diffs `[42.547, 39.517, 33.012, 27.259 | 17.815]` -> **`dummy_offset = 4`** (`vol[4+j] <-> ttl10[j]`).
  - `sub-04`: BOLD `[64, 64, 37, 934]`, `TR = 2.0 s`, `TTL10` `16.262–1874.262 s`, initial RMS diffs `[77.075, 45.499, 51.637, 43.912 | 20.940]` -> **`dummy_offset = 4`** (`vol[4+j] <-> ttl10[j]`).

## D. EEG Preprocessing and Artifact Assessment (Gate 2)
- All 3 runs: `1000 Hz`, `47` EDF channels (`FCz` reference), all 19 canonical CBraMod 10-20 channels (`FP1..PZ`, `T7/T8/P7/P8 -> T3/T4/T5/T6`) finite and present; raw Volts converted to µV (`* 1e6`) once.
- Preprocessing: zero-phase FIR bandpass `0.3–75 Hz` + `50 Hz` notch + anti-aliased polyphase resampling `1000 Hz -> 200 Hz` (`resample_poly(1, 5)`); CBraMod inputs scaled `/ 100.0` per official `pretrain_trainer.py` / `isruc_dataset.py` (`PatchEmbedding.spectral_proj` has no internal normalization).
- Post-filter `0.3–75 Hz + 50 Hz` EEG QA (`sub-01 / sub-02 / sub-04`): median channel std `34.3 / 25.7 / 33.6 µV`, 99th-percentile window abs `347.1 / 95.9 / 168.0 µV`, max `|corr(bandpower, ECG)|` `0.443 / 0.466 / 0.343`. Auxiliary channels (`ECG`, `ft_valance`, `ft_arousal`, `ft_x`, `ft_y`) retained separately as nuisance/control regressors (`n_unique` 8–31 for FEELTRACE step trajectories).

## E. FSL Preprocessing Runtime and Registration QA (Gate 3)
- Pipeline (`fsl/6.0.7.20`): drop verified pre-TTL dummy scans (`fslroi`), 6-DOF `mcflirt -spline_final`, `bet`, `epi_reg` BBR, `flirt + fnirt` (`T1_2_MNI152_2mm`), single-step 4-way parallel `applywarp --interp=spline`, and chunked ANTsPy `A3` warp to `MNI152NLin2009cAsym 2 mm`. Note: slice-timing (`BOLD_slice_code = 0`, `BOLD_slice_duration = 0.0`) and susceptibility distortion correction (no fieldmap acquired) were not performed.
- `sub-01` profiled first before running `sub-02` and `sub-04`:
  - `sub-01` successful QA job `15378632` (`00:12:52` elapsed, `10.42 GB` MaxRSS); `sub-02` `15378640` (`00:30:15`, `50:38` CPU, `12.37 GB` MaxRSS, peak `1.3G`, post-cleanup `work=57M`); `sub-04` `15378641` (`00:29:52`, `46:37` CPU, `12.81 GB` MaxRSS, peak `1.3G`, post-cleanup `work=58M`).
  - Motion & spatial alignment (`sub-01 / sub-02 / sub-04`): `mcflirt` abs mean RMS `2.2838 / 2.2644 / 1.3906 mm`, rel mean RMS `0.1679 / 0.1209 / 0.1170 mm`; MNI brain mask Dice `0.9252 / 0.9030 / 0.9161`; `bold_out_vs_in_mean_ratio` `0.0660 / 0.0742 / 0.0656`.

## F. Exact Atlas Identity and Coverage (Gate 4)
- Resolved historical 450-ROI contract: ACM MM uses **Tian-S3 (1..50) + Schaefer-400 (1..400)** from `MM_2F_spatial_assets.json` (DiFuMo-450 was used only in NeuroBOLT 64-ROI records).
- Observed-support masking (zero-fill excluded): `sub-01 / sub-02 / sub-04` observed mask coverage `1.0000 / 0.99998 / 0.99990`, **min parcel coverage `1.0000 / 1.0000 / 1.0000` (`0/450` parcels `< 99%`)**, min parcel voxel count `42`, all `450 x 930` ROI time series finite and nonconstant.

## G. Actual Eligible Participants and Galleries (Gate 5)
- All 3 development participants passed Gates 1–4.
- Frozen gallery (`MM_4A_PRE_SCORE_PROTOCOL_FREEZE.md`): interior steady-state starts `starts = (20, 40, ..., 880)` -> **`K = 44` disjoint 40-s windows per subject** (`40–1800 s`, leaving `40 s` leading and `60 s` trailing margin).
- Participant-disjoint LOSO evaluation: `2` training subjects (`88` pairs) -> `1` held-out subject (`44` pairs); exact uniform chance MRR = `H_44 / 44 = 0.0994`; `43` nonzero cyclic shifts + `21` even-block (`80-s`) shifts.

## H. Diagnostic A Results and Nuisance Controls
- **Controls passed:**
  - Planted positive control (`K=44`, 3 roles): Ridge `1.0000`, RRR-4 `1.0000`, CCA-4 `1.0000`, CKA `0.9910`.
  - Within-modality lag-1 autocorrelation (`sub-01 / sub-02 / sub-04`): `EEG bp+cov` `0.340 / 0.396 / 0.558`; `ROI-450 lag0` `0.827 / 0.811 / 0.636`.
- **Unresidualized `EEG -> ROI-450`:**
  - Linear CKA: `0.4432` (`+0.1976` vs shifts) at `lag0` and `0.4463` (`+0.1968`) at `lag4s` for `log_band_power_plus_covariance`; `0.4499–0.4547` for `log_band_power`; `0.3792–0.3820` for `log_covariance`.
  - LOSO MRR (`chance = 0.0994`): `log_band_power_plus_covariance` Ridge `0.1090 (lag0) / 0.1042 (lag4s) / 0.1017 (lag6s)`, RRR-4 `0.1137 / 0.1102 / 0.1035`, CCA-4 `0.0972 / 0.0966 / 0.0949`; `log_covariance` Ridge `0.1131 (lag4s)`.
- **Nuisance & stimulus controls (Ridge MRR / CKA):**
  - `Motion -> ROI-450`: CKA **`0.4876 (+0.2751)`** (`lag0`), **`0.4941 (+0.2788)`** (`lag4s`), Ridge MRR `0.1039 / 0.1048`.
  - `TrialTiming -> ROI-450`: Ridge MRR **`0.1263` (`lag0`) / `0.1252` (`lag4s`)**.
  - `FEELTRACE -> ROI-450`: Ridge MRR **`0.1187` (`lag0`) / `0.1160` (`lag4s`)**, CKA `0.1644–0.1727`.
  - `ECG -> ROI-450`: Ridge MRR `0.0984 / 0.1013`, CKA `0.2744–0.2818`.
  - `EEG_bp_cov -> Nuisance`: `ECG` Ridge MRR **`0.1271`** (`CKA 0.2298`), `Motion` CKA **`0.4404 (+0.1225)`** (MRR `0.1058`), `FEELTRACE` MRR `0.1154` (`CKA 0.1542`).
- **`AllNuisance`-residualized `EEG_bp_cov -> ROI-450` (train-only regression):**
  - `lag0`: Ridge `0.0985` (`null 0.0994`), RRR-4 `0.0991`, CCA-4 `0.1042`.
  - `lag4s`: Ridge `0.0978`, RRR-4 `0.1003`, CCA-4 `0.1084` (`exceed_fraction 0.775`).

## I. Diagnostic B Factorial Results
Executed on NVIDIA RTX A6000 (`15378728`, `59.64 s` active, peak `650 MB` allocated; CBraMod `repeat_max_diff = 0.0`, SwiFT batch-one `repeat_max_diff = 0.0`; `SwiFT` & `CBraMod` random controls seeded `20261215`):
- Selected `lag0` / `lag4s` LOSO Ridge & RRR-4 MRR (vs `0.0994` chance; all unresidualized):
  - `Conv_bp_cov -> ROI-450`: Ridge `0.1090 / 0.1042`, RRR-4 `0.1137 / 0.1102` (`CKA 0.4432 / 0.4463`).
  - `Conv_bp_cov -> SwiFT_pretrained`: Ridge `0.1124 / 0.1147`, RRR-4 `0.1094 / 0.1102` (`CKA 0.4497 / 0.4537`).
  - `Conv_bp_cov -> SwiFT_random`: Ridge `0.1056 / 0.1145`, RRR-4 `0.1104 / 0.1094` (`CKA 0.4974 / 0.4970`).
  - `CB_pretrained_enc_centered -> ROI-450`: Ridge `0.1014 / 0.1125`, RRR-4 `0.0976 / 0.0956` (`CKA 0.3629 / 0.3660`).
  - `CB_pretrained_enc_centered -> SwiFT_pretrained`: Ridge `0.1045 / 0.1019`, RRR-4 `0.1034 / 0.1018` (`CKA 0.3961 / 0.4014`).
  - `CB_pretrained_enc_centered -> SwiFT_random`: Ridge `0.1017 / 0.1050`, RRR-4 `0.1142 / 0.1126`.
  - Random CBraMod (`CB_random_enc_centered -> ROI-450 / SwiFT_pretrained`): Ridge `0.0959–0.1001`, RRR-4 `0.0913–0.0938`.
- **Finding:** Neither frozen foundation encoder improves cross-subject retrieval over conventional EEG/ROI features or `SwiFT_random`.

## J. Diagnostic C Encoder-vs-Projection Results
- Same-forward parity check passed (`cb_enc_vs_identity_max_diff = 0.0`, `cb_proj_vs_full_max_diff = 0.0`).
- `CB_pretrained_enc_centered` vs `CB_pretrained_proj_centered`:
  - vs `ROI-450` (`lag0 / lag4s` Ridge): `enc` `0.1014 / 0.1125` vs `proj` `0.1077 / 0.1078`.
  - vs `SwiFT_pretrained` (`lag0 / lag4s` Ridge): `enc` `0.1045 / 0.1019` vs `proj` `0.1211 / 0.1127`.
  - Random controls (`CB_random_enc_centered` vs `CB_random_proj_centered` -> `SwiFT_pretrained` `lag0` Ridge): `0.0995` vs `0.1094`.
- **Finding:** Removing `proj_out` (`nn.Identity()`) does not rescue LOSO retrieval; the `proj_out` difference in MM-3A was a genuine contract bug but **not** the primary alignment bottleneck.

## K. Prespecified Temporal Diagnostic Results
- `centered` (`30 s`) vs `two_context` (`30 + 30 s` uniform mean) and `lag0` (`0 s`) vs `lag4s` (`+4 s`):
  - `CB_pretrained_enc_two_context -> ROI-450` (`lag0 / lag4s` Ridge): `0.1002 / 0.1086` (vs `centered` `0.1014 / 0.1125`).
  - `CB_pretrained_enc_two_context -> SwiFT_pretrained` (`lag0 / lag4s` Ridge): `0.1014 / 0.0996` (vs `centered` `0.1045 / 0.1019`).
  - No reproducible gain from 60-s uniform context averaging or `+4 s` shift at 40-s window granularity.

## L. Evidence-Based Attribution of the Main Research Bottleneck
1. **Dataset-specific limitations — RULED OUT as primary blocker on `ds002725`:** Clean 19-channel EEG, exact `n=930` `TTL10` sync, `dummy_offset` resolved (`0/4/4`), 100% 450-ROI support, `K=44` disjoint windows.
2. **CBraMod representation-readout (`proj_out`) bug — RULED OUT as primary blocker:** `proj_out = nn.Identity()` performs similarly to or slightly below `proj_out` in LOSO and remains near chance.
3. **Primary bottlenecks identified jointly:**
   - **Experimental-design / sample-regime limitation:** 3-subject LOSO provides only `N = 88` training pairs across `285–768`-D feature spaces, and has not yet separated cross-subject anatomical/spectral heterogeneity from within-subject predictability.
   - **Fundamental physiological observability & global-pooling limitation:** In passive music listening, slow/global 40-s representations are dominated by shared nuisance variance (`Motion`, `ECG`, `FEELTRACE`, `TrialTiming`), and regressing out `AllNuisance` collapses Ridge/RRR-4 LOSO MRR to chance (`0.0978–0.1003`).
4. **Foundation encoders & alignment:** Frozen CBraMod and SwiFT global means do not outperform conventional features or random controls under this regime; complex alignment architectures or NeuroPlatonic training are **not yet justified**.

## M. Updated Permanent Direction A/B/C Checklist
Updated in `acmmm/planning/RESEARCH_DIRECTION_CHECKLIST.md`: Direction A remains primary (`A1–A5` updated to `PARTIAL` / `PASS for baselines`, `A6–A12` `NOT STARTED`); Directions B and C remain `DEFERRED` (`B1/B4/B6`, `C1/C3` updated with MM-4A evidence).

## N. Updated Storage Ledger and Resource Accounting
Updated in `acmmm/planning/DATA_STORAGE_LEDGER.md`.
- **Transfer:** `1,070,814,953` B (cap `5,000,000,000` B).
- **Storage:** `ds002725-mm4a` steady `7.4 GiB` (`6,335,298,495` B apparent; peak `< 9.0 GiB` additional vs `15 GB` cap); `accre_storage` `/data/neurogroup` `24.0 / 25.5 TiB`.
- **Slurm accounting (`sacct` across all 8 jobs, including failed/OOM/cancelled):**
  - `15376298` (`FAILED`, 4s, 4c), `15376301` (`CANCELLED`, 3322s, 4c), `15378483` (`OOM`, 1219s, 4c), `15378627` (`FAILED`, 22s, 2c), `15378632` (`COMPLETED`, 772s, 2c), `15378640` (`COMPLETED`, 1815s, 4c), `15378641` (`COMPLETED`, 1792s, 4c), `15378728` (`COMPLETED`, 74s, 2c, 1× A6000).
  - **Total allocated CPU time:** `34,344` CPU-core-s = **`9.5400` CPU-core-hours** (cap `24 h`).
  - **Total allocated A6000 GPU time:** `74` s = **`0.02056` GPU-hours** (cap `1.0 h`).

## O. Independent Numerical Verification and Tests
- `acmmm/qa/mm4a_independent_verify.py`: **`INDEPENDENT_REPLAY_PASS: checks=252, max_abs_error=0.000e+00`**.
- Unit test suite (`venv-nifti/bin/python -m unittest discover -s acmmm/tests`): re-run after all edits (including new `_safe_rrr4_scores` `gesvd` fallback and synthetic `run_diagnostic_a` tests in `test_mm4a_diagnostics.py`); exact count recorded in commit/final summary.

## P. Exact Next Scientific Experiment
Execute a **zero-download MM-4B diagnostic** on the existing cached `ds002725` derived arrays to test **within-subject contiguous-block CV vs LOSO** and **sub-40-s / temporal-token readouts vs 40-s global pooling** after `AllNuisance` residualization, isolating whether exploitable neural correspondence exists within individuals before requesting any cohort expansion or starting Direction A training.

## Q. Local Commit and GitHub Synchronization Status
Committed locally on `codex/acmmm-mm11`; remote push attempted non-interactively and status recorded honestly in final handoff.
