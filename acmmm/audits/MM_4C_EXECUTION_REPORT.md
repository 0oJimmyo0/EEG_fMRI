# MM-4C Execution Report — Functional Observability and Artifact-Controlled Alignment

**Date:** 2026-12-15 (America/Chicago)  
**Worktree & Branch:** `.work/acmmm-mm11`, branch `codex/acmmm-mm11`  
**Status:** EXECUTED (Zero-download, CPU-only; Decision **T** — Active-Task Qualification via ATR `atr-EfP-2025` DUA / `ds000116` reserve)

---

## A. Repository and Scope State
- Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`, starting HEAD `8d388cb6471b4f1cde7ac94c660281a9dbd85a9d`.
- Fresh zero-download scope receipt recorded (`mm4c_scope_receipt_private.json`): `0` B new participant signal acquisition, `0` new checkpoints, `0.0` GPUh, `<= 1 GB` additional working storage, `<= 8` CPU-core-hours. Remaining 18 `ds002725`, reserved NATVIEW, and locked NeuroBOLT participants unopened; no ICME/ICML changes.
- Prescore protocol frozen in [MM_4C_PRE_SCORE_PROTOCOL_FREEZE.md](file:///data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/audits/MM_4C_PRE_SCORE_PROTOCOL_FREEZE.md).
- Repository-local skills (`source-driven-development`, `verification-before-completion`, `systematic-debugging`) manually applied (automatic activation not claimed).

## B. Permanent Residualization-Validity Record
- Created [ALIGNMENT_EVALUATION_VALIDITY.md](file:///data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/planning/ALIGNMENT_EVALUATION_VALIDITY.md) documenting the MM-4B `xy_both` failure case, exact mathematical mechanism (`- Z_ev @ coef_x` and `- Z_ev @ coef_y` inducing shared evaluation-time $Z_{\text{ev}}$-indexed structure despite train-only fitting), and distinctions among train–test leakage, shared-transformation dependence, finite-sample regression artifacts, and conditioning on biological/behavioral variance.

## C. Synthetic Evaluation-Validity Results
- Preserved MM-4B pure-noise + real-`N3` audit:
  - `xy_both`: **`0.6558`** (`loso_44`) and **`0.9558`** (`within_22`).
  - `y_only`: **`0.1139`** (`loso_44`) and **`0.1635`** (`within_22`).
- Verified MM-4B/4C synthetic suite (`test_mm4b_diagnostics.py` + `test_mm4c_diagnostics.py`): independent noise, shared nuisance, shared signal, correlated signal+nuisance, planted functional observability (`loso_r > 0.90`), multi-positive `mAP`/`P@5` (`> 0.70`), and block-aware incremental ridge (`delta_r > 0.15`, reduced `MSE`).

## D. Available Functional Labels and Task Semantics (`ds002725`)
- Inspected `sub-01`, `sub-02`, `sub-04` `events.tsv`, `events.json`, and `feeltrace_nuisance` caches:
  - `trial_type == 768` (`12` events/run) marks generic trial starts only; **no musical stimulus IDs, condition labels, or audio features** are present.
  - Available continuous functional endpoints: `valence` (`ft_valance`, `col 0`, `22–32` unique 40-s window means/run) and `arousal` (`ft_arousal`, `col 1`, `23–31` unique means/run), collected continuously via a joystick (`ft_x`, `ft_y`, `Motor_cursor` `6-D`).

## E. Conventional and Foundation Functional-Observability Results (Task C, `alpha = 100.0`)
- **Shortcut references (`valence` / `arousal` `loso_r`, `within_r`):**
  - `Motor_cursor` (`ft_x, ft_y`): **`+0.9435 / +0.9503`** (`mse 0.2207 / 0.2081`), `within_r = +0.7284 / +0.6654`.
  - `N1_plus_Motor`: `+0.8604 / +0.8213`, `within_r = +0.5847 / +0.4676`.
  - `N1_tech`: `+0.1192 / -0.0017`, `within_r = +0.3217 / +0.2804`.
- **EEG (`valence` / `arousal` `loso_r`, `within_r`):**
  - `log_band_power` (`95-D`): `+0.3630 / +0.3753` (`ex = 0.91 / 0.86`), `within_r = +0.1571 / +0.1520`.
  - `Conv_bp_cov` (`285-D`): `+0.2148 / +0.3378`, `within_r = +0.0864 / +0.1570`.
  - `CB_pretrained_enc`: `+0.2301 / +0.2153`, `within_r = -0.1091 / -0.0017` (below `CB_random_enc`: `+0.3076 / +0.2854`).
  - `CB_pretrained_proj`: `+0.0384 / -0.0298`.
- **fMRI (`valence` / `arousal` `loso_r`, `within_r`):**
  - `ROI-450_lag0`: **`+0.6653 / +0.6061`** (`ex = 1.00 / 0.98`, `mse = 8.09 / 4.52`), `within_r = +0.1079 / +0.1452`.
  - `SwiFT_pretrained_lag0`: **`-0.0089 / +0.2442`** (`mse = 53.36 / 69.11`), `within_r = +0.0618 / -0.0511`.
  - `SwiFT_random_lag0`: `-0.0945 / +0.1287`.
- **Interpretation:** `ROI-450` LOSO `r = 0.61–0.67` (`mse > 4.5`, `within_r = 0.11–0.15`) reflects inter-subject/motor-scale shifts rather than strong within-run affective tracking; `SwiFT_pretrained` loses even this `ROI-450` signal (`mse > 53`).

## F. Functionally Grounded Affect Correspondence (Task D, `mAP` & `P@5`, chance `P@5 = 0.2500`)
- `Conv_bp_cov -> ROI-450_lag0`:
  - `N0`: `mAP = 0.3360` (`null = 0.3176`), `P@5 = 0.2654` (`null = 0.2516`).
  - `N1_tech_y_only`: `mAP = 0.3390` (`null = 0.3199`), `P@5 = 0.2631`.
  - `N1_plus_Motor_y_only`: `mAP = 0.3278` (`null = 0.3194`), `P@5 = 0.2587` (`null = 0.2518`).
- `CB_pretrained_enc -> SwiFT_pretrained_lag0`: `N0` `mAP = 0.3475`, `P@5 = 0.2815` -> `N1_tech_y_only` `P@5 = 0.2413` -> `N1_plus_Motor_y_only` `P@5 = 0.2124` (below chance).
- Shortcut baselines (`N0`): `Motor_cursor -> ROI-450` `mAP = 0.3726` (`P@5 = 0.2908`); `TrialTiming -> ROI-450` `mAP = 0.3624` (`P@5 = 0.3186`). Both exceed `EEG -> ROI-450`.

## G. `N1` Incremental EEG Diagnostic (Task E)
- **MM-4B `uniform_a100` (`lag0`) reproduced:** `loso_macro_nuis_r = +0.0823`, `both_r = +0.1133`, `delta_r = +0.0310`, **but `loso_macro_delta_mse = +1.0986` (MSE worsened)** and `within_delta_r = -0.0866`. Per-subject LOSO `delta_r`: `sub-01: +0.0762` (`delta_mse +2.010`), `sub-02: +0.1275` (`+2.274`), `sub-04: -0.1107` (`-0.988`).
- **Prespecified `block_aware_10_300` (`alpha_nuis=10.0, alpha_eeg=300.0`):** `loso_macro_delta_r` shrinks to **`+0.0176`** (`lag0`: `sub-01 +0.0040`, `sub-02 -0.0158`, `sub-04 +0.0646`; `delta_mse = -0.4904`) and `+0.0166` (`lag4s`). `within_delta_r` stabilizes to `+0.0395` (`lag0`) / `+0.0409` (`lag4s`).
- **Conclusion:** The MM-4B `N1` LOSO `delta_r = +0.0310` is **not** a consistent, generalizable improvement.

## H. ATR (`atr-EfP-2025`) Source and Selective Acquisition Qualification (Task F)
- Official sources: Nature *Scientific Data* (`10.1038/s41597-026-06734-1`) and ATR BICR (`https://bicr.atr.jp/dbi/download/dataset-of-eeg-fmri-with-cwl/`).
- Verified properties: **39 participants** (including traveling-subject subset on Siemens 3T Prisma fit 64-ch & Verio 12-ch); **fMRI `TR = 0.8 s`**; **63-ch EEG + 1-ch ECG + 4-ch Carbon Wire Loops (CWLs)** (Brain Products); tasks include **visual oddball**, **n-back (0-back & 2-back)**, and **resting state**, with author-linked MATLAB/Python CWL/autoreject preprocessing scripts.
- **Access & compatibility gaps requiring DUA before download:**
  1. Non-commercial research use only; requires submitting a signed **Data Usage Agreement (DUA)** via email to `dbi_db` at ATR BICR to obtain download credentials.
  2. Exact EEG sampling rate, 10-20 channel names, run durations, BIDS layout, and selective per-subject transfer bytes cannot be audited until DUA credentials are granted.
  3. At `TR = 0.8 s`, SwiFT's 20-frame window spans `16.0 s` vs CBraMod's `30.0 s` (requiring explicit temporal-support design or Direction B consideration).
- **Reserves retained:** OpenNeuro `ds000116` (public active-task oddball reserve) and `ds003768` (functional-state sleep reserve).

## I. Decision: **Decision T — Active-Task Qualification**
Passive continuous classical music (`ds002725`) lacks stimulus IDs/audio, is confounded by joystick motor ratings (`Motor_cursor r = 0.94–0.95`), fails to show robust within-run affect observability (`within_r = 0.11–0.15`), and yields no `N1`-or-`Motor`-controlled affective alignment above shortcut references. We select **Decision T** (active-task qualification via ATR `atr-EfP-2025`, with `ds000116` as public fallback if ATR DUA is delayed).

## J. Updated Direction A/B/C Checklist
Updated in [RESEARCH_DIRECTION_CHECKLIST.md](file:///data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/planning/RESEARCH_DIRECTION_CHECKLIST.md): Direction A remains primary with provisional refinement **Functionally grounded observability-aware predictive views** (not validated); Direction B explicitly records that unpooled foundation temporal-token readout remains untested; Direction C remains `DEFERRED`.

## K. Exact Next Executable Research Experiment
1. **Proposed (requires researcher DUA submission):** Submit the ATR `atr-EfP-2025` DUA to `dbi_db` (`https://bicr.atr.jp/dbi/download/dataset-of-eeg-fmri-with-cwl/`) to obtain repository credentials and perform a **metadata-only + 2-participant technical pilot qualification** (verifying EEG sampling rate, 19-ch CBraMod overlap, CWL channels, `TR = 0.8 s` SwiFT compatibility, run duration, and exact transfer/storage budget before any download).
2. **Public fallback (if ATR DUA is unavailable):** Qualify OpenNeuro `ds000116` (auditory/visual oddball simultaneous EEG–fMRI) metadata for a 2–3 participant technical pilot.

## L. Verification and Resource Accounting
- **Independent replay:** [mm4c_independent_verify.py](file:///data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/qa/mm4c_independent_verify.py) passed **`MM4C_INDEPENDENT_REPLAY_PASS: checks=2, max_abs_error=4.441e-16`**.
- **Unit tests:** `venv-nifti/bin/python -m unittest discover -s acmmm/tests` (includes 3 new MM-4C tests in [test_mm4c_diagnostics.py](file:///data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/tests/test_mm4c_diagnostics.py)) run after final edit.
- **Resources:** `0` B new transfer, `0` new checkpoints, `0.0` GPUh, `+34,653` apparent bytes (`34 KB` JSON; `ds002725-mm4a` total `6,335,635,724` B / `7.4 GiB`), `~9.7 s` local CPU (`~0.0027` CPUh vs `8.0` cap).

## M. Local Commit and GitHub Synchronization Status
Committed locally on `codex/acmmm-mm11`; push remains blocked unless GitHub HTTPS/SSH credentials are configured.
