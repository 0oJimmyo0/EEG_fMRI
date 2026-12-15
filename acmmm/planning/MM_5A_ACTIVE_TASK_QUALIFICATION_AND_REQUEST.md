# MM-5A Active-Task Qualification & Bounded MM-5B Pilot Request

**Date:** 2026-12-15 (America/Chicago)  
**Worktree & Branch:** `.work/acmmm-mm11`, branch `codex/acmmm-mm11`  
**Status:** QUALIFICATION COMPLETE; AWAITING CREDENTIALS/MANIFEST & SCOPED MM-5B EXECUTION APPROVAL

---

## 1. ATR (`atr-EfP-2025`) Access & Protocol Qualification
- **Official sources:** Tsutsumi, Kishi, et al. (*Scientific Data* 2026, `10.1038/s41597-026-06734-1`); provider portal `https://bicr.atr.jp/dbi/download/dataset-of-eeg-fmri-with-cwl/`; DUA PDF `tsutsumi_kishi_etal_Data-Usage-Agreement-updated-on-2026-02-05.pdf`.
- **Access & compliance requirements:** Non-commercial research only; signed DUA, human-subjects training proof, named collaborators, coauthorship/acknowledgment compliance, and data-security compliance (no restricted signals/credentials transmitted externally). Researcher confirmed permission has been obtained (`2026-12-15`); repository download credentials/URL must be supplied locally before MM-5B transfer.
- **Cohort & hardware:** 39 participants across inside-scanner and outside-scanner sessions (`ses-1`, `ses-2`), Brain Products 63-ch EEG + 1-ch ECG + **4-ch Carbon Wire Loops (CWLs)**, two 3T Siemens scanners:
  - **Prisma (prioritized homogeneous protocol):** `TR = 0.8 s`, 64-ch head coil.
  - **Verio (excluded from initial cohort):** `TR = 2.5 s`, 12-ch head coil.
- **Tasks & native foundation-model context arithmetic:**
  - **N-back (`0-back` vs `2-back`) — PRIMARY ENDPOINT:** Single-digit stimuli (`0–9` / `1–9`), 2 blocks per condition per recording, `60` trials × `1,500 ms` (`10 ms` pre + `500 ms` stim + `990 ms` post) = **`90.0 s` per condition block**, plus `40 s` pre-task and `30 s` post-task fixation.
    - **CBraMod (`30.0 s`):** Fits **3 disjoint 30-s windows** inside each 90-s condition block (`~6` per condition per run, `~12` per session) without crossing block boundaries.
    - **SwiFT (`20` frames at Prisma `TR = 0.8 s` = `16.0 s`):** Fits **5 disjoint 16-s windows** inside each 90-s block (`16.0 s` SwiFT window centered/HRF-lagged inside each `30.0 s` CBraMod window).
  - **Visual oddball — SECONDARY POSITIVE CONTROL:** `250` trials × `1,300 ms` (`325 s`/run; `80%` standard circles, `20%` target stars). Rapid overlapping HRFs prevent isolating single-trial 30-s windows; used for ERP/GLM positive controls only.

## 2. Public Reserve Verification (`ds000116`)
- Verified via `OpenNeuroDatasets/ds000116` API & `https://legacy.openfmri.org/dataset/ds000116/`:
  - Modern OpenNeuro `ds000116` `sub-01` contains only `['anat', 'func']` (no `eeg/`).
  - Legacy `ds000116_R1.0.0_raw.tgz` returned HTTP 404; legacy page links only monolithic `ds000116_R2.0.0_raw.tgz`.
  - Uses custom 43-bipolar-pair cap (`34` re-referenced channels, not 19-ch 10-20) and `TR = 2.0 s` oddball-only runs.
  - **Role:** Retained only as a secondary public fallback if ATR transfer is blocked; `ds003768` retained as functional-state reserve.

## 3. Mandatory Positive Controls & Foundation Token-Cache Contract
- **Authoritative EEG & CWL pathway:** Recover author-linked ATR MATLAB/Python CWL + autoreject scripts; verify raw units, sampling rate, 19 canonical 10-20 channels, scanner trigger sync, GA/BCG/CWL regression, and retain **CWL signals strictly as nuisance/artifact controls** (never neural features).
- **Conventional positive controls (before foundation models):**
  - EEG: `log_band_power`, `log_covariance`, `bp+cov`, plus oddball ERP P300 / N-back load contrast.
  - fMRI: `ROI-450` (Tian-S3 + Schaefer-400, `fsl/6.0.7.20`), task-GLM contrast (`2-back > 0-back`, `target > standard`), motion + CWL + ECG nuisance references.
- **Unpooled foundation token preservation (`acmmm/qa/mm5a_token_contract.py`):**
  - Save native **CBraMod `[N, 19, 30, 200]`** (`enc` and `proj` tagged separately) and **SwiFT `[N, 288, 2, 2, 2, 20]`** (batch-one inference, `float32`/`float16`), alongside `global_avg`, `ordered_bins` (with train-only PCA), `hrf_or_task_weighted`, and `hamming_control` readouts + matched random-backbone controls.
- **Evaluation validity (`ALIGNMENT_EVALUATION_VALIDITY.md`):** No `xy_both` residualization; strictly train-only fitting; full-pipeline cyclic/block nulls; separate Questions 1 (functional retention, balanced accuracy), 2 (cross-modal alignment), and 3 (within-condition multi-positive retrieval controlling task, timing, motor, and CWL artifacts).

## 4. Storage, Compute & Scoped MM-5B Pilot Request
- **Current `accre_storage` (2026-12-15 14:43:06):** `/data/neurogroup` = `24.0 TiB / 25.5 TiB` (`~1.5 TiB` lab headroom); User Home `40.7 / 186.3 GiB`; existing ACM MM store `~10.44 GiB` allocated.
- **Proposed MM-5B Technical Pilot (2 Prisma participants, N-back + oddball + T1w):**
  - Transfer ceiling: `<= 6.0 GB` (exact allowlist to be frozen from authorized ATR directory listing before download).
  - Peak simultaneous working storage: `<= 12.0 GB` (reusing existing `fsl/6.0.7.20`, `MM_2F` spatial assets, CBraMod & SwiFT checkpoints).
  - Compute ceilings: `<= 16` CPU-core-hours, `<= 0.5` A6000 GPUh, `0` new checkpoints, no NeuroPlatonic training.
- **Conditional Expansion Gate (MM-5C, 6–8 Prisma participants total, reserving >=10 Prisma subjects untouched):** Triggered only if 2-subject pilot passes synchronization, CWL-artifact QA, and conventional `0-back vs 2-back` positive controls (`balanced_acc > 0.65` in both modalities).
- **Decision Framework after Adequate Active-Task Cohort:** `GO-A` (predictive views), `GO-B` (temporal tokens/layers), `GO-C` (shared/private), `NO-GO` (reframe), or `BLOCKED`.
