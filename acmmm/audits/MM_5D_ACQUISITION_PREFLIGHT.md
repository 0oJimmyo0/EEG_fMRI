# MM-5D Resource & Acquisition Preflight (Metadata-Only)

- **Date:** 2026-12-16
- **Dataset:** OpenNeuro `ds006040` v1.0.2 (`CC0`, GitHub tree `70db5b19189043462a46772e814d70d252e8844d`)
- **Status:** **PREFLIGHT COMPLETE — ZERO NEW DOWNLOADS EXECUTED**

## 1. Proposed Participant & File Manifest (`sub-010..sub-017`)
- **Selected Participants (`8`):** `sub-010`, `sub-011`, `sub-012`, `sub-013`, `sub-014`, `sub-015`, `sub-016`, `sub-017` (deterministic ascending IDs; `sub-018..sub-029` remain sealed).
- **Per-Subject Files (`44` objects/subject = `352` objects total, `0` missing in pinned tree):**
  - `func` (`28` objects/subject): `sub-XXX/func/*_{GRAD,IMGRAD}_run-{1,2}_bold.json` + `derivatives/sub-XXX/func/*_{GRAD,IMGRAD}_run-{1,2}_{desc-confounds_timeseries.{tsv,json},space-MNI152NLin2009cAsym_desc-brain_mask.{nii.gz,json},space-MNI152NLin2009cAsym_desc-preproc_bold.{nii.gz,json}}`.
  - `eeg` (`16` objects/subject): `sub-XXX/eeg/*_{GRADON,IMGRADON}_run-{1,2}_eeg.json` + `derivatives/sub-XXX/eeg/*_{GRADON,IMGRADON}_run-{1,2}_desc-anc0qrsrm_eeg.{set,fdt,json}`.

## 2. Resource Budget & Quota Headroom
- **Estimated Download Size:** `~19.5 GB` (`~2.44 GB`/subject, extrapolated from verified `MM-5C` `6`-subject transfer of `14,638,309,536` B; proposed cap `<= 22.0 GB`).
- **Estimated Persistent + Peak Temporary Storage:** `~36.0 GB` (raw `~19.5 GB` + derived CPU/ROI/3-seed CBraMod token caches `~16.5 GB`; proposed cap `<= 45.0 GB`).
- **Compute Requirements:** `~3.5` CPU-core-hours (`prep` + `eval` + `replay`; proposed cap `<= 8` CPU-core-hours) and `~0.15` A6000 GPU-hours (for `CB_pre_enc`, `CB_pre_proj`, and `3`-seed `CB_rand_enc` extraction using existing verified checkpoint `0792cb80...`; proposed cap `<= 0.5` GPUh).
- **Checkpoints & Dependencies:** `0` new checkpoints (`0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178` reused), `0` new packages (`venv-nifti` reused).
- **Quota Headroom (`accre_storage` @ `2026-12-16 23:43:07`):** `/data/neurogroup` `24.2 TiB / 25.5 TiB` (`1.3 TiB ≈ 1,430 GB` free — >30× proposed peak storage).
