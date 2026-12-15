# MM-4A Consolidated Acquisition & Execution Request

**Date:** 2026-12-15  
**Status:** PROPOSAL ONLY — AWAITING RESEARCHER APPROVAL  
**Worktree / Branch:** `.work/acmmm-mm11` / `codex/acmmm-mm11`  
**Private Allowlist SHA-256:** `dd1809d9eea1995a27da5d42b4d198ee007d33426b8c9f6fe1c976f026195fac` (27 objects, `1,070,814,953` bytes)

---

## 1. Requested Scope & Purpose

Authorize one bounded **MM-4A** development-only stage on **OpenNeuro `ds002725` v1.0.0** (`10.18112/openneuro.ds002725.v1.0.0`, CC0) to execute root-cause Diagnostics A, B, and C:

1. **Selective Acquisition:** 3 deterministically selected development participants × 1 `classicalMusic` run + `T1w` anatomical scan each (`27` objects, `1,070,814,953` expected bytes). All 18 remaining participants stay unacquired and preserved for independent evaluation.
2. **Synchronization & EEG Qualification (CPU):** Verify BOLD volume count vs. `n=930` direct scanner `TTL` (`trial_type=10`) pulses (and reconcile `TTL-relay` `trial_type=47` pre-scan triggers), inspect 1000 Hz 19-channel canonical montage (`FP1..PZ`), residual MR/cardiac/ocular artifacts, and freeze candidate eligibility (`K >= 20` disjoint 40-s contexts target).
3. **fMRI Preprocessing & Spatial Qualification (CPU):** Use cluster-installed **`fsl/6.0.7.20`** (`mcflirt` motion correction + 6-DOF motion nuisance parameters, `bet` brain extraction, `flirt`/`fnirt` T1w-to-MNI152 2-mm registration, single-step `applywarp` to MNI152 2-mm) + existing verified `MM_2F` atlases (`Tian-S3` + `Schaefer-400` 450-ROI observed-support extraction) + `mm2g_swift` 96³×20 volumetric preparation.
4. **Diagnostic A (CPU):** Conventional EEG (log band power, log covariance, combined) vs. 450-ROI BOLD using Ridge / RRR / regularized CCA, plus synthetic planted-signal, block/shift nulls, motion nuisance, and continuous FEELTRACE affect confound controls.
5. **Diagnostic B & C (GPU):** Batch-one frozen **SwiFT** (`contrastive_pretrained.ckpt`) and **CBraMod** (`pretrained_weights.pth`) + matched random-backbone controls, extracting **both** CBraMod `proj_out = nn.Identity()` encoder embeddings and original pretraining `proj_out` outputs in the same forward pass.

---

## 2. Resource Ceilings & Destination

- **Approved Private Storage Destination:** Dedicated subdirectory under the existing approved external ACM MM data store (`acmmm-data/ds002725-mm4a/`, outside Git worktrees).
- **ACCRE Quota Context (`accre_storage` 2026-12-15):** `/data/neurogroup` is at `24.0 TiB / 25.5 TiB` (`~1.5 TiB` group headroom remaining).
- **New Data Transfer Cap:** `<= 5,000,000,000` bytes (`~1.07 GB` expected for the 27-object allowlist).
- **Additional Peak Working Storage Cap:** `<= 15,000,000,000` bytes (`~10–12 GB` expected peak during FSL MNI registration, cleaning intermediate uncompressed 4D volumes after 2-mm MNI + 450-ROI + SwiFT input verification).
- **CPU Cap:** `<= 8` cores, `<= 4` elapsed job-hours, `<= 24` allocated CPU-core-hours.
- **GPU Cap:** `<= 1.0` aggregate A6000 GPU-hours (expected `<= 0.5` GPU-hours for 3-subject batch-one SwiFT + CBraMod extraction + random controls).
- **New Pretrained Checkpoints:** `0` (reuse existing verified CBraMod and SwiFT checkpoints).
- **Excluded:** No CineBrain, `ds003768`, reserved NATVIEW participants, locked NeuroBOLT participants, ICME/ICML changes, or NeuroPlatonic method training.
