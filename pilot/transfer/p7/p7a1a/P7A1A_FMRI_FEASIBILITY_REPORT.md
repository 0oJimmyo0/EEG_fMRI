# P7-A1a — fMRI Preprocessing Technical Feasibility Report

Status: **actual geometry/header/fieldmap technical checks complete; full real fMRI preprocessing NOT executed within authorized caps → feasibility PARTIAL (not a pass of full preprocessing).** Overall stage decision is **`TECHNICAL_NO_GO`** because independent hard EEG/channel/support failures exist. No real participant-level DiFuMo target time series, real ROI time series or EEG–BOLD association was generated or inspected.

## 1. Actual BOLD/T1w/fieldmap technical checks (all three pilot runs)

### BOLD NIfTI and JSON
| Run | Shape | Voxel zooms (mm) | dtype | qform/sform | Affine det | Nonfinite values | Intensity min/max/mean | Per-volume mean CV |
|---|---|---|---|---|---:|---:|---|---:|
| pilot_A | [80, 80, 35, 286] | [3.0, 3.0, 4.0, 2.0999999046325684] | int16 | 1/1 | -36.000008 | 0 | 0/2111/155.97 | 0.00410 |
| pilot_B | [80, 80, 35, 286] | [3.0, 3.0, 4.0, 2.0999999046325684] | int16 | 1/1 | -35.999999 | 0 | 0/2014/132.82 | 0.00508 |
| pilot_C | [80, 80, 35, 286] | [3.0, 3.0, 4.0, 2.0999999046325684] | int16 | 1/1 | -35.999996 | 0 | 0/2580/134.21 | 0.00492 |

All BOLD images: 4D `[80, 80, 35, 286]`, 286 volumes matching R128 count, JSON TR 2.1 s, 35 slice-timing entries, `PhaseEncodingDirection=j-`, `TotalReadoutTime=0.0387103 s`, `SeriesDescription=resting-pre-motor`, finite affines/determinants (~−36), no nonfinite values, first-volume zero fraction ~0.0126, per-volume mean CV ~0.004–0.005 (technical QC only; no motion correction was run). Finite affine matrices are kept private/unprinted except aggregates; orientation non-orthogonality max <6e-8.

### T1w structural
| Run | Shape | Voxel zooms (mm) | dtype | qform/sform | Affine det | Nonfinite values | Nonzero fraction | JSON TE (s) / TR (s) |
|---|---|---|---|---|---:|---:|---:|---|
| pilot_A | [192, 256, 256] | [0.9999980330467224, 1.0, 1.0] | int16 | 1/1 | 0.999998 | 0 | 0.763 | 0.00228 / 2.3 |
| pilot_B | [192, 256, 256] | [0.9999955892562866, 1.0, 1.0] | int16 | 1/1 | 0.999996 | 0 | 0.830 | 0.00228 / 2.3 |
| pilot_C | [192, 256, 256] | [0.9999973773956299, 1.0, 1.0] | int16 | 1/1 | 0.999997 | 0 | 0.840 | 0.00228 / 2.3 |

All T1w volumes are 3D `[192, 256, 256]` ~1 mm isotropic, affine finite/det ~1, no nonfinite values, nonzero coverage 0.763–0.840. Structural-to-functional registration was not executed.

### Fieldmap
| Run | Shape | Voxel zooms (mm) | dtype | Affine det | Nonfinite | Intensity min/max/mean | Negative/positive fraction | JSON EchoNumber | JSON EchoTime (s) |
|---|---|---|---|---|---:|---:|---|---:|---:|
| pilot_A | [80, 80, 35] | [3.0, 3.0, 4.000001907348633] | int16 | -36.000014 | 0 | -4096/4094/-154.51 | 0.556/0.431 | 2 | 0.00738 |
| pilot_B | [80, 80, 35] | [3.0, 3.0, 4.0] | int16 | -35.999999 | 0 | -4096/4094/91.95 | 0.436/0.551 | 2 | 0.00738 |
| pilot_C | [80, 80, 35] | [3.0, 3.0, 3.999995231628418] | int16 | -35.999953 | 0 | -4096/4094/39.42 | 0.456/0.530 | 2 | 0.00738 |

Fieldmap JSONs identify Siemens `gre_field_mapping`, EchoNumber **2**, EchoTime **7.38 ms**, TR 0.4 s, field strength 3 T, phase encoding `j-`; fieldmap NIfTI shape `[80,80,35]` and voxel sizes 3×3×4 mm match BOLD spatial grid, not T1w 1 mm. Single EchoNumber-2 magnitude/phase-Units-unlabeled image is present; JSON has no `Units` field and no accompanying phase-difference/B0 field map is documented. **SDC usability is not established from release metadata/NIfTI; distortion correction was not invented or executed.**

## 2. Pinned full preprocessing path and resource gap

- **Candidate path:** fMRIPrep **23.0.1** official BIDS App (FSL/ANTs/FreeSurfer-based); source authors' NeuroImage 2022 preprocessing used 1000 Functional Connectomes Project scripts with FSL/AFNI and is not commit-pinned, so it is not used as a runnable frozen implementation.
- **What was not run and why:** no task-local fMRIPrep/FSL/ANTs/FreeSurfer container or binaries exist in the isolated environment; fetching a container exceeds the authorized ≤2 GB source/dependency cap; full motion correction, BOLD–T1w registration, fieldmap/SDC qualification, confound extraction and real DiMo atlas/affine verification were therefore **not executed** within the authorized CPU envelope. This is recorded as **PARTIAL**, not silently simplified or claimed on real data.
- **Exact additional work required for future target generation:** (1) task-local pinned fMRIPrep/FSL container or explicitly approved equivalent with fresh source/dependency/storage/CPU caps; (2) fieldmap validation and SDC decision (including missing phase-difference/B0/units qualification); (3) full motion correction, registration, brain extraction/segmentation, confound extraction and QC; (4) real BOLD atlas/affine verification and real DiFuMo-64 extraction only at a separately authorized target-generation stage, never in P7-A1a.

## 3. Synthetic technical-semantics fixtures (authorized; no real BOLD)

- **Spatial transform:** nibabel/nilearn `resample_img` synthetic blob rotation `8°`, translation `[3.0, -2.0, 1.5]` mm; identity resample max absolute error `2.76e-8` (≤1e-6); blob centroid error `0.000575` voxel (≤1 voxel); finite nonsingular affine. PASS.
- **Ordered DiFuMo-64 extraction semantics:** official `nilearn.datasets.fetch_atlas_difumo(dimension=64, resolution_mm=2)` plus `NiftiMapsMasker` on a synthetic 4D volume with known ROI-index time courses; 64 maps, 64 ordered labels (first `1`, last `64`; label-order SHA-256 recorded in synthetic summary), extracted shape `[12, 64]`, synthetic ordered recovery relative error `9.04e-7` (≤1e-4), finite. No real participant BOLD data entered this extraction fixture. PASS. Official atlas files were fetched into the private source cache and hashed; no real target time series was produced.

## 4. Feasibility verdict

Actual NIfTI geometry/affine/volume/TR/coverage/fieldmap compatibility checks are complete and finite/pass basic technical checks for all three runs. Synthetic spatial transform and ordered DiFuMo-64 semantics pass. Full real fMRIPrep motion/registration/SDC preprocessing is **PARTIAL / not executed within caps**, with exact additional work above. Under the frozen decision rule this would cap a no-hard-failure case at `PARTIAL_TECHNICAL_QUALIFICATION`; because hard EEG/channel/support failures also occur, the stage decision is **`TECHNICAL_NO_GO`**.
