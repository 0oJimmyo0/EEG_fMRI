# ICME-R8 Spatial Registration Audit

**Scope:** ds002739 mean-EPI-to-MNI registration on existing three exposed pilots (6 runs) and MULTI-CLARID pilot motion correction / EPI-to-T1 / T1-to-MNI registration (3 pilots), using task-local SimpleITK 2.5.7, existing nilearn MNI152 template data and existing DiFuMo-64 2mm maps. No EEG-based registration optimization, model fitting or prediction. Raw and QC images remain private outside Git.

## Frozen pipeline and versioned repairs

- Frozen implementation: SimpleITK image registration (Mattes mutual information 50 bins, random 20% sampling seed, linear interpolation, multi-resolution), not header-affine resampling. ds002739 uses rigid + affine + B-spline on mean EPI vs MNI152 2mm template; MULTI uses volume-0-referenced rigid motion correction (correlation), EPI-to-T1 rigid+affine MI, T1-to-MNI rigid+affine+B-spline MI, and DiFuMo-64 extraction with NiftiMapsMasker (allow_overlap=True, standardize=False, detrend=False).

- Versioned repairs: (1) SimpleITK 2.6.0 pin changed to 2.5.7 for Python 3.9 compatibility (verified wheel, API/version checked); (2) B-spline LBFGSB limited to 5 iterations after 100-iteration coarse-grid fit produced implausible 65.5 mm displacement despite high Dice/coverage (all QC thresholds unchanged); (3) SimpleITK registration threads pinned to 1 after multi-thread random sampling caused non-deterministic affine local optima (verified repeat determinism); rotation plausibility computed by polar decomposition; resample keyword fixed; (4) public-safety alias redaction in manifest. Failed attempts preserved privately and counted (11).

- Synthetic pre-processing tests: **12 / 0 failures** (`R8_REGISTRATION_SYNTHETIC_TEST_REPORT.json`) covering NIfTI RAS/LPS orientation, SimpleITK resample direction, linear interpolation, sequential/composite transform order, rigid/affine API, B-spline initializer, atlas grid and DiFuMo masker recovery.

## ds002739 T1map anatomical investigation

- Payload T1map headers: 192×256×256, 1.0 mm isotropic, LAS, qform/sform code 1 (native/scanner anatomical), finite int16 values 0–~985; quantitative T1-map contrast rather than standard skull-stripped T1w. All 3 T1maps verified against official MD5/SHA-256. They provide no embedded MNI transform and were not required because direct mean-EPI-to-MNI intensity registration was executed; used for anatomical context only. Released BOLD remains native oblique 70×70×32×771, 3.0×3.0×3.3 mm, xform codes 1/1.

## ds002739 registration results

| Pilot | Run | NMI identity→affine→final | Brain Dice | Affine det | Polar rotation (deg) | Translation (mm) | B-spline max disp (mm) | B-spline Jac min | Atlas coverage median/min | QC |
|---|---|---|---|---|---|---|---|---|---|---|
| ds002739_pilot_A | 01 | 0.1923→0.3323→0.3539 | 0.9367 | 0.856 | 22.52 | 25.03 | 15.86 | 0.811 | 0.998/0.492 | PASS |
| ds002739_pilot_A | 02 | 0.1886→0.3315→0.3493 | 0.9250 | 0.860 | 21.32 | 26.66 | 9.98 | 0.865 | 0.997/0.485 | PASS |
| ds002739_pilot_B | 01 | 0.1754→0.3365→0.3533 | 0.9337 | 0.834 | 9.90 | 29.07 | 9.06 | 0.892 | 0.999/0.621 | PASS |
| ds002739_pilot_B | 02 | 0.1714→0.3374→0.3553 | 0.9333 | 0.824 | 8.77 | 29.74 | 8.78 | 0.902 | 0.998/0.626 | PASS |
| ds002739_pilot_C | 01 | 0.1532→0.3514→0.3607 | 0.9463 | 0.771 | 12.59 | 31.73 | 6.73 | 0.881 | 0.997/0.549 | PASS |
| ds002739_pilot_C | 02 | 0.1535→0.3503→0.3596 | 0.9490 | 0.765 | 13.03 | 31.80 | 8.01 | 0.884 | 0.998/0.648 | PASS |

- ds002739 spatial registration pass count: **6/6** runs. Private overlays and transform dictionaries saved under private outputs; public summary `R8_DS002739_REGISTRATION_SUMMARY.json`.

## MULTI-CLARID registration and timing limitations

| Pilot | Motion pass (max rot/trans mm; no-degradation fraction) | EPI→T1 NMI/Dice/pass | T1→MNI NMI/Dice/pass | Composite point check | Atlas coverage median/min | Overall |
|---|---|---|---|---|---|---|
| multiclarid_pilot_A | True (1.00/0.29 mm; 1.000) | 0.1942/0.6535/True | 0.2601/0.8254/True | True | 1.000/0.993 | PASS |
| multiclarid_pilot_B | True (1.21/0.42 mm; 1.000) | 0.2090/0.7063/True | 0.2568/0.7816/True | True | 1.000/1.000 | PASS |
| multiclarid_pilot_C | True (0.96/1.00 mm; 1.000) | 0.1927/0.6239/True | 0.2603/0.8357/True | True | 1.000/1.000 | PASS |

- MULTI-CLARID registration pass count: **3/3** pilot datasets. Slice timing is present for 37 slices (0–1.946 s) in all pilots; no fieldmaps are in the release, so susceptibility distortion is NOT corrected and remains a declared limitation. Rigid motion parameters from registration plus existing BOLD events/JSON are available for future nuisance modeling; no nuisance regression or predictive model was fitted. Private overlays saved. Physical dummy-volume timing and undocumented reference/preprocessing parameters remain separate R8 Task 4 limitations; they are not repaired by spatial registration.

