# ICME-R8 ROI Extraction Verification

**Contract:** DiFuMo-64 2mm maps (`sha256 c16cd4d8…`), union mask any map>0, existing nilearn 0.12.0 `NiftiMapsMasker` with allow_overlap=True, standardize=False, standardize_confounds=True, detrend=False, high_variance_confounds=False, resampling_target='data'. Full aligned BOLD and extracted targets are private outside Git; only aggregate metrics and independent recomputation checks are public.

## Extraction results

| Dataset | Key | Target shape | Finite | Target std min/max | Zero-variance ROIs | Aligned file / target hashes match | QC |
|---|---|---|---|---|---|---|---|
| ds002739 | ds002739_pilot_A_run-01 | 771×64 | True | 2.131e+04/7.904e+04 | 0 | recorded | PASS |
| ds002739 | ds002739_pilot_A_run-02 | 771×64 | True | 2.582e+04/9.613e+04 | 0 | recorded | PASS |
| ds002739 | ds002739_pilot_B_run-01 | 771×64 | True | 3.818e+04/1.555e+05 | 0 | recorded | PASS |
| ds002739 | ds002739_pilot_B_run-02 | 771×64 | True | 4.239e+04/1.468e+05 | 0 | recorded | PASS |
| ds002739 | ds002739_pilot_C_run-01 | 771×64 | True | 4.074e+04/1.784e+05 | 0 | recorded | PASS |
| ds002739 | ds002739_pilot_C_run-02 | 771×64 | True | 4.634e+04/1.958e+05 | 0 | recorded | PASS |
| ds005795 | multiclarid_pilot_A | 300×64 | True | 2.396e+05/1.152e+06 | 0 | recorded | PASS |
| ds005795 | multiclarid_pilot_B | 300×64 | True | 1.585e+05/9.967e+05 | 0 | recorded | PASS |
| ds005795 | multiclarid_pilot_C | 300×64 | True | 1.858e+05/1.095e+06 | 0 | recorded | PASS |

## Independent recomputation

- Direct independent least-squares decoder `pinv(M_mask) @ Y_mask` computed from the saved aligned private BOLD arrays and the pinned DiFuMo maps; independent of the masker transform path; mask union voxels = 131238.

| Dataset | Key | Status | Max abs diff | Relative Frobenius diff |
|---|---|---|---|---|
| ds002739 | ds002739_pilot_A_run-01 | verified | 1.715e+03 | 1.113e-05 |
| ds002739 | ds002739_pilot_A_run-02 | verified | 1.669e+03 | 1.138e-05 |
| ds002739 | ds002739_pilot_B_run-01 | verified | 1.841e+03 | 1.188e-05 |
| ds002739 | ds002739_pilot_B_run-02 | verified | 1.869e+03 | 1.198e-05 |
| ds002739 | ds002739_pilot_C_run-01 | verified | 1.634e+03 | 1.090e-05 |
| ds002739 | ds002739_pilot_C_run-02 | verified | 1.722e+03 | 1.078e-05 |
| ds005795 | multiclarid_pilot_A | verified | 1.282e+04 | 1.174e-05 |
| ds005795 | multiclarid_pilot_B | verified | 1.276e+04 | 1.244e-05 |
| ds005795 | multiclarid_pilot_C | verified | 1.156e+04 | 1.206e-05 |

- Acceptance: target extraction finite, correct shape (771×64 ds002739; 300×64 MULTI), no zero-variance ROI, independent decoder relative Frobenius difference ≤1e-4 and scale-aware absolute difference ≤1e-3×max|saved target| (raw intensities are unscaled ~1e6–1e8). See `R8_ROI_INDEPENDENT_RECOMPUTE.json`. No EEG features, model fitting or prediction were computed.

