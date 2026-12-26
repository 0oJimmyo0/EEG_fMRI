# ICME-R7 ROI Extraction Audit — ds002739 Technical Pilots

**Decision:** **DiFuMo-64 ROI target extraction was NOT executed.** The Task 3 spatial gate fails on the released BOLD spatial frame. No EEG–BOLD association, target extraction, model fitting, or predictive scoring was performed on ds002739.

## Existing pinned atlas asset

- Reused existing local nilearn-compatible DiFuMo-64 2 mm atlas maps: shape `(104, 123, 104, 64)`, zooms `(2.0, 2.0, 2.0, 1.0)`, axis codes `RAS`, qform_code=0, sform_code=2, SHA-256 `c16cd4d84d648be1d6c09719def825fc0028d852b4302e2e4784739f3ee0f0f5`. No atlas download occurred in R7.

- Atlas affine (world mm): `[[2,0,0,-96],[0,2,0,-132],[0,0,2,-78],[0,0,0,1]]`, RAS orientation, 2 mm isotropic, MNI/template-aligned grid (sform_code=2), 64 volumes/labels.

## Released BOLD header inspection

| Pilot | Run | Shape | Voxel zooms / TR | Axis codes | qform / sform | Affine center world (mm) | Axis obliquity from nearest cardinal (deg) | DiFuMo direct grid compatible |
|---|---|---|---|---|---|---|---|---|
| pilot_A | 01 | 70×70×32×771 | 3×3×3.3×2 | LAS | 1 / 1 | 6.79, 3.09, 0.56 | 1.92, 8.39, 8.60 | False |
| pilot_A | 02 | 70×70×32×771 | 3×3×3.3×2 | LAS | 1 / 1 | 6.79, 3.09, 0.56 | 1.92, 8.39, 8.60 | False |
| pilot_B | 01 | 70×70×32×771 | 3×3×3.3×2 | LAS | 1 / 1 | 5.68, 10.33, -1.96 | 2.29, 5.50, 5.96 | False |
| pilot_B | 02 | 70×70×32×771 | 3×3×3.3×2 | LAS | 1 / 1 | 5.68, 10.33, -1.96 | 2.29, 5.50, 5.96 | False |
| pilot_C | 01 | 70×70×32×771 | 3×3×3.3×2 | LAS | 1 / 1 | 2.28, 3.46, -11.40 | 2.84, 8.74, 9.15 | False |
| pilot_C | 02 | 70×70×32×771 | 3×3×3.3×2 | LAS | 1 / 1 | 2.28, 3.46, -11.40 | 2.84, 8.74, 9.15 | False |

- Every released BOLD header has **771 volumes**, TR **2.0 s**, 32 slices, and anisotropic voxel sizes ~**3.0×3.0×3.3 mm** (slice spacing 3.3 mm).
- Every released BOLD has **qform_code=1 and sform_code=1** (scanner/anatomical coordinate codes), **LAS** axis codes, and a subject-specific oblique affine (axes tilted by ~1.9–9.2° from cardinal axes; centers differ across participants). This is not an MNI template grid (MNI/DiFuMo grid here is 104×123×104, 2 mm isotropic, RAS, sform_code=2).
- README states that EPI images were registered to MNI using FSL tools for analysis and registration visually checked. **Documented analysis registration does not establish that the released NIfTI files are in MNI space.** Header evidence directly contradicts direct MNI-atlas resampling of these files.
- No MNI-warped functional derivative or transform/registration matrix was present in the pinned release tree (no `derivatives/`, `fmap/`, or transform objects). The released files have native oblique geometry and cannot be masked/resampled directly with DiFuMo-64 without a verified MNI transform.

## Gate and required resolution

- `bold_771_volumes_tr2_headers = PASS`
- `bold_mni_registration_verified = FAIL`
- `difumo64_direct_grid_compatibility = FAIL`
- `roi_target_extraction = BLOCKED` (not executed)

**Exact unresolved requirement:** provide/authorize an official MNI-warped BOLD derivative or a verified subject/session EPI-to-MNI transform with registration QC (or explicitly authorize a separately frozen registration workflow using suitable tools/anatomy). Blindly resampling the released oblique native-space BOLD to DiFuMo-64 would fabricate spatial correspondence. No BOLD preprocessing was re-applied; no FreeSurfer/container/software installation occurred.

