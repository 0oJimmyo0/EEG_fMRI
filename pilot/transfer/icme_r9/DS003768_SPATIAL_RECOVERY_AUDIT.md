# ds003768 Spatial Recovery Audit — R8-Style Motion, EPI→MNI Registration and DiFuMo-64 ROI
**Stage:** ICME-R9 Task 4 (existing three ds003768 technical pilots only; no expansion; no predictive fitting)
**Status:** R8-style spatial pipeline executed on **3/3** existing technical pilots: motion QC **3/3 PASS**, registration/coverage QC **3/3 PASS**, ROI+independent LS **3/3 PASS**. Prior P7-A1a `TECHNICAL_NO_GO` and exposure restrictions are preserved.
**Frozen registration contract:** direct mean motion-corrected EPI → MNI152 2mm template via SimpleITK 2.5.7 rigid + affine + early-stopped B-spline (`max_iters=5`, threads=1, random 20% sampling seed 20261221); translation <100 mm, rotation <45°, affine det in [0.25,4], NMI final > pre-identity and >= affine−1e-4, brain-mask Dice >=0.35, B-spline max displacement <=20 mm, Jacobian det min >0.1, atlas coverage median >=0.50 with every map >=1 valid voxel. Motion correction: rigid volume-1 reference, max rotation <10°, max translation <10 mm, >=95% volumes correlation not degraded >0.02 (R8 code reused read-only). No SDC claimed.
## 1. Per-pilot spatial results
| Pilot | Motion max rot/trans | No-degradation | NMI pre / affine / final | Dice | Reg rot / trans | B-spline max disp / J min | Atlas coverage median / min | ROI shape; finite; zero-var | Independent LS rel / max abs | Coord eq max abs | Wall s |
|---|---:|---:|---|---:|---|---|---|---|---|---:|---:|
| ds003768_pilot_A | 1.230° / 0.438 mm | 1.000 | 0.166 / 0.248 / 0.262 | 0.929 | 14.80° / 20.31 mm | 18.31 mm / 0.865 | 0.9999 / 0.6732 | [286, 64]; True; 0 | 3.66e-06 / 2.717e+01 | 0.00e+00 | 62.2 |
| ds003768_pilot_B | 1.690° / 1.294 mm | 1.000 | 0.094 / 0.234 / 0.251 | 0.936 | 13.16° / 37.50 mm | 10.45 mm / 0.850 | 0.9997 / 0.7820 | [286, 64]; True; 0 | 4.02e-06 / 2.313e+01 | 0.00e+00 | 63.8 |
| ds003768_pilot_C | 0.877° / 3.074 mm | 1.000 | 0.126 / 0.245 / 0.254 | 0.940 | 11.77° / 28.60 mm | 6.66 mm / 0.885 | 1.0000 / 0.8430 | [286, 64]; True; 0 | 4.39e-06 / 2.400e+01 | 0.00e+00 | 62.8 |

- Motion file/MNI crop/DiFuMo targets are private outside Git; only aggregate metrics/hashes appear here. Public aliases only; actual release labels remain in the private map.
- `fixed_template_sha256=59f181df4b14d9e01ed256f721d4a6422f4fc01dfdcf124726994d5f079fe624`; `atlas_sha256=c16cd4d84d648be1d6c09719def825fc0028d852b4302e2e4784739f3ee0f0f5`. All ROI targets are shape 286×64, finite, zero zero-variance ROIs; independent direct least-squares recomputation from saved private aligned crop mask voxels matches NiftiMapsMasker targets within ≤1e-4 relative Frobenius and scale-aware absolute tolerance. Full BOLD arrays/targets are private; no raw signals in public artifacts.

## 2. Fieldmap / susceptibility distortion audit (existing raw)
| Pilot | Fieldmap geom matches BOLD | Affine max abs diff vs BOLD | EchoNumber / EchoTime | Units field | Phase/B0 evidence | SDC usable / executed |
|---|---|---:|---|---|---|---|
| ds003768_pilot_A | shape+zooms=True | 3.6454 | 2 / 0.00738 s | False | False | False / False |
| ds003768_pilot_B | shape+zooms=True | 0.0000 | 2 / 0.00738 s | False | False | False / False |
| ds003768_pilot_C | shape+zooms=True | 0.0000 | 2 / 0.00738 s | False | False | False / False |

Single EchoNumber-2 magnitude/intensity-like fieldmap image with unlabeled Units, no phase/phase-difference/B0 map documented; SDC not established and not invented. Remains a remediable limitation if phase/B0 at matched geometry can be obtained, but not resolvable from current release.

## 3. Interpretation
- The R8-style motion, direct mean-EPI→MNI registration and DiFuMo-64 ROI extraction (including independent LS recompute) **resolve the spatial-preprocessing blocker for the existing three pilots** insofar as motion QC, registration QC, atlas coverage and ROI extraction pass and are independently reproducible.
- This does **not** establish susceptibility distortion correction: the released fieldmap is a single EchoNumber-2 magnitude/intensity-like image with unlabeled units and no phase-difference/B0 map; SDC remains unresolved and was not invented. Full fMRIPrep was not installed or run; motion parameters are private and no confound regression/EEG-BOLD association/predictive modelling was performed.
- Prior hard EEG/BCG/channel/support failures (below) remain decisive: spatial recovery cannot upgrade ds003768 to eligible or authorize experiments. Prior `TECHNICAL_NO_GO`, exposure and frozen P7-A1a/P7-A2-R artifacts are preserved.
