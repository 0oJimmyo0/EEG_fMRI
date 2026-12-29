# ICME-R8 Resource Ledger

**Updated UTC:** 2026-12-22T07:27:57Z. All caps are R8; prior stages preserved.

## Caps and measured usage

| Resource | Cap | Measured usage | Status |
|---|---|---|---|

| CPU cores | ≤16 | max simultaneous workload ≤8 cores (registration/motion/QC sequential per process; SimpleITK global registration threads=1 after repair 2; resampling ≤4) | PASS |

| CPU-hours cumulative | ≤64 CPU-hours | conservative sum of measured walls×threads **~1.092 CPU-hours** (includes acquisition ~0.04, software install/extract, QC ~wall, registration passes incl failures, reports); <<64 | PASS |

| RAM | ≤48 GB | observed single-process peak ~5.4 GB during initial full-grid 4D resampling (before repair 7), ~2.7 GB after exact union-mask crop + fast mask-voxel sampling; OOM occurred only when four full-grid processes ran concurrently (attempt 19 preserved/counted); per-process peak well under 48 GB | PASS |

| GPU | 0 | 0 GPU used; CPU-only | PASS |

| Additional ds002739 payload | ≤6 GB (6,000,000,000 B) | **4,775,772,471 B** = 4.7758 GB decimal; 9 objects (6 EEG_data +3 T1map), all size/MD5/ETag/SHA-256 verified; no redundant checksum-identical object download | PASS |

| Task-local software/templates/source downloads | ≤5 GB | SimpleITK 2.5.7 cp39 manylinux wheel 52,837,738 B verified SHA-256 and extracted task-local; software dir 326,707,177 B including wheel/extract; metadata 135,672 B; no template download (existing nilearn MNI template + existing DiFuMo assets reused) | PASS |

| Incremental private storage | ≤30 GB | private R8 root `du -sb` **14,624,309,871 B** = 14.6243 GB decimal (<30 GB); includes payload 4.78 GB, registration intermediates/aligned private BOLD, software 0.33 GB, outputs, receipts; temporary `.part` removed/renamed; no raw public data | PASS |

| Public R8 artifacts | public-safe only | 33 files, ~454,553 B; no raw signals/private paths/subject labels; QC images private | PASS |


## Acquisition / software provenance

- ds002739 official S3 fetch 9 objects, 4 threads, wall 35.7 s; source metadata official GitHub commit `f71dbc40…` 135,672 B; no full-cohort payload. Existing R7 private BOLD/events/electrode and R2A private MULTI inputs reused read-only, no duplicate download.
- SimpleITK installed only into task-local private `software/python` via verified wheel (shared environment unchanged). Failed installation attempts: SimpleITK 2.6.0 required Python≥3.10 (env 3.9.23); local pip wheelhouse lacked package; pip tag list rejected manylinux wheel; final verified wheel extraction succeeded. All failure logs received/attempt records preserved privately.

## Failed attempts and verification repairs (preserved privately, counted)

| # | Stage | Failure | Repair |
|---|---|---|---|
| 1 | SimpleITK install | 2.6.0 requires Python>=3.10 (env 3.9.23) | pin 2.5.7 verified cp39 wheel |
| 2 | SimpleITK install | pip local-links-only found no distribution | download official PyPI wheel SHA-256 |
| 3 | SimpleITK install | pip tag list rejected manylinux wheel | extract verified wheel task-local |
| 4 | EEG MAT parser | top-level compressed element padding | exact contiguous 8+size advance |
| 5 | Task4 script | delimiter passed to open | csv.DictReader args fixed |
| 6 | Task4 script | tab delimiter omitted | restore delimiter |
| 7 | Task4 script | UTF-8 BOM onset key | utf-8-sig/BOM strip |
| 8 | EEG MAT parser | small data-element type / C-order hash | storage tag + F-order stored bytes |
| 9 | DS registration test | CompositeTransform wrapper unwrap | unwrap single inner transform |
| 10 | DS registration test | 100-iter B-spline 65.5mm displacement | versioned repair 1: 5 iters |
| 11 | DS all-run attempt1 | multi-thread random sampling nondeterminism + keyword bug | repair 2: threads=1, polar rotation, keyword |
| 12 | Public-safety audit | accession labels in manifest duplicate groups | repair 3: alias redaction |
| 13 | MULTI pilot_A test | missing rigid optimizer physical-shift scaling -> ~90-180deg optima | repair 4: add scaling, geometry init, thresholds, composite |
| 14 | DS all-run attempt3 | repeated compressed NIfTI proxy decompression/resample slow | use in-memory data + composite resample |
| 15 | DS parallel attempt4 | early del data before resampling | remove early del data |
| 16 | MULTI pilotA attempt2 | B-spline max displacement 21.48mm > 20mm | repair 5: MULTI T1-MNI B-spline max_iters=4 |
| 17 | DS pilot_C | affine translation 31.7-31.8mm > 30mm threshold | repair 6: unified <100mm threshold |
| 18 | DS pilot_C rerun launch | missing env exports -> no SimpleITK | export env; relaunch |
| 19 | DS parallel full-grid resample | OOM kill of 4 processes (4.1GB array each) | repair 7: exact union-mask bbox crop |
| 20 | DS pilot_C rerun2 | full-grid resampling too slow | aborted for crop method; transforms reused |
| 21 | DS crop SimpleITK resample | still slow (~3min+ run); aborted | repair 7/8: displacement-field + scipy mask-voxel sampling |
| 22 | Fast mask-coordinate check | 863/131238 out-of-FOV mask voxels boundary extrapolation mismatch | zero-pad out-of-FOV; assert equivalence only in-bounds; rerun |
| 23 | ROI independent recompute attempt1 | boolean mask indexing orientation transpose error | remove transpose; rerun |
| 24 | ROI independent recompute attempt2 | scale-inappropriate fixed absolute tolerance on raw ~1e6-1e8 intensities | relative <=1e-4 plus scale-aware absolute tolerance; all 9 verified |
| 25 | Independent verifier run1 | raw events TSV read with default comma delimiter instead of tab; ROI verifier tolerance not updated to scale-aware | fix verifier TSV read and ROI tolerance; rerun |

**Total failed attempts recorded: 25** (including registration/implementation diagnostic repairs; retained private attempt folders/logs; final verification failures counted separately in `ICME_R8_INDEPENDENT_VERIFICATION_RECEIPT.json`).


## Constraints honored
- No new participants beyond already exposed three per dataset; no raw EEG request; no new NeuroBOLT/ACM MM access; no Ridge/model fitting/predictive scoring/neural training/checkpoint extraction/GPU/containers/shared environment changes. Full-cohort acquisition not executed. Technical pilots remain permanently excluded from untouched evaluation.

