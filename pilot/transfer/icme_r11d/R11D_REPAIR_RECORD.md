# ICME-R11D Repair Record

## Repair 001 — VHDR `[Channel Infos]` section parser (pre-cohort; during Pilot A EEG stage)
- **Discovery:** Pilot A EEG stage returned `FAIL_EEG_GATES` solely on `source_header_format=false`; private header checks showed `raw_labels_match_expected_order=false` while all other header checks passed.
- **Root cause (systematic debugging):** the shared VHDR parser matched every line starting with `ChN=` across the whole file. Derivative VHDR files contain a second block under `[Coordinates]` with `Ch1..Ch64` coordinate lines, so the derivative labels list had 128 entries (64 channel names followed by 64 coordinate labels). This was a parser implementation defect, not a participant/quality failure.
- **Fix:** parse `ChN=` channel lines only inside the `[Channel Infos]` section (stop at the next `[Section]`). Identical fix applied to Task 1 audit, Task 1 independent verifier, and R11D EEG library.
- **Blast radius verified:** Task 1 public field `derivative_labels_match_raw_count` had incorrectly been 0; after repair it is **16/16** and Task 1 independent verification passes **36/36** (including a new explicit derivative-labels-match-raw check). All other Task 1 counts/thresholds unaffected. Pilot A re-run after repair.
- **Preserved originals:** `attempts/r11d_eeg_lib_v1_before_parser_repair.py`, `attempts/r11d_task1_audit_v1_before_parser_repair.py`, `attempts/r11d_verify_task1_v1_before_parser_repair.py`. Task 1 audit/verifier re-executed; synthetic qualification re-executed.
- **Methodology unchanged:** no protocol/config threshold, participant rule, mask, or decision rule modified. Freeze manifest updated only for repaired script hash and this repair record.

## Repair 002 — B-spline Jacobian plausibility key typo (Pilot A spatial stage)
- **Discovery:** Pilot A spatial stage completed motion correction and entered T1 registration QC, then raised `KeyError: 'bspline_jacobian_min_det'`.
- **Root cause:** R8 `transform_plausibility` returns `bspline_jacobian_det_min`; R11D referenced `bspline_jacobian_min_det`.
- **Fix:** corrected the dictionary key only; no QC value/threshold/method change. Original script preserved at `attempts/r11d_spatial_stage_v1_before_repair002.py`; freeze manifest updated for repaired script hash. Pilot A spatial stage re-run.
