# ICME-R12H-R Defect Reproduction and Mapping Audit

- Status: **PASS** (15/15 checks).
- Frozen original protocol, code hashes and original `sim_tasks` outputs remain untouched.
- Defect: in `r12h_sim.py::_run_task`, the combined active batch has primary rows 0–9 and correlated participant-varying rows 10–18, but the sensitivity destination slice used `met[sl_rows]`/`alpha_norm[sl_rows]` with destination indices 1–9, copying source rows 1–9 (shared primary cells) into correlated participant-varying sensitivity cells.
- Sentinel reproduction: 495/495 metric entries and 45/45 alpha entries wrong in the affected slice. Direct condition-specific evaluation of C1 allocation 0 draw 0 confirms corrupted rows differ from true varying conditions (max metric diff 0.418968, alpha diff 900) while primary/reference/iid unaffected cells match direct evaluation within 1e-5.
- Existing C1 task files audited: 245 files (allocations 0–244); corruption signature exact row-copy across all existing files. Mapping audit CSV covers all grids/reps/conditions (116 rows; 18 affected rep×condition rows).
- Reusable unaffected outputs: primary rows, reference rows, sensitivity iid rows and row 0 null_iid, allocation labels/universes/counts. Affected rows must be recomputed with identical seeds and inputs.
