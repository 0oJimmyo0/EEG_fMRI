# ICME-R12H-R Repair Protocol — Confirmed Indexing Defect Repair and Completion

**Stage:** ICME-R12H-R. **Starting verified HEAD:** `67df88057db83ab56236402409a565d902c0b23f` on `codex/t0-transfer` (PR #3). **Authorization:** additive repair and completion of the existing frozen ICME-R12H investigation only; preserve original frozen protocol, files, hashes and outputs; no real fMRI outcomes, NeuroBOLT, R13/R14, new teachers, mitigation search, new datasets or manuscript drafting.

## 1. Confirmed defect and affected scope

In frozen `r12h_sim.py::_run_task`, the correlated test draw combined active batch has primary shared conditions in source rows 0–9 and correlated participant-varying sensitivity conditions in source rows 10–18. The affected branch copied `met[sl_rows]` and `alpha_norm[sl_rows]` using the sensitivity destination indices 1–9 instead of source rows 10–18. This copied shared primary cells into the correlated participant-varying sensitivity cells for `sensitivity_mechanism` grid, representations C1 and F1, all 360 allocations, all 100 draws, all 5 arms, all 11 metrics and `alpha_norm`, and corrupted the corresponding task sums/sumsq. Counts and allocation labels/universes were not corrupted. All other grids/rows are unaffected: primary grid, reference grid, sensitivity iid rows (including row 0 `null_iid`), sensitivity_rep grid C2/F2, and all allocation metadata.

Task 1 repair audit (`r12h_repair_audit.py`, `R12H_R_DEFECT_AUDIT.json/.md`, `R12H_R_CONDITION_MAPPING_AUDIT.csv`) reproduced the defect with condition-tagged sentinel tensors (all 9×5×11 metric entries and 9×5 alpha entries wrong per affected draw) and direct condition-specific evaluation on existing C1 allocation 0 draw 0. It audited every grid/condition mapping (116 grid-rep-condition rows), all 38 condition definitions, counts, labels/universes, selected alphas, and existing task files (allocations 0–244 C1 at execution start). Existing affected rows show exact byte-value equality to primary shared source rows 1–9.

## 2. Additive repair execution (`r12h_sim_repair_v1.py`)

- Original frozen code, hashes, protocol/config and all original outputs in private `sim_tasks/` are preserved untouched and logically quarantined for repair; repaired outputs go to private `repaired_v1/tasks`, `repaired_v1/aggregates`, `repaired_v1/per_draw`.
- **Explicit source/destination mapping:** `VAR_CORR_SOURCE_ROWS = [10,…,18]`, `VAR_CORR_DEST_ROWS = [1,…,9]`; assertions enforce exact mapping. Full-task execution uses the same frozen teachers, conditions, seeds, target draws, readout arms, metrics and grids as `R12H_PROTOCOL.md` unchanged.
- **Existing verified C1 task files (allocations 0–244):** reuse all unaffected arrays verbatim (primary, reference, iid sensitivity, metadata) and recompute only the 9 correlated participant-varying sensitivity rows across draws 0–99 with identical frozen residual draw seeds and inputs; reset and recompute only those rows' `sums`, `sumsq`, `counts` and `max_closure`. No original file is overwritten.
- **Missing tasks:** execute all missing C1 indices 245–359, all F1, and all C2/F2 with corrected full-task code and identical frozen seeds/inputs. Precompute/task outputs mirror frozen task schema; max closure checked ≤1e-8 (engine direct checks ≤1e-10).
- **Aggregation:** after all 1,440 repaired task files are verified present and counts complete, regenerate all aggregates and per-draw label means into `repaired_v1/`; original aggregates/per-draw outputs (none completed before repair) remain untouched. Analysis/decision/figures/verifier read repaired outputs only.
- Repair protocol, code and manifest are frozen before repair execution (`R12H_R_REPAIR_MANIFEST.json`), preserving `R12H_PROTOCOL_FREEZE_MANIFEST.json` and all dependency hashes unchanged.

## 3. Completion of frozen Tasks 1–4 and additive interpretation audit

All originally frozen teachers, grids, SNR/draw counts, thresholds, metrics, decomposition identities, expected-risk bootstrap and classification rules remain unchanged. Task 1–4 outputs are regenerated from repaired arrays. The additive Task 4 interpretation audit is separate from the frozen classification and reconstructs the real-study estimand:

`D_interaction = (G_{F1,A} − G_{C1,A}) − (G_{F1,C} − G_{C1,C})`

with paired MC uncertainty (test and independent reference draws), exact energy/alignment decomposition, individual G intervals for contributing cells, and joint usefulness of F1/C1 × A/C contributing cells. It explicitly distinguishes this interaction contrast from the frozen readout contrast `D_{a,b}=NMSE_a−NMSE_b`, preserves the six prespecified readout classification pairs, distinguishes teacher construction from equal recoverability, and distinguishes conditional MC uncertainty from participant generalization.

## 4. Verification, resources and STOP

Independent verifier must check original frozen hashes/artifacts unchanged, repair manifest/code hashes, sentinel/regression reproduction, repaired vs original unaffected parity and affected correction, all 38 mapping/condition/draw/count/label/alpha checks, direct production-path replays on repaired cells, aggregate recomputation, expected-risk/regret/usefulness/reversal classification, numerical decompositions, privacy/public safety and cumulative resource caps (≤150 CPU core-h including previous attempts, ≤8 workers, ≤48 GB RAM, GPU 0, ≤12 GB incremental private storage, zero downloads). All prior R12/R12F/R12G/R12H conclusions and frozen artifacts remain preserved. **STOP after verified ICME-R12H-R.**
