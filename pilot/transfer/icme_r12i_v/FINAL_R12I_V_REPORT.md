# ICME-R12I-V Final Report — Independent Verification, Stringent Usefulness, and Practical Decision Qualification

**Stage:** ICME-R12I-V (STOP after R12I-V).  
**Starting verified HEAD:** `284223fb2e91c9557a8640db3e4e178ff00916fe` on `codex/t0-transfer` (PR #3).  
**Scope:** Retrospective additive independent verification and decision qualification using existing R12H-R/R12I synthetic inputs, private arrays, and frozen manifests. All historical artifacts, negative decisions, classifications, and exposure records are preserved unmodified.

## 1. Verification Coverage Corrections (`R12I_V_STANDALONE_VERIFICATION_RECEIPT.json`)

- **Erratum issued:** `R12I_V_VERIFICATION_ERRATUM.md` explicitly records that `r12i_gamma_verify.py` grouped shifts by `(rep, alloc_index, condition, draw)` (cross-arm only, not cross-rep).
- **Standalone `sklearn` replay (`r12i_v_coverage_manifest.json`, `r12i_v_verify.py`):** **PASS 16/16** (`planned=16`, `executed=16`, `independently_compared=16`, `skipped=0`, `failed=0`):
  - **Cross-arm shift cancellation:** `groups_checked = 4`, `max_diff = 0.00e+00`.
  - **Cross-rep (`C1` vs `F1`) shift cancellation:** `matched_C1_F1_pairs_checked = 5`, `max_diff = 0.00e+00`.
  - **Direct feature-space `gamma=0` vs `P_offset`:** `max_diff = 3.33e-15`.
  - **Direct feature-space `gamma=1` vs original `P`:** `max_diff = 0.00e+00` (separate independent call).
  - **Production engine float64 parity:** `max pred_diff = 3.55e-15`, `max nmse_prod_f64_diff <= 1e-10`.
  - **Mixed-precision check vs stored `repaired_v2` float32 `per_draw`:** `max f32_nmse_diff = 5.56e-08`.
  - Coverage spans `C1`/`F1`, `N3`/`N6`/`N9`, all 5 readouts (`A`, `H`, `C_rho0.01`, `fixed_norm100`, `CV_1SE`), balanced strong, planted controls, null, and both draw namespaces (`test`/`reference`).

## 2. Independent 120-Cell Replay (`R12I_V_120_CELL_REPLAY.csv`, `R12I_V_SUMMARY.json`)

Without importing any production analysis or classification helpers:
- **Exact parity across all 120 reference pair cells × 3 interventions (`orig`, `P_offset`, `P_c`):** `mismatches = 0`, `max_numeric_diff = 0.00e+00`.
- **Shared identical-index paired bootstrap sensitivity across interventions:** **`0` flips** vs historical bootstrap indices (`R12I_V_SUMMARY.json`).

## 3. Stringent Usefulness & Practical Significance

Original frozen pooled usefulness is retained; **stringent usefulness** requires **both** readouts to independently satisfy usefulness at **`N3`, `N6`, and `N9`**:

| Mode | Stringent Pairs | Expected Reversals | 3-Label Disagreements | Exact Reconciliation |
|---|---:|---:|---:|---|
| Original `P` | **9** | **6** | **6** | Exact match |
| `P_offset` (approved) | **20** | **11** | **11** | Exact match |
| `P_c` (diagnostic) | **27** | **16** | **17** | Exact match |

### Reconciliation of the 6 Original Stringent Reversals (`R12I_V_ORIGINAL_6_STRINGENT_REVERSALS.csv`)
These 6 dependent pair cells arise from only **3 distinct `teacher × rep × SNR` settings** (not 6 independent replications):
- **`feature_offset_dependent` (2/6):** `F1 | F1_planted strong` `A vs C_rho0.01` and `A vs fixed_norm100` (`meanE = +0.01864 / +0.01758`, `tempE = +0.00685 / +0.00606`, `tempA = -0.00670 / -0.00449`). Both endpoint reversal and 3-label disagreement disappear under `P_offset` (`pref = N3/N3`, regret `0.00000`).
- **`temporal_persistence` (4/6):**
  - `F1 | common_balanced strong | A vs fixed_norm100`: `pref = N9/N3` persists under `P_offset` (`orig` `stab = 1.000/0.852`, small `fixed_norm100` margin `0.00008`, `rel_min` regret `0.0016/0.0170` vs `rel_rng` `1.000/1.000`; `tempE = -0.02994`, `tempA = +0.05477`).
  - `F1 | F1_planted moderate | A vs fixed_norm100`: `pref = N9/N3` persists (`stab = 1.000/1.000`, `rel_min` `0.0026/0.0207`; `tempE = -0.02808`, `tempA = +0.05404`).
  - `F1 | F1_planted strong | C_rho0.01 vs CV_1SE`: `pref = N3/N6` persists (`stab = 1.000/0.998`, `rel_min` `0.0575/0.0038`; `tempE = +0.02047`, `tempA = -0.06257`).
  - `F1 | F1_planted strong | fixed_norm100 vs CV_1SE`: `pref = N3/N6` persists (`stab = 1.000/0.998`, `rel_min` `0.0575/0.0036`; `tempE = +0.02126`, `tempA = -0.06478`).

### Inspection of `common_balanced|shared|correlated|strong` `F1` (`R12I_V_CB_STRONG_F1_AUDIT.csv`)
- **`A` and `fixed_norm100`:** pass all usefulness criteria at `N3`, `N6`, `N9`, and `pooled`.
- **`C_rho0.01`:** passes at `N3` (`r2 = +0.00266 [+0.00244, +0.00287]`), `N6` (`r2 = +0.00077 [+0.00054, +0.00100]`), and `pooled` (`r2 = +0.00082 [+0.00061, +0.00104]`), **but fails `r2_pass` at `N9` specifically** (`r2 = -0.00095 [-0.00118, -0.00073]`), which excludes `A vs C_rho0.01` from the original stringent set.

## 4. `D_interaction` & Projected-Offset Curvature Sign Heterogeneity (`R12I_V_D_INTERACTION_HETEROGENEITY.csv`)

Across the 10 primary conditions (independent reference draws):
- **`D_interaction` (NMSE):** `8` positive, `2` negative (`C1_planted moderate -0.01350`, `C1_planted strong -0.07014`).
- **Projected-offset curvature (`D_int_feat_offset_sq`):** `6` positive, `4` negative (`common_balanced strong -0.00952`, `C1_planted strong -0.02819`, `F1_planted moderate -0.00104`, while `F1_planted strong +0.02083`).

## 5. Limitations, Resources, and STOP

- **Limitations:** Conditional synthetic Monte Carlo uncertainty given frozen feature geometry, manifests, and evaluation participants; dependent pair cells are not independent replications; no real-world acquisition recommendations are made.
- **Resources (`R12I_V_RESOURCE_LEDGER.json`):** CPU **~0.04 / 20 core-hours**, workers **1 / 4**, RAM **<2 / 16 GB**, GPU **0**, incremental storage **<0.01 / 2 GB**, downloads **0 B**.
- **STOP after ICME-R12I-V.** No R13/R14 access, NeuroBOLT, real fMRI outcomes, new teachers, datasets, architectures, mitigation search, or manuscript drafting.
