# ICME-R15B-V Final Report — Inventory Repair, Independent Verification, and Intercept-vs-Temporal Decision Attribution

**Stage:** ICME-R15B-V (STOP after R15B-V).  
**Starting verified HEAD:** `e44a977b812bcbe5e28fb662bc54e115561ede61` on `codex/t0-transfer` (PR #3).  
**Scope:** Additive inventory repair, independent verification against actual saved production `alpha_records`, and intercept-vs-temporal shrinkage diagnostic on existing exposed `ds007216` R10/R15B arrays and public-safe tracked evidence. All historical R10–R15B files preserved byte-identically.

## 1. Repaired Complete 4-Dataset Inventory (`R15BV_REPAIRED_COMPLETE_INVENTORY.csv`)
- **Fixes both confirmed defects (`R15BV_ERRATUM.md`):** exact `"train_mean"` key (`0.9734006330177846`) and exact `R13D` nested JSON path (`results[ds][budget]["orig_intercept"]["F1_N3_{A,C}_abs"]`).
- **245 rows, 0 blank fields, all 4 datasets nonempty:** `ds007216=234` (`54` R10 + `90` R11 + `90` R15B orig-mode), `ds003768=4`, `ds002725=4`, `NeuroBOLT=3`.

## 2. Independent Production Verification (`R15BV_VERIFICATION_RECEIPT.json`)
- Independent standalone `sklearn` CV selection (`A`/`H`/`CV_1SE`), `fixed_norm100`, and `C_rho0.01` matched-df inversion vs **actual saved production `alpha_records`** (exact allocation-index-to-label-slot mapping):
  - **PASS 12/12**, `max_rel_diff = 6.28e-16` (0 failures, 0 skipped).
- Independent aggregate replay confirmed:
  - Original `F1` preferences: **`A=N9`, `C_rho0.01=N3`, `CV_1SE=N6`**.
  - Metric sensitivity (`orig`, 30 cells): all 3 agree `6/30`; `NMSE vs r` disagree `20/30`; `NMSE vs R2` disagree `4/30`.
  - Positive point-mean counts (of `90` cells per mode): `orig` (`impr_zero>0: 1`, `r2>0: 0`), `offset` (`8`, `0`), `pc` (`71`, `0`).

## 3. Intercept & Shrinkage Diagnostic (`R15BV_INTERCEPT_SHRINKAGE_DIAGNOSTIC.csv`, `R15BV_F1_READOUT_TABLE.csv`)
- **`CV_1SE` collapses to the upper-grid ceiling (`alpha_norm = 1e5`) in `100.0%` of allocations across ALL SIX representations (`C1, C2, F1, F2, R1, R2`).**
- **Allocation-specific `train_mean` baseline on `F1`:** `G_alloc_trainmean = -0.00171946`, preferred label **`N6`** (cancels identically across readouts: `0.00e+00`).
- **Compact `F1` Reviewer Table:**

| Readout | NMSE (`N3/N6/N9`) | `r` (`N3`) | `frac_1e5` (`N3`) | `G` | `G_tm` | `G_excess` (`p`) | Pref (`orig/exc`) | Stability (`boot/LOO13`) |
|---|---|---:|---:|---:|---:|---:|---|---|
| `A` | `0.98047/0.97919/0.97829` | `0.0188` | `0.458` | `+0.002185` | `-0.001719` | `+0.003905` (`1.22e-5`) | `N9/N9` | `0.91/1.00` |
| `C_rho0.01` | `0.97515/0.97578/0.97730` | `0.0195` | `0.000` | `-0.002146` | `-0.001719` | `-0.000427` (`0.392`) | `N3/N3` | `0.73/1.00` |
| `CV_1SE` | `0.97594/0.97583/0.97766` | `0.0183` | `1.000` | `-0.001718` | `-0.001719` | `+0.000001` (`0.481`) | `N6/N9` | `0.59/0.62` |

- **Interpretation:** `CV_1SE`'s apparent `N6` preference (`boot_stab = 0.59`) across all 6 representations is explained by **intercept-only shrinkage to `alpha_norm=1e5`** (`G_excess = +0.000001`, `p = 0.481` on `F1`), not a feature-driven allocation optimum. Subtracting the allocation-specific baseline changes the objective from absolute NMSE to excess NMSE over the training-mean intercept (shifting `CV_1SE` from `N6` to `N9` on `F1`). Non-significance of `G_excess` is **not** claimed as equivalence.

## 4. Limitations, Resources, and STOP
- **Limitations:** Retrospective conditional inference (`n=13`, fixed 10-participant training core / overlapping universes); `0/90` cells pass full usefulness in any mode.
- **Resources (`R15BV_RESOURCE_LEDGER.json`):** CPU **`~0.03 / 15` core-hours**, workers **`1 / 4`**, RAM **`<2 / 8` GB**, GPU **`0`**, incremental storage **`<0.01 / 2` GB**, downloads **`0` B**.
- **STOP after ICME-R15B-V.** No R12J, R14C, NeuroBOLT private access, new readouts, datasets, neural training, mitigation development, or manuscript drafting.
