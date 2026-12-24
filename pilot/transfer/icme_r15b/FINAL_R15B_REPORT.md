# ICME-R15B Final Report — Real-Data Allocation Decision Audit, Readout Robustness, and Participant-Offset Sensitivity

**Stage:** ICME-R15B (retrospective audit; STOP after R15B).  
**Starting verified HEAD:** `3b34b5b77b5bc3933f569467364637ef2ce94763` on `codex/t0-transfer` (PR #3).  
**Scope:** Authorized tracked public-safe evidence (`codex/t0-transfer`, read-only `codex/t0-transfer-r11b@47f8bbe`) and existing previously exposed `ds007216` B360 private caches (`runs/icme-r10-internal/`, `runs/icme-r9b-internal/`, read-only). No NeuroBOLT private access, no new data, no GPU.

## 0. R15A Errata & Complete Inventory (`R15B_R15A_ERRATUM.md`, `R15B_COMPLETE_REAL_DATA_INVENTORY.csv`)
- Reconstructed **147 rows** from machine-readable upstream sources (all **54** `R10_ABSOLUTE_PERFORMANCE.csv` model cells + **90** `R11_SWEEP_ABSOLUTE_PERFORMANCE.csv` cells + **3** historical NeuroBOLT rows), preserving R15A's original 17-row file byte-identically.
- Corrected zero-regret scope: `R13D`'s `0.000000` regret covers **`ds003768` and `ds002725` ONLY**, not `ds007216`. Independently verified `ds007216` `A / C` preferences: `C1 N3/N6`, `C2 N3/N6`, `F1 N9/N3`, `F2 N3/N3`, `R1 N6/N6`, `R2 N6/N6`.
- Replaced report-string checks with machine-readable source-key and numerical checks in `r15b_verify.py`.

## 1. Exact Reproduction & Absolute Usefulness (`ds007216`, 5 Readouts × 14 Cached Reps)
- **R10 reproduction (`R15B_SUMMARY.json`):** `max_abs_nmse_diff_54_cells = 5.56e-12`, `primary_F1_vs_C1_ArmA_diff = 7.35e-12`.
- **Engine exact float64 checks:** `max_closure = 2.66e-15`, `max_r_invariance_diff = 9.30e-16`.
- **Absolute usefulness (of 90 cells per mode = `6 reps × 5 arms × 3 labels`; beats both nulls with positive `r` and `R2`):**
  - Original `P`: **`0 / 90`**
  - Intercept-preserving `P_offset`: **`0 / 90`**
  - Prediction centering `P_c`: **`0 / 90`**
- No allocation recommendation should be made from relative gains alone.

## 2. Readout Robustness & Participant-Offset Intervention (`R15B_ALLOCATION_DECISIONS.csv`, `R15B_PAIRWISE_READOUT_COMPARISON.csv`, `R15B_OFFSET_DECOMPOSITION.csv`)

| Mode | Comparison (`F1`) | `G_a` | `G_b` | `G_a - G_b` | Paired `t` `p` | Pref `a / b` | Regret `(a→b, b→a)` |
|---|---|---:|---:|---:|---:|---|---|
| `orig` | `A vs C_rho0.01` | `+0.00219` | `-0.00215` | `+0.00433` | `5.80e-5` | `N9 / N3` | `(0.00215, 0.00219)` |
| `offset` | `A vs C_rho0.01` | `+0.00061` | `-0.00239` | `+0.00300` | `7.16e-4` | `N9 / N3` | `(0.00239, 0.00061)` |
| `pc` | `A vs C_rho0.01` | `+0.00233` | `-0.00067` | `+0.00300` | `7.16e-4` | `N9 / N3` | `(0.00067, 0.00233)` |
| `orig` | `A vs CV_1SE` | `+0.00219` | `-0.00172` | `+0.00390` | `1.22e-5` | `N9 / N6` | `(0.00183, 0.00090)` |
| `offset` | `A vs CV_1SE` | `+0.00061` | `-0.00172` | `+0.00233` | `7.57e-4` | `N9 / N6` | `(0.00183, 0.00017)` |
| `pc` | `A vs CV_1SE` | `+0.00233` | `-0.00000` | `+0.00233` | `7.57e-4` | `N9 / N3` | `(0.00000, 0.00233)` |

- **Decomposition (orig `G_a - G_b`):**
  - `F1 A vs C_rho0.01` (`+0.00433`): `tempE = +0.00376`, `meanE = +0.00138` (`fo2 = +0.00190`, `cross = -0.00052`), `meanA = -0.00004`, `tempA = -0.00076`.
  - `F1 A vs CV_1SE` (`+0.00390`): `tempE = +0.00334`, `meanE = +0.00155` (`fo2 = +0.00167`, `cross = -0.00012`), `meanA = +0.00003`, `tempA = -0.00101`.
  - `C1 A vs C_rho0.01` (`-0.00407`): `meanE = -0.00384` (`fo2 = -0.00138`, `cross = -0.00246`), `tempE = -0.00136`, `meanA = +0.00032`, `tempA = +0.00080`.
- **Intervention effect across representations:** Under `P_offset`, `C1` and `C2` converge across `A/H/C_rho0.01/fixed_norm100` to `N3`, eliminating their `N3/N6` disagreements. For `F1`, the `A vs C` (`N9/N3`) and `A vs CV_1SE` (`N9/N6`) disagreements persist, though `F1 A` bootstrap stability drops from `0.91` (`orig`) to `0.46` (`P_offset`).

## 3. Metric Sensitivity (`R15B_METRIC_SENSITIVITY.csv`)
On identical fitted predictions (`orig` mode, 30 cells = `6 reps × 5 arms`):
- All three metrics (`NMSE`, temporal `Pearson r`, `R2`) agree in only **`6 / 30`** cells.
- `NMSE` vs `Pearson r` disagree in **`20 / 30`** cells; `NMSE` vs `R2` disagree in **`4 / 30`** cells.

## 4. Verification, Limitations, Resources, and STOP
- **Standalone `sklearn` verification (`R15B_VERIFICATION_RECEIPT.json`):** **PASS 12/12** (`planned=12, executed=12, independently_compared=12, skipped=0, failed=0`), `nmse_diff = 0.00e+00`, `max g0_rel = 8.51e-17`, `max pred_rel = 2.34e-16`. Initial run under absolute `1e-11` tolerance flagged raw-BOLD scale (`~1e5`, variance `~8e9`); preserved transparently and resolved with scale-aware relative tolerance (`<= 1e-12`).
- **Limitations:** Retrospective conditional inference (`n=13`, fixed 10-participant training core / overlapping universes); all real-data configurations fail usefulness baselines (`0/90`); no universal mechanism or mitigation claims.
- **Resources (`R15B_RESOURCE_LEDGER.json`):** CPU **`~0.50 / 40` core-hours** (`r15b_engine.py` `1700.9s = 0.472 core-h`), workers **`1 / 6`**, RAM **`<2 / 16` GB**, GPU **`0`**, incremental private storage **`<0.01 / 4` GB**, downloads **`0` B**.
- **STOP after ICME-R15B.** No R12J, R14C, new datasets, neural training, mitigation search, or manuscript drafting.
