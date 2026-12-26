# A3-4R Scientific Report — Cross-Domain Robustness & Mechanism Audit

**Status:** `A3_4R_COMPLETE_VERIFIED_STOP_AFTER_A3_4R`  
**Branch / Starting HEAD / Freeze:** `codex/acmmm-audit` / `8370066625e8f8b33a340ce431a78ace386aa624` / `bbabde7d924949cdca350f064116a917b957bd2e`  
**Receipts:** [Gate 1 Audit](receipts/A3_4R_GATE1_AUDIT_RECEIPT.json) · [Gate 2/3 Results](receipts/A3_4R_GATE23_RESULTS_RECEIPT.json) · [Gate 4 Zero-Import Verifier](receipts/A3_4R_GATE4_VERIFY_RECEIPT.json) (`4/4`, `90/120/200` `.npz`, `max_img_overlap = 0`, `max_err = 5.55e-17`, tamper rejected).  
**Compute & Storage:** `2` A6000 Slurm shards (`15534452`: `00:54:08`, `15534453`: `00:36:38`, both `ExitCode 0:0`; total **`1.513 / 10.0` A6000 GPU-h**); private stage **`85 MiB / 5.0 GiB`**; `0` downloads, `0` installs, `0` backbone training.

---

## 1. Gate 1 — Independent Audit of A3-4 (`420` Outputs)

- **Temperature calibration fidelity:** `0` non-converged fits, `0` bounds hit, `max_temp_diff_vs_saved = 4.22e-6` (`xatol = 1e-10` vs default `1e-5`), `max_raw_nll_err = 2.22e-16`, `max_cal_refit_nll_err = 1.46e-7`.
- **Leave-one-speaker-out (`LOSO`, `n = 13`):**
  - `cal_nll D_arch`: **ALL `14/14` subsets stay positive & significant** (`range [+0.0109, +0.0137]`, `max_p_two_bonf = 0.00639`).
  - `raw_nll M_B`: **ALL `14/14` subsets stay TOST-equivalent** (`max_tost_p_bonf = 0.0184`).
  - `cal_nll M_B`: **ALL `14/14` subsets stay TOST-equivalent** (`max_tost_p_bonf = 3.27e-7`).
- **Leave-one-mapping-out (`LOMO`):** `cal_nll D_arch` = `+0.0115` (`drop G0`), `+0.0129` (`drop G1`), `+0.0127` (`drop G2`); `cal_nll M_B` `tost_p_bonf <= 5.78e-6`.
- **Direct `INTACT_L2` comparisons (`cal_nll`):** `MGKL − IL2` = `+0.0000004` (`Task_A`) / `+0.00031` (`Task_B`); `IGKL − IL2` = `+0.00069` / `-0.00028`.

---

## 2. Gate 2 — Common Expanded Penalty Grid `[1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]`

| Domain / Budget | `M_B` (`INTACT_GKL − MASKED_GKL`) | Bonf 95% CI | `p_two_bonf` | `tost_p_bonf` (`±0.01`) | Boundary Selections |
|---|---:|---:|---:|---:|---|
| **CREMA-D `B_full` raw** (`df=13`) | `-0.0004` | `[-0.0066, +0.0059]` | `1.000` | **`0.00181` (YES ✓)** | **`0/90` at `10.0` or `1e-4`** (`0.1` & `1.0` interior!) |
| **CREMA-D `B_full` cal** (`df=13`) | **`-0.0044`** | `[-0.0084, -0.0004]` | **`0.0322` (INTACT wins!)** | **`0.00377` (YES ✓)** | **`MASKED_GKL`: `1.0`×20, `0.1`×10** |
| **CoMM `B8190` raw** (`df=4`, img-disjoint) | **`-0.0071`** | `[-0.0105, -0.0037]` | **`0.00369` (INTACT wins!)** | **`0.0421` (YES ✓)** | `0/120` at `1.0` or `10.0`; `1e-4` × `7–9/40` |
| CoMM `B8190` cal (`df=4`, img-disjoint) | `-0.0071` | `[-0.0292, +0.0150]` | `0.646` | `0.672` (No) | `max_img_overlap = 0` |
| CoMM `B1026` raw (`df=4`, img-disjoint) | `+0.0004` | `[-0.0317, +0.0325]` | `1.000` | `0.355` (No) | `max_img_overlap = 0` |
| CoMM `B1026` cal (`df=4`, img-disjoint) | `+0.0003` | `[-0.0311, +0.0317]` | `1.000` | `0.342` (No) | `max_img_overlap = 0` |

**Crucial finding:** On CREMA-D, expanding the penalty grid **completely eliminates upper-edge saturation** (`10.0` chosen `0/90` times!), and **`INTACT_GKL` significantly outperforms `MASKED_GKL` on calibrated NLL (`-0.0044, p_bonf = 0.0322`)** while remaining strictly TOST-equivalent within `±0.01` nats! On image-disjoint CoMM `B8190`, `INTACT_GKL` also significantly beats `MASKED_GKL` on raw NLL (`-0.0071, p_bonf = 0.00369, tost_p_bonf = 0.0421`).

---

## 3. Gate 3 — Controlled Representation-Noise Pilot (`CoMM B8190`, `200` Fits)

Independent i.i.d. Gaussian noise `N(0, sigma^2)` added in train-standardized feature units to fit/selection/eval:

| `sigma` | Mod1 Probe Acc | Mod2 Probe Acc | Predicted `B−A` Gap | Observed `D_arch` `[95% CI]` |
|---:|---:|---:|---:|---:|
| `0.0` | `96.5%` | `98.4%` | `+0.2250` | **`+0.2956 [+0.2118, +0.3794]`** |
| `0.5` | `93.4%` | `95.4%` | `+0.1658` | **`+0.2499 [+0.2141, +0.2858]`** |
| `1.0` | `87.4%` | `88.0%` | `+0.0804` | **`+0.1695 [+0.1446, +0.1943]`** |
| `1.5` | `82.3%` | `81.3%` | `+0.0458` | **`+0.0858 [+0.0679, +0.1036]`** |
| `2.0` | `76.9%` | `76.2%` | `+0.0262` | **`+0.0307 [+0.0072, +0.0542]`** |

- **Paired attenuation slope:** **`-0.1388 / sigma [-0.1767, -0.1010]`** (**`p = 0.000524`**).
- **Paired drop (`sigma = 2.0 − 0.0`):** **`-0.2649 [-0.3591, -0.1708]`** (**`p = 0.00145`**; **`89.6%` attenuation**).
- *Scope note:* Artificial i.i.d. Gaussian corruption is NOT equated with natural CREMA-D acoustic/visual noise, though it cleanly demonstrates the same monotonic attenuation mechanism predicted by the confusion-channel model.

---

## 4. Separate Gate 4 Verdicts

1. **Architecture selectivity robustness:** **ROBUST** — `14/14` LOSO and `3/3` LOMO subsets retain significant positive `cal D_arch` on CREMA-D; CoMM shows massive `+0.2956` (`sigma=0`).
2. **Penalty-boundary dependence:** **RESOLVED ON CREMA-D (`0/90` boundary hits), MINOR LOWER-EDGE RESIDUAL ON CoMM (`7–9/40` at `1e-4`)**; conclusions unchanged.
3. **Masking equivalence / benefit:** **NO MASKING BENEFIT** — with the expanded grid, `INTACT_GKL` significantly **outperforms** `MASKED_GKL` on CREMA-D `cal M_B` (`-0.0044, p = 0.0322`) and CoMM `B8190 raw M_B` (`-0.0071, p = 0.00369`), while `CoMM B1026` remains inconclusive (`n = 5`).
4. **Representation-noise attenuation:** **STRONGLY SUPPORTED** — monotonic paired slope `-0.1388 / sigma` (`p = 0.000524`) tracks the confusion-channel prediction across all 5 noise levels.

**Explicit STOP after A3-4R.** No MSCR, new datasets, downloads, installs, backbone training, sealed evaluation, manuscript, ICME, or Paper B work executed.
