# A5-1D — GQA Failure Decomposition, 2×2 Counterfactuals & Failure-Conditioned Feasibility

- **Stage:** `A5-1D` (branch `codex/acmmm-audit`, pre-execution freeze `390a9fde889104c1c091a6f9ddd60474ec65c5ec`)
- **Status:** `A5_1D_AUDIT_COMPLETE` / `A5_1D_VERIFY_PASS` (SLURM `15606174`, `00:04:04`, `0:0`)
- **Scope:** CPU-only diagnostics reusing all 40 A5-1C2 epoch-10 checkpoints, CLIP caches, A5-1B banks, and A5-1C1 balanced probes. No training, downloads, feature extraction, or sealed access.

## 1. Failure Decomposition (epoch 10, 5-seed mean, `n = 128` pairs)

| Bg | Head | Set | `M` | `COMP` | `OVER` (`R>0`) | `REV` (`R<0`) | `NEUT` | `gap` | `R_mean` | `B_mean` | `|B|` | `CE` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `CTRL` | `QONLY` | `UC_bal` | `20.4` | `0.0` | `48.6` | `59.0` | `0.0` | `0.0000` | `+0.037` | `+0.011` | `0.409` | `0.723` |
| `CTRL` | `IONLY` | `UC_bal` | `12.8` | `11.2` | `34.0` | `70.0` | `0.0` | `0.0875` | `-0.020` | `-0.055` | `0.221` | `1.681` |
| `CTRL` | `ADD` | `UC_bal` | `20.6` | `0.2` | `41.0` | `66.2` | `0.0` | `0.0016` | `+0.004` | `+0.097` | `0.527` | `0.774` |
| **`CTRL`** | **`MUL`** | **`UC_bal`** | **`57.6`** | **`0.2`** | **`34.6`** | **`35.6`** | **`0.0`** | **`0.0016`** | **`+1.130`** | **`+0.331`** | **`1.415`** | **`0.737`** |
| `CTRL` | `QONLY` | `WP_bal` | `34.4` | `2.6` | `54.2` | `36.8` | `0.0` | `0.0203` | `+0.393` | `+0.425` | `0.691` | `1.262` |
| `CTRL` | `IONLY` | `WP_bal` | `15.2` | `13.6` | `35.6` | `63.6` | `0.0` | `0.1062` | `-0.000` | `-0.001` | `0.195` | `1.673` |
| `CTRL` | `ADD` | `WP_bal` | `32.4` | `3.8` | `55.6` | `36.2` | `0.0` | `0.0297` | `+0.418` | `+0.454` | `0.768` | `1.361` |
| **`CTRL`** | **`MUL`** | **`WP_bal`** | **`49.2`** | **`8.6`** | **`35.8`** | **`34.4`** | **`0.0`** | **`0.0672`** | **`+1.236`** | **`+0.082`** | **`1.274`** | **`1.371`** |
| `NAT` | `MUL` | `UC_bal` | `62.4` | `0.2` | `32.6` | `32.8` | `0.0` | `0.0016` | `+1.112` | `-0.329` | `1.082` | `0.598` |
| `NAT` | `MUL` | `WP_bal` | `68.2` | `0.0` | `33.6` | `26.2` | `0.0` | `0.0000` | `+1.444` | `-0.768` | `1.185` | `0.530` |

**Top competitor answers (`CONTROLLED__MUL`, `WP_bal`):** `"right" (30)`, `"left" (29)`, `"front" (4)`, `"blue" (1)`. On `UC_bal`: `"hill" (1)`. Thus `CONTROLLED__MUL` reaches the same binary-restricted pair accuracy on `WP_bal` (`0.4516`) as `UC_bal` (`0.4516`), with the `0.0672` full-vs-restricted gap driven by non-binary spatial competitor outputs on withheld predicates.

## 2. 2×2 Interaction Counterfactuals (`CONTROLLED`, 5-seed mean)

Identities verified to machine precision: `max |R - (V+Q)| = 1.78e-15`, `max |B - (GM+I)| = 1.78e-15`. Model invariants: `ADD max |I| = 1.78e-15`, `QONLY max |V| = 2.22e-16 / |I| = 1.11e-16`, `IONLY max |Q| = 0.0 / |I| = 0.0`.

| Set | Head | `V_mean` | `Q_mean` | `I_mean` | `|I|_mean` | `orig` pair | `swap` pair | `orig_yn` | `swap_yn` |
|---|---|---|---|---|---|---|---|---|---|
| `UC_bal` | `QONLY` | `+0.000` | `+0.037` | `+0.000` | `0.000` | `0.1594` | `0.1328` | `0.1594` | `0.1328` |
| `UC_bal` | `IONLY` | `-0.020` | `+0.000` | `+0.000` | `0.000` | `0.1000` | `0.1000` | `0.1875` | `0.1875` |
| `UC_bal` | `ADD` | `-0.035` | `+0.039` | `+0.000` | `0.000` | `0.1609` | `0.1422` | `0.1625` | `0.1437` |
| **`UC_bal`** | **`MUL`** | **`+1.063`** | **`+0.068`** | **`-0.021`** | **`0.298`** | **`0.4500`** | **`0.4031`** | **`0.4516`** | **`0.4078`** |
| `WP_bal` | `QONLY` | `+0.000` | `+0.393` | `+0.000` | `0.000` | `0.2688` | `0.0406` | `0.2891` | `0.0484` |
| `WP_bal` | `IONLY` | `-0.000` | `+0.000` | `+0.000` | `0.000` | `0.1187` | `0.1187` | `0.2250` | `0.2250` |
| `WP_bal` | `ADD` | `-0.001` | `+0.419` | `+0.000` | `0.000` | `0.2531` | `0.0500` | `0.2828` | `0.0703` |
| **`WP_bal`** | **`MUL`** | **`+0.851`** | **`+0.385`** | **`-0.061`** | **`0.279`** | **`0.3844`** | **`0.2531`** | **`0.4516`** | **`0.3250`** |

Diagnostics conditional on semantic compatibility; no causal mediation inferred.

## 3. Failure-Conditioned Feasibility & Original `N64` Arms (`CONTROLLED__MUL` e10)

### Counterbalanced family feasibility (out of `15 = 5 seeds × 3 draws`, existing `K8_N256` banks only)

| Family | Universe | `ELIGIBLE` | `STRICT_ELIGIBLE` |
|---|---|---|---|
| **`FAM_N16_K24`** (`K=[2,4], N=16`) | `4` comps/pred, `≥2` pairs/comp | **`15 / 15`** | **`14 / 15`** |
| `FAM_N16_K124` (`K=[1,2,4], N=16`) | `4` comps/pred, `≥4` pairs/comp | `3 / 15` | `0 / 15` |
| `FAM_N32_K24` (`K=[2,4], N=32`) | `4` comps/pred, `≥4` pairs/comp | `3 / 15` | `0 / 15` |
| `FAM_N32_K248` (`K=[2,4,8], N=32`) | `8` comps/pred, `≥4` pairs/comp | `0 / 15` | `0 / 15` |

### Original 7 `A5-1B` `N64` arms (`CONTROLLED__MUL` e10, mean across 5 seeds × 3 draws)

| Arm | Comps | `q/c` | `M` | `P` | `CF` | `elig_rate` | `strict_rate` | `CE` | `R_mean` |
|---|---|---|---|---|---|---|---|---|---|
| `K2_g0` | `8` | `8` | `30.2` | `27.1` | `6.7` | `0.528` | `0.417` | `0.720` | `+1.388` |
| `K2_g1` | `8` | `8` | `33.1` | `24.2` | `6.7` | `0.483` | `0.376` | `0.657` | `+1.456` |
| `K2_g2` | `8` | `8` | `31.3` | `26.5` | `6.2` | `0.511` | `0.403` | `0.677` | `+1.627` |
| `K2_g3` | `8` | `8` | `29.5` | `26.3` | `8.2` | `0.540` | `0.406` | `0.706` | `+1.164` |
| `K4_g01` | `16` | `4` | `31.7` | `25.5` | `6.9` | `0.505` | `0.396` | `0.707` | `+1.408` |
| `K4_g23` | `16` | `4` | `30.7` | `26.2` | `7.1` | `0.521` | `0.405` | `0.692` | `+1.416` |
| `K8_all` | `32` | `2` | `28.9` | `28.8` | `6.3` | `0.548` | `0.450` | `0.742` | `+1.243` |

## 4. Independent Verification, Discrepancies & Resources

- **`A5_1D_VERIFY_PASS`** (`57.66s`, `zero_production_imports = true`): verified `320` decomp rows, `320` counterfactual rows, **`35/35` private witnesses (`1,312` pairs)** from raw metadata + caches + weights, and **`8/8` exact mutation rejections** through `validate_bundle`.
- Historical tie preserved: `A5-1C2 CONTROLLED__MUL__s1027__e10 UI` FP64 gap `1.805e-08`.
- Two benign PyTorch `TypedStorage` deprecation warnings on stderr; exit `0:0`.
- **Resources:** CPU `00:16:16` (`0.27 / 30.0` core-h), GPU `0`, private storage `248 KiB / 5.0 GiB`.
- **Public Artifacts:** `A5_1D_{FAILURE_DECOMPOSITION,COUNTERFACTUAL_2X2,FEASIBILITY_SUMMARY,N64_ARMS_AUDIT}.csv`, `receipts/A5_1D_{AUDIT,VERIFY}_RECEIPT.json`.
