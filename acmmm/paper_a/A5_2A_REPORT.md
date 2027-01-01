# A5-2A — Failure-Conditioned GQA Semantic Composition Coverage (`N = 16`, `K2` vs `K4`)

- **Stage:** `A5-2A` (branch `codex/acmmm-audit`, pre-outcome freeze `a99f22eb00711b5a23658e460d819b4c403bc6e6`)
- **Status:** `A5_2A_BUILD_COMPLETE` / `A5_2A_TRAIN_EVAL_COMPLETE` / `A5_2A_VERIFY_PASS`
- **Scope:** Exact pair-counterbalanced `K2` vs `K4` corrective training (`N=16` unique pairs, `4` preds) reusing all `15` A5-1D `CONTROLLED MUL` epoch-10 `ELIGIBLE FAM_N16_K24` witnesses verbatim. `60` corrective runs + `5` shared `REPLAY128` controls = `65` runs. No downloads, extraction, backbone training, or sealed access.

## 1. Primary & Secondary Contrast Results (`K4 − K2`, rotations avg within draw, draws avg within seed)

| Regime | Update | `K4` | `K2` | `REPLAY128` | `K4 − K2` (SD) | Range | Sign (`+/−/=`) | `K4 − REP` | `K2 − REP` |
|---|---|---|---|---|---|---|---|---|---|
| **`UC_bal` (Primary)** | **`u80`** | **`0.4581`** | **`0.4557`** | `0.4547` | **`+0.002344`** (`0.004454`) | `[-0.003906, +0.006510]` | **`3+ / 1− / 1=`** | `+0.003385` | `+0.001042` |
| `UC_bal` | `u160` | `0.4599` | `0.4625` | `0.4547` | `-0.002604` (`0.003566`) | `[-0.006510, +0.002604]` | `1+ / 4− / 0=` | `+0.005208` | `+0.007812` |
| `WP_bal` | `u80` | `0.3911` | `0.3935` | `0.3875` | `-0.002344` (`0.004454`) | `[-0.006510, +0.005208]` | `1+ / 4− / 0=` | `+0.003646` | `+0.005990` |
| `WP_bal` | `u160` | `0.3911` | `0.3922` | `0.3875` | `-0.001042` (`0.006066`) | `[-0.010417, +0.006510]` | `1+ / 2− / 2=` | `+0.003646` | `+0.004688` |

**Per-seed primary differences (`K4 − K2`, `UC_bal`, `u80`):** `42: -0.003906`, `1027: +0.006510`, `3407: +0.002604`, `67: +0.006510`, `666: 0.000000`.

## 2. Acquisition, Unselected Witnesses, Transitions, UI & Retention

| Metric | `u0` | `u80 K2` | `u80 K4` | `u80 REPLAY128` | `u160 K2` | `u160 K4` | `u160 REPLAY128` |
|---|---|---|---|---|---|---|---|
| `SELECTED_16` pair acc | `0.0000` | `1.0000` | `1.0000` | — | `1.0000` | `1.0000` | — |
| `UNSELECTED_16` pair acc | `0.0000` | `0.0979` | **`0.1354`** | — | `0.1083` | **`0.1437`** | — |
| `UC_bal` net gain (rep / reg) | `0.0000` | `+0.0057` (`7.2/6.5`) | **`+0.0081`** (`7.3/6.3`) | `+0.0047` (`6.0/5.4`) | **`+0.0125`** (`8.2/6.6`) | `+0.0099` (`8.1/6.9`) | `+0.0047` (`6.8/6.2`) |
| `WP_bal` net gain | `0.0000` | **`+0.0091`** | `+0.0068` | `+0.0031` | **`+0.0078`** | `+0.0068` | `+0.0031` |
| `UI` all pair acc | `0.5208` | `0.5398` | `0.5405` | — | `0.5332` | `0.5358` | — |
| `UI` exposed macro (denom) | `0.4950 / 0.4922` | `0.5078` (`7.0`) | `0.5055` (`14.0`) | — | `0.5134` (`7.0`) | `0.5137` (`14.0`) | — |
| `UI` unexposed macro (denom) | `0.5148 / 0.5250` | `0.5328` (`22.3`) | `0.5479` (`15.3`) | — | `0.5264` (`22.3`) | `0.5378` (`15.3`) | — |
| `retention_v2` ov / yn / non-yn | `0.4494/0.6170/0.3597` | `0.4519/0.6209/0.3616` | `0.4519/0.6207/0.3616` | `0.4522/0.6215/0.3616` | `0.4533/0.6220/0.3630` | `0.4531/0.6218/0.3629` | `0.4536/0.6230/0.3630` |

## 3. Verification, Discrepancies & Resources

- **`A5_2A_VERIFY_PASS`** (`91.22s`, `zero_production_imports = true`): verified manifest/schedule SHA-256 (`f331078d...`), exact counterbalancing (`K2-A∪B == K4-A∪B`), cycle visits, probe disjointness, **all `130/130` retained checkpoints** (`u80`, `u160`) in pure-NumPy FP64 (`66,560` endpoint predictions, **`0` raw ties, `0` non-tie mismatches**), primary contrast reproduction (`diff = 2.5e-07`), and **`8/8` exact mutation rejections** through `validate_bundle`.
- One benign PyTorch `TypedStorage` warning on GPU stderr; exit `0:0`.
- **Resources:** GPU `00:01:06` (`0.02 / 3.0` A6000 GPU-h), CPU `15606274` (`00:01:46`) + `15606278` (`00:04:24`) + `15606280` (`00:07:52`) = **`00:14:02` (`0.23 / 30.0` core-h)**, private storage `1.5 GiB / 15.0 GiB`.
- **Public Artifacts:** `A5_2A_{EVAL_RESULTS,RETENTION_RESULTS,UI_EXPOSURE_RESULTS}.csv`, `receipts/A5_2A_{BUILD,TRAIN,VERIFY}_RECEIPT.json`.
