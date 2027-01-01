# A5-2C — GQA Transfer-Localization and Wording-Robustness Audit (EXPLORATORY)

- **Stage:** `A5-2C` (branch `codex/acmmm-audit`, pre-execution freeze `3377bab68d1d93d080b52fa7cdccaf88a8991d85`)
- **Status:** `A5_2C_AUDIT_COMPLETE` / `A5_2C_VERIFY_PASS` (SLURM `15606508`, `00:06:32`, `0:0`)
- **Scope:** CPU-only **EXPLORATORY** audit reusing A5-1C2 `u0`, A5-2A `REPLAY128` `{u80, u160}`, and A5-2B `450` `{u80, u160}` checkpoints. Zero training, downloads, feature extraction, new splits, or sealed access.

## 1. Primary Exploratory Diagnostic: `K4_N64` Within-Target Transfer (`[1 direct, 1 same_comp_unsel, 2 comp_absent]`)

Evaluated on identical untrained targets across the 256-pair bank (rotations averaged per pair, draws averaged within seed; `5` seeds):

| Update | Baseline State | Group | `scu − absent` (SD) | Range | Sign (`+/−/=`) | `scu − REP` | `absent − REP` |
|---|---|---|---|---|---|---|---|
| **`u80`** | **`INIT_FAIL`** | **`ALL`** | **`+0.047614`** (`0.016435`) | `[+0.018853, +0.059593]` | **`5+ / 0− / 0=`** | **`+0.063734`** (`5+/0−`) | `+0.016120` (`3+/2−`) |
| `u80` | `INIT_FAIL` | `G01` | `+0.048079` (`0.018526`) | `[+0.018651, +0.064555]` | `5+ / 0− / 0=` | — | — |
| `u80` | `INIT_FAIL` | `G23` | `+0.046536` (`0.022089`) | `[+0.017663, +0.077791]` | `5+ / 0− / 0=` | — | — |
| **`u160`** | **`INIT_FAIL`** | **`ALL`** | **`+0.055826`** (`0.018842`) | `[+0.032912, +0.082929]` | **`5+ / 0− / 0=`** | — | — |
| `u80` | `INIT_MAST` | `ALL` | `+0.008013` (`0.022503`) | `[-0.017778, +0.041640]` | `3+ / 2− / 0=` | — | — |
| `u160` | `INIT_MAST` | `ALL` | `+0.002711` (`0.023771`) | `[-0.031707, +0.033515]` | `3+ / 2− / 0=` | — | — |

Per-seed `u80 INIT_FAIL ALL` (`scu − absent`): `42: +0.050184`, `1027: +0.055747`, `3407: +0.018853`, `67: +0.053693`, `666: +0.059593`. Transfer is consistent across both rotation groups (`G01: +0.0481`, `G23: +0.0465`), showing minimal rotation-group confounding.

## 2. Other Conditions (`256`-bank, `u80`, `INIT_FAIL`) & Fixed `UI` Exposure Deltas vs `REPLAY128`

| Condition | `dir` | `scu` | `abs` | `REPLAY128` | `UI exp − REP` (`n_comps`) | `UI unexp − REP` (`n_comps`) |
|---|---|---|---|---|---|---|
| `K2_N64` | `0.7386` | — | `0.0811` | `0.0676` | **`+0.0394`** (`7.3`) | `+0.0051` (`22.0`) |
| `K4_N64` | — | — | — | `0.0676` | **`+0.0246`** (`14.7`) | `+0.0016` (`14.7`) |
| `K8_N64` | `0.7437` | `0.1046` | — | `0.0676` | `+0.0166` (`29.3`) | — |
| `K8_N128` | `0.4162` | `0.1105` | — | `0.0676` | `+0.0251` (`29.3`) | — |
| `K8_N256` | `0.2359` | — | — | `0.0676` | **`+0.0339`** (`29.3`) | — |

## 3. Wording-Robustness & `V/Q/I` Decomposition of A5-2B `C1/C2`

| Contrast | Update / Probe / Metric | Mean (SD) | Sign (`+/−/=`) |
|---|---|---|---|
| `C1 (K8_N64 − K2_N64)` | `u80 UC_bal` orig full / swap full | `-0.002604` (`0.006176`) / `+0.000651` (`0.003019`) | `2+/3−/0=` / `3+/2−/0=` |
| `C1 (K8_N64 − K2_N64)` | `u80 WP_bal` orig full / orig yn / swap full | `-0.001432` / `-0.001953` / `-0.000911` | `2+/3−` / `1+/4−` / `1+/3−/1=` |
| `C2 (K8_N256 − K8_N64)` | `u80 UC_bal` orig full / swap full | `+0.002734` (`0.005608`) / **`+0.005078`** (`0.006693`) | `2+/2−/1=` / **`4+/1−/0=`** |
| `C2 (K8_N256 − K8_N64)` | `u160 UC_bal` orig full / swap full | **`+0.010417`** (`0.008171`) / **`+0.005078`** (`0.005974`) | **`5+/0−/0=`** / **`4+/1−/0=`** |
| `C2 (K8_N256 − K8_N64)` | `u160 UC_bal` `V` / `Q` / `I` | `-0.014272` (`0+/5−`) / `+0.000498` / `-0.000362` | lower `|V|` logit scale |

## 4. Bug Caught by Zero-Import Verifier, Verification & Resources

- **Bug caught & fixed:** Initial run `15606490` failed independent verification (`spot_diff = 0.014389 = 2/139`). Root cause isolated via `15606501`: line 291 of `acmmm/paper_a/a5_2c_audit.py` summed two `np.bool_` values (`True + True == True`), clipping `comp_absent` from `1.0` to `0.5` whenever both absent rotations were correct (which inflated `INIT_MAST` to a spurious `+0.454`!). Fixed with explicit `float(...)` casts and verified no other occurrences exist.
- **Verified rerun (`15606508`, `A5_2C_VERIFY_PASS`, `32.46s`, `zero_production_imports = true`):** `k4_contrast_diff = 6.67e-08`, `spot_replay_s42_d0_u80_diff = 3.45e-07`, all 5 CSV SHA-256s verified, and **`8/8` exact mutation rejections** through `validate_bundle`.
- **Resources:** CPU `15606490` (`00:34:40` failed preserved) + `15606501` (`00:05:04`) + `15606508` (`00:26:08`) = **`01:05:52` (`1.10 / 30.0` core-h)**, GPU `0`, private storage `176 KiB / 5.0 GiB`.
- **Public Artifacts:** `A5_2C_{K4_WITHIN_TARGET,OTHER_COND_BANK,UI_EXPOSURE_DELTA,PROBE_WORDING_DECOMP,PREDICATE_HETEROGENEITY}.csv`, `receipts/A5_2C_{AUDIT,VERIFY}_RECEIPT.json`.
