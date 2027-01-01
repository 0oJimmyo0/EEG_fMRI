# A5-2B — GQA Composition vs Instance Coverage (Exact Aggregate Pair Counterbalancing)

- **Stage:** `A5-2B` (branch `codex/acmmm-audit`, pre-outcome freeze `3042bc88f55868955d82626463d9d30550e1947a`)
- **Status:** `A5_2B_BUILD_COMPLETE` / `A5_2B_TRAIN_EVAL_COMPLETE` / `A5_2B_VERIFY_PASS`
- **Scope:** `15` arms × `3` draws × `5` seeds = `225` new mixed-supervision runs (`450` retained `u80`/`u160` checkpoints) reusing original A5-1B `control_K8_N256` banks (`256` pairs/draw), exact A5-2A background schedules, and A5-2A `REPLAY128` controls. No downloads, extraction, backbone training, or sealed access.

## 1. Primary & Secondary Contrasts (rotations avg within condition, draws avg within seed)

| Contrast | Regime / Update | Mean (SD) | Range | Sign (`+/−/=`) | Per-seed diffs (`42, 1027, 3407, 67, 666`) |
|---|---|---|---|---|---|
| **`C1: K8_N64 − K2_N64` (Primary)** | **`UC_bal u80`** | **`-0.002604`** (`0.006176`) | `[-0.013021, +0.002604]` | **`2+ / 3− / 0=`** | `-0.013021, +0.002604, +0.001302, -0.002604, -0.001302` |
| **`C2: K8_N256 − K8_N64` (Primary)** | **`UC_bal u80`** | **`+0.002734`** (`0.005608`) | `[-0.002604, +0.009115]` | **`2+ / 2− / 1=`** | `+0.009115, +0.008464, -0.001302, 0.000000, -0.002604` |
| `C1: K8_N64 − K2_N64` | `UC_bal u160` | `-0.005469` (`0.006853`) | `[-0.015625, +0.002604]` | `1+ / 4− / 0=` | `-0.015625, -0.001302, +0.002604, -0.006510, -0.006510` |
| **`C2: K8_N256 − K8_N64`** | **`UC_bal u160`** | **`+0.010417`** (`0.008171`) | `[+0.001953, +0.023438]` | **`5+ / 0− / 0=`** | `+0.006510, +0.001953, +0.012370, +0.023438, +0.007812` |
| `C1: K8_N64 − K2_N64` | `WP_bal u80` | `-0.001432` (`0.005664`) | `[-0.007812, +0.004557]` | `2+ / 3− / 0=` | `-0.003906, -0.007812, -0.004557, +0.004557, +0.004557` |
| `C2: K8_N256 − K8_N64` | `WP_bal u80` | `-0.000521` (`0.008124`) | `[-0.012370, +0.010417]` | `2+ / 3− / 0=` | `-0.012370, -0.001302, +0.010417, +0.001302, -0.000651` |

## 2. Condition Means (`UC_bal` / `WP_bal` strict pair acc)

| Condition | `u80 UC_bal` | `u160 UC_bal` | `u80 WP_bal` | `u160 WP_bal` |
|---|---|---|---|---|
| `REPLAY128` (reused A5-2A) | `0.4547` | `0.4547` | `0.3875` | `0.3875` |
| `K2_N64` | `0.4603` | `0.4638` | `0.3931` | `0.3909` |
| `K4_N64` | `0.4566` | `0.4600` | `0.3940` | `0.3922` |
| `K8_N64` | `0.4577` | `0.4583` | `0.3917` | `0.3944` |
| `K8_N128` | `0.4596` | `0.4661` | `0.3943` | `0.3951` |
| **`K8_N256`** | **`0.4604`** | **`0.4688`** | `0.3911` | `0.3938` |

## 3. Acquisition, Transitions, `UI` & `retention_v2`

| Update | Condition | `SEL` (init fail / mast) | `UC_bal` net (`rep/reg`) | `UI` all (`exp`) | `retention_v2` ov / yn / non-yn |
|---|---|---|---|---|---|
| `u80` | `K2_N64` | `0.8648` (`0.7379 / 0.9987`) | `+0.0103` (`7.0 / 5.6`) | `0.5388` (`0.5567`) | `0.4521 / 0.6218 / 0.3613` |
| `u80` | `K4_N64` | `0.8622` (`0.7317 / 1.0000`) | `+0.0066` (`6.9 / 6.0`) | `0.5393` (`0.5436`) | `0.4521 / 0.6218 / 0.3612` |
| `u80` | `K8_N64` | `0.8677` (`0.7445 / 0.9995`) | `+0.0077` (`6.7 / 5.8`) | `0.5436` (`0.5346`) | `0.4521 / 0.6218 / 0.3613` |
| `u80` | `K8_N128` | `0.6969` (`0.4159 / 0.9953`) | `+0.0096` (`6.8 / 5.5`) | `0.5492` (`0.5430`) | `0.4522 / 0.6225 / 0.3611` |
| `u80` | `K8_N256` | `0.5990` (`0.2359 / 0.9852`) | `+0.0104` (`6.7 / 5.3`) | `0.5550` (`0.5518`) | `0.4524 / 0.6231 / 0.3611` |
| `u160` | `K2_N64` | `0.9768` (`0.9549 / 1.0000`) | `+0.0138` (`8.3 / 6.5`) | `0.5349` (`0.5585`) | `0.4532 / 0.6222 / 0.3628` |
| `u160` | `K4_N64` | `0.9836` (`0.9679 / 1.0000`) | `+0.0100` (`8.1 / 6.8`) | `0.5364` (`0.5494`) | `0.4532 / 0.6223 / 0.3628` |
| `u160` | `K8_N64` | `0.9883` (`0.9775 / 1.0000`) | `+0.0083` (`8.1 / 7.0`) | `0.5378` (`0.5311`) | `0.4532 / 0.6222 / 0.3628` |
| `u160` | `K8_N128` | `0.8612` (`0.7318 / 0.9989`) | `+0.0161` (`8.3 / 6.3`) | `0.5476` (`0.5392`) | `0.4532 / 0.6225 / 0.3627` |
| `u160` | **`K8_N256`** | `0.6966` (`0.4183 / 0.9927`) | **`+0.0187` (`9.1 / 6.7`)** | **`0.5601` (`0.5567`)** | `0.4534 / 0.6232 / 0.3626` |

## 4. Independent Verification, Discrepancies & Resources

- **`A5_2B_VERIFY_PASS`** (`201.56s`, `zero_production_imports = true`): verified manifest/schedule SHA-256 (`fc6c64d8...`), exact 256-pair partition inside every condition/draw, exposure balance (`max-min <= 1`), probe disjointness, **all `450/450` retained checkpoints** in pure-NumPy FP64 (`230,400` endpoint predictions: **`0` non-tie mismatches**, `1` raw FP32/FP64 boundary tie on `TB_R4_d1__s1027__K8_N64_q0__u80 uc_p1[82]`, gap `6.647e-07`), `C1/C2` reproduction (`1.67e-07` / `3.75e-07`), and **`8/8` exact mutation rejections** through `validate_bundle`.
- One benign PyTorch `TypedStorage` warning on GPU stderr; exit `0:0`.
- **Resources:** GPU `00:02:33` (`0.04 / 3.0` A6000 GPU-h), CPU `15606316` (`00:01:48`) + `15606321` (`00:10:12`) + `15606326` (`00:15:36`) = **`00:27:36` (`0.46 / 40.0` core-h)**, private storage **`5.0 GiB / 25.0 GiB`**.
- **Public Artifacts:** `A5_2B_{EVAL_RESULTS,RETENTION_RESULTS,ACQ_RESULTS,UI_EXPOSURE_RESULTS}.csv`, `receipts/A5_2B_{BUILD,TRAIN,VERIFY}_RECEIPT.json`.
