# A5-1C2 — GQA Frozen-Feature Baseline Training & Corrective Eligibility Diagnosis

- **Stage:** `A5-1C2` (branch `codex/acmmm-audit`, pre-execution freeze `4e72544c137688f22307a242f4f06bf1ef3e934c`)
- **Status:** `A5_1C2_PREFLIGHT_PASS` / `A5_1C2_TRAIN_EVAL_COMPLETE` / `A5_1C2_VERIFY_PASS`
- **Scope:** Frozen 512-D CLIP ViT-B/16 baseline training (40 runs, 200 checkpoints) + outcome evaluation + corrective eligibility diagnosis on existing A5-1B/C1 banks. No corrective training, downloads, feature re-extraction, backbone updates, or sealed/val/test access.

## 1. Preflight & Vocabulary (`15605697`, `58.48s`)

- All 4 CLIP cache SHA-256 hashes verified; exact coverage of `943,000` raw records, `72,140` unique images, `537,837` unique normalized questions, `0/0/0` role overlaps, and balanced probe quotas (`32×4` each for `UC_bal` and `WP_bal`).
- **Fixed `bg_CONTROLLED_v2`-only vocabulary:** `1,162` normalized answers (`yes_idx=0`, `no_idx=1`; private SHA `c173ebb9ae05e5329ad97ab409dd855e5aba76bbfd645cdbaed46f16a02aed99`).
- **OOV by role:** `bg_CONTROLLED_v2 = 0/575,831 (0.0%)`, `bg_NATURAL_v2 = 45,529/821,415 (5.5428%, ignored via ignore_index=-100)`, `retention_v2 = 5,167/91,307 (5.6589%)`, `fit_banks / ui_banks / uc_bal / wp_bal = 0 (0.0%)`.

## 2. Epoch-10 Baseline Results (`15605700`, `20m25s`, 5-seed mean)

Exact A4-1B `VQAHead` (`QONLY`, `IONLY`, `ADD`, `MUL`), AdamW `lr=1e-3`, `wd=1e-4`, `batch=256`, 10 epochs, single-answer multiclass CE, shared shuffles within `(background, seed)`. Saved epochs `[0, 1, 2, 5, 10]`. Shared `UC_bal`/`WP_bal` evaluated once per model/checkpoint.

### `CONTROLLED` (primary)

| Head | `UC_bal` pair (SD) | `UC_bal` top-1 | `UC_bal` NLL | `WP_bal` pair (SD) | `WP_bal` top-1 | `WP_bal` NLL | `UI` macro pair (SD) | `retention_v2` ov / yn / non-yn |
|---|---|---|---|---|---|---|---|---|
| `QONLY` | `0.1594` (`0.0301`) | `0.5117` | `0.723` | `0.2687` (`0.0352`) | `0.5422` | `1.262` | `0.1522` (`0.0075`) | `0.3616 / 0.5660 / 0.2523` |
| `IONLY` | `0.1000` (`0.0289`) | `0.3352` | `1.681` | `0.1187` (`0.0289`) | `0.3734` | `1.673` | `0.1273` (`0.0235`) | `0.1691 / 0.4105 / 0.0401` |
| `ADD` | `0.1609` (`0.0290`) | `0.4914` | `0.774` | `0.2531` (`0.0251`) | `0.5070` | `1.361` | `0.2217` (`0.0189`) | `0.4333 / 0.5651 / 0.3628` |
| **`MUL`** | **`0.4500`** (`0.0263`) | **`0.6750`** | **`0.737`** | **`0.3844`** (`0.0338`) | **`0.5781`** | `1.371` | **`0.5208`** (`0.0173`) | **`0.4494 / 0.6170 / 0.3597`** |

### `NATURAL` (secondary)

| Head | `UC_bal` pair (SD) | `UC_bal` top-1 | `UC_bal` NLL | `WP_bal` pair (SD) | `WP_bal` top-1 | `WP_bal` NLL | `UI` macro pair (SD) | `retention_v2` ov / yn / non-yn |
|---|---|---|---|---|---|---|---|---|
| `QONLY` | `0.1703` (`0.0400`) | `0.5180` | `0.710` | `0.3922` (`0.0384`) | `0.6789` | `0.583` | `0.1322` (`0.0175`) | `0.3932 / 0.5965 / 0.2844` |
| `IONLY` | `0.1094` (`0.0472`) | `0.3250` | `1.694` | `0.1453` (`0.0279`) | `0.4094` | `1.647` | `0.1303` (`0.0179`) | `0.1687 / 0.4045 / 0.0426` |
| `ADD` | `0.1703` (`0.0470`) | `0.5086` | `0.742` | `0.4328` (`0.0290`) | `0.6969` | `0.594` | `0.1641` (`0.0301`) | `0.4731 / 0.5952 / 0.4078` |
| **`MUL`** | **`0.4875`** (`0.0211`) | **`0.6984`** | **`0.598`** | **`0.5328`** (`0.0411`) | **`0.7336`** | **`0.530`** | **`0.5149`** (`0.0399`) | **`0.4879 / 0.6462 / 0.4033`** |

Key observation: `MUL` outperforms `ADD` by **`+0.2891`** (`UC_bal`), **`+0.1313`** (`WP_bal`), and **`+0.2991`** (`UI` macro) strict pair accuracy under `CONTROLLED` training, while `ADD`, `QONLY`, and `IONLY` remain low (`0.1000–0.2687`).

## 3. Corrective Eligibility Diagnosis (`control_K8_N256`, epoch 10, mean across 5 seeds × 3 draws)

| Background | Head | `MASTERED` | `PARTIAL` | `COMPLETE_FAILURE` | `ELIGIBLE` (min/comp) | `STRICT_ELIGIBLE` (min/comp) | `K8 / K4 / K2` elig comps (/32) | `K8 / K4 / K2` strict comps (/32) |
|---|---|---|---|---|---|---|---|---|
| `CONTROLLED` | `QONLY` | `43.6` | `184.3` | `28.1` | `212.4` (`1.1`) | `182.3` (`0.4`) | `30.7 / 29.3 / 15.9` | `29.7 / 25.9 / 10.7` |
| `CONTROLLED` | `IONLY` | `37.0` | `129.5` | `89.5` | `219.0` (`4.0`) | `86.4` (`0.1`) | `32.0 / 31.7 / 10.5` | `24.2 / 10.2 / 0.1` |
| `CONTROLLED` | `ADD` | `51.5` | `168.7` | `35.7` | `204.5` (`2.6`) | `167.1` (`1.8`) | `31.9 / 30.1 / 8.9` | `31.7 / 25.5 / 3.9` |
| **`CONTROLLED`** | **`MUL`** | **`124.0`** | **`104.2`** | **`27.8`** | **`132.0`** (`0.1`) | **`102.5`** (`0.1`) | **`27.9 / 20.4 / 0.7`** | **`26.9 / 13.0 / 0.1`** |
| `NATURAL` | `MUL` | `122.8` | `108.7` | `24.5` | `133.2` (`0.0`) | `108.1` (`0.0`) | `26.7 / 20.2 / 1.3` | `25.6 / 15.2 / 0.3` |

Cross-seed overlap (`CONTROLLED__MUL`, out of 256 pairs): `elig_all5 = 34–42`, `strict_elig_all5 = 8–16`. Existing fixed `K2` (`8/comp`) subsets cannot be saturated with strictly eligible pairs for `MUL` without expanding the per-composition candidate pool or relaxing fixed subsets.

## 4. Independent Zero-Import Verification (`15605984`, `152.72s`)

- **Status:** `A5_1C2_VERIFY_PASS` (`zero_production_imports = true`).
- Independently reconstructed `CONTROLLED`-only vocabulary, cache mappings, pair states, and CSV aggregations across `1,800` eval rows.
- Verified **all `200/200` checkpoints** via pure-NumPy FP64 forward pass (`529,600` endpoint predictions): **`0` non-tie mismatches**. The `3` raw argmax differences were the same single UI example across `TB_R4_d0/d1/d2` on `CONTROLLED__MUL__s1027__e10` with FP64 logit gap **`1.805e-08`** (`yes` vs `no` FP32/FP64 boundary tie).
- **`8/8` exact mutation rejections** through `validate_bundle`: `AGGREGATION_CORRUPTION`, `CHECKPOINT_SUBSTITUTION`, `FEATURE_INDEX_MISMATCH`, `INCORRECT_PREDICTION`, `PAIR_STATE_ERROR`, `PREDICATE_IMBALANCE`, `ROLE_OVERLAP`, `VOCAB_LEAKAGE`.

## 5. Resources & Artifacts

- **GPU:** `00:20:25` (`0.34 / 5.0` A6000 GPU-h).
- **CPU:** `15605697` (`00:04:20`), `15605700` (`01:21:40`), `15605900` (`00:14:48`, initial strict-tie run preserved), `15605984` (`00:10:40`). Total **`01:51:28` (`1.86 / 40.0` core-h)**.
- **Private Storage:** `1.5 GiB / 30.0 GiB` in `$ACMMM_DATA/paper_a-a5_1c2` (200 checkpoints + compact predictions + frozen vocab).
- **Public Artifacts:** `A5_1C2_EVAL_RESULTS.csv`, `A5_1C2_ELIGIBILITY_SUMMARY.csv`, `receipts/A5_1C2_{PREFLIGHT,TRAIN,VERIFY}_RECEIPT.json`.
