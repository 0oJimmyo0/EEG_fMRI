# P6-B0-A — Reconciled Resource Ledger for P6-B1, P6-C and P6-D

Status: **planning arithmetic only; P6-B0-A executed no feature extraction, model inference, target decode, scientific fitting/scoring, GPU job, payload acquisition or checkpoint download. P6-B1/C/D/P7 are NOT AUTHORIZED.** Machine-readable companion: `P6B0A_RESOURCE_LEDGER.json`. This ledger applies researcher-approved amendment A3: binds bridge-inclusive P6-B1 counts, independently reconciles all P6-B1/C/D storage arithmetic (including reported bridge correction and net discrepancy), recalculates P6-D after complete removal of the 64-frame calibration intervention with no 52-frame substitute under A2, and freezes proposed caps as authorization requests only.

## 1. P6-B0-A planning-stage resource caps and accounting

| Resource | P6-B0-A cap | Accounting rule |
|---|---:|---|
| Allocated CPU-core-hours | ≤4.0 | interactive source/document/utility/test/verifier commands accounted conservatively at one core-equivalent; no GPU/fitting jobs |
| New private storage | ≤500,000,000 B | task-local private logs/receipts/source-check scratch only; public deliverables under Git are documentation/scripts/configs/JSON |
| GPU-hours | 0 | none |
| New neural payload | 0 B | none; no real feature extraction or target decode |
| New checkpoints | 0 | none; no checkpoint download |
| Shared environment edits | 0 | none; existing read-only Python/numpy/scipy/sklearn used for synthetic tests only |

P6-B0-A actual logs/measured private bytes/CPU are recorded in `P6B0A_VERIFICATION_REPORT.md`; the stage remains far below its 4 CPU-h / 500 MB caps.

## 2. P6-B1 bridge-inclusive matrix counts (verified binding)

Frozen design: 12-participant/15-training-scan discovery cohort, four outer folds ×12 draws ×3 budgets `B1440/B720/B360` ×3 participant counts `N3/N6/N9` = **432 canonical allocations** reused from unchanged `P6B0_ALLOCATION_MANIFEST.json` (SHA-256 `692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b`; 100 unique inner partition definitions).

| Component | Outer fits | Inner partitions | Ridge solves or equivalent |
|---|---:|---:|---:|
| Primary ordered 19-ch Arm A | 2,592 | 7,776 | 2,592×40 = 103,680 |
| Primary ordered 19-ch Arm H outer refit | 2,592 | 0 | 2,592 |
| Primary ordered 19-ch Arm C fixed df | 2,592 | 0 | 2,592 |
| PCA controls ranks 64/128 (Arm A extended) | 5,184 | 15,552 | 5,184×40 = 207,360 |
| Global/native pooling Arm A | 2,160 | 6,480 | 2,160×40 = 86,400 |
| Global/native pooling Arm C | 2,160 | 0 | 2,160 |
| **Base total (19-ch ordered+global+PCA)** | **17,280** | **29,808** | **404,784** |
| Historical 26-ch bridge C1/C2/F1/F2 Arm A | 1,728 | 5,184 | 1,728×40 = 69,120 |
| Historical 26-ch bridge C1/C2/F1/F2 Arm C | 1,728 | 0 | 1,728 |
| **Historical 26-ch bridge total** | **3,456** | **5,184** | **70,848** |
| **Bridge-inclusive P6-B1 total (binding)** | **20,736** | **34,992** | **475,632** |

- The frozen P6-B0 machine-readable config projection recorded only the base `17,280 / 29,808 / 404,784`; A3 replaces that machine projection for future authorization with the verified bridge-inclusive `20,736 / 34,992 / 475,632` while P6-B0 bytes remain preserved.
- “Ridge solves or equivalent” is a count convention (extended/PCA Arm A: 3 inner folds ×13 alpha +1 outer = 40; Arm H outer refit =1; Arm C fixed df =1). Runtime must reuse one fitting-partition SVD across all alpha candidates; 475,632 is **not** a count of independent SVD decompositions.

## 3. P6-B1 storage arithmetic and full reconciliation

### 3.1 Artifact convention and line items

- **Prediction condition:** `15 scans ×501 frames ×64 ROIs ×4 B float32 = 1,923,840 B` per aggregate condition.
- **Feature caches:** `dims ×501 ×4 B float32 ×15 scans`.
- **Refined historical-array artifact formula:** non-PCA `(2d + d×64 + 64 + min(B,d)) × 8 B + 12,000 B metadata`; PCA `(2d + d×K + K×64 + 64 + min(B,K)) × 8 B + 12,000 B metadata` with `K=64/128`.

| P6-B1 storage line item | Exact computation | Bytes |
|---|---|---:|
| 19-ch raw feature caches (ordered 4,912 dims + global 1,548 dims = 6,460) | 6,460×501×4×15 | **194,187,600** |
| Historical 26-ch bridge raw caches (520+1924+800+800=4,044 dims) | 4,044×501×4×15 | **121,562,640** |
| **All raw feature caches** | above sum | **315,750,240** |
| Base prediction conditions (primary A/H/C 1,944 + global A/C 1,080 + PCA 1,296 =4,320) | 4,320×1,923,840 | **8,310,988,800** |
| Bridge prediction conditions (4×3×3×12×2=864) | 864×1,923,840 | **1,662,197,760** |
| Base fit artifacts refined: primary ordered 3,494,416,896 + global/native 769,886,208 + PCA 3,650,918,400 | refined formula | **7,915,221,504** |
| Bridge fit artifacts refined (dims 520/1924/800/800, Arms A+C) | refined formula | **1,905,776,640** |
| Total predictions (base+bridge) | 9,973,186,560 | **9,973,186,560** |
| Total fit artifacts refined (base+bridge) | 7,915,221,504+1,905,776,640 | **9,820,998,144** |
| **Refined bridge-inclusive raw total (caches+predictions+fits)** | 315,750,240+9,973,186,560+9,820,998,144 | **20,109,934,944** |

### 3.2 Independent reconciliation against P6-B0 stated arithmetic

- **P6-B0 resource-plan stated bridge-inclusive raw total:** `20,054,369,376 B` = base `16,794,614,880 B` (cache `315,750,240` + base predictions `8,310,988,800` + base fit artifacts stated `8,167,875,840`) + bridge extra `3,259,754,496 B` (bridge fit estimate `1,597,556,736` =3,456×462,256 + bridge predictions `1,662,197,760`).
- **Bridge fit-artifact correction:** P6-B0 used primary-family average artifact size (`462,256 B`) for bridge fits, but bridge dims are `520/1924/800/800` (average 1,011). Refined historical-array formula gives bridge fit artifacts **`1,905,776,640 B`**, which is **`308,219,904 B` above** the resource-plan estimate `1,597,556,736 B`.
- **Base fit-artifact refinement:** refined base fit artifacts are **`7,915,221,504 B`**, which is **`−252,654,336 B` below** P6-B0 stated `8,167,875,840 B` (flat rounded average convention). Recomputing P6-B0's own flat dim-formula from exact dimensions gives `8,167,882,752 B`, a `+6,912 B` rounded-average discrepancy relative to P6-B0 stated `8,167,875,840 B`.
- **Net total discrepancy:** `+308,219,904 B` (bridge fit refinement) `− 252,654,336 B` (base fit refinement vs P6-B0 stated) = **`+55,565,568 B`** (`20,109,934,944 B − 20,054,369,376 B`). Anchored to exact-dimension P6-B0-style recompute `8,167,882,752 B`, the net difference is `+55,558,656 B` (`−252,661,248 + 308,219,904`), with the `6,912 B` difference fully accounted by P6-B0 rounded-average reporting.
- **Cap headroom:** proposed P6-B1 storage cap is `40,000,000,000 B`; refined raw total leaves **`19,890,065,056 B` (`~19.89 GB`) headroom** before metadata/temp/failed/verification margin. Caps remain planning-sufficient but are **not authorized**.
- **Runtime planning bound from P6-B0-R synthetic profile:** fit SVD-reuse CPU `9,221.8367 s = 2.561621312235356 CPU-h` (primary ordered `2,282.6170 s`; global `437.9492 s`; PCA controls approx two ranks `4,565.2341 s`; bridge `1,936.0363 s`); conservative P6-B1 total estimate `6.842431968353034 CPU-h`. This is a bounded synthetic planning bound only, not authorization; mandatory real-data smoke gate must re-profile.

## 4. P6-C reconciliation (scope unchanged; NOT AUTHORIZED)

P6-C remains F1 CBraMod and F2 LaBraM only × five seeds `[11,23,47,89,137]` =10 random downstream encoders, B1440/B720, N3/N9, Arm A extended + Arm C fixed.

| Item | Value / reconciliation |
|---|---:|
| Outer fits / inner partitions / solves | **3,840 / 5,760 / 78,720** |
| Random feature caches (1,000 dims×501×4×15×10) | **300,600,000 B** |
| Predictions float32 (960 conditions×1,923,840) | **1,846,886,400 B** |
| P6-B0 planning fit artifacts used in raw total | **1,737,216,000 B** =3,840×**452,400 B** (d=800 flat artifact convention: 800×64×8 + 2×800×8 +30,000) |
| P6-B0 table-label discrepancy | Table label cites `462,256 B` multiplier; literal `3,840×462,256 = 1,775,063,040 B`, a **+37,847,040 B** label-only discrepancy; raw total `3,884,702,400 B` is arithmetically consistent with `452,400 B` per config, not `462,256 B` |
| Refined historical-array fit artifacts | **1,693,409,280 B** =1,920×441,312 (B1440) +1,920×440,672 (B720); **−43,806,720 B** vs P6-B0 planning value |
| Raw totals: P6-B0 planning / refined | **3,884,702,400 B** / **3,840,895,680 B** |
| Proposed cap / headroom | 10,000,000,000 B; headroom refined `6,159,104,320 B` (`6,115,297,600 B` planning). Caps unchanged and **not authorized**. |

## 5. P6-D recalculation after A2 calibration removal (NOT AUTHORIZED)

Under A2 the infeasible 64-frame off-support calibration intervention is removed entirely; **no 52-frame alternative is substituted**. Retained: training-only baseline (already P6-B1 primary), `transductive_full501` non-deployable retrospective diagnostic (1,152 fixed-α outer fits), and qualified non-primary `UBM_fullrecord_vs_training_scaler` sensitivity (192 UBM-only outer fits).

| Item | Value / calculation |
|---|---:|
| Removed calibration feature cache | **18,862,080 B** |
| Removed calibration prediction storage (288 conditions×1,923,840) | **554,065,920 B** |
| Removed calibration fit artifacts (1,152×462,256 conservative) | **532,518,912 B** |
| **Total removed from P6-B0 P6-D raw** | **1,105,446,912 B** (`2,492,021,760 − 1,386,574,848`) |
| Retained outer fits | **1,152 transductive + 192 UBM = 1,344** |
| Retained prediction conditions / predictions | 288+48=336; `554,065,920 + 92,344,320 =` **646,410,240 B** |
| Retained feature cache (UBM alternative ordered 1,536-d; transductive reuses P6-B1 cache) | **46,172,160 B** |
| Retained fit artifacts refined | transductive `518,771,712` + UBM `159,774,720` = **678,546,432 B** (`693,992,448 B` P6-B0-style comparison) |
| **Refined retained raw total** | **1,371,128,832 B** (`554,065,920+46,172,160+92,344,320+678,546,432`) |
| P6-B0-style retained raw comparison | **1,386,574,848 B** |
| Proposed cap / headroom refined | 10,000,000,000 B; **8,628,871,168 B** headroom. Caps unchanged (CPU≤12, GPU≤1, storage≤10 GB) and **not authorized**. |

## 6. Proposed caps and non-authorization statement

- **P6-B1 proposed caps (planning request only; NOT AUTHORIZED):** CPU `≤24.0` core-hours; A6000 GPU `≤6.0` GPU-hours including failed attempts/verification with max `1` concurrent A6000 and per-job walltime `≤30 min`; peak private storage `≤40,000,000,000 B`; new payload `0 B`; new checkpoints `0`; new source/dependency transfer `0 B`; shared-environment edits `0`; no neural training/fine-tuning; all failed/superseded/verification attempts counted.
- **P6-C proposed caps:** CPU≤12 core-h, GPU≤4 GPU-h, storage≤10 GB, one concurrent A6000, payload0/checkpoints0/source-dep0/shared-env0; **NOT AUTHORIZED**.
- **P6-D proposed caps:** CPU≤12 core-h, GPU≤1 GPU-h, storage≤10 GB, one concurrent A6000, payload0/checkpoints0/source-dep0/shared-env0; **NOT AUTHORIZED**.
- **Stop conditions:** no automatic execution; every stage requires explicit researcher authorization, fresh pre-access config/protocol freeze binding source/config/code/feature/target/checkpoint/environment/role hashes, private role guard, resource ledger, mandatory real-data extraction/runtime smoke gate PASS for P6-B1 with numeric tolerances, independent verification and fresh readiness receipt; no cap expansion without new approval; stop on technical invalidity, role/leakage violation, unresolved provenance or cap/timebox risk; preserve all historical artifacts. **P6-B1/C/D/P7 are NOT AUTHORIZED; STOP after P6-B0-A.**
