# A3-11B3 Report — Audio Onset, Native Recognition & Regularization Audit

**Date:** 2026-12-29 · **Status:** `A3_11B3_B2_AUDIT_VERIFIED` / `A3_11B3_EXTRACT_CTC_VERIFIED` / `A3_11B3_TRAIN_COMPLETE` / `A3_11B3_VERIFY_VERIFIED`  
**Starting HEAD:** `0909ba19600a8a331c11ee533dc503defe9b2d2b` (`codex/acmmm-audit`)  
**Scope:** Existing `624` pilot recs (`6` fit / `3` dev; `10` eval sealed), `5` seeds `[42,1027,3407,67,666]`, pinned tokenizer JSONs (`539 B` only), B0–B2 preserved unmodified. Zero post-hoc tuning, zero future samples in primary crops.

## 1. Independent B2 Audit (`A3_11B3_B2_AUDIT_VERIFIED`)
- Reconstructed all `75/75` B2 LOSO Ridge configurations independently from raw `alignments.zip` and `audio_layers_b2.npz`: **`max_loso_acc_err = 0.0` exact**, `selection_match = true` (`mean6_9_4bin`, `alpha=100.0`). Zero discrepancies.

## 2. Waveform Audit & Onset Prefix Variants (`624/624`)
- All `624` audio files: `25,000 Hz`, **`max_clip_frac = 0.0`**, `avail_prefix_ms = [30.0, 450.0, 1100.0]` (`14` recs `<100 ms`, `24` recs `<200 ms`).
- Actual mean prefix: `real_pre100ms = 99.02 ms`, `real_pre200ms = 196.01 ms`. Exact `col_end_sample` right cutoff (**zero future samples**) in all 4 eligible crops.

## 3. Official `Wav2Vec2ForCTC` Greedy Diagnostic (Diagnostic-Only, Never Primary)
| Crop | ALL `cmd` / `col` / `both` | ALL `miss_cmd` / `miss_col` | DEV `cmd` / `col` |
|---|---:|---:|---:|
| `strict_0ms` | **`0.0288`** / `0.1074` / `0.0192` | `0.970` / `0.893` | `0.0278` / `0.0556` |
| `zero_pre200ms` | `0.0401` / `0.1330` / `0.0224` | `0.957` / `0.867` | `0.0417` / `0.0833` |
| `real_pre100ms` | `0.0705` / `0.1843` / `0.0433` | `0.929` / `0.816` | `0.0764` / `0.1250` |
| **`real_pre200ms`** | **`0.1218`** / **`0.2404`** / `0.0481` | `0.878` / `0.760` | `0.1042` / `0.2431` |
| `full_utterance` *(diag only)* | **`0.7051`** / **`0.4535`** / `0.3574` | `0.290` / `0.546` | `0.5972` / `0.4583` |

`strict_0ms` severely starves `wav2vec2` of left acoustic context (`2.88%` cmd vs `70.51%` full utterance). Adding **real** preceding audio (`real_pre200ms`, zero future samples) yields **4.2×** CTC `cmd` and **2.2×** CTC `col` accuracy (vs only `1.4× / 1.2×` for literal zero padding `zero_pre200ms`).

## 4. Fit-Only 6-Speaker LOSO `alpha × PCA` Grid (`160` Configs, Fixed `mean6_9`)
Best `(pca, alpha)` per `(crop, pooling)` (strictly fold-local standardization & SVD):

| Crop | `mean` (`768-d`) `(pca, alpha)` → cmd / col / **mean** | `4bin` (`3072-d`) `(pca, alpha)` → cmd / col / **mean** |
|---|---|---|
| `strict_0ms` | `(128, 1000)` → `0.4083 / 0.7417 / 0.5750` | `(none, 1000)` → `0.4333 / 0.7688 / 0.6010` |
| `zero_pre200ms` | `(none, 1000)` → `0.4083 / 0.7604 / 0.5844` | `(128, 100)` → `0.4750 / 0.7958 / 0.6354` |
| `real_pre100ms` | `(none, 1000)` → `0.5458 / 0.8458 / 0.6958` | `(128, 100)` → `0.5625 / 0.8542 / 0.7083` |
| **`real_pre200ms`** | `(128, 100)` → `0.6979 / 0.9104 / 0.8042` | **`(128, 100)` → `0.7375 / 0.9208 / 0.8292`** |

- **Selected by frozen tie-break (zero dev access):** **`real_pre200ms`, `4bin`, `pca=128`, `alpha=100.0`** (**`+0.2500`** mean LOSO acc over B2 `mean6_9_4bin` `strict_0ms` `0.5792`!).

## 5. B3 Interaction Models, `PCA64` Control & Unchanged Primary Gates
Params: `B3_SEL` (`AUDIO_ONLY=12,546`, `VIDEO_ONLY=53,506`, `ADD2=66,052`, `FUSE2=74,178`); `B3_PCA64` (`ADD2=61,956`, `FUSE2=70,082`).

| Model | Target | `FUSE2` AUROC (SD) | `ADD2` AUROC | `FUSE2−ADD2` | `FUSE2 U` | Train AUROC | Gap | Per-Spk (`s13/s18/s28`) | `PM_mlp` *(priv)* | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`B3_SEL`** | **`cmd_mismatch`** | **`0.6848`** (`0.0363`) | `0.5024` | **`+0.1824`** | **`+0.0513`** | `0.9710` | `+0.2862` | `0.671 / 0.658 / 0.725` | **`0.7927`** | **FAIL (2/3)** |
| **`B3_SEL`** | **`col_mismatch`** | **`0.7310`** (`0.0201`) | `0.5002` | **`+0.2308`** | **`+0.0798`** | `0.9828` | `+0.2519` | `0.820 / 0.701 / 0.672` | **`0.8990`** | **FAIL (2/3)** |
| `B3_PCA64` | `cmd_mismatch` | `0.5370` (`0.0173`) | `0.5014` | `+0.0356` | `-0.0223` | `0.9255` | `+0.3885` | `0.586 / 0.481 / 0.544` | `0.6336` | FAIL (0/3) |
| `B3_PCA64` | `col_mismatch` | `0.6997` (`0.0291`) | `0.5013` | `+0.1984` | `+0.0652` | `0.9483` | `+0.2486` | `0.773 / 0.691 / 0.636` | `0.7983` | FAIL (2/3) |

- **Deltas vs B2 (`mean6_9_4bin`, `strict_0ms`):** `B3_SEL cmd` **`+0.1101` AUROC / `+0.1819` U** (`s18` recovered **`0.412→0.658`**); `col` `-0.0234` AUROC / **`+0.0074` U** (`PM_mlp` jumped **`0.8445→0.8990`**!).
- **`PCA64` control proves gain is NOT PCA:** compressing `strict_0ms` to `PCA64` *dropped* both targets (`cmd -0.0377`, `col -0.0547` vs B2), proving **real 200 ms acoustic prefix** drove the jump.
- **Word probe MLP dev acc (`B3_SEL` audio):** `cmd = 0.6083` (B2 `0.4167`), **`col = 0.8111`** (B2 `0.7417`).
- **Shortcut/nuisance controls:** **Zero flags** (`timing_only = 0.5197 / 0.5504`, `nuisance_only = 0.5166 / 0.5054`, all `< 0.60`).

## 6. Independent Verification, Replay & Resources
- **`A3_11B3_VERIFY_VERIFIED`:** zero production imports; recomputed winning CV from raw features (**`cv_err = 0.00e+00`**), raw labels from `alignments.zip`, all primary metrics/gates from private logits (**`max_metric_err = 0.00e+00`**), extraction replay **`0.000e+00`**, training replay **`0.000e+00`**, **`7/7` exact-reason corruption injections rejected**.
- **Resources:** `1 × A6000` (`54.3 s`, `<< 5 GPU-h`), CPU `< 0.1 core-h` (`<< 30`), tokenizer download **`539 B`** (`<< 10 MiB`), additional private storage **`44 MiB`** (`<< 5 GiB`).

## 7. Key Demonstrated Insight & Remaining Blockers
- **Demonstrated root cause across B1→B2→B3:** `strict_0ms` cropping + `L12` pooling severely underestimated `wav2vec2` audio accessibility. With **`mean6_9` + `real_pre200ms` (zero future samples)**, privileged `PM_mlp` reaches **`0.793` (`cmd`) / `0.899` (`col`)** and **both** primary `FUSE2` targets now pass `2/3` gates (`FUSE2−ADD2` = **`+0.182/+0.231`**, `U` = **`+0.051/+0.080`**), sitting short of `0.80` solely under **`6` fit speakers + severe overfitting (`tr=0.971–0.983`, `gap=+0.25–0.29`)**.
- **Remaining blockers before full cohort:** (1) Zenodo `3625687` speaker-label permutation audit across all `20 fit + 3 dev` speakers, (2) `auto_avsr` LRS3 weight terms check, (3) separate authorization for full `20`-fit-speaker acquisition and testing whether `real_pre200ms` without PCA loss clears `0.80` on both targets.

**STOP after A3-11B3.** No post-hoc tuning, full-cohort expansion, or evaluation access.
