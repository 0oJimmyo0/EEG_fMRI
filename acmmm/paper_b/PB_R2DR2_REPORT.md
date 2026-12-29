# PB-R2D-R2 — Final Numerical and Provenance Correction Report

- **Stage:** PB-R2D-R2 (STOP after PB-R2D-R2)
- **Status:** `COMPLETE_WITH_3_UNRESOLVED_PROJECTION_GAPS` (Item 1 R2C 1,360-certificate audit `PASSED`; Item 2 strict qualification `54/68 -> 65/68`, 3 cells honestly retained as approximate/unresolved; Item 3 affected `BARY`/`BARY-MIX` outputs recomputed and contrasted)
- **Base HEAD:** `7837b9f0ed7bf73f609618827db97a9a123cc257`
- **Freeze commit:** `ba657154bf2a7e539bab79e7a1dd969e70de84b1`
- **Frozen protocol:** `acmmm/paper_b/pbr2dr2/CMJ_PBR2DR2_PROTOCOL_FROZEN.json` (`sha256: c506d62cdd549dd11d26d9d1ebcf8d9ba208e1cf567ff21e473caecfd1986277`)
- **Historical preservation:** All PB-R2B, PB-R2C, PB-R2D, and PB-R2D-R outputs, flags, and errata are preserved unchanged.

## 1. Item 1 — Independent PB-R2C 1,360-Certificate Reconstruction

In PB-R2D-R, standalone verifier `pbr2dr_verify.py`'s `_rows_from_manifest()` selected `selected_blocks` for `all_pair`, dropping **171** incomplete trailing rows relative to production `pbr1a_common.manifest_selected_rows()`, which uses `np.arange(per_anchor_orders[p]["sampled_T"])`.

The standalone PB-R2D-R2 verifier (`pbr2dr2_r2c_indep_verify.py`, **zero production imports**, Slurm job `15565038`, `COMPLETED`, `0:0`, `02:53.625` CPU) reconstructed all 1,360 certificates using `sampled_T`:

- **Before (`pbr2dr_verify.py`) max abs error:** `0.02515326437467058`
- **After (`pbr2dr2_r2c_indep_verify.py`) max abs error:** **`2.433608869978343e-13`**
- **Classification matches:** **`1,360 / 1,360`**
- **Row-count mismatches:** **`0`**
- **Missing trailing rows recovered in `all_pair`:** **`171`**
- **Max permutation marginal (`mq`) error:** `6.217248937900877e-15`
- **By condition:** `10m_uniform: 5.06e-14`, `30m_uniform: 1.91e-14`, `3m_uniform: 2.43e-13`, `all_pair: 1.60e-14`
- **By arm:** `MIX: 6.04e-14`, `P: 1.31e-14`, `RANK: 2.13e-14`, `SHRINK: 9.55e-15`, `SHUFFLE: 9.77e-15`, `SS: 2.43e-13`
- **By seed:** `42: 8.44e-15`, `67: 7.55e-15`, `666: 7.99e-15`, `1027: 9.77e-15`, `3407: 8.88e-15`, `none: 2.43e-13`

> **Note on `manifest_digest_matches`:** The standalone verifier logged `"0/68"` because it serialized `{p: [int(i) ...]}` directly rather than matching `pbr1a_common`'s `selected_rows_sha256` wrapper format. Row counts had `0` mismatches and all `1,360/1,360` certificates matched to `2.43e-13`.

Receipt: [`CMJ_PBR2DR2_R2C_1360_INDEP_VERIFY.json`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbr2dr2/CMJ_PBR2DR2_R2C_1360_INDEP_VERIFY.json)

## 2. Item 2 — Targeted Refinement of the 14 Unresolved Projections

Only the 14 unresolved PB-R2D-R projections were refined (Slurm array `15565039_[1-14%14]`, all `COMPLETED`, `0:0`); the **54** previously strictly qualified projections were reused untouched. Objective (unregularized quadratic barycentric projection, `arXiv:1808.02681`) and frozen tolerances (`row/col/R_row_sum <= 1e-10`, `min_pi >= -1e-10`, `gap_dual_signed <= max(1e-6, 1e-5 * obj)`) were kept unchanged.

- **Previously qualified (reused):** `54 / 68`
- **Refinement attempted:** `14` (all `14` improved and had dependent outputs recomputed)
- **Newly strictly qualified:** **`11`** (`rot=2 3m nat`, `rot=4 3m pca`, `rot=4 10m nat`, `rot=5 3m pca`, `rot=6 10m nat`, `rot=6 10m pca`, `rot=9 3m pca`, `rot=10 3m nat`, `rot=11 10m nat`, `rot=13 10m pca`, `rot=16 10m nat`)
- **Final strictly qualified:** **`65 / 68`** (`100%` of `10m_uniform` cells strictly qualified: `34/34`)
- **Final strictly feasible (`R_row_sum <= 1e-10`):** **`68 / 68`** (`R_row_sum` on all 14 refined cells `1.22e-15..2.44e-15`)
- **Final unresolved (not strictly qualified; retained transparently):** **`3 / 68`** (all in `3m_uniform`):

| rotation | condition | teacher | old_gap | new_gap | rel_gap | obj_final | R_row_sum_max_resid | weighted_centroid_err_ub |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 5 | `3m_uniform` | `native` | `6.641e-06` | `1.700e-06` | `3.045e-05` | `0.055834` | `1.55e-15` | `1.304e-03` |
| 6 | `3m_uniform` | `native` | `1.393e-04` | `6.324e-06` | `9.594e-05` | `0.065918` | `1.55e-15` | `2.515e-03` |
| 16 | `3m_uniform` | `pca16_standardized` | `2.230e-06` | `1.500e-06` | `1.880e-05` | `0.079780` | `1.22e-15` | `1.225e-03` |

CSV: [`CMJ_PBR2DR2_UNRESOLVED_TABLE.csv`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/CMJ_PBR2DR2_UNRESOLVED_TABLE.csv)

## 3. Item 3 — Complete `BARY-MIX` Contrasts vs `P` and `P-HIST`

All 14 improved projections had their `BARY`/`BARY-MIX` models and contrasts recomputed (`15565040`, `COMPLETED`, `0:0`). No new arms were added.

| condition | teacher | ref | 19MF1 | rMF1 | pwAUC | NLLu | Brier | FG/BG AUPRC |
|---|---|---|---|---|---|---|---|---|
| `3m_uniform` | `native` | `P` | `+0.0024` `[-0.0013,+0.0062]` | `+0.0070` `[-0.0006,+0.0148]` | `+0.0042` `[-0.0037,+0.0123]` | **`-0.4086`** `[-0.5277,-0.3165]` | **`-0.0747`** `[-0.1000,-0.0581]` | `+0.0086` `[-0.0001,+0.0170]` |
| `3m_uniform` | `native` | `P-HIST` | **`+0.0080`** `[+0.0048,+0.0109]` | `+0.0051` `[-0.0000,+0.0100]` | `+0.0022` `[-0.0042,+0.0084]` | **`+0.0820`** `[+0.0229,+0.1368]` | **`-0.0143`** `[-0.0274,-0.0033]` | **`+0.0148`** `[+0.0067,+0.0229]` |
| `3m_uniform` | `pca16_std` | `P` | `+0.0026` `[-0.0039,+0.0090]` | `+0.0040` `[-0.0039,+0.0121]` | `-0.0035` `[-0.0128,+0.0056]` | **`-0.2741`** `[-0.3488,-0.2200]` | **`-0.0627`** `[-0.0698,-0.0565]` | `+0.0138` `[-0.0053,+0.0339]` |
| `3m_uniform` | `pca16_std` | `P-HIST` | **`+0.0051`** `[+0.0003,+0.0098]` | **`+0.0082`** `[+0.0024,+0.0155]` | `-0.0019` `[-0.0094,+0.0052]` | `+0.0191` `[-0.0157,+0.0567]` | **`-0.0163`** `[-0.0200,-0.0120]` | **`+0.0235`** `[+0.0065,+0.0410]` |
| `10m_uniform` (primary) | `native` | `P` / `P-HIST` | `-0.0019` `[-0.0072,+0.0035]` | `-0.0033` `[-0.0077,+0.0010]` | `-0.0047` `[-0.0100,+0.0010]` | `-0.0034` `[-0.0413,+0.0309]` | `+0.0014` `[-0.0045,+0.0078]` | **`-0.0087`** `[-0.0173,-0.0008]` |
| `10m_uniform` | `pca16_std` | `P` / `P-HIST` | `-0.0053` `[-0.0110,+0.0004]` | **`-0.0070`** `[-0.0130,-0.0014]` | **`-0.0097`** `[-0.0142,-0.0052]` | `+0.0275` `[-0.0124,+0.0629]` | `+0.0030` `[-0.0033,+0.0091]` | `-0.0034` `[-0.0124,+0.0064]` |

**Honest unfavorable findings:**
- At `10m_uniform` (where `P == P-HIST` identically and all `34/34` projections are strictly qualified), `BARY-MIX` does **not** beat `P` on discrimination or FG/BG AUPRC (`native`: 19MF1 `-0.0019`, rMF1 `-0.0033`, pwAUC `-0.0047`, FG/BG AUPRC `-0.0087`; `pca16_std`: 19MF1 `-0.0053`, rMF1 `-0.0070`, pwAUC `-0.0097`).
- At `3m_uniform`, `BARY-MIX` has **worse** `NLLu` than `P-HIST` (`+0.0820 [+0.0229, +0.1368]` for `native`, 14/17 participants worse; `+0.0191 [-0.0157, +0.0567]` for `pca16_std`), despite better Brier (`-0.0143` / `-0.0163`) and 19MF1 (`+0.0080` / `+0.0051`).
- Competing-control contrasts at `10m_uniform native` remain unchanged in substance: `BARY-MIX` beats `P-STRONG` (`19MF1 +0.0415`), `P-SMOOTH` (`+0.0718`, `pwAUC +0.0068`), `NULL-MIX` (`+0.0739`, `pwAUC +0.0079`), and `MIX` calibration (`NLLu -0.0957`, `Brier -0.0117`).

## 4. Resource Accounting

Recorded in [`CMJ_PBR2DR2_RESOURCE_ACCOUNTING.json`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/CMJ_PBR2DR2_RESOURCE_ACCOUNTING.json):
- **Slurm jobs:** `16/16` (`15565038`, `15565039_1..14`, `15565040`) `COMPLETED`, exit `0:0`
- **CPU:** `2.4287` core-hours / `15.0` cap (`8,743.386` CPU s)
- **Peak RSS:** `3.568` GiB / `32.0` GiB per-job cap
- **GPU:** `0.0`
- **Private storage (`pbr2dr2/`):** `13.34` MiB (`13,991,376` B) / `2.0` GiB cap
- **Downloads / installations / sealed data / `sbj_0`:** `0`

**STOP after PB-R2D-R2.**
