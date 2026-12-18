# TIL-1R Task D: Proposed HAC Acquisition & Evaluation Manifest (RGB + Audio Only)

**Date:** 2026-12-18  
**Dataset:** `https://huggingface.co/datasets/hdong51/Human-Animal-Cartoon`  
**Pinned HuggingFace Revision SHA:** `799cccce4d335a6ff44654ee7d18220802edefb4`  
**Status:** Metadata-only manifest (`0` B HAC recording payload downloaded during TIL-1R; optical flow strictly excluded).

---

## 1. Exact File-Level Manifest (RGB + Audio + Official Splits Only)

| Object Path (`hdong51/Human-Animal-Cartoon`) | Exact Size (Bytes) | Role |
|---|---|---|
| `HAC_train_only_human.csv` | `36,663` | Official Human train split (`7` classes) |
| `HAC_test_only_human.csv` | `9,108` | Official Human test split (`7` classes) |
| `HAC_train_only_animal.csv` | `14,522` | Official Animal train split (`7` classes) |
| `HAC_test_only_animal.csv` | `3,467` | Official Animal test split (`7` classes) |
| `HAC_train_only_cartoon.csv` | `17,043` | Official Cartoon train split (`7` classes) |
| `HAC_test_only_cartoon.csv` | `4,266` | Official Cartoon test split (`7` classes) |
| `human.zip` | `5,169,481,226` | Human domain RGB videos + audio WAVs |
| `animal.zip` | `4,116,532,239` | Animal domain RGB videos + audio WAVs |
| `cartoon.zip` | `1,491,971,114` | Cartoon domain RGB videos + audio WAVs |
| **Total Acquisition Payload** | **`10,778,069,648` B (`10.04 GiB`)** | Excludes `EPIC-KITCHENS-*` and `HAC-C-*` |

*(Optical flow directories inside extracted archives, if any, will be deleted/ignored without extraction or processing.)*

---

## 2. Domain Combinations, Grouping & Partition Rules

- **Three LODO Configurations:**
  1. `Animal + Cartoon -> Human`
  2. `Human + Cartoon -> Animal`
  3. `Human + Animal -> Cartoon`
- **Clip/Video Identity & Duplicate-Content Grouping:** Parse clip/video identifiers from `HAC_{train,test}_only_{dom}.csv` (`row[0]`) and assign `group_id` at the **source video / clip-root level** (grouping any repeated/sub-clipped segments from the same video together) to prevent near-duplicate frame leakage across roles.
- **4-Way Role Partitioning (`TILDatasetBundleV2`):**
  - Source domains: deterministic `group_id`-disjoint split of official `HAC_train_only_{src_dom}.csv` into `source_train` (`~70%` of source groups) and `source_select` (`~30%` of source groups); official `HAC_test_only_{src_dom}.csv` serves as `source_assess` (`group_id`-disjoint from train/select).
  - Target domain: official `HAC_test_only_{tgt_dom}.csv` (or combined `test`+`train` held completely untouched during training/selection, **zero** target label exposure) serves as `target_assess`.

---

## 3. Extraction, Comparators, Positive Controls & Resource Estimate

- **Official Preprocessing & Extraction:** `dataloader_HAC.py :: get_spectrogram_piece` (`160,000` samples, `nperseg=512, noverlap=353`, log-spectrogram) + `AVENet` (`256-D` pretrained frozen pooling); SlowFast R101 RGB (`2304-D` `cls_head.avg_pool` frozen). Single-pass deterministic extraction on A6000 (`eval()`).
- **Comparators & Positive Controls (5 seeds `0..4`):**
  - Revised Contract v2 (`TIL_1R_REVISED_MATHEMATICAL_CONTRACT.md`): `unimodal_a`, `unimodal_b` (`UNI_POOL`), `add_indep`, `add_joint`, `add_cap` (`ADD_POOL`), `int_erm`, `frozen_add_plus_res`, `emap_int_erm`.
  - Official `MMDG_Benchmark/Action recognition/train_ERM.py` positive control on source domains to verify baseline pipeline parity.
- **Estimated Resources for HAC Execution (`TIL-1-H`):**
  - Transfer: `10.04 GiB` (`<= 50 GB`).
  - Peak Storage (zip + extracted RGB/WAV + cached features): `~24 GiB` (`<= 50 GB`).
  - Compute: `~1.5–3.0` A6000 GPU-hours for single-pass frozen feature extraction + ERM positive control; `~0.5` CPU-core-hours for 5-seed TIL-v2 + independent replay.
