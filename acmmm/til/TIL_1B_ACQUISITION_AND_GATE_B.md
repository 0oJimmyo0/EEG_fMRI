# TIL-1B: Dataset Acquisition, Resource Qualification & Gate B

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11` (`5905346`)  
**Status:** **Gate B PASS** for `HUST Motor` & `MMSA (MOSI -> CH-SIMS)`; **`HAC` BLOCKED** (documented below).

---

## 1. Acquisition Manifest & Measured Storage

| Dataset | Source & Revision | Acquired Objects | Transfer Bytes | Extracted / Persistent Storage | Status |
|---|---|---|---|---|---|
| **HUST Motor** | `MMDG_Benchmark/HUSTmotor/` (`82180e88...`); Google Drive `1U-Z8pO74G2qRouCTgfdeGr0FNtUPyyoO` | `24` raw `.txt` files (`6` fault states × `4` speeds `5,10,20,30 Hz`) | `234,422,288` B (`223.6 MiB`) | `223.6 MiB` (`til1-hust/raw/`) | **QUALIFIED** |
| **MMSA (`MOSI` + `CH-SIMS`)** | `MMDG_Benchmark/MMSA/` (`82180e88...`); Google Drive `1tQSw1S16ujHQ069W3QTi3BJ49Q8Gya8N` | `casp_dataset.zip` -> extracted `mosi.pkl` (`747.3 MB`) + `sims.pkl` (`629.8 MB`) | `2,873,434,885` B (`2.68 GiB`) | `~3.96 GiB` (`til1-mmsa/`) | **QUALIFIED** |
| **HAC (`Human-Animal-Cartoon`)** | `hdong51/Human-Animal-Cartoon` (`MMDG_Benchmark/Action recognition/`) | `0` B (metadata preflight only) | `0` B | `0` B | **BLOCKED** (`mmcv`, `soundfile`, `imageio` missing for official `mmaction` `slowfast_r101` RGB encoder) |

- **Total Transfer:** `3,107,857,173` B (`2.89 GiB` <= `50 GB` limit).
- **Total Persistent Storage:** `~4.18 GiB` (`<= 100 GB` limit).
- **Private Receipts:** `acmmm-data/til1-hust/hust_receipt_private.json` (`24/24` SHA-256), `casp_dataset.zip` SHA-256 `f4f81e95d625b5b2d05003aec2daf9d5d1a683ad8786a02ec513d1ad9da42657`.

---

## 2. Dataset Technical Contracts

1. **HUST Motor (`25,600 Hz`, `163,840` rows = `6.40 s`/recording, `6` classes):**
   - `HUST_preprocess.py` uses `1,024`-point windows (`L=1024`), randomly sampling `800+200=1,000` overlapping windows per recording.
   - **Leakage-Controlled Primary TIL-1 Protocol:** Non-overlapping `1,024`-point windows (`160` disjoint windows/recording) partitioned into contiguous chronological blocks with `1,024`-sample (`1`-window) boundary exclusion margins: `[0..87]` (`source_train`, `88`), `[89..109]` (`source_select`, `21`), `[111..134]` (`source_assess`, `24`), `[136..159]` (`target_assess`, `24`). Zero raw-signal overlap across roles.
2. **MMSA `MOSI -> CH-SIMS` (`768-D` text, `25-D` audio, `2` sentiment classes `>0` vs `<=0`):**
   - `mosi.pkl` (`train` `1,274` segs across `52` videos; `valid`/`test` **untouched**) split video-disjointly into `source_train` (`30` vids), `source_select` (`11` vids), `source_assess` (`11` vids).
   - `sims.pkl` (`test` `457` segs, video-disjoint) used as `target_assess` (with `regression_labels * 3` per `MMDG_Benchmark/MMSA/utils/dataloader.py`).
3. **HAC (`BLOCKED`):**
   - `MMDG_Benchmark/Action recognition/train_ERM.py` requires `mmcv` + `mmaction` (`slowfast_r101_8x8x1_256e_kinetics400_rgb`) + `soundfile` + `imageio`. None of `mmcv`/`soundfile`/`imageio` are installed in `venv-nifti`, and silent encoder substitution is prohibited. Reported as **BLOCKED**.
