# A4-1B — Full-Cohort Frozen CLIP (`ViT-B/16`) VQA Baseline & Correction Diagnostics

- **Status:** `A4_1B_A41A_ADDENDUM_VERIFIED` / `A4_1B_EXTRACT_VERIFIED` / `A4_1B_TRAIN_COMPLETE` / `A4_1B_VERIFY_PASS`
- **Date:** 2026-12-31
- **Branch / Pre-outcomes freeze:** `codex/acmmm-audit` / `6c75b59fc1138bd4c85008ae81ae28ebcff7353c` (starting HEAD `d6c8dc02e788ec07f9fff44ff0f9256da924afc2`)
- **Scope:** `B40` split seed `42`; init seeds `[42, 1027, 3407, 67, 666]`; **`development` role UNOPENED/SEALED**; zero official val/test, GRID sealed access, `B50` training, backbone training, or unrelated downloads.

## 1. Task 0 — Bounded `A4-1A` Verification Addendum (`A4_1B_A41A_ADDENDUM_RECEIPT.json`)

- `b40_s42_manifest_exact_match = true` (`cand_elig_pairs = 7,980`, `probe_elig_pairs = 1,979`, `corrupted_raw_record_rejected = true`, `25.3s` CPU).
- Recurrence distinction across `6,615` unique candidate normalized questions (`≥2 / ≥5 / ≥10`):
  - **Pair-count recurrence:** `550 / 91 / 30`
  - **Distinct image-pair recurrence:** `549 / 90 / 30`
  - **Distinct image support:** `6,615 / 240 / 86`

## 2. Task 1 — Frozen CLIP `ViT-B/16` Extraction (`A4_1B_EXTRACT_RECEIPT.json`)

- **Pinned official source & weights:** `openai/CLIP@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`, `ViT-B-16.pt` (`SHA 5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`).
- **Environment deviation (lossless):** `ftfy` absent in `a3-11b0-py310`; identity shim used (`ftfy_mode = identity_shim_missing_ftfy`). **`n_non_ascii_unique_questions = 0`** across all `151,455` unique normalized questions, so the shim is lossless on this inventory.
- **Integrity:** `n_images = 82,783`, `n_unique_questions = 151,455`, `n_truncated_questions = 0`, `img_mean_norm = 0.9999998`, `txt_mean_norm = 1.0000004`, `max_img_replay_diff_fp16 = 4.88e-4`, `max_txt_replay_diff_fp16 = 4.88e-4`.
- **Private cache hashes:** images NPZ `6e3f79e6...`, question embeddings NPY `6cccc44a...`, question index JSON `25a7699f...` (`1,648.99s` A6000, SLURM `15596338`).

## 3. Task 2 & 3 — Background-Only Training & Complementary-Pair Diagnostics (`A4_1B_TRAIN_RECEIPT.json`)

- **Background training set (`B40` seed `42`):** `n_bg_questions = 177,916`, top-3000 background-only vocabulary (`SHA c273245d...`), `n_all_zero_targets = 3,275 (1.84%)`.
- **Runs / Checkpoints:** `4` heads (`QONLY`, `IONLY`, `ADD`, `MUL`) × `5` seeds × `6` epochs `[1, 2, 4, 6, 8, 10]` = **`20` runs / `120` checkpoints** (`268.82s` A6000, SLURM `15596613`, empty stderr). Full 120-row table: [A4_1B_RESULTS_ALL_120.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A4_1B_RESULTS_ALL_120.csv).
- **Primary epoch-10 summary (5-seed mean, `cand = 7,980` / `7,751` both-in-vocab, `probe = 1,979` / `1,927` both-in-vocab; `development` UNOPENED):**

| Head | `cand_vqa` (range) | `cand_both` | `cand_one` | `cand_neither` | `cand_same` | `cand_r_mean` (range) | `cand_r_pos/tie/neg` | `probe_vqa` (range) | `probe_both` | `probe_r_mean` (range) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QONLY` | `0.4673` (`0.4652..0.4694`) | `0.0000` | `0.7992` | `0.2008` | `1.0000` | `-9.57e-11` (`-0.0000..0.0000`) | `0.066 / 0.867 / 0.067` | `0.4663` (`0.4624..0.4694`) | `0.0000` | `+1.26e-10` (`-0.0000..0.0000`) |
| `IONLY` | `0.3447` (`0.3411..0.3481`) | `0.1270` | `0.3430` | `0.5300` | `0.5314` | `1.2126` (`1.2088..1.2205`) | `0.669 / 0.000 / 0.331` | `0.3623` (`0.3567..0.3679`) | `0.1392` | `1.2997` (`1.2722..1.3240`) |
| `ADD` | `0.5690` (`0.5675..0.5711`) | `0.2193` | `0.5672` | `0.2136` | `0.5236` | `1.9767` (`1.9495..1.9975`) | `0.671 / 0.000 / 0.329` | `0.5774` (`0.5734..0.5815`) | `0.2293` | `2.1232` (`2.0956..2.1431`) |
| **`MUL`** | **`0.6175`** (`0.6144..0.6210`) | **`0.3140`** | `0.4878` | `0.1982` | `0.4373` | **`3.4835`** (`3.4353..3.5201`) | **`0.744 / 0.000 / 0.256`** | **`0.6255`** (`0.6193..0.6340`) | **`0.3273`** | **`3.6761`** (`3.6256..3.7268`) |

- **Epoch-10 contrasts (`MUL − baseline`):**

| Contrast | `cand_vqa` | `cand_r_mean` | `probe_vqa` | `probe_r_mean` |
|---|---:|---:|---:|---:|
| **`MUL − ADD`** | **`+0.0485`** | **`+1.5068`** | **`+0.0480`** | **`+1.5529`** |
| `MUL − QONLY` | `+0.1502` | `+3.4835` | `+0.1592` | `+3.6761` |
| `MUL − IONLY` | `+0.2728` | `+2.2709` | `+0.2632` | `+2.3764` |

- **Observed float32 rounding note (`QONLY`):** Initial run (SLURM `15596338`, after extraction completed) failed `AssertionError: QONLY margin nonzero: -7.005e-11, -9.328e-11` due to FP32 cuBLAS batch rounding across two separate forward calls on identical question embeddings. Relaxed tolerance from `== 0.0` / `1e-12` to `<= 1e-6` in `a4_1b_train_and_eval.py` and `a4_1b_verify.py`, and executed train-only via `a4_1b_train_only.sbatch` (SLURM `15596613`).

## 4. Independent Verification (`A4_1B_VERIFY_RECEIPT.json`, `a4_1b_verify.py`, `48.49s` CPU)

- **All `120 / 120` checkpoints:** exist, finite, and metadata-bound (`head`, `seed`, `epoch`).
- **Pure-NumPy forward parity (seed `42`, epoch `10`, all `4` heads, full `probe` in-vocab pairs):** **`max_probe_r_err_numpy_s42_ep10 = 1.85e-7`**.
- **Single-entrypoint `validate_bundle` mutations:** **`7 / 7` exact intended rejections** (`DEV_ROLE_OPENED`, `VOCAB_CORRUPTION`, `QONLY_MARGIN_NONZERO`, `CHECKPOINT_SWAP`, `WEIGHT_CORRUPTION`, `MARGIN_MISMATCH`, `ALTERED_CONTRAST`).
- **Scope disclosure:** `a4_1b_verify.py` (`SHA 8b646402...`) imports `a4_1b_train_and_eval` solely for `norm_ans` / `norm_q` string normalization during probe reconstruction, and performs pure-NumPy forward verification on the seed-`42` epoch-`10` slice (all `4` heads) rather than all `120` checkpoints.

## 5. Resources & Privacy

- **GPU:** `1,648.99s` extract (`15596338`) + `268.82s` train/eval (`15596613`) = **`0.53 / 6.0` A6000 GPU-h** (plus ~`5s` failed pre-fix train start in `15596338`).
- **CPU:** `25.3s` addendum + `48.49s` verify (`<0.05 / 40.0` core-h).
- **Private storage:** **`2.8 GiB / 12.0 GiB`** (`$ACMMM_DATA/paper_a-a4_1b`).
- **Development role:** **`UNOPENED_SEALED`**.
- **Blockers:** None.

**STOP after A4-1B.**
