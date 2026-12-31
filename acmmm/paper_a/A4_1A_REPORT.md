# A4-1A — VQA v2 Training Cohort Finalization & COCO `train2014` Acquisition

- **Status:** `A4_1A_A40_ADDENDUM_VERIFIED` / `A4_1A_COHORT_VERIFIED` / `A4_1A_COCO_VERIFIED` / `A4_1A_VERIFY_PASS`
- **Date:** 2026-12-31
- **Branch / Pre-execution freeze:** `codex/acmmm-audit` / `7eba58d3ba3183138d45a299d5f09121fd2cb073` (starting HEAD `131180824612c7b0cd831daf54410ee25dbf9097`)
- **Scope:** CPU-only (`0` GPU, training, models, val/test, or sealed access).

## 1. Bounded `A4-0` Verification Addendum (`A4_1A_A40_ADDENDUM_RECEIPT.json`)

- **Pinned official evaluator:** `GT-Vision-Lab/VQA@a013f004` `vqaEval.py` (`SHA f08edfcad5be...`).
- **Normalization parity across ALL `4,437,570` official answers (`162,496` unique raw strings):** **`0` differences** between `A4-0` normalizer and official `vqaEval.py`.
- **Raw answer-set overlap & ties:** `raw_answer_set_overlap_pairs = 93,047` / `200,343` unique edges; `non_unique_modal_tie_pairs = 28,857`.

## 2. Full-Cohort `B50` & `B40` Image-Hash Manifests (`A4_1A_SPLIT_COVERAGE.csv`, Seed `42` Primary)

All `82,783` official VQA v2 training image IDs assigned outcome-blindly (`0` image/question-ID overlap across roles). Private manifests: `$ACMMM_DATA/paper_a-a4_1a/a4_1a_manifests_seed42_private.json`.

| Config | Role | Images | Eligible Pairs (`≥7/10`, uniq, diff) | Uniq Endpoints | Max Reuse | `q_in_bg` (uniq / pair) | `qt_in_bg` (uniq / pair) | `q_in_cand≥2/5/10` (pair) | `OOV` top `1K/2K/3K` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B40` (primary)** | `candidate` | `24,977` | **`7,980`** | `15,884` | `5` | `0.370 / 0.474` | `1.000 / 1.000` | `0.240 / 0.100 / 0.053` | `0.032 / 0.024 / 0.020` |
| **`B40` (primary)** | `probe` | `12,346` | **`1,979`** | `3,951` | `2` | `0.434 / 0.480` | `1.000 / 1.000` | `0.145 / 0.077 / 0.042` | `0.030 / 0.020 / 0.018` |
| **`B40` (primary)** | `development` | `12,351` | **`1,991`** | `3,973` | `3` | `0.433 / 0.476` | `1.000 / 1.000` | `0.147 / 0.070 / 0.042` | `0.036 / 0.025 / 0.022` |
| `B50` | `candidate` | `24,858` | `7,825` | `15,591` | `4` | `0.389 / 0.490` | `1.000 / 1.000` | `0.243 / 0.096 / 0.048` | `0.032 / 0.023 / 0.019` |
| `B50` | `probe` | `8,080` | `884` | `1,765` | `2` | `0.489 / 0.512` | `1.000 / 1.000` | `0.152 / 0.069 / 0.038` | `0.030 / 0.019 / 0.017` |
| `B50` | `development` | `8,375` | `916` | `1,827` | `2` | `0.496 / 0.522` | `1.000 / 1.000` | `0.157 / 0.075 / 0.039` | `0.031 / 0.021 / 0.016` |

- `B40` more than **doubles** `probe` (`884 → 1,979`) and `development` (`916 → 1,991`) eligible pairs relative to `B50` while keeping `candidate` nearly identical (`7,825 → 7,980`) and `qt_in_bg = 1.000` across all 5 seeds.
- Full 5-seed eligibility sensitivity (`≥5 / ≥7 / ≥9` + same-answer controls) saved in [A4_1A_ELIGIBILITY_SENSITIVITY.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A4_1A_ELIGIBILITY_SENSITIVITY.csv).

## 3. COCO `train2014.zip` Acquisition & Full JPEG Integrity (`A4_1A_COCO_RECEIPT.json`)

- **TLS transport note:** Virtual-hosted `https://images.cocodataset.org/zips/train2014.zip` returned `curl (60)` SAN mismatch; switched to the **official path-style AWS S3 HTTPS endpoint** `https://s3.amazonaws.com/images.cocodataset.org/zips/train2014.zip` (`200 OK`, identical `ETag "289af3433b84b5b8622626b10146c1bc-1611"`, full verified TLS).
- **Archive integrity:** `13,510,573,713` bytes, CRC OK, `0` duplicate filenames, **`82,783 / 82,783`** VQA train image IDs matched (`0` missing).
- **Full JPEG decode (`PIL.Image.load()` on ALL `82,783` images):** **`0` corrupt**, dimensions verified in receipt.

## 4. Independent Verification (`a4_1a_verify.py`, `2.91s` CPU)

- Zero production imports; directly checks raw VQA ZIPs, `train2014.zip` inventory (`82,783 / 82,783`), and private manifests.
- Single-entrypoint `validate_bundle`: clean pass + **`8 / 8` exact genuine corruption rejections** (`RAW_ANSWER_CORRUPTION`, `BROKEN_JOIN`, `DUPLICATE_PAIR`, `IMAGE_LEAKAGE`, `CROSSING_PAIR`, `ASSIGNMENT_CORRUPTION`, `MISSING_JPEG`, `ALTERED_SUMMARY`).

## 5. Resources & Blockers

- **CPU:** `797.15s` (run + download + full 82,783-JPEG decode) + `2.91s` verify (`<0.3 / 25.0` core-h). **GPU:** `0`.
- **Private storage:** `16 GiB / 40 GiB` cap (`$ACMMM_DATA/paper_a-a4_1a`).
- **Blockers:** None.

**STOP after A4-1A.**
