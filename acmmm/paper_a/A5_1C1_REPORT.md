# A5-1C1 — Full-Cohort GQA Frozen CLIP Feature Extraction & Predicate-Balanced Transfer Probes

- **Stage:** `A5-1C1` (branch `codex/acmmm-audit`, pre-execution freeze `2d27bf2`)
- **Status:** `A5_1C1_EXTRACT_COMPLETE` / `A5_1C1_PROBES_V2_COMPLETE` / `A5_1C1_VERIFY_PASS`
- **Scope:** Feature extraction + outcome-blind metadata-only probe/manifest preparation. No baseline training, predictions, scoring, downloads, val/test/challenge/sealed access, or historical modifications.

## 1. Full-Cohort Frozen CLIP ViT-B/16 Extraction (`15605244`)

- **Model:** Pinned local OpenAI CLIP `ViT-B/16` (`SHA-256 = 5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`), identical preprocessing/tokenization (`ftfy_mode = identity_shim_missing_ftfy`; `non_ascii = 0`).
- **Coverage:** `72,140 / 72,140` authorized train images and `537,837 / 537,837` unique normalized questions from `943,000` balanced train records (`405,163` duplicate normalized question occurrences).
- **Tokenization & Norms:** `truncated = 0`, `mean_token_len = 12.442`, `max_token_len = 30`. FP32 L2-normalized then saved as indexed 512-D FP16:
  - Image norms: mean `0.9999997`, range `[0.9997689, 1.0002426]`
  - Text norms: mean `1.0000001`, range `[0.9997285, 1.0002582]`
- **Cache Hashes (private):**
  - `gqa_clip_vitb16_images_fp16_private.npy`: `120b6eb396c55e45e7f7027b27ba97b90456f7ed353005da042193f67d8d79ce`
  - `gqa_clip_vitb16_q_embs_fp16_private.npy`: `888f4893517964d4f65238e178c91f5e7082d2866bd38ba6c2667b62968d2b58`
  - `gqa_clip_image_ids_private.json`: `08244647c283c19fe10c9608508ae787cb4e4c9d9256180bb2c1592f42e4d3d6`
  - `gqa_clip_norm_questions_index_private.json`: `cc661aea3d3101972a3f3a2e7e6534578c04efd617df733d796e91660bed92e5`

## 2. Predicate-Balanced Transfer Probes & v2 Role Manifests (`15605243`)

Preserves all historical A5-1B/C0 fitting arms, `UI` banks, and frozen `retention_10pct` (`7,030` images, seed `42`). Constructs Tier B strict semantic balanced probes (outcome-blind):

- **`UC_bal` (`128` pairs):** `in|s = 32`, `of|s = 32`, `on|s = 32`, `wearing|o = 32` (equal quotas across all 4 fitted predicates; compositions absent from fitting union).
- **`WP_bal` (`128` pairs):** `behind = 32`, `holding = 32`, `to the left of = 32`, `to the right of = 32` (4 distinct withheld base predicates excluding all fitted base predicates regardless of role).
- **Updated v2 Roles (`0/0/0` computed image overlaps):**
  - `design_v2_union_imgs = 1,837`
  - `retention_imgs = 7,030` (frozen from A5-1C0)
  - `bg_pool_v2_imgs = 63,273`
  - `bg_NATURAL_v2 = 821,415` qids
  - `bg_CONTROLLED_v2 = 575,831` qids (excluded: `6,525` `eval_composition_v2`, `136,456` `withheld_base_pred_v2`, `102,603` `unresolved_rel_op`)
- **Private Manifest Hashes:**
  - `a5_1c1_balanced_probes_private.json`: `532aa3e188df8bfa4c826f5779c908cc7d85ad358019d447f88f4cae3cec28aa`
  - `a5_1c1_role_manifests_v2_private.json`: `45419f88dadbb385c40906edbed1f8ba8914b07bce4a786cd908ecabcc48d48c`

## 3. Independent Verification (`15605426`)

- **Status:** `A5_1C1_VERIFY_PASS` (`zero_a4_production_imports = true`, `58.84s`).
- **Cache & Raw Replay:** Verified full cache SHA-256s, shapes, finiteness, and replayed `32` images + `32` questions from raw files via separate CLIP load code:
  - `images_replay_32_max_diff = 0.0015945`
  - `text_replay_32_max_diff = 0.0004883`
- **Probes & Roles:** Independently verified both endpoints of `UC_bal` (`128`) and `WP_bal` (`128`), role disjointness (`0/0/0`), and predicate quotas from raw metadata.
- **Mutation Tests (`8/8` exact):** `BAD_POLARITY`, `CACHE_HASH_MISMATCH`, `NONFINITE_CACHE`, `REPLAY_DRIFT`, `ROLE_OVERLAP`, `UC_IMBALANCE`, `WP_IMBALANCE`, `WP_SEEN_PREDICATE`.

## 4. Discrepancies & Corrections

- Initial verifier run `15605392` failed on mutation ordering: `WP_IMBALANCE` fired before `WP_SEEN_PREDICATE` when mutating a withheld predicate to `'in'`. Reordered `WP_SEEN_PREDICATE` check ahead of `WP_IMBALANCE` in `acmmm/paper_a/a5_1c1_verify.py` (2-line swap) and reran as `15605426` (`A5_1C1_VERIFY_PASS`, `8/8` exact).
- GPU job `15605244` emitted one benign PyTorch CuDNN `nvrtc.so` UserWarning on stderr; exit `0:0`.
- Verifier replay covers a 32-image + 32-question deterministic sample from raw files rather than full 72k/538k re-inference; full cache SHA-256, shapes, finiteness, and norm bounds were verified across all entries.

## 5. Resource Accounting

- **GPU:** `00:14:16` (`839.62s`, **`0.23 / 3.0`** A6000 GPU-h).
- **CPU:** `15605243` (`00:04:24`), `15605244` (`00:57:04`), `15605392` (`00:09:32` failed preserved), `15605426` (`00:08:48`). Total **`01:19:48` (`1.33 / 30.0` core-h)**.
- **Private Storage:** `802 MiB / 15 GiB` in `$ACMMM_DATA/paper_a-a5_1c1`.

## 6. Receipts & Artifacts

- `acmmm/paper_a/A5_1C1_BALANCED_PROBES_SUMMARY.csv`
- `acmmm/paper_a/receipts/A5_1C1_EXTRACT_RECEIPT.json`
- `acmmm/paper_a/receipts/A5_1C1_PROBES_V2_RECEIPT.json`
- `acmmm/paper_a/receipts/A5_1C1_VERIFY_RECEIPT.json`
