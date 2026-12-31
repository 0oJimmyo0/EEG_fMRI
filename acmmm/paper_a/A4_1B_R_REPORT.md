# A4-1B-R — Baseline Scoring Repair, Full Independent Verification & Corrective Failure Decomposition

- **Status:** `A4_1B_R_AUDIT_COMPLETE` / `A4_1B_R_VERIFY_PASS`
- **Date:** 2026-12-31
- **Branch / Pre-rescoring freeze:** `codex/acmmm-audit` / `5554e68c419d83de66e9185a3a8f9f892babe2ba` (starting HEAD `902924668a04ea73b5143d407aba5be7fe9ef60e`)
- **Scope:** CPU-only (`0` GPU, `0` training, `0` downloads, `0` feature extraction). `B40` split seed `42`, init seeds `[42, 1027, 3407, 67, 666]`. **`development` role UNOPENED/SEALED.** Historical `A4-1B` artifacts preserved untouched.

## 1. Task 1 — Normalization, Vocab & Soft-Target Diagnosis (`vqaEval.py` SHA `f08edfcad5be...`)

Compared historical `A4-1B` `norm_ans` against verbatim pinned official `vqaEval.py` normalization across ALL `3,770,460` authorized answer instances (`background`, `candidate`, `probe`):

- `n_unique_raw_diff_strings = 0`, `n_ans_instances_diff = 0 / 3,770,460`
- `modal_diff_qids_count = 0`, `bg_modal_diff_qids_count = 0`
- `vocab_order_diffs_count = 0`, `soft_target_diff_qids_count = 0`
- `elig_diff`: `candidate 7,980 == 7,980 (0/0)`, `probe 1,979 == 1,979 (0/0)`
- **`training_diff_detected = false`** — all 120 `A4-1B` checkpoints remain valid without retraining or relabeling.
- **Minor official `vqaEval.py` quirk documented:** `cond_vs_uncond_raw_diff_qids_count = 91` unanimous-raw questions where `vqaEval.py` skips punctuation/digit normalization because `len(set(gtAnswers)) == 1`, whereas unconditional normalization applies it.

## 2. Task 2 — Official Leave-One-Out Scoring Erratum (vs Historical `min(1, count/3)`)

Verified exact parity between explicit 10-subset leave-one-out scoring, the closed-form count formula, and `soft_target_val(c)` across all `c ∈ {0..10}` (`≤ 1e-12`):

- `c = 1`: official `0.30` vs approx `0.3333` (`+0.0333`)
- `c = 2`: official `0.60` vs approx `0.6667` (`+0.0667`)
- `c = 3`: official `0.90` vs approx `1.0000` (`+0.1000`)
- `c ∈ {0, 4..10}`: exact match (`0.0` diff).

## 3. Task 3 — Full 120-Checkpoint Pure-NumPy Reconstruction (`ZERO` A4 Production Imports)

- Reconstructed ALL **`120 / 120`** checkpoints on full `candidate` (`7,980` pairs) & `probe` (`1,979` pairs), plus ALL **`20 / 20`** epoch-10 models on full `background` (`177,916` questions).
- Parity vs historical `A4_1B_RESULTS_ALL_120.csv`: **`max_approx_vqa_err = 0.00e+00`**, **`max_r_err = 1.19e-7`**, **`max_qonly_r_abs = 0.00e+00`** (exact zero across all 30 `QONLY` checkpoints).
- Full tables: [A4_1B_R_RESULTS_ALL_120.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A4_1B_R_RESULTS_ALL_120.csv), [A4_1B_R_BG_EPOCH10.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A4_1B_R_BG_EPOCH10.csv).

### Epoch-10 Corrected Official VQA Scores (5-Seed Mean; `development` UNOPENED)

| Head | `bg_off` (`Δ vs app`) | `cand_off_pair` (`Δ`) | `cand_off_uniq` | `cand_off_inv` | `cand yes/no · num · oth` | `probe_off_pair` (`Δ`) | `probe_off_uniq` | `probe_off_inv` | `probe yes/no · num · oth` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QONLY` | `0.4712` (`-0.0089`) | `0.4605` (`-0.0068`) | `0.4618` | `0.4722` | `0.5807 · 0.3473 · 0.2822` | `0.4595` (`-0.0068`) | `0.4593` | `0.4701` | `0.5860 · 0.3287 · 0.2651` |
| `IONLY` | `0.2755` (`-0.0039`) | `0.3401` (`-0.0046`) | `0.3411` | `0.3498` | `0.5834 · 0.0031 · 0.0366` | `0.3573` (`-0.0050`) | `0.3575` | `0.3667` | `0.6023 · 0.0037 · 0.0344` |
| `ADD` | `0.7234` (`-0.0132`) | `0.5624` (`-0.0066`) | `0.5629` | `0.5755` | `0.6056 · 0.4288 · 0.5478` | `0.5707` (`-0.0068`) | `0.5709` | `0.5828` | `0.6176 · 0.4346 · 0.5452` |
| **`MUL`** | **`0.8077`** (`-0.0130`) | **`0.6115`** (`-0.0060`) | **`0.6121`** | **`0.6264`** | **`0.6952 · 0.4400 · 0.5369`** | **`0.6194`** (`-0.0061`) | **`0.6195`** | **`0.6327`** | **`0.7041 · 0.4415 · 0.5372`** |

- **Official `MUL − ADD` contrasts:** `bg +0.0843`, `cand_pair +0.0492` (vs approx `+0.0485`), `probe_pair +0.0487`; `cand_r_mean +1.5068`, `probe_r_mean +1.5529`.

## 4. Task 4 — Corrective Failure Decomposition (`MUL` Epoch 10, Both Modal Answers In-Vocab)

Private indexed predictions saved at `$ACMMM_DATA/paper_a-a4_1b_r/ep10_mul_preds_private.npz`. Full cross-tabs: [A4_1B_R_FAILURE_XTABS_MUL_EP10.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A4_1B_R_FAILURE_XTABS_MUL_EP10.csv).

| Role (`n_both_inv`) | `both_top1_correct` | `same_pred_one_correct` | `same_pred_neither` | `bidir_ok_top1_fail` | `bidir_fail` | `both_m_pos` | `r_pos / tie / neg` (`tol=1e-6`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`candidate` (`7,751`)** | `2,505.4` (`32.32%`) | **`3,126.8` (`40.34%`)** | `291.2` (`3.76%`) | `544.0` (`7.02%`) | `1,283.6` (`16.56%`) | `40.40%` | `0.7436 / 0.0000 / 0.2564` |
| **`probe` (`1,927`)** | `647.8` (`33.62%`) | **`757.0` (`39.28%`)** | `74.2` (`3.85%`) | `138.2` (`7.17%`) | `309.8` (`16.08%`) | `41.79%` | — |

- **Tie-tolerance sensitivity (`MUL` ep10):** `both_m_pos` invariant across `tol ∈ {0, 1e-6, 1e-4}` (`0.4040` cand / `0.4179` probe); shifts slightly at `tol = 1e-2` (`0.4022` / `0.4168`; `r_tie = 0.0020 / 0.0024`).
- **5-seed overlap (`any_failure`):** `2,905` (`cand`) / `708` (`probe`) fail on ALL 5 seeds; `5,547` / `1,351` on `≥3/5`; mean pairwise Jaccard **`0.680` (`cand`) / `0.674` (`probe`)**.
- **Dominant subgroup patterns (seed `42` cross-tabs):**
  - `yes/no` (`n=4,502` cand): **`53.0%` `same_pred_one_correct`**, `36.1%` both correct, `10.5%` `bidir_fail`.
  - `number` (`n=1,172` cand): only `18.1%` both correct (`32.6%` `bidir_fail`, `25.3%` `same_pred_one_correct`, `14.3%` `bidir_ok_top1_fail`).
  - Rare answers (`min_bg_ans_freq < 10`, `n=123` cand): **`5.7%` both correct** (`43.1%` `bidir_fail`, `23.6%` `bidir_ok_top1_fail`).
  - Initial difficulty (`ep1_bce_quartile`): `Q1_low 41.9%` vs `Q4_high 19.6%` both correct (`cand`).

## 5. Task 5 — Independent Verifier & Clean Rerun Parity

- **`a4_1b_r_verify.py` (`SHA 7ae78e5d...`, zero A4 production imports, `18.28s` CPU):** clean pass (`re_probe_vqa_s42 = 0.613239`) + **`8 / 8` exact genuine corruption rejections** (`DEV_ROLE_OPENED`, `ROLE_ASSIGNMENT_CORRUPTION`, `VOCAB_CORRUPTION`, `RAW_ANSWER_CORRUPTION`, `WEIGHT_CORRUPTION`, `FEATURE_ROW_MAPPING_CORRUPTION`, `PREDICTION_ROW_CORRUPTION`, `ALTERED_CONTRAST`).
- **Initial failed run preserved (systematic debugging):** reordering `validate_bundle` so weight/feature/prediction checks execute before `raw_gt10` score check resolved `PREDICTION_ROW_CORRUPTION` hitting `RAW_ANSWER_CORRUPTION` first.
- **Clean rerun parity (excluding `elapsed_s`):** **`CLEAN_RERUN_VERIFY_PARITY=EXACT_MATCH`**.

## 6. Resources & Blockers

- **CPU:** `977.87s` audit + `18.28s` verify (`<0.3 / 30.0` core-h). **GPU:** `0`.
- **Additional private storage:** **`1.6 MiB / 5.0 GiB`** (`$ACMMM_DATA/paper_a-a4_1b_r`).
- **Blockers:** None.

**STOP after A4-1B-R.**
