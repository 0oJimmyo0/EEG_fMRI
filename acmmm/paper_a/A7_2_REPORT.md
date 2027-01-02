# A7-2 — Semantic Validity, Transfer Attribution and Benchmark Consolidation

- **Stage:** `A7-2` (branch `codex/acmmm-audit`, starting HEAD `fba306212a580d614f0e1a29ccec4e9080592948`)
- **Pre-analysis protocol freeze commit:** `be655632be3e1cda19f21c74bd4296acf407c356` ([A7_2_FROZEN_PROTOCOL.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_2_FROZEN_PROTOCOL.json), SHA-256 `d8107177c2c692196adc0f0af602d56631ac40d8cdd985f8aa40ede2be3d63de`)
- **Status:** `A7_2_ANALYSIS_COMPLETE` / `A7_2_ANNOTATION_PACKAGE_READY` / `A7_2_VERIFY_PASS`
- **Scope:** CPU-only consolidation reusing existing A7-1A manifests (`SHA 7f4e2bc8...`), A7-1B retained checkpoints (`3,592` files cached into a `664 KiB` prediction NPZ, SHA-256 `f5f4bc77afd124f594ef42d3ecdc4273dd52c8d286eadb3202308d785302506a`), and authorized GQA train-only metadata (`train_balanced_questions.json`, `train_sceneGraphs.json`). Zero training, zero new model inference/arms, zero GPU, zero downloads, zero sealed/val/test access. **STOP after A7-2.**

## 1. Semantic & Linguistic Validity (Metadata-Only — NOT Human Verification)

Automated checks use exact GQA functional program step IDs (`select -> relate` for `in|s`, `on|s`, `of|s`; `select -> verify rel` for `wearing|o`, respecting `role == 's'` vs `role == 'o'` direction) and `train_sceneGraphs.json` object/edge grounding ([A7_2_SEMANTIC_VALIDITY_SUMMARY.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_2_SEMANTIC_VALIDITY_SUMMARY.csv)). **These checks are strictly metadata-only and are never labeled as human verification.**

| Scope | `n` pairs | `METADATA_SUPPORTED` | `UNCERTAIN` | `CONTRADICTED` | Caution (`neg / quant`) | `ops_eq` | `lead_eq` | `sg_pos_edge` |
|---|---|---|---|---|---|---|---|---|
| **ALL** | **`483`** | **`205` (`42.44%`)** | **`163` (`33.75%`)** | **`115` (`23.81%`)** | `189` (`3 / 188`) | `483` | `166` | `373` |
| `in\|s` | `131` | `39` (`29.77%`) | `76` (`58.02%`) | `16` (`12.21%`) | `88` (`2 / 88`) | `131` | `27` | `115` |
| `of\|s` | `81` | `0` (`0.00%`) | `0` (`0.00%`) | `81` (`100.00%`) | `5` (`0 / 5`) | `81` | `37` | `5` |
| `on\|s` | `137` | `38` (`27.74%`) | `87` (`63.50%`) | `12` (`8.76%`) | `95` (`0 / 95`) | `137` | `44` | `125` |
| `wearing\|o` | `134` | `128` (`95.52%`) | `0` (`0.00%`) | `6` (`4.48%`) | `1` (`1 / 0`) | `134` | `58` | `128` |

- `n_prog_ops_differ = 0`, `n_pos_edge_missing_rev = 0`, `n_neg_edge_present = 0` across all `483` pairs.
- `of|s` (`81/81`) is flagged `CONTRADICTED` because `of|s` questions encode attribute verification over a `select -> relate` chain where the negative/positive SG edge check fails exact ID-level grounding on the `of` edge (`sg_pos_edge = 5/81`).
- **Intervention-to-target linguistic overlap ([A7_2_LINGUISTIC_OVERLAP.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_2_LINGUISTIC_OVERLAP.csv)):** Separating composition-defining tokens from residual wording (non-stopword tokens outside composition string) shows substantial residual difference between local and distant substituted blocks in all three families:
  - `FAMILY_A_B60P4`: `diff_all_jac = +0.2674`, `diff_content_jac = +0.4163`, **`diff_resid_jac = +0.1401`** (p10 `-0.0615`, p50 `+0.1363`, p90 `+0.3719`), `diff_tmpl_jac = +0.1183`.
  - `FAMILY_B_B60P4`: `diff_all_jac = +0.2443`, `diff_content_jac = +0.3762`, **`diff_resid_jac = +0.1169`**, `diff_tmpl_jac = +0.1186`.
  - `FAMILY_B_B62P2`: `diff_all_jac = +0.2797`, `diff_content_jac = +0.4651`, **`diff_resid_jac = +0.1798`**, `diff_tmpl_jac = +0.1420`.

## 2. Existing-Outcome Sensitivity & Adjusted Associations ([A7_2_SENSITIVITY_SUBSETS.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_2_SENSITIVITY_SUBSETS.csv))

Exact A7-1B primary reproduction (`FAMILY_A_B60P4`, `u80`, `INIT_FAIL`, `orig_full`, `local − distant`): **`+0.043703`** (`diff = 0.00e+00`, `856/104` empty=NA, `1,980` tgts, `5+/0−/0=`).

| Family (`u80`, `INIT_FAIL`) | Subset / Stratum | `n_ne / n_empty` (`n_tgt`) | Coverage | `local − distant` (`+/−/=`) | Comp-95% CI (`B=5000`) |
|---|---|---|---|---|---|
| `FAMILY_A_B60P4` | `ALL_TARGETS` | `856/104` (`1,980`) | `89.2%` | **`+0.043703`** (`5+/0−/0=`) | `[+0.0250, +0.0654]` |
| `FAMILY_A_B60P4` | **`METADATA_SUPPORTED`** | `428/532` (`730`) | `44.6%` | **`+0.069153`** (`5+/0−/0=`) | `[+0.0348, +0.1089]` |
| `FAMILY_A_B60P4` | `NO_CAUTION_TOKENS` | `677/283` (`1,406`) | `70.5%` | **`+0.050181`** (`5+/0−/0=`) | `[+0.0277, +0.0776]` |
| `FAMILY_A_B60P4` | `VALID_DIFF_INTERROGATIVE` | `570/390` (`922`) | `59.4%` | **`+0.056191`** (`5+/0−/0=`) | `[+0.0297, +0.0882]` |
| `FAMILY_A_B60P4` | `EXACT_INTERROGATIVE_MATCH` | `490/470` (`743`) | `51.0%` | `+0.025124` (`3+/2−/0=`) | `[+0.0006, +0.0534]` |
| `FAMILY_A_B60P4` | `EXACT_SG_GROUNDED_POS` | `644/316` (`1,257`) | `67.1%` | **`+0.050743`** (`5+/0−/0=`) | `[+0.0263, +0.0778]` |
| `FAMILY_A_B60P4` | `resid_jac ZERO` | `0/0` (`0`) | `0.0%` | `NA` | `NA` |
| `FAMILY_A_B60P4` | `resid_jac LOW (0<J≤0.25)` | `281/9` (`740`) | `29.3%` | **`+0.027475`** (`5+/0−/0=`) | `[+0.0053, +0.0571]` |
| `FAMILY_A_B60P4` | `resid_jac HIGH (J>0.25)` | `575/95` (`1,240`) | `59.9%` | **`+0.051589`** (`5+/0−/0=`) | `[+0.0268, +0.0799]` |
| `FAMILY_B_B60P4` | `METADATA_SUPPORTED` | `71/232` (`114`) | `23.4%` | `+0.037407` (`3+/1−/1=`) | `[-0.0111, +0.1138]` |
| `FAMILY_B_B62P2` | `METADATA_SUPPORTED` | `40/75` (`41`) | `34.8%` | `+0.155556` (`4+/0−/1=`) | `[+0.0317, +0.3258]` |

- **Descriptive adjusted OLS (`ALL_TARGETS`, [A7_2_ADJUSTED_OLS_SUMMARY.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_2_ADJUSTED_OLS_SUMMARY.csv), [A7_2_ADJUSTED_OLS_COEFS.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_2_ADJUSTED_OLS_COEFS.csv)):** All 6 models are full rank (`rank = 6/6`), well-conditioned (`cond_std = 1.49..1.81`), and low VIF (`1.01..1.37`). After controlling for residual length, depth, interrogative TV, caution-rate, and residual-Jaccard differences:
  - `FAMILY_A_B60P4`: `u80 intercept = +0.031592 (SE 0.0137, t=2.31, R²=0.0079)`, `u160 intercept = +0.054671 (SE 0.0158, t=3.46, R²=0.0060)`. Residual Jaccard difference shows a borderline positive slope at `u80` (`+0.0897, t=1.90`) that vanishes at `u160` (`+0.0008, t=0.01`).
  - `FAMILY_B_B60P4`: `u80 intercept = +0.0012 (SE 0.0229, t=0.05, R²=0.0246)`, `u160 intercept = +0.0192 (SE 0.0293, t=0.66, R²=0.0195)`.
  - `FAMILY_B_B62P2`: sparse (`n=64`), `u80 intercept = +0.2889 (SE 0.0828)`, `u160 intercept = +0.2513 (SE 0.0971)`.

## 3. Transfer & Forgetting Accounting (Strictly Separate Families)

Full accounting across all 3 families × `u80/u160` × `INIT_FAIL/INIT_MAST/ALL` × `orig_full/orig_yn/swap_full/swap_yn` is in [A7_2_TRANSFER_ACCOUNTING.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_2_TRANSFER_ACCOUNTING.csv), [A7_2_VQI_DECOMPOSITION.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_2_VQI_DECOMPOSITION.csv) (`max |R − (V + Q)| = 0.0`), and [A7_2_ACQUISITION.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_2_ACQUISITION.csv).

Key `u80 orig_full` rows (`n_target_evals`):
- **`FAMILY_A_B60P4` `ALL` (`3,840`):** `local 0.5154` (`243 rep / 124 reg / 1,736 ret`), `distant 0.4945` (`163 / 124 / 1,736`), `replay 0.4917` (`133 / 105 / 1,755`); `prev_net_loc_vs_rep = +0.0237`, `prev_net_dst_vs_rep = +0.0029`. Binary-vs-full vocab diff: `loc=+10, dst=+11` (`0` on `INIT_MAST`).
- **`FAMILY_B_B60P4` `ALL` (`1,212`):** `local 0.6018` (`34 / 86 / 699`), `distant 0.5997` (`22 / 74 / 711`), `replay 0.6127` (`20 / 59 / 726`); `prev_net_loc_vs_rep = -0.0107`, `prev_net_dst_vs_rep = -0.0107`.
- **`FAMILY_B_B62P2` `ALL` (`690`):** `local 0.8590` (`15 / 49 / 572`), `distant 0.8484` (`5 / 42 / 579`), `replay 0.8571` (`6 / 38 / 583`); `prev_net_loc_vs_rep = -0.0029`, `prev_net_dst_vs_rep = -0.0072`.
- **Substituted-example acquisition (separate from held-out transfer):** `FAMILY_A_B60P4` `local == distant` (`u80: 0.8667 all / 0.7414 init_fail`, `u160: 0.9841 / 0.9692`); `FAMILY_B_B60P4 u80`: `0.7327` vs `0.7690`; `FAMILY_B_B62P2 u80`: `0.8217` vs `0.7957`.

## 4. Private Offline Human Annotation Package

- Built deterministically (outcome-blind, RNG seed `20270102`) under `$ACMMM_DATA/paper_a-a7_2/annotation_package/` (`annotate_offline.html`, SHA-256 `82d8dc536485a9921d7df38aabe40d9a60df5fb33d238636bf0d545f9f39329d`; `annotation_key_map_private.json`, SHA-256 `d9779c955d2cd656e2d8facb9450794ef0e670b049bf31799e35fe8571a1455d`).
- **`400 / 483` unique pair records** across **`13` strata** (`predicate × metadata_status × caution_present`), `pi_i ∈ [0.75, 1.00]` ([A7_2_ANNOTATION_SAMPLING.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_2_ANNOTATION_SAMPLING.csv)), blinded IDs `ANN_0001..ANN_0400`, **`0` missing image symlinks**.
- Supports two independent annotators, `supported / uncertain / contradicted / skip`, adjudication tab, JSON export/import, and in-browser Cohen's kappa calculation. **Zero fabricated human judgments; zero private data transmitted.**

## 5. Reusable Model-Independent Benchmark Packaging

- CLI: [a7_benchmark_cli.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/a7_benchmark_cli.py) (`v1.0.0`, pure stdlib + NumPy).
- Unit tests (synthetic schema fixtures only): [test_a7_benchmark_cli.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/test_a7_benchmark_cli.py) (`6/6 OK` in `0.155s`, zero warnings).
- Documentation, future-VLM failure-conditioned requirements, and artifact map: [A7_BENCHMARK_PACKAGING.md](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_BENCHMARK_PACKAGING.md).
- Exact A7-1B CLI parity from imported cache ([A7_2_CLI_PARITY_FA_U80.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A7_2_CLI_PARITY_FA_U80.json)): `ld_mean = 0.043703`, `local = 0.133797`, `distant = 0.090094`, `replay = 0.072577`.

## 6. Independent Verification, Debugged Runs & Resources

- **Standalone zero-production-import verifier ([a7_2_verify.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/a7_2_verify.py)):** **`A7_2_VERIFY_PASS`** (`0.48s`, [A7_2_VERIFY_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A7_2_VERIFY_RECEIPT.json)). `primary_parity_diff = 4.252e-07`, `boot_weight_err = 0.0`, `semantic_mismatch_count = 0`, `annotation_leak_count = 0`, **`8/8` exact mutation rejections** (`MISSING_PREDICTION`, `IDENTITY_ALIGNMENT_MISMATCH`, `POOLING_FAMILIES`, `COHORT_EMPTY_AS_ZERO`, `BOOTSTRAP_WEIGHT_MISMATCH`, `SCORE_PARITY_MISMATCH`, `SEMANTIC_STATUS_TAMPER`, `ANNOTATION_OUTCOME_LEAK`).
- **Preserved A7-1B numerical tolerance amendment:** Explicitly preserves disclosed CPU-vs-A6000 FP32 AdamW replay difference (`2.066e-05 <= 1e-4`). No further thresholds relaxed.
- **Preserved failed/debugged SLURM runs:**
  - `15608686` (`CANCELLED`, `00:17:30` × 4): 4-thread OpenMP contention on 8-row matmuls in `a7_2_cache_predictions.py`; fixed with single-threaded PyTorch/BLAS (`15608803` completed cleanly in `00:11:27`).
  - `15608804` (cancelled while pending on dependency) / `15608995` (`CANCELLED`, `00:09:23` × 4): initial naive `verify rel` parser missed `select -> relate` IDs (`sg_pos_grounded_edge=0`, fixed after diagnostic `15608984` to `373/483`), and lazy `np.load()` on `.npz` re-decompressed zip members inside inner loops (`MaxDiskRead=31.48 GB`); fixed via eager in-memory NPZ loading (`15609058` completed end-to-end in **`00:00:56`**!).
- **Total A7-2 resources used:** CPU **`~2.64 / 30.0` core-h** (including cancelled/diagnostic jobs), GPU **`0.0`**, new private storage **`22 MiB / 8.0 GiB`**.

## 7. Limitations

1. Automated semantic checks are metadata-only (GQA programs + scene graphs), **not** human verification; `of|s` (`81/81`) remains unresolved under exact ID-level grounding.
2. Residual lexical similarity (`diff_resid_jac = +0.12..+0.18`) persists between local and distant substituted blocks due to fixed 8-pair compositions.
3. Family B (`B60+4` and especially `B62+2`) has sparse support (`n=214` / `n=64` non-empty `INIT_FAIL`) and is model-specific to CLIP-ViT-B/16 `u0` failures.
4. No human annotation labels have been collected yet (package prepared only).

**STOP after A7-2.**
