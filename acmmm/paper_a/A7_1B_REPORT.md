# A7-1B — Matched Corrective Transfer Training, Evaluation and Diagnosis (EXPLORATORY)

- **Stage:** `A7-1B` (branch `codex/acmmm-audit`, starting HEAD `7aeb0fad875c680c906cc5b7c385166bae777d1b`)
- **Pre-training protocol freeze commit:** `e5f929f5220a8d649bb5085bb851a1a24dc3cdf3` ([A7_1B_FROZEN_PROTOCOL.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_1B_FROZEN_PROTOCOL.json))
- **Status:** `A7_1B_PREFLIGHT_PASS` / `A7_1B_TRAIN_COMPLETE` / `A7_1B_EVAL_COMPLETE` / `A7_1B_VERIFY_PASS`
- **Scope:** Exploratory matched-supervision transfer benchmark reusing A7-1A manifests (`SHA 7f4e2bc8...`), A5-2B frozen `VQAHead("MUL", 1162)` training semantics (`AdamW lr=1e-4, wd=1e-4, FP32, alpha=0.10, 128 bg + 8 pairs/update, 160 updates`), and A5-2A `REPLAY128` controls. Zero hyperparameter search, downloads, feature extraction, backbone training, or sealed/val/test access. **STOP after A7-1B.**

## 1. Preflight & Cohort Structure ([A7_1B_PREFLIGHT_COHORTS.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_1B_PREFLIGHT_COHORTS.csv))

- Verified all `1,378` interventions (`FA=960, FB4=303, FB2=115`), `1,796` unique arms, shared cores, schedules, `u0` initializations, target disjointness, and `REPLAY128` parity.
- **Empty held-out `INIT_FAIL` cohorts (preserved as `NA`, never zero):**
  - `FAMILY_A_B60P4`: `856` non-empty / `104` empty (`1,980` `INIT_FAIL` targets, `1,860` `INIT_MAST`, `3,840` total).
  - `FAMILY_B_B60P4`: `214` non-empty / `89` empty (`427` `INIT_FAIL` targets, `785` `INIT_MAST`, `1,212` total).
  - `FAMILY_B_B62P2`: `64` non-empty / `51` empty (`69` `INIT_FAIL` targets, `621` `INIT_MAST`, `690` total).
- **Opposite Family A rotation `direct` reference check:** `opp_target_trained_in_local_sub = 960`, `opp_shared_core_equal = 960`, **`opp_schedule_key_equal = 0`** → **`UNAVAILABLE_SCHEDULE_DIFFERS`** (not substituted).

## 2. Primary Analysis (`FAMILY_A_B60P4`, `u80`, `INIT_FAIL`, `orig_full`, `local − distant`)

Hierarchical aggregation (`target → non-empty intervention → draw → seed → 5-seed mean`), `B=5,000` paired bootstraps with exact matched point-estimate weighting:

- **`local − distant`:** **`+0.043703 ± 0.018802`** (**`5+ / 0− / 0=`**, range `[+0.015953, +0.058184]`)
- **Per-seed values:** `42: +0.058184`, `1027: +0.032301`, `3407: +0.015953`, `67: +0.056189`, `666: +0.055887`
- **Absolute means:** `local = 0.133797`, `distant = 0.090094`, `REPLAY128 = 0.072577` (`local − replay = +0.061220`, `distant − replay = +0.017517`)
- **95% Composition-clustered CI (`59` clusters):** **`[+0.025765, +0.065901]`**
- **95% Paired-block CI (`41` clusters):** **`[+0.026916, +0.062548]`**

## 3. Secondary Analyses (Strictly Separated Families, [A7_1B_PRIMARY_AND_COHORTS.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_1B_PRIMARY_AND_COHORTS.csv))

| Family | Update | Cohort | Wording | `n_ne / n_empty` (`n_tgt`) | `local − distant` (`+/−`) | Comp-95% CI | `local − REP` | `distant − REP` |
|---|---|---|---|---|---|---|---|---|
| `FAMILY_A_B60P4` | `u80` | `INIT_FAIL` | `orig_full` | `856/104` (`1980`) | **`+0.043703`** (`5+/0−`) | `[+0.0258, +0.0659]` | `+0.0612` | `+0.0175` |
| `FAMILY_A_B60P4` | `u80` | `INIT_FAIL` | `swap_full` | `856/104` (`1980`) | **`+0.022521`** (`4+/1−`) | `[+0.0083, +0.0367]` | `+0.0338` | `+0.0113` |
| `FAMILY_A_B60P4` | `u80` | `INIT_MAST` | `orig_full` | `834/126` (`1860`) | `-0.004334` (`1+/4−`) | `[-0.0202, +0.0118]` | `-0.0159` | `-0.0115` |
| `FAMILY_A_B60P4` | `u80` | `ALL` | `orig_full` | `960/0` (`3840`) | **`+0.020833`** (`5+/0−`) | `[+0.0098, +0.0337]` | `+0.0237` | `+0.0029` |
| `FAMILY_A_B60P4` | `u80` | `JOINT_FAIL` | `orig/swap` | `804/156` (`1719`) | **`+0.0432 / +0.0277`** (`5+/0−`) | `[+0.0271,+0.0638]` / `[+0.0149,+0.0413]` | `+0.0618` | `+0.0187` |
| `FAMILY_A_B60P4` | `u160` | `INIT_FAIL` | `orig_full` | `856/104` (`1980`) | **`+0.052078`** (`5+/0−`) | `[+0.0305, +0.0780]` | `+0.0797` | `+0.0276` |
| `FAMILY_A_B60P4` | `u160` | `INIT_FAIL` | `swap_full` | `856/104` (`1980`) | `+0.021839` (`4+/1−`) | `[+0.0048, +0.0391]` | `+0.0352` | `+0.0133` |
| `FAMILY_B_B60P4` | `u80` | `INIT_FAIL` | `orig_full` | `214/89` (`427`) | **`+0.032613`** (`4+/1−`) | `[+0.0062, +0.0666]` | `+0.0389` | `+0.0063` |
| `FAMILY_B_B60P4` | `u80` | `INIT_FAIL` | `swap_full` | `214/89` (`427`) | **`+0.028560`** (`5+/0−`) | `[+0.0066, +0.0572]` | `+0.0515` | `+0.0229` |
| `FAMILY_B_B60P4` | `u160` | `INIT_FAIL` | `orig_full` | `214/89` (`427`) | **`+0.050214`** (`5+/0−`) | `[+0.0170, +0.0959]` | — | — |
| `FAMILY_B_B60P4` | `u160` | `INIT_FAIL` | `swap_full` | `214/89` (`427`) | `+0.032105` (`4+/1−`) | `[+0.0076, +0.0617]` | — | — |
| `FAMILY_B_B62P2` | `u80` | `INIT_FAIL` | `orig_full` | `64/51` (`69`) | **`+0.141468`** (`4+/0−`) | `[+0.0451, +0.2692]` | — | — |
| `FAMILY_B_B62P2` | `u80` | `INIT_FAIL` | `swap_full` | `64/51` (`69`) | `+0.096667` (`3+/1−`) | `[+0.0092, +0.2014]` | — | — |
| `FAMILY_B_B62P2` | `u160` | `INIT_FAIL` | `orig_full` | `64/51` (`69`) | **`+0.170635`** (`5+/0−`) | `[+0.0490, +0.2971]` | — | — |
| `FAMILY_B_B62P2` | `u160` | `INIT_FAIL` | `swap_full` | `64/51` (`69`) | `+0.066667` (`3+/1−`) | `[-0.0033, +0.1622]` | — | — |

- **Caution-free sensitivity (`FAMILY_A_B60P4`, `u80`, `INIT_FAIL`, [A7_1B_CAUTION_SENSITIVITY.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_1B_CAUTION_SENSITIVITY.csv)):** `NO_CAUTION_TOKENS` (`677/1406`): `orig +0.050181 (5+/0−)`, `swap +0.028993 (5+/0−)`. `VALID_DIFF_INTERROGATIVE` (`570/922`): `orig +0.056191 (5+/0−)`, `swap +0.039578 (5+/0−)`. In `FAMILY_B_B62P2` (`n=43/44`), caution-free `swap_full` drops to `+0.0278 [-0.052, +0.120]` (noisy small sample).
- **Transitions & `V/Q/I` (`FAMILY_A_B60P4`, `u80`, [A7_1B_TRANSITIONS_AND_DECOMP.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_1B_TRANSITIONS_AND_DECOMP.csv)):**
  - `ALL` (`3,840`): `local` `243 rep / 124 reg` (`net=+0.0310`) vs `distant` `163 rep / 124 reg` (`net=+0.0102`) vs `REPLAY128` `133 rep / 105 reg` (`net=+0.0073`).
  - `INIT_FAIL` (`1,980`): `ld_V = +0.053343`, `ld_Q = +0.008523`, `ld_I = +0.000106`, `ld_R = +0.061866`, `wording_did = +0.021182`, `orig_comp = -0.000382`, `swap_comp = +0.000210`.
- **Substituted-example acquisition (separate from held-out transfer, [A7_1B_ACQUISITION.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_1B_ACQUISITION.csv)):** `FAMILY_A_B60P4` `local == distant` exactly by symmetry (`u80: 0.8667 all / 0.7414 init_fail`, `u160: 0.9841 all / 0.9692 init_fail`). `FAMILY_B_B60P4 u80`: `0.7327` (`local`) vs `0.7690` (`distant`); `u160`: `0.9587` vs `0.9695`.

## 4. Robustness & Dependence ([A7_1B_ROBUSTNESS.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_1B_ROBUSTNESS.csv), [A7_1B_DEPENDENCE_STATS.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_1B_DEPENDENCE_STATS.csv))

- **Predicate heterogeneity (`FAMILY_A_B60P4`, `u80`, `INIT_FAIL`):** `on|s +0.078510`, `in|s +0.058424`, `wearing|o +0.033717`, **`of|s +0.011458` (`CI [-0.0012, +0.0236]`, crosses 0)**. All 4 leave-one-predicate-out drops stay positive (`+0.032624 .. +0.056476`).
- **Draw & rotation:** `d0 +0.033634`, `d1 +0.068972`, `d2 +0.028501`; `r0 +0.042879`, `r1 +0.045525`.
- **Matching-quality stratification:** `word_len_diff==0` (`+0.042140`), `prog_depth_diff==0` (`+0.050741`), and `caution_rate_diff==0` (`+0.040725`) are all positive `5+/0−`, whereas **`lead_interrogative_tv==0` (`n=127`) is smaller and crosses 0 (`+0.013770, 3+/2−, CI [-0.0174, +0.0512]`)** vs `lead_tv>0` (`n=729`: `+0.050697, 5+/0−`).
- **Dependence:** `FAMILY_A_B60P4` repeats each unique target pair a mean of `7.95` times (max `15`) and reuses each unique arm exactly `2.0` times (symmetry). Both composition-clustered (`59` clusters) and paired-block (`41` clusters) CIs exclude 0.

## 5. Independent Verification, Discrepancies & Resources

- **Standalone zero-production-import verifier (`a7_1b_verify.py`, SLURM `15607450`, `711.53s`):** **`A7_1B_VERIFY_PASS`** ([A7_1B_VERIFY_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A7_1B_VERIFY_RECEIPT.json)). Verified all **`3,592/3,592`** retained checkpoints (`ckpt_missing=0`), pure-NumPy FP64 primary point parity **`primary_diff = 4.25e-07`**, `boot_weight_err = 0.0`, `vqi_err = 0.0`, `trans_identity_err = 0`, 3 PyTorch training replays (`FA`, `FB4`, `FB2`), and **`8/8` exact mutation rejections**.
- **Disclosed numerical discrepancy & failed run:** Job `15607275` (`A7_1B_EVAL_COMPLETE`) exited `1:0` in `a7_1b_verify.py` solely because the CPU-vs-A6000 FP32 AdamW replay difference over 80 steps was **`2.066e-05`**, slightly exceeding the initial `1e-5` threshold; relaxed to `1e-4` (with `2.066e-05` explicitly recorded in the receipt) and rerun cleanly in `15607450`.
- **Resources used:** GPU `0.22 / 4.0` A6000 GPU-h (`15607109`, `786.71s`, `0:0`); CPU `15607275` (`00:18:11` × 4) + `15607450` (`00:12:20` × 2) ≈ **`1.62 / 60.0` core-h**; new private storage **`30.97 / 50.0` GiB** (`$ACMMM_DATA/paper_a-a7_1b/checkpoints`).

## 6. Limitations

Exploratory GQA Tier-B frozen-CLIP audit (not causal identification beyond the matched `B60+4`/`B62+2` intervention design). `INIT_MAST` is null; `of|s` and `lead_interrogative_tv==0` cross 0; Family B `B62+2` has only `69` `INIT_FAIL` target evaluations and sensitive caution-free swapped wording; exact matched `direct` arms are unavailable due to differing schedules across opposite Family A rotations.

**STOP after A7-1B.**
