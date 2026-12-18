# TIL-1R Task A: Verification Closure Report

**Date:** 2026-12-18  
**Branch / Commit Base:** `codex/acmmm-mm11` (`239f728b330cea3be4d4f705e1be049c08ebb4e0`)  
**Status:** **Gate A PASS** (all feasible checks verified; historical gaps explicitly documented).

---

## 1. Closed Verification Gaps (`A1`–`A7`)

| Subtask | Implementation | Verification Evidence |
|---|---|---|
| **A1. Complete Aggregate & Group-Level Replay** | `acmmm/til/verification/til1v_replay.py :: verify_and_replay` | Recomputed all `24` entries per config in `til1v_results.json["configs"][cid]["comparisons"]` (`values`, `mean`, `sd`, `se`, `wins_pos`, `n` across fixed/selected additive, selected unimodal, frozen residual, clipped/unclipped, uncalibrated/temp-scaled). Persisted & verified per-group paired differences in `acmmm-data/til1v-results/til1r_group_paired_diffs.json` (`18` HUST `sa`, `6` HUST `ta`, `10` MOSI `sa`, `59` SIMS `ta` groups) separately from seeds. |
| **A2. Historical Progression Gate Replay** | `til1v_replay.py :: verify_and_replay` | Independently recomputed `EMAP` diffs (`emap_sa_diff`, `emap_ta_diff`) on identical `src_sub_idx`/`tgt_sub_idx` subsets, verified all 5 historical gates against `til1_replay_receipt.json`, and separated config counts (`3` HUST configs `G_src >= 0.02`) from unique dataset families (`["HUST"]` = `1/2`, `["HUST", "MMSA"]` = `2/3`). Documented `til1_replay_receipt.json` config-vs-family ambiguity. |
| **A3. Fail-Closed Integrity** | `til1v_replay.py :: verify_and_replay` | Enforced exact `EXPECTED_CONFIGS`, `EXPECTED_SEEDS = [0..4]`, `MODEL_NAMES`, valid shapes/class indices, explicit `np.isfinite` checks *before* tolerance comparisons, unique `sample_id`s, `hist_npz` vs `v_npz` `sa`/`ta` consistency, and SHA-256 input receipts (`til1v_replay_receipt.json`). `19,480` checks passed, `max_abs_diff = 1.421e-14`. |
| **A4. Independent Temperature Verification** | `til1v_replay.py :: verify_and_replay` | Independently optimized `T > 0` (`log T in [-3, 3]`) strictly on `source_select` unclipped NLL via `scipy.optimize.minimize_scalar`: `max_objective_diff = 6.880e-09`, `0` near-flat objectives (`< 1e-4`), and **`31` boundary hits** (`|log T| >= 2.99`, explaining OOD target NLL blow-up on near-ceiling HUST `source_select`). |
| **A5. Dependence-Intervention Provenance** | `til1v_replay.py :: _verify_donor_bijection` | Verified `tm_cc_donor` and `tm_gc_donor` bijections, stratum invariance, and `0.0` `unimodal_a` shift on HUST `[111,135)`. Historical `til1d_preds_private.npz` `sa_cc`/`ta_cc`/`sa_gc`/`ta_gc` verified for `0.0` `unimodal_a` shift; exact donor-index arrays were **not persisted** in `til1d_preds_private.npz` (**`UNVERIFIABLE FROM HISTORICAL ARTIFACTS`** without deterministic seed refit). |
| **A6. MMSA Reproducibility** | `acmmm/til/diagnostics/til1v_mmsa_audit.py` | Committed public-safe reproducible script covering valid-step masking/pooling, coordinate stats, `source_train` normalization/`1e-6` floor (`0` hits), `z`-quantiles (`38.64%` `|z|>10` in SIMS audio, `z_ta_max=2522.55`), and class-conditional unimodal errors (`unimodal_a` `ta` `class_0_acc=0.175`, `class_1_acc=0.787`). Labelled as independent reconstruction of the TIL-1-V inline diagnostic. |
| **A7. Negative Tests** | `acmmm/til/tests/test_til1v.py` | `10/10` pass (`test_1`..`test_9` + `test_clean_replay_passes`): each fails closed with the exact intended `ValueError` regex on corrupted gain aggregate, corrupted historical gate decision, missing seed, missing config, `NaN` logits, negative temperature, duplicate `sample_id`, invalid/cross-class donor bijection, and duplicate EMAP subset index. |
