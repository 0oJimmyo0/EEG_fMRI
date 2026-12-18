# TIL-1-V Pre-Score Protocol Freeze (Tasks B–E)

**Date:** 2026-12-18  
**Starting Commit:** `6ebfb2a1a2c1f78436a15764b9da6f3d368cf933` (`codex/acmmm-mm11`)  
**Status:** Frozen prior to executing Tasks B–E scoring scripts.

---

## 1. Preserved Historical Contracts
- Preserve `D-071`–`D-087` and all historical files under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1-results/` (`til1c_gate_c.json`, `til1d_preds_private.npz`, `til1d_results.json`, `til1_replay_receipt.json`) untouched.
- Write all new TIL-1-V private artifacts to `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1v-results/`.
- Never access `mosi.pkl['valid']`, `mosi.pkl['test']`, `mosi_raw['test']`, `sims.pkl['train']`, `sims.pkl['valid']`, `ds006040 sub-010..029`, or download HAC videos.

## 2. Task B — Comparator & Calibration Freeze
- **Exact Seeded Refitting for `source_select` Logits:** Re-run `fit_and_predict_til_v2(..., hidden_dim=64, seed=s, epochs=80, lr=1e-3, weight_decay=1e-3, run_emap=False)` for `s in 0..4` on all 5 configs (`HUST_LODO_{5,10,20,30}HZ`, `MMSA_MOSI_TO_SIMS`). Verify `max_abs_diff <= 1e-5` on `source_assess` and `target_assess` logits against `til1d_preds_private.npz`.
- **Source-Selected Comparators (per config & seed, using `source_select` group-macro unclipped NLL ONLY):**
  - Additive pool: `{"add_indep", "add_joint", "add_cap"}` -> `f_add_selected`.
  - Unimodal pool: `{"unimodal_a", "unimodal_b"}` -> `f_uni_selected`.
  - Fixed pairs: `add_cap vs int_erm`, `add_joint vs int_erm`, `add_indep vs int_erm`, `add_cap vs frozen_add_plus_res`.
- **Metrics:** Clipped (`eps=1e-7`) and unclipped (stable log-sum-exp) group-macro NLL, micro NLL, class-balanced NLL, balanced accuracy, macro-F1, multiclass Brier score (`mean_i sum_c (p_{ic} - 1_{y_i=c})^2`). Paired seed-level & group-level differences (`Mean, SD, SE, win counts`).
- **Source-Select-Only Temperature Scaling:** For each config, seed, and model, optimize scalar `T > 0` (`log T in [-3, 3]`, 1D `scipy.optimize.minimize_scalar` or L-BFGS) minimizing unclipped `source_select` micro NLL, then apply `logits / T` to `source_assess` and `target_assess`. Never fit `T` on assessment data.

## 3. Task C — HUST Temporal & Recording-Level Freeze
- Reuse `MMDG_Benchmark` (`82180e88...`) `HUST_preprocess.py` & `data_loader_1d.py` unchanged.
- Verify raw recording IDs (`run_id`) and physical sample intervals `[w*1024, (w+1)*1024)`.
- Evaluate the **already-trained** per-seed models (zero target refitting/selection) on **time-matched target windows `[111, 135)`** vs historical **`[136, 160)`**, plus `cc` and `gc` re-pairing (persisting exact donor index arrays).

## 4. Task D — MMSA Provenance & Observability Freeze
- Inspect `MMDG_Benchmark/MMSA`, `MMSA`, and `CMU-MultimodalSDK` documentation/scripts.
- Compute on `mosi.pkl['train']` and `sims.pkl['test']` (read-only): sequence lengths, zero-length/constant dims, `source_train` std & `1e-6`-floor hits, standardized feature quantiles/extremes on `source_assess` vs `target_assess`, unimodal source observability, and class-conditional error breakdown.

## 5. Task E — Independent Replay & Negative Tests Freeze
- Zero imports from `acmmm.til.baselines.*`, `acmmm.til.verification.metrics*`, `til1d_runner.py`, or `til1v_runner.py`.
- Verify all historical metrics, Task B–D metrics, unique dataset/family counts, progression criteria `1..5`, and donor-index permutation invariance.
- Add `unittest` negative tests confirming fail-closed behavior on corrupted gain, gate decision, dataset count, split identity, and permutation receipt.
