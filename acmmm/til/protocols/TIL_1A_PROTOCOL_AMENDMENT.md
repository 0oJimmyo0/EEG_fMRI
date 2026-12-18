# TIL-1A: Protocol Amendment & Hardening Specification

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11` (`3c53937`)  
**Status:** Frozen prior to `TIL-1B..1E` dataset acquisition and scoring (**Gate A**).

---

## 1. Amendments to TIL-0C / TIL-0D

1. **Four-Way Role Separation (`schema_v2.py`):**
   - Replaces 3-way `(source_train, source_val, target_eval)` with 4-way `(source_train, source_select, source_assess, target_assess)`.
   - `source_train`: model fitting and source-only standardization.
   - `source_select`: hyperparameter / checkpoint selection only.
   - `source_assess`: held-out source interaction utility ($G_{\text{source\_assess}}$); never used for fitting or selection.
   - `target_assess`: held-out target interaction utility ($G_{\text{target\_assess}}$); labels are never passed to training/selection APIs.
   - All 4 roles must be strictly `group_id`-disjoint (fail-closed validation).
2. **Strengthened Interaction Controls (`models_v2.py`):**
   - Retains `unimodal_a`, `unimodal_b`, `add_indep`, `add_joint`, `add_cap`, `int_erm`, `mro_adapted`.
   - Adds `emap_int_erm`: official `EMAP_EMNLP2020/emap.py :: emap` applied to `int_erm` on a fixed group-stratified subset of `<= 300` observations per environment (`source_assess`, `target_assess`), compared against `int_erm` on the **exact same** observations. Verified to preserve `add_cap` logits (`max_abs_diff < 1e-5`).
   - Adds `frozen_add_plus_res`: freezes `add_cap` and trains a low-rank bilinear/MLP interaction residual $r_{\text{int}}(A, B) = W_r (\text{LN}(U_A A) \odot \text{LN}(U_B B))$ (explicitly zero-when-unimodal bilinear interaction term, rank `16`).
3. **Strict Capacity Tolerance (`<= 5%`):**
   - Enforces `abs(params(add_cap) - params(int_erm)) / params(int_erm) <= 0.05` (fail-closed `ValueError` otherwise).
4. **Frozen Optimization & Selection Contract:**
   - Lightweight readouts: `Adam(lr=1e-3, weight_decay=1e-3)`, `epochs=80`, `5` prespecified seeds `0..4`, checkpoint selected by minimum `source_select` NLL.
5. **Class-Prior Sensitivity & Independent Replay (`metrics_v2.py`):**
   - Reports both group-macro NLL, observation-micro NLL, and **class-balanced NLL** (equal weight per class) to account for source-vs-target class-prior shifts.
   - Independent verifier recomputes all metrics, $G_e$, $\Delta G$, EMAP diffs, and Gate 1–5 progression criteria from saved prediction arrays without importing `models_v2`.
