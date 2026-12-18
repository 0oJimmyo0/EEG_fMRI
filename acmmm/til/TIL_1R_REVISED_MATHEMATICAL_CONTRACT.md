# TIL-1R Task B: Revised Mathematical and Experimental Contract (`v2`)

**Date:** 2026-12-18  
**Status:** Proposed revised contract for researcher review (preserves original TIL-0C/TIL-1A definition as historical under `D-088`).

---

## 1. Decomposed Predictive Risk & Interaction Quantities

For any environment $e \in \{\text{source\_assess}, \text{target\_assess}\}$ and fixed **source-selected** predictors $(f_{\text{uni}}, f_{\text{add}}, f_{\text{int}})$ selected exclusively on `source_select`:
- **Additive fusion benefit:**
  $$U_e = R_e(f_{\text{uni}}) - R_e(f_{\text{add}})$$
- **Incremental interaction benefit:**
  $$I_e = R_e(f_{\text{add}}) - R_e(f_{\text{int}})$$
- **Total multimodal benefit:**
  $$M_e = R_e(f_{\text{uni}}) - R_e(f_{\text{int}})$$
- **Interaction transport loss:**
  $$L_I = I_{\text{source\_assess}} - I_{\text{target\_assess}}$$

**Exact Algebraic Identity:**
$$M_e = \big(R_e(f_{\text{uni}}) - R_e(f_{\text{add}})\big) + \big(R_e(f_{\text{add}}) - R_e(f_{\text{int}})\big) = U_e + I_e$$

**Precondition on $L_I$:** Positive $L_I > 0$ is **not** interpreted as loss of useful interaction unless source incremental interaction utility ($I_{\text{source\_assess}} > 0$) has first been established.

---

## 2. Proper Scoring Rule, Comparators, and Diagnostics

1. **Primary Proper Scoring Rule:** **Stable unclipped NLL** (log-sum-exp, float64) aggregated as group-macro NLL (primary), micro NLL, and class-balanced NLL. Historical `eps=1e-7` clipped NLL is retained only as a compatibility sensitivity.
2. **Secondary Metrics:** Balanced accuracy (`bAcc`), `macro_f1`, multiclass Brier score, and calibration diagnostics (source-select-only temperature scaling $T$ with boundary/flat-objective reporting, plus ECE/NLL gap $\text{NLL} - \text{NLL}_{\text{temp}}$).
3. **Strong Comparator Pools (`source_select` only):**
   - `ADD_POOL = {add_indep, add_joint, add_cap}` -> $f_{\text{add}} = \arg\min_{m \in \text{ADD\_POOL}} R_{\text{source\_select}}(m)$.
   - `UNI_POOL = {unimodal_a, unimodal_b}` -> $f_{\text{uni}} = \arg\min_{m \in \text{UNI\_POOL}} R_{\text{source\_select}}(m)$.
4. **Six Separated Phenomena:**
   1. Additive fusion benefit ($U_e$).
   2. Incremental interaction benefit ($I_e$).
   3. Total multimodal benefit ($M_e$).
   4. Interaction transport loss ($L_I$, conditional on $I_{\text{src}} > 0$).
   5. Marginal modality degradation ($R_{\text{tgt}}(f_{\text{uni}}) - R_{\text{src}}(f_{\text{uni}})$).
   6. Calibration degradation ($R_e(f) - R_e(f / T_{\text{sel}})$ and Brier shift).
5. **Operational Utility vs Information-Theoretic Synergy:** $I_e$ measures *model-class-conditioned operational predictive utility* (whether $f_{\text{int}}$ lowers held-out NLL relative to $f_{\text{add}}$), which is distinct from information-theoretic PID synergy $S(A, B; Y)$ (deferred to post-qualification LSMI/PID analysis).

---

## 3. Proposed Prospective Qualification Thresholds (For Researcher Approval)

- **Gate R1 (Benchmark Diversity):** `>= 2` (target `>= 3`) distinct measurement families with verified feature provenance (no unresolved cross-lingual/cross-scale mismatch).
- **Gate R2 (Genuine Source Interaction):** $I_{\text{source\_assess}} \ge 0.02$ unclipped NLL over the **strong source-selected additive comparator** $f_{\text{add}}$ (with positive seed/group consistency) in `>= 2` datasets.
- **Gate R3 (Interaction Transportability / Loss):** At least one environment shift exhibiting material interaction transport loss ($L_I \ge 0.02$ given $I_{\text{src}} \ge 0.02$) AND at least one stable-interaction positive control ($I_{\text{src}} \ge 0.02, I_{\text{tgt}} \ge 0.02$).
- **Gate R4 (Functional Non-Additivity):** Positive EMAP gap ($\text{NLL}(\text{EMAP}(f_{\text{int}})) - \text{NLL}(f_{\text{int}}) \ge 0.02$) or dependence-intervention sensitivity on `source_assess`.
