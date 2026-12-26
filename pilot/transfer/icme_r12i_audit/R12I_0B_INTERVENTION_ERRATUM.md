# Erratum to ICME-R12I 0B Audit — Intervention Terminology Clarification

**Date:** 2026-12-24  
**Status:** Additive erratum preserving all existing 0B audit outputs unmodified.

In this directory (`pilot/transfer/icme_r12i_audit/`):
- `0b_offset_exact_fast.py`
- `0b_offset_removal_analysis.py`
- `R12I_OFFSET_REMOVAL_ALL_120_CELLS.csv`
- `R12I_OFFSET_REMOVAL_SUMMARY.json`
- `R12I_0B_FIDELITY_AUDIT_REPORT.md`

the intervention evaluated and labeled `centered_P` / "offset removal" is **prediction centering**:
$$P_c = P - \operatorname{mean}_t(P)$$
which sets each evaluation participant×ROI's predicted temporal mean to zero.

**It is NOT the approved intercept-preserving feature-offset intervention:**
$$P_{\text{offset}} = P - \operatorname{mean}_t(P) + \bar{Y}_{\text{train}}$$
where $\bar{Y}_{\text{train}}$ is the allocation-specific fitted training-target mean per ROI.

All original 0B artifacts in this directory are preserved untouched as historical audit evidence of the prediction-centering diagnostic $P_c$. The corrected intercept-preserving intervention $P_{\text{offset}}$, alongside original $P$ and prediction-centered $P_c$ separately, is implemented and verified additively in `pilot/transfer/icme_r12i/` under `R12I_INTERVENTION_CORRECTION_PROTOCOL.md`.
