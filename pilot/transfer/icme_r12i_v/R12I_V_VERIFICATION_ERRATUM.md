# ICME-R12I-V Verification Erratum — Cross-Representation Shift Cancellation

**Date:** 2026-12-24  
**Status:** Additive erratum preserving historical `pilot/transfer/icme_r12i/r12i_gamma_verify.py` and `R12I_STANDALONE_VERIFICATION_RECEIPT.json` unmodified.

In `pilot/transfer/icme_r12i/r12i_gamma_verify.py`, `shift_by_arm` was keyed by `(rep, alloc_index, condition, draw)`, which established **cross-arm** cancellation within a representation, **not** explicit **cross-representation (`C1` vs `F1`)** cancellation within identical `(alloc_index, condition, draw, arm)`.

This gap is now explicitly closed and verified in `pilot/transfer/icme_r12i_v/r12i_v_verify.py` (`R12I_V_STANDALONE_VERIFICATION_RECEIPT.json`), which separately checks:
- **Cross-arm shift cancellation:** `groups_checked = 4`, `max_diff = 0.00e+00`.
- **Cross-representation (`C1` vs `F1`) shift cancellation:** `matched_C1_F1_pairs_checked = 5`, `max_diff = 0.00e+00`.

Additionally, the redundant `g1_diff` self-comparison line prior to the independent `P_g1_check` call in `r12i_gamma_verify.py` is removed in `r12i_v_verify.py`.
