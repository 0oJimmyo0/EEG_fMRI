# A3-1 Versioned Erratum — A3-P Scaled-NLL Cancellation Correction

**Status:** `A3_1_ERRATUM_VERIFIED`  
**Date:** 2026-12-25  
**Preserved Historical Artifacts (Unmodified):** [A3P_FROZEN_PROTOCOL.json](A3P_FROZEN_PROTOCOL.json), [A3P_QUALIFICATION_REPORT.md](A3P_QUALIFICATION_REPORT.md), [a3p_verify.py](a3p_verify.py), [A3P_VERIFICATION_RECEIPT.json](receipts/A3P_VERIFICATION_RECEIPT.json).  
**Independent Verification:** [a3_1_verify.py](a3_1_verify.py) / [A3_1_VERIFICATION_RECEIPT.json](receipts/A3_1_VERIFICATION_RECEIPT.json).

## Finding — Catastrophic Cancellation in `logsumexp(logits) - logits[y]`

At high logit scale `t = 50`, `logsumexp(logits) - logits[y]` cancels in IEEE-754 float64 when `exp(logits[k] - logits[y]) < 2^-53 ≈ 1.11e-16`. Specifically, on the 6 diagonal cells of the 36-cell `CREMA-D irony` closed-form construction (margin `= 2.0`), `50 * (-2.0) = -100` gives `exp(-100) ≈ 3.72e-44`, which rounds to `0.0` inside `1 + exp(-100)`, leaving only the off-diagonal residual `6.156e-196`.

Replacing with cancellation-free `log1p(sum_{k != y} exp(logits[k] - logits[y]))` and independently verifying with 80-digit `mpmath`:

| Target (`t = 50`) | Naive A3-P (`logsumexp - l_y`) | Stable `log1p` (float64) | Independent `mpmath` (80 dps) | Rel. Error |
|---|---:|---:|---:|---:|
| **`CREMA-D irony` closed-form (36 cells)** | `6.156471780812094e-196` | **`6.200126626701394e-45`** | **`6.200126626701394e-45`** | `< 1e-15` |

All 6 historical A3-P LP/Farkas certificates (`CREMA-D` 14-cell & 36-cell primal feasible; `Binary XOR` 2×2 & `CoMM synergy` 10×10 dual Farkas infeasible; `XOR` 3-cell & `CoMM share` 10×10 primal feasible) re-verified cleanly.

**Distinction preserved:** LP certificates operate on **privileged categorical surrogates** `(x1, x2)` — not raw multimedia embeddings or official neural training pipelines.
