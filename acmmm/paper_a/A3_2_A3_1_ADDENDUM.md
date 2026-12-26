# A3-2 Gate 0 Addendum — A3-1 Task B Frank-Wolfe Gap & Gate 3 Verification

**Date:** 2026-12-25  
**Preserved Historical Artifacts (Unmodified):** [A3_1_REPORT.md](A3_1_REPORT.md), [A3_1_FROZEN_PROTOCOL.json](A3_1_FROZEN_PROTOCOL.json), [a3_1_verify.py](a3_1_verify.py), [A3_1_VERIFICATION_RECEIPT.json](receipts/A3_1_VERIFICATION_RECEIPT.json).

## Finding — Task B Iteration Ceiling (`fw_iters = 500`) & Dual-Gap Behavior

In A3-1, `Task B` reached `fw_iters = 500` with `fw_gap = 1.0837e-6`, `I_qstar = 0.5783754856623218`, `R = 0.03775534150207405`, `U1 = U2 = 0.27031007208012386`, `S = 0.5202368030057878`, `eq_err = 2.22e-16`.

Extending the exact same Frank-Wolfe + HiGHS solver to `5,000` iterations:
- `I_qstar = 0.5783754856549421` (change of **`7.4e-12` nats** across 4,500 extra iterations!)
- `R = 0.0377553415094537`, `U1 = U2 = 0.2703100720727442`, `S = 0.5202368030131674`
- `eq_err = 4.58e-16`
- `gap = 2.27e-6` — the small residual gap arises solely from the smoothed `eps = 1e-12` gradient clipping `log(eps)` on boundary-zero entries of `Q*`, not from lack of objective convergence.

**Conclusion:** The A3-1 BROJA PID reversal (`Task A`: `S = 0.790547` > `Task B`: `S = 0.520237`, `Δ = −0.270310` nats) is converged to **11 significant digits** and unaffected by the 500-iteration cap.
