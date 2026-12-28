# A3-10A Synthetic Batching Verification Report

**Status:** `A3_10A_SYNTHETIC_VERIFIED`
- Scope: deterministic synthetic z/y and fixed parameter vector `[0.37, -0.52, 0.81]` only; no real outcomes/features, no model fitting/training.
- Checks: `freeze_and_protocol=True`, `constant_loss_exact_mass_coefficients=True`, `stream_effective_mass_sums_exact=True`, `shape_mass_residual_bounded=True`, `gradient_decomposition_exact=True`, `analytic_gradient_finite_difference_ok=True`, `deterministic_replay_bitwise_exact=True`, `cross_stream_normalization_negative_control_rejected=True`.
- Max constant-loss mass error: `2.220e-16`; max stream epoch mass error: `3.331e-16`; max per-shape mass deviation (uniform target 0.1): `0.090002` (k1 residual as documented).
- Max gradient decomposition error: `1.665e-16`; max finite-difference gradient error: `1.750e-10`; deterministic replay bitwise exact: `True`.
- Negative control cross-stream minibatch normalization changes loss/gradient and background mass from intended `0.90` to `0.055556`; such normalization is not used.
- Receipt: `receipts/A3_10A_SYNTHETIC_RECEIPT.json`.
- **STOP after A3-10A synthetic verification (no model training/scoring).**
