# P6-B1 Full Representative Pre-Scaling Verification Report

Status: **PASS — decision `FULL_PILOT_VERIFICATION_PASS`**. Representative real-cache checks completed after independent full-cache verification and before scaling the 20,736-fit full matrix. Scope: four representative allocations spanning B1440/B720 and N6/N9 (`u0-d00-B1440-N9, u1-d01-B1440-N6, u2-d02-B720-N9, u3-d03-B720-N6`), all 21 tasks / 15 feature variants / Arms A,H,C / PCA64 & PCA128 / 26ch bridge. Coverage: 84 task-allocation configurations, 108 outer-task inner-selection calls covering 324 inner fold partitions, 192 outer fit configurations (including Arm A/H/C and PCA ranks), 720 prediction objects, 48 PCA outer checks, 60 Arm C fixed-df checks, 8 sklearn spot-checks, 4 scan-metric parity spot-checks. All selected alphas matched exactly (`108/108`).

## Worst-case production-vs-independent-replay parity

- scaler mean / scale max abs: `0` / `0` (tolerances 1e-10 / 1e-10).
- singular values max abs: `0`; coefficients `0` (≤1e-6); intercepts `0` (≤1e-8).
- prediction max abs / rel: `0` / `0` (≤1e-5 / 1e-5).
- selection curves max abs: `0` (≤1e-6); achieved df max abs `0` (≤1e-8).
- Arm C fixed-df target rel max `3.7e-16` (≤1e-6); alpha normalized rel max `0` (≤1e-7); inner fixed-df target rel max `3.7e-16`, inner alpha rel max `0`, inner achieved df abs max `0`.
- PCA explained variance ratio max abs `0` (≤1e-10); components `0` (≤1e-6); PCA mean `0` (≤1e-10); PCA prediction `0` (≤1e-5).
- sklearn outer spot-checks: coef max abs `3.36e-17` (≤1e-6), intercept `1.39e-17` (≤1e-8), prediction `9.89e-09` (≤1e-5), PCA explained `2.78e-17` (≤1e-10).
- scan-metric parity max abs: common-reference NMSE `0`, raw MSE `0`, Pearson r `0`, R² `9.71e-17`, bias `1.04e-17`, prediction variance `0`, target variance `0` (all ≤1e-12).

## Resource and continuation

- Pilot phase CPU `0.0993` allocated core-h; cumulative incl smoke `0.6956` CPU core-h / `0.2855` GPU-h; private storage `316,347,744` B; within caps: `True`.
- Failures: 0. Full production scaling is permitted only if this pilot PASS receipt and full cache verification PASS receipt remain fresh; no methodology changes.
