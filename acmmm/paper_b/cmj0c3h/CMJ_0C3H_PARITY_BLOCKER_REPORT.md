# CMJ-0C3-H-E Parity Blocker Report — CPU/GPU Historical Logit Tolerance Unresolved

**Stage:** CMJ-0C3-H-E — Intervention Headroom Diagnostic Execution (blocked at Task 1–2 parity preflight)
**Status:** `BLOCKED_HISTORICAL_PARITY_TOLERANCE_UNRESOLVED`
**Frozen protocol at block:** `CMJ_0C3H_PROTOCOL_FROZEN.json` SHA-256 `25a10688e4e66d4103407317422142c823bde17e0f814fca211e955807415b7d` (protocol freeze verification 11/11 VERIFIED)
**Execution stop state:** validation labels were **not opened**; the separate analyzer was **not run**; action logits were **not frozen**; H1/H2/H3/H4 and headroom classification were **not computed**. No GPU was used; no dataset acquisition occurred; no dev_test/sealed access occurred.

## 1. What passed before the blocker

- Frozen protocol/code hashes verified **11/11** (`CMJ_0C3H_PROTOCOL_FREEZE_VERIFICATION.json`), including all approved amendments, 21 unique primary actions, raw-latent interpolation, CFFA/interior selection procedure, three distinct oracles, bootstrap dependence disclosure, deferred ridge-grid expansion, and gates H1–H4.
- Core synthetic/fixture tests **7/7 passed** (`CMJ_0C3H_CORE_TESTS_RECEIPT.json`).
- Synthetic complete-workload profile passed the 80% cap rule (`CMJ_0C3H_WORKLOAD_PROFILE.json`): projected CPU `0.0227 core-h` (9.1% of `0.25`), private storage `271.3 MB` (54.3% of `500 MB`), public `1.5 MB` (75% of `2 MB` soft cap), GPU 0, acquisition 0, within 80% caps.
- Frozen artifact provenance checks passed (3/3 checkpoints, 16/16 models, 12/12 features, 6/6 score outputs, 2/2 fit metadata; metadata/order/shapes valid).
- Label-free computation of all 25 actions (21 primary + 4 external mean reference) × 9 streams × 3 seeds × 18,242 validation epochs completed on CPU and interpolation endpoint identity checks passed (`α=0` Source-Only, `α=1` full replacement; argmax mismatch 0).

## 2. Verification failure

Approved protocol parity requirement: **max_abs logit difference ≤1e-5 and exact argmax parity** against historical CMJ-0C2 arm logits.

Observed across all 13 checked historical parity groups (including `source_only`, `masked_fusion_oracle`, `mean_imputation_oracle`, `predicted_latent_ridge_oracle`, clean-latent replacement, and all policy-guided masked/mean/predicted-latent arms):

- **Exact argmax parity: 0 mismatches** across all checked logits.
- **Max absolute logit difference: `1.9073486328125e-5`** (failing groups: 13/13; group maxima range `1.335e-5`–`1.907e-5`). Threshold was `1.0e-5`.

## 3. Root cause

Saved CMJ-0C2 logits were produced by GPU float32 forward passes. Recomputing from identical frozen checkpoints and validation embeddings on CPU (float32 or float64) produces identical argmax decisions but differs by a few float32 ulps at large-magnitude logits (|logit| up to ~25).

We explicitly tested mathematically exact CPU arithmetic (float64 gates/classifier/fusion from stored fp32 weights/inputs): its maximum absolute difference from saved GPU `source_only` logits is **`1.52587890625e-5`**, still above the frozen `1e-5` max_abs tolerance. Relative error is ~`7.5e-7`. Therefore the failure is **not** an implementation bug that can be fixed by more accurate CPU math: any exact CPU computation remains >1e-5 away from GPU-rounded saved logits at some extreme logits. No CPU rounding-order variant tested reduced the full parity max below 1e-5. Matching saved GPU rounding would require GPU execution (prohibited: GPU=0) or relaxing/changing the approved parity criterion (methodology change; not done silently).

## 4. Preserved failures and state

- Failed compute logs preserved privately: initial metadata-key failure (`compute_action_logits_v1.log`), endpoint/probe stream bug (`compute_action_logits_v2.log`), and final parity failure (`compute_action_logits_v3.log`, also `failed_parity_v1/compute_action_logits_parity_failed_v3.log`).
- Unfrozen failed action-logit array preserved privately under `failed_parity_v1/` and **not used** for analysis.
- Public blocker receipt: `CMJ_0C3H_PARITY_BLOCKER_RECEIPT.json` (hashes/parity details; no private data).
- No validation labels were opened; no headroom analysis artifacts created; original CMJ-0C3-H-P proposal/gap/readiness/amendment/verification and historical CMJ-0C2 results remain unchanged.

## 5. Required researcher decision

To proceed, the researcher must explicitly approve one of:

1. **Combined numerical parity criterion** such as `np.allclose(atol=1e-5, rtol=1e-5)` or documented relative-error bound (e.g., max relative error ≤1e-5) plus exact argmax parity, acknowledging CPU-vs-GPU float32 rounding; or
2. An explicit CPU parity tolerance better matched to float32 cross-device rounding (the observed max is `1.91e-5` absolute, `~1e-6` relative, argmax exact); or
3. Another authorized resolution (e.g., GPU parity verification would violate current GPU=0 resource cap unless separately authorized).

Without an explicit researcher decision, execution remains blocked at parity preflight; no headroom results (H1/H2/H3/H4) or headroom classification are claimed.
