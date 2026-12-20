# CMST-0 Erratum — Kronecker Ordering in the Historical Protocol Freeze

**Date:** 2026-12-19
**Scope:** CMST-0V Task C erratum for `acmmm/paper_b/cmst/CMST_0_PROTOCOL_FREEZE.md`; **historical freeze and historical code/results are not rewritten or modified.**
**Status:** Notation erratum only; no mathematical contract, implementation output, screen result, or CMST-0 frozen decision changes.

---

## 1. Erratum

The historical CMST-0 protocol §1.1 specifies **observation-major / target-fastest** vectorization of vector-valued targets `Y ∈ R^{n×T}`:
`y = [vec_row(Y_train); vec_row(Y_test)] ∈ R^{(n_train+n_test)T}`, with `L_{j,obs} = [-H_j, I_{n_test}]`.

- **Historical freeze text:** writes `L_j = I_T ⊗ L_{j,obs}`.
- **Correct statement for observation-major/target-fastest stacking:** `L_j = L_{j,obs} ⊗ I_T`.

For observation-major stacking, `L_{j,obs} ⊗ I_T` acts independently on each target column (`t`) while preserving the flat observation-major/target-fastest output order; its action is exactly the row-major flattened residual `(Y_test − H_j Y_train).reshape(-1)`. The written `I_T ⊗ L_{j,obs}` instead interleaves target and observation axes (target-major), so it is not the operator matching the stated stacking order when `T>1` and `H_j` is non-scalar. For `T=1` both orders coincide. This is a notation/typo in the historical freeze text, not a change to the intended `R_j(y)=||Y_test−H_j Y_train||_F^2/(n_test T)` or contrast formula.

The historical erratum is recorded in this new file in accordance with CMST-0V rules; `CMST_0_PROTOCOL_FREEZE.md` and its original SHA-256 `7b8e8c46611adee8513d4dffd3403156e1cc53a31b68f1a4bba6d674e9fa5d75` remain unchanged.

## 2. Verification that Production and Independent Replay Already Use the Correct Ordering

Implementation audit of historical CMST-0 source (read-only; not modified):

- **Production `acmmm/cmst/cmst0_core.py`:** `dense_contrast_coefficients` forms `G_obs = L_{j,obs}^T L_{j,obs}` and extends it as `Gap_ext = np.kron(G_obs, np.eye(T, dtype=np.float64))` (line 286); `dense_individual_risk_coefficients` similarly uses `G_ext = np.kron(G_obs, np.eye(T, dtype=np.float64))` (line 404). Since `(L_obs ⊗ I_T)^T(L_obs ⊗ I_T) = (L_obs^T L_obs) ⊗ I_T`, this is exactly the correct observation-major ordering. `lowrank_contrast_coefficients` acts per target column on observation blocks and matches this dense construction to relational tolerance in all historical tests.
- **Historical independent replay `acmmm/cmst/cmst0_replay.py`:** `coeff_dense` forms `L1 = np.kron(L1_obs, eye_t)` and `L2 = np.kron(L2_obs, eye_t)` (lines 326–327); `coeff_risk` forms `L_ext = np.kron(L_obs, np.eye(target_len, dtype=np.float64))` (line 396). Both use the correct `L_obs ⊗ I_T` ordering.
- **New CMST-0V tests (`acmmm/tests/test_cmst0v.py`):** `test_kronecker_ordering_production_and_historical_replay` constructs a literal `L_obs ⊗ I_T`, verifies its action equals row-major `(Y_test−H_jY_train).reshape(-1)`, verifies `L_obs⊗I_T` gap equals `kron(G_obs, I_T)`, verifies the wrong `I_T⊗L_obs` residual differs (`>1e-6`, observed large), and verifies historical production `dense_contrast_coefficients` / `lowrank_contrast_coefficients`, and historical replay `coeff_dense` / `coeff_risk` all match literal correct coefficients within `PARITY_TOL=1e-7`. Fresh unit-test result: **8/8 CMST-0V tests passed** (see `CMST_0V_ANALYTICAL_FINDINGS.md` for final run log/receipt).
- **CMST-0V independent replay:** `acmmm/cmst/cmst0v_replay.py::replay_erratum_check` independently verifies the literal correct-vs-wrong ordering and gap identity for `T=2,3` with zero production imports; its receipt status is recorded separately.
- Official API reference checked: NumPy `numpy.kron` documentation (https://numpy.org/doc/stable/reference/generated/numpy.kron.html; installed NumPy `2.4.2` docstring: "Kronecker product of two arrays. Computes the Kronecker product, a composite array made of blocks of the second array scaled by the first.") confirms the block-scaling convention used in the explicit tests.

## 3. Impact Assessment

- No historical CMST-0 production/replay numeric result or frozen decision changes: both already implemented `L_obs ⊗ I_T` (or its equivalent `G_obs` Kronecker extension/per-target action) and independent replay parity passed to `≤1.02e-14` intervals / `≤9.77e-15` witness objectives.
- CMST-0 frozen decision remains **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`**.
- CMST-0V Task A/B numerical definitions use the same corrected observation-major ordering; no protocol parameters, seeds, gates, or historical artifacts were modified.
