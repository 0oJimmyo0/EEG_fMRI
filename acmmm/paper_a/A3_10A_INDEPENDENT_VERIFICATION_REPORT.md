# A3-10A Independent Verification Report

**Status:** `A3_10A_VERIFY_VERIFIED`  
**Verifier:** `a3_10a_verify.py` (zero production imports)  
**Receipt:** `receipts/A3_10A_VERIFY_RECEIPT.json`

- Checks: `alternative_rule_formula_and_nll=True`, `bound_receipt_consistent=True`, `certificate_receipt_consistency=True`, `fixed_roles_and_standardization_unchanged=True`, `inventory_independent_validation=True`, `item1_independent_complementary_audit=True`, `preserved_historical_artifacts_unchanged=True`, `prevalences_exact_half=True`, `protocol_freeze_and_receipt_statuses=True`, `schedule_independent_reconstruction=True`, `synthetic_independent_gradient_parity=True`, `tamper_rejection_all=True`, `unimodal_additive_structural_bound_conditions=True`, `version_space_singleton_C_T=True`, `weighted_P_target_prevalence_identical_across_k=True`.
- Independent item1 audit: `True`; unique images/features `13600/13600`; standardization exact `True`.
- Independent inventory/schedule reconstruction: inventory `True`, schedules `True`; background shape patterns `{'(1, 1, 1, 1, 1, 1, 1, 1, 1, 1)': 162, '(1, 1, 1, 1, 1, 1, 1, 1, 2, 0)': 1, '(1, 1, 1, 1, 1, 1, 1, 2, 1, 0)': 1, '(1, 1, 1, 1, 1, 1, 2, 1, 1, 0)': 1, '(1, 1, 1, 1, 1, 2, 1, 1, 1, 0)': 1, '(1, 1, 1, 2, 1, 1, 1, 1, 1, 0)': 1, '(1, 1, 2, 1, 0, 1, 1, 1, 1, 1)': 1, '(1, 2, 1, 1, 0, 1, 1, 1, 1, 1)': 1, '(2, 1, 1, 1, 0, 1, 1, 1, 1, 1)': 1}`.
- Independent certificate checks: max weighted-P error vs analytic `1.665e-16`, max across-k/stream diff `0.000e+00`, shape-mass residual by k `{'1': 0.090001872456175, '10': 1.0389119125597812e-05, '170': 1.0389119125597812e-05}`, receipt consistency errors `[]`.
- Independent synthetic gradient reconstruction (torch autograd on same synthetic data) max loss diff `2.220e-16`, max grad norm diff `1.943e-16`, max finite-difference gradient error `1.168e-10`.
- Historical A3-9F base170 shape-balance check: `2/10`; detail in receipt.
- Tamper rejection: `14/14` sentinels rejected.
- Errors: `[]`. Elapsed `3.380` s, CPU `3.348` s. **STOP after A3-10A.**
