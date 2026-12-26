# ICME-R10 Task 1 — R9B Manifest and Contract Audit

**Created UTC:** 2026-12-22T22:36:34Z. **Manifest/protocol audit pass:** `True`.
**Dataset pin:** ds007216 v1.2.0, commit `b39a218f49dc980913abcb28a841987014b07832`, CC0.

## Verified frozen inputs
- R9B public freeze/amendment hash checks: `True` (original freeze, Amendments V1–V3 and their manifest chains).
- Eligible B360 participants: **23** = **10 training-core** + **13 untouched evaluation**; duplicate processed-signal hashes: 0.
- Both public technical-pilot aliases are in the training-core pool: 2/2; in untouched evaluation: 0/2.
- 10 overlapping leave-one-core-out universes, each with 9 training-core participants and 12 AG(2,3) BIBD draws; N3/N6/N9 = 3/6/9 participants × 120/60/40 frames = 360 frames each; complements/nesting and pair balance verified.
- One universal B360 allocation manifest is referenced for every representation; support intervals are 120-frame centered sub-blocks from each participant's longest valid contiguous span.
- All 23 analysis-ready R9B cache directories contain required files with expected headers. Training-core residualized targets reconstruct raw targets minus nuisance OLS residuals within tolerance; all 10 training-core nuisance matrices have rank 33 and valid 120-frame supports. Sealed evaluation signal values were not opened.

## Documentation discrepancy (preserved, not repaired)
- **R9B_FINAL_REPORT_PILOT_ALL_ROLES_OVERSTATEMENT:** FINAL_R9B_REPORT.md says pilots are excluded from evaluation and all roles. Both public technical-pilot aliases are assigned to training_core (10-member pool), neither to untouched_evaluation (13-member sealed set); protocol sections 2/5 and R9B eligibility/sealed/allocation manifests assign roles deterministically over all 23 eligible participants. **Resolution:** actual frozen R9B protocol sections 2/5 plus private eligibility/sealed/allocation manifests; R10 prompt also expects 23 eligible, 10 training-core, 13 untouched eval with pilots outside evaluation. No silent repair or rewriting of R9B artifacts; documented discrepancy; R10 uses actual frozen manifests unchanged.

## Scope
- B360 primary only; B720, S1-only experiment and additional datasets are excluded. No R9B frozen artifact was modified.
