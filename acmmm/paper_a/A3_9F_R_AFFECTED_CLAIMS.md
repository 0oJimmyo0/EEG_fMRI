# A3-9F-R Affected-Claim Inventory
**Status:** `A3_9F_R_CORRECTED_ANALYSIS_VERIFIED`; historical A3-9F artifacts preserved unchanged.

## Direct numeric/code artifacts affected
- `acmmm/paper_a/a3_9f_analyze.py`: `contrasts_for_subset` lines 329-345 (extra `0.5 * sub.mean(axis=0)` twice); fixed logic documented in `A3_9F_R_ERRATUM.md`; historical script left unchanged.
- `acmmm/paper_a/a3_9f_verify.py`: `contrast_subset` lines 405-420 same duplicated defect; historical verifier passed tautologically; left unchanged.
- `acmmm/paper_a/receipts/A3_9F_ANALYSIS_RECEIPT.json`: affected fields `primary_contrasts.H1/H2/H3.seed_range.per_seed`, `.seed_range.min/max`, `.assignment_range.per_assignment`, `.assignment_range.min/max`; all other numeric fields rechecked unchanged.
- `acmmm/paper_a/A3_9F_SCIENTIFIC_REPORT.md`: affected seed-range/assignment-range values in H1/H2/H3 bullets (lines 13-15).
- `acmmm/paper_a/A3_9F_PRIMARY_CONTRASTS.md`: affected `Seed range` and `Assignment range` columns in the primary-hypotheses table.
- `acmmm/paper_a/receipts/A3_9F_VERIFY_RECEIPT.json` and `A3_9F_INDEPENDENT_VERIFICATION_REPORT.md`: verification coverage claims for seed/assignment range checks were tautological due to duplicated formula; replacement independent verification is `A3_9F_R_VERIFY_RECEIPT.json`/`A3_9F_R_INDEPENDENT_VERIFICATION_REPORT.md`.
- `acmmm/paper_a/A3_9F_FAILURE_LOG.md`: did not record this defect; preserved; failure is recorded in `A3_9F_R_FAILURE_LOG.md`.
- `acmmm/paper_a/receipts/A3_9F_RESOURCE_ACCOUNTING_RECEIPT.json`: hash/byte manifest only; unaffected numerically, preserved.

## Governance summaries containing affected values/claims (superseded by A3-9F-R note)
- `AGENTS.md` A3-9F session note: seed ranges `H1 .1965–.2227`, `H2 .0772–.0919`, `H3 −.0683–.0074` and assignment ranges `.21129–.21203`, `.08323–.08778`, `−.04488–−.04026`; all halved in error.
- `MEMORY.md` A3-9F section: refers to seed/assignment ranges recorded in historical receipt; corrected values supplied in A3-9F-R section.
- `acmmm/planning/HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`: A3-9F entries referencing seed/assignment ranges; corrected/superseded by A3-9F-R entries.

## Claims verified unaffected
- Primary H1/H2/H3 estimates/CI/t/p/Holm/sign-flip/LOSO, M(k), direction-pooled target curves/AUC, representative target means, threshold crossings, coverage denominators, q-response curves and reverse endpoint ordinary/swapped baselines are unchanged (recomputed; differences at floating precision).
- No experimental or training claim affected; no historical A3-9F artifact modified.

## Audit of remaining aggregation code
- Every `*0.5` / `0.5*` averaging factor in `a3_9f_analyze.py` and `a3_9f_verify.py` was audited: legitimate 0.5 factors are `0.5*(mu10+mu11-... )` DC/DT definitions, weighted-AUROC tie half-credit, logcosh(s/2), direction average `0.5*(A_up+A_down)`, target average `0.5*(A_color+A_texture)`, trapezoid `0.5*(y_i+y_i+1)*dx`, and intermediate checks; no other double-averaging/extra-halving found. `a3_9f_reports.py`, preflight, training and resource scripts were inspected for analogous pooling factors; none affect results. Independent grouped-CSV verification asserts seed-mean and assignment-mean identities to primary at `1e-10`, catching any analogous defect.
