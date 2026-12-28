# A3-9A Discrepancies and Claim Qualifications

**Audit receipt:** `receipts/A3_9A_AUDIT_RECEIPT.json`; 11 entries. No literature/novelty/publication verdict or research redesign.

## DISC-01 — A3-8A vs historical A3-P (historical_correction)

A3-P 14-cell support omitted five neutral-base cells (0,1)..(0,5); actual cached CREMA-D support is 19 cells. LP feasibility/infeasibility decisions unchanged across 14/19/36, but uniform binary additive NLL changes (.4844→.3570 for 19; .4506 for 36).

- **Evidence:** `A3_8A_SCIENTIFIC_REPORT.md`; `A3_8A_CERTIFICATION_REPORT.md`; `receipts/A3_8A_CERTIFICATION_RECEIPT.json`
- **Status / resolution:** Documented; historical A3-P preserved; resolved in A3-8A with qualification.

## DISC-02 — A3-8A → A3-8B (implementation_verification_correction)

A3-8A donor_local expression included a tautological 'or cid in clip_emo' clause; A3-8B preflight replaced it with strict same-role donor/clip/speaker/label checks. A3-8A conclusions unaffected; historical files unchanged.

- **Evidence:** `A3_8A_DONOR_LOCAL_ERRATUM.md`; `A3_8B_PREFLIGHT_REPORT.md`; `receipts/A3_8B_PREFLIGHT_RECEIPT.json`
- **Status / resolution:** Documented; no historical overwrite; strict re-verification passed 4,920/4,920 rows.

## DISC-03 — A3-8A/A3-8C (source_behavior_discrepancy)

SynIB Appendix H.2 specifies NEU paired uniformly with any non-matching label and mutant count floor; pinned clone 3f3d3b86 implements row-uniform non-neutral fallback and round(alpha*mean). Cached manifests follow clone; 19-cell support preserved.

- **Evidence:** `A3_8A_SCIENTIFIC_REPORT.md`; `A3_8C_SCIENTIFIC_REPORT.md`; `A3_8A_GATE4_VERIFY_RECEIPT.json`
- **Status / resolution:** Documented; both sources imply 19-cell support; official pairs/roles unchanged.

## DISC-04 — A3-8B (protocol_clarification)

A3-8A prospective split language was overridden by A3-8B frozen protocol: source_train=fit, source_select=selection, source_assess=calibration, development_assess=evaluation.

- **Evidence:** `A3_8B_SCIENTIFIC_REPORT.md`; `A3_8B_FROZEN_PROTOCOL.json`; `A3_8A_A3_8B_DESIGN.md`
- **Status / resolution:** Documented; A3-8B analysis follows frozen override.

## DISC-05 — A3-8E → A3-8F (historical_correction)

A3-8E CoMM cached-fallback counts used filename-level unions (train 3,000 / test 893; 750/206 quartets). A3-8F content SHA-256 dedupe found 25,999 unique images (23,999 train / 2,000 test), 0 content/feature train-test overlap, 1 duplicate content (feature diff 0), and all 893 test attribute combinations / 2,000 test images sharing a combination with union-train via other cached renders. A3-8E filename counts and quartet fallback counts are therefore superseded for content-level construction.

- **Evidence:** `A3_8E_EXTERNAL_FEASIBILITY_REPORT.md`; `A3_8F_FEASIBILITY_REPORT.md`; `receipts/A3_8E_SOURCE_FALLBACK_RECEIPT.json`; `receipts/A3_8F_FEASIBILITY_RECEIPT.json`
- **Status / resolution:** Documented; A3-8E preserved; A3-8F/A3-8G use content-level inventory; combination overlap disclosed as historical exposure.

## DISC-06 — A3-8F → A3-8G (claim_qualification)

A3-8F trained one shared task-agnostic classifier across both task supports; conjunction AND solves both supports exactly (0/102,944 errors), and pooled support cannot distinguish AND from XNOR (differ only on state00). A3-8F's 'meaningfully_extends_A3_8D=true' under its frozen rule is valid for shared conjunction/interaction utility but does not establish two distinct target-specific interactions; A3-8G supplies the target-specific test.

- **Evidence:** `A3_8G_A3_8F_AUDIT_QUALIFICATION.md`; `receipts/A3_8G_AUDIT_RECEIPT.json`; `A3_8F_SCIENTIFIC_REPORT.md`
- **Status / resolution:** Qualified by A3-8G; A3-8F artifacts preserved; no historical overwrite.

## DISC-07 — A3-8F (unsupported_claim_scope)

A3-8F prose 'paired advantage is not driven by one task' is based on similar color/texture point estimates; no formal task-difference hypothesis test is present in the frozen analysis receipt. Treat as descriptive similarity only, not a tested null of task homogeneity.

- **Evidence:** `A3_8F_SCIENTIFIC_REPORT.md`; `receipts/A3_8F_ANALYSIS_RECEIPT.json`
- **Status / resolution:** Reported as wording/quantification qualification; no numeric result changed.

## DISC-08 — A3-8B (qualification)

ADD2−ADD7 primary raw NLL support weakens under A3P14 neutral-base exclusion (+0.0820, speaker CI includes 0; SPEAKER_ONLY_DONOR_SENSITIVE); calibrated primary contrasts inconclusive; all 140 different-speaker eval rows ironic vs 738 same-speaker rows mostly non-ironic. Reported as severe shortcut confound.

- **Evidence:** `A3_8B_SCIENTIFIC_REPORT.md`; `A3_8B_RESULTS_TABLE.md`; `receipts/A3_8B_ANALYSIS_RECEIPT.json`
- **Status / resolution:** Disclosed qualification; claim limited to raw NLL and not shortcut-free.

## DISC-09 — A3-8C/A3-8D (causal_scope_qualification)

Shift/degradation results (frozen A3-8B raw NLL > ln2 on matched quartets; original→quartet NLL increases; orientation/metadata controls) are distribution-shift/control sensitivities, not causal proof of shortcut exploitation. LP feasibility/infeasibility is separate from finite-learner outcomes.

- **Evidence:** `A3_8C_SCIENTIFIC_REPORT.md`; `A3_8D_SCIENTIFIC_REPORT.md`; `A3_8D_FAILURE_LOG.md`
- **Status / resolution:** Disclosed; reports preserve distinction.

## DISC-10 — A3-8G (scope_qualification)

A3-8G target-specific utility is supported within cached single-modality CoMM with historical combination exposure and near-ceiling separability; frozen A3-8F state00 accuracy 1.0 is consistent with an AND-like extension but does not distinguish AND/XNOR from supports alone or establish causal shortcut exploitation.

- **Evidence:** `A3_8G_SCIENTIFIC_REPORT.md`; `A3_8G_A3_8F_AUDIT_QUALIFICATION.md`; `receipts/A3_8G_ANALYSIS_RECEIPT.json`
- **Status / resolution:** Reported qualification; no causal or multimodal generalization claim.

## DISC-11 — A3-8E (evidence_scope)

Winoground/EqBen/SugarCrepe/ARO source facts were audited from frozen metadata/receipts; gated full license was not readable and raw access returned 401. No new literature or network access was performed in A3-9A.

- **Evidence:** `A3_8E_EXTERNAL_FEASIBILITY_REPORT.md`; `receipts/A3_8E_SOURCE_FALLBACK_RECEIPT.json`
- **Status / resolution:** Evidence scope documented; historical source audit preserved.

