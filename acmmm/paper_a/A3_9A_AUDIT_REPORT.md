# A3-9A Manuscript Evidence Audit Report

**Date:** 2026-12-27  
**Branch / starting HEAD:** `codex/acmmm-audit` / `ec27f4a833bd2c3107ceccedc21250e806aae366`  
**Status:** `A3_9A_COMPLETE_VERIFIED_STOP_AFTER_A3_9A`  
**Audit scope:** CPU-only retrospective reconstruction/evidence audit of A3-8A–G from frozen artifacts; no literature review, novelty assessment, research direction, publication verdict, experimental redesign, training, new scoring, downloads, installs, or sealed access. Historical artifacts preserved unchanged.

## 1. Verification status

- Audit receipt: `receipts/A3_9A_AUDIT_RECEIPT.json` — **`A3_9A_AUDIT_VERIFIED`** (stages A–G, contracts, Boolean enumeration, differences, ledger path validation all true; 37 claim-ledger entries, 11 discrepancy/qualification entries).
- Independent verifier: `receipts/A3_9A_VERIFY_RECEIPT.json` — **`A3_9A_VERIFY_VERIFIED`** (14/14 checks, 12/12 tamper mutations rejected; zero production/audit imports; no training/model scoring).
- All official pins and frozen seeds `[42,1027,3407,67,666]` verified; A3-8A–G protocol/freeze/verification hash/status chains verified.

## 2. Reconstructed headline evidence (details in comparison tables and claim ledger)

| Stage | Headline reconstructed evidence | Primary source evidence paths |
|---|---|---|
| A3-8A | Support 19 cells (A3-P 14 omitted `(0,1)..(0,5)`); seven-class LP feasible/direct binary LP infeasible on 14/19/36; uniform binary additive NLL .4844/.3570/.4506; collapse/nonlinear witness & general k verified; 560-file noise reconstruction and 90×90 strata realization (2,808/8,100 covering, 0 equal, best min 18) reconstructed. | `acmmm/paper_a/A3_8A_CERTIFICATION_REPORT.md`, `A3_8A_RECONSTRUCTION_AND_FEASIBILITY_REPORT.md`, `receipts/A3_8A_*` |
| A3-8B | ADD2−ADD7 +0.0973, CI [.0012,.1935], p_bonf .0234 `SUPPORTED_MEANINGFUL`; ADD2−ADD7_BIN +0.0473 INCONCLUSIVE; ADD7_BIN−ADD7 +0.0501 INCONCLUSIVE (opposite-significant); calibrated primaries INCONCLUSIVE; severe same-speaker confound (.9932 rule vs .8330 best model). | `acmmm/paper_a/A3_8B_SCIENTIFIC_REPORT.md`, `A3_8B_RESULTS_TABLE.md`, `receipts/A3_8B_ANALYSIS_RECEIPT.json` |
| A3-8C | Quartets primary 256/56/59/79, sentence 42/10/10/13, intensity 194/42/45/62; all frozen A3-8B raw NLL > ln2 and exact4=0; partial ranking/C_bin signals; matched controls chance; shift not causal. | `acmmm/paper_a/A3_8C_SCIENTIFIC_REPORT.md`, `A3_8C_CONSTRUCTION_CERTIFICATION.md`, `receipts/A3_8C_*` |
| A3-8D | Identity/additive bounds verified; 50 candidates/25 selected; primary raw U ADD2 −.0002, ADD7 .0490 NOT, ADD7_BIN .0535 NOT, FUSE2 .0735 SUPPORTED, FUSE7 .0649 NOT; calibrated U .0511–.0670; ADD2 0/385 U>0 violations; frozen recalibration ranking invariant. | `acmmm/paper_a/A3_8D_SCIENTIFIC_REPORT.md`, `A3_8D_RESULTS_TABLE.md`, `receipts/A3_8D_ANALYSIS_RECEIPT.json` |
| A3-8E | 2×2 identities/D pattern/nuisance criterion/additive bounds/fixtures reconstructed; strict ranking = Winoground Group on `-s`; Winoground gated auto 20 score JSONLs/401/no scores; EqBen/SugarCrepe/ARO pins; filename-level CoMM fallback counts (later superseded). | `acmmm/paper_a/A3_8E_MATHEMATICAL_AUDIT.md`, `A3_8E_EXTERNAL_FEASIBILITY_REPORT.md`, `receipts/A3_8E_*` |
| A3-8F | Content cache 25,999 unique images/roles; 3,573/1,184/1,193/484 certified rectangles; shared FUSE2 raw U .31894/.29915 both supported; ADD2 ceiling; bootstrap/LOSO positive; 10 selected shared models. | `acmmm/paper_a/A3_8F_SCIENTIFIC_REPORT.md`, `A3_8F_FEASIBILITY_REPORT.md`, `A3_8F_RESULTS_TABLE.md`, `receipts/A3_8F_*` |
| A3-8G | Audit conjunction solves A3-8F supports 0/102,944 errors; 1,715/520/525/171 certified blocks; P1 color .692025, P2 texture .651943, P3 mean .671984 > ln2/2; reciprocal-target chance; frozen A3-8F shared FUSE2 .7254≤.75; 20 selected target-specific models. | `acmmm/paper_a/A3_8G_A3_8F_AUDIT_QUALIFICATION.md`, `A3_8G_FEASIBILITY_REPORT.md`, `A3_8G_RESULTS_TABLE.md`, `A3_8G_SCIENTIFIC_REPORT.md`, `receipts/A3_8G_*` |

## 3. Boolean function audit (A3-8F/G)

All 16 Boolean functions of `(color_diff, texture_diff)` enumerated (`A3_9A_BOOLEAN_FUNCTIONS_AND_DIFFERENCES.md`):

- **A3-8F color support (states 01/11):** 4 compatible functions (`AND`, `color_diff`, `XNOR`, `color_diff OR NOT texture_diff`).
- **A3-8F texture support (states 10/11):** 4 compatible functions (`AND`, `texture_diff`, `XNOR`, `texture_diff OR NOT color_diff`).
- **A3-8F pooled support (states 01/10/11):** **2** compatible functions: **AND (0001)** and **XNOR (1001)**; they agree on 01/10/11 and differ only on state **00**, which is absent from A3-8F.
- **Fully crossed color target (all four states, y=color_diff):** exactly **1** function (`color_diff`, 0011).
- **Fully crossed texture target:** exactly **1** function (`texture_diff`, 0101).
- **Same function for both fully crossed targets:** **0** functions.
- **Shared bounds:** over all 16 deterministic functions, max mean accuracy across both fully crossed targets = **0.75** (attained by AND, color_diff, texture_diff, OR); arbitrary shared probabilistic predictor min mean NLL = **ln2/2 = 0.3465735902799732** (mean U ceiling ln2/2). Frozen A3-8F shared FUSE2 on crossed blocks: mean accuracy .7254, raw NLL 3.0505 ≥ ln2/2 (consistent with AND-like extension on state00 accuracy 1.0, but supports alone cannot distinguish AND/XNOR).

## 4. Factual A3-8F vs A3-8G differences and reusable artifacts

- **Image inventory:** both use the same content-unique cache (25,999 images; original role counts 14,354/4,803/4,842/2,000). A3-8F uses 14,292/4,736/4,772/1,936 images (3,573/1,184/1,193/484 rectangles); A3-8G uses 13,720/4,160/4,200/1,368 images (1,715/520/525/171 blocks). Role-image overlap F vs G: fit 13,683, selection 4,118, calibration 4,168, evaluation 1,337 (total 23,306). Standardization is stage-specific fit-only (14,292 unique fit images F vs 13,720 G; μ/sd max diff .00568/.00648).
- **Support/rows:** A3-8F 16 rows/rectangle (2 tasks ×4 pairs ×2 orientations), color supports {01→0,11→1}, texture {10→0,11→1}, state00 absent; 102,944 total rows (51,472/task). A3-8G 32 identical rows/block (16 cross-render pairs ×2 orientations), balanced states 00/01/10/11 (8 each), color target = color_diff, texture target = texture_diff; 93,792 total rows / 5,472 evaluation rows per target (1368/state).
- **Architecture/supervision:** same ArmModel (ADD2 74,244; FUSE2 82,370 params); A3-8F learns one shared task-agnostic classifier per arm/seed (10 selected from 20 candidates: ADD2/FUSE2 ×5 seeds); A3-8G trains four separate classifiers (ADD2/FUSE2 × color/texture; 20 selected from 40 candidates). No task/target metadata inputs in either.
- **Optimization/budget:** same AdamW wd1e-4, lr [.001,.003], batch256, epochs≤100, patience20, seeds; A3-8F selected epochs 5–52, T 1.87–20.09, training receipt elapsed 617.8 s; A3-8G selected epochs 9–100, T 1.42–20.09, training receipt elapsed 1582.0 s. Both use supervised binary CE with stage-specific fit-only standardization and calibration-only temperature.
- **Evaluation:** A3-8F 7,744 eval rows (484 rects ×2 tasks×8) with primary U per task vs 0 (m=2); A3-8G 5,472 eval rows/target (171 blocks×32) with primary P1/P2 U per target and P3 mean > ln2/2 (m=3), plus reciprocal-target and frozen A3-8F shared-ceiling checks. Verdicts: A3-8F `A3_8F_PRIMARY_SUPPORTED_BOTH_TASKS`; A3-8G `A3_8G_TARGET_SPECIFIC_UTILITY_SUPPORTED`.
- **Reusable artifacts for a matched factorial experiment (inventory only; NOT executed):** content cache NPZ + origin mapping, both stages' fit/selection/calibration/evaluation manifests, stage-specific standardizations, selected score NPZs and checkpoints (10 F / 20 G), frozen protocols, shared `a3_8b_core.py` ArmModel, A3-8G conjunction audit certificate, and existing verification scripts/receipts. Exact paths/sizes/hashes are in `A3_9A_BOOLEAN_FUNCTIONS_AND_DIFFERENCES.md` §3.

## 5. Discrepancies and unsupported/qualified claims

Full list with evidence/resolution: `A3_9A_DISCREPANCIES_AND_UNSUPPORTED_CLAIMS.md` (11 entries). Key items:

1. **A3-P → A3-8A support correction:** 14-cell map omitted five neutral-base cells; actual cached support is 19; LP decisions unchanged but additive NLL changes.
2. **A3-8A `donor_local` tautology:** corrected by A3-8B preflight strict same-role donor check; A3-8A conclusions unchanged.
3. **SynIB Appendix vs pinned clone:** NEU fallback and `round` vs `floor` differences; cached manifests follow clone; 19-cell support.
4. **A3-8B split clarification:** A3-8A split language overridden by frozen A3-8B role mapping.
5. **A3-8E → A3-8F CoMM inventory correction:** filename-level 3,000/893 and 750/206 fallback counts superseded by content-level 25,999 unique images (23,999/2,000), 0 content overlap, 1 duplicate content; all 893 test combinations / 2,000 test images share combinations with union-train renders.
6. **A3-8F → A3-8G claim qualification:** A3-8F’s “meaningfully extends” result is for a shared task-agnostic conjunction classifier; pooled support has **AND/XNOR ambiguity**; no target-specific interaction claim from A3-8F alone. A3-8G supplies the target-specific distinction.
7. **Unsupported/overstated wording:** A3-8F “paired advantage is not driven by one task” has no formal task-difference test in the frozen analysis receipt; treat as descriptive similarity only. No direct numerical contradictions between receipts and headline reconstruction were found after the documented corrections.
8. **Causal/scope qualifications:** metadata/shortcut predictability, frozen-model quartets, distribution shifts and A3-8G near-ceiling target utility do not prove causal shortcut exploitation; A3-8G remains single-modality cached CoMM with historical combination exposure; A3-8E source facts are from frozen metadata (gated license unread, no network recheck).

## 6. Artifact paths

- `acmmm/paper_a/A3_9A_COMPARISON_TABLES.md` — stage contracts, reconstructed headline table, A3-8B contrast table.
- `acmmm/paper_a/A3_9A_CLAIM_EVIDENCE_LEDGER.md` — 37 claim entries with exact evidence paths/populations/estimands/uncertainty/controls/qualifications.
- `acmmm/paper_a/A3_9A_BOOLEAN_FUNCTIONS_AND_DIFFERENCES.md` — all 16 Boolean functions, compatibility sets, AND/XNOR/shared bounds, A3-8F/G differences, reusable artifacts.
- `acmmm/paper_a/A3_9A_DISCREPANCIES_AND_UNSUPPORTED_CLAIMS.md` — 11 discrepancy/qualification entries.
- `acmmm/paper_a/A3_9A_INDEPENDENT_VERIFICATION_REPORT.md` — independent verifier report.
- `acmmm/paper_a/A3_9A_FAILURE_LOG.md` — preserved audit/verifier/report failures.
- `acmmm/paper_a/a3_9a_audit.py`, `a3_9a_verify.py`, `a3_9a_reports.py`.
- `receipts/A3_9A_AUDIT_RECEIPT.json`, `receipts/A3_9A_VERIFY_RECEIPT.json`, `receipts/A3_9A_RESOURCE_ACCOUNTING_RECEIPT.json`.

**STOP after A3-9A.**
