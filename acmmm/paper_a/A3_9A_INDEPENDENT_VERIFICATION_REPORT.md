# A3-9A Independent Verification Report

**Status:** `A3_9A_VERIFY_VERIFIED` — **14/14 checks**, **12/12 tamper tests rejected**  
**Verifier:** `acmmm/paper_a/a3_9a_verify.py` (zero production/audit-module imports; read-only; no training, model forward, or new scoring)  
**Receipt:** `receipts/A3_9A_VERIFY_RECEIPT.json`  
**Elapsed/CPU:** 2.44 s wall / 2.78 s process CPU  
**Audit receipt SHA-256:** recorded in verify receipt

## Checks passed

1. `contracts_hashes_status`: protocol files/hashes/freeze receipts/verification statuses and check sets verified for A3-8A–G.
2. `stage_A`: independently reconstructed support19/A3P14 omission from cached role manifest, LP seven-class feasible/direct-binary infeasible certificates on 14/19/36 supports, and CACHED19 additive NLL; matches audit and receipt.
3. `stage_B`: independently recomputed A3-8B primary raw contrasts/CIs/p/decisions and fusion contrasts/decisions from frozen selected scores with two-way speaker+donor SE, plus source-train same-speaker rule metrics; matches receipt.
4. `stage_C`: independently recomputed frozen A3-8B primary quartet metrics (NLL, AUROC, balanced, exact4, mixed C_bin) for all five arms from private score matrix and manifest, including additive near-zero contrast handling.
5. `stage_D`: independently recomputed A3-8D primary raw U for ADD2/FUSE2 and ADD2 additive bound over all 385 speaker-role-seed cells (0 violations, max U ≈ −1.94e-5).
6. `stage_E`: independently regenerated 2,000 random 2×2 identities/bounds (same frozen seed/order) and counterexample fixtures; matches math receipt/audit.
7. `stage_F`: independently recomputed FUSE2 primary raw U/p/decisions for color/texture and ADD2 per-group C/NLL/strict bounds from frozen selected scores/manifests; matches audit/receipt.
8. `stage_G`: independently recomputed P1/P2/P3 primary U/p/decisions and reciprocal-target FUSE2 U from selected scores/block manifest; verified frozen A3-8F shared ceiling inequalities from receipt.
9. `boolean_16_enumeration`: independently enumerated all 16 Boolean functions: compatibility counts 4 color-support / 4 texture-support / 2 pooled (AND 0001, XNOR 1001) / 1 full color (x) / 1 full texture (t) / 0 joint; max deterministic mean accuracy 0.75; shared probabilistic min mean NLL = ln2/2; AND/XNOR ambiguity verified.
10. `differences_and_reuse`: independently recomputed A3-8F/G role image sets/overlap, standardization unique images, training/selected counts, and reusable-artifact inventory; private reusable paths are relative labels (no host absolute paths).
11. `ledger_and_discrepancies`: 37 ledger entries have all required fields and every evidence path exists; 11 discrepancies/qualification entries present.
12. `audit_receipt_verified`: audit status and all stage/Boolean/difference/contract checks true.
13. `report_files_present`: all four public markdown evidence files exist/non-empty.
14. `tamper_rejection`: 12 tamper mutations detected — A NLL, B mean, C metric, D U, E fixture, F U, G P3, Boolean compatibility, difference overlap, ledger bad evidence path, contract status, audit status.

## Scope

Verification confirms the retrospective audit receipt and public evidence tables/ledger are internally consistent and reproducible from frozen artifacts. It does not re-run training, model scoring, downloads, literature search, or redesign. All historical artifacts remain unchanged.
