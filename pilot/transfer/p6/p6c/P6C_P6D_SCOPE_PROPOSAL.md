# P6-C — Bounded P6-D Scope Proposal (NOT AUTHORIZED; NOT EXECUTED)

Created `2026-12-20T22:16:41Z`. **Status: proposal only; P6-D/P7 remain NOT AUTHORIZED; stop after P6-C.** No commands/data/experiments from this proposal were executed.

## Basis from P6-C

- P6-C completed architecture-matched fully random downstream controls for F1 CBraMod and F2 LaBraM Base (five seeds each) on the existing 12-participant/15-training-scan discovery cohort, reusing verified P6-B1 pretrained F1_ordered/F2_ordered results only after identity/denominator/rescoring checks, with independent complete-matrix replay PASS. All seeds/null/contradictory findings are reported in `P6C_SCIENTIFIC_RESULTS.json` and `P6C_SCIENTIFIC_DECISION.md`.

## Proposed bounded P6-D options (requiring separate explicit researcher authorization and fresh pre-access freeze)

- **Option D1 (analysis-only extension, no new data/GPU):** post-P6-C sensitivity synthesis restricted to the discovery cohort, e.g. reporting the descriptive F1/F2 J/G consistency patterns alongside P6-B1 representation-allocation findings, with no new inferential gate, no seed selection, no change to P6-C results. Estimated CPU ≤2 core-h; GPU 0; storage ≤2 GB.

- **Option D2 (authored method note / public-safe technical report):** consolidate P6-A1/P6-B0/P6-B1/P6-C methodological contracts, initialization/tokenizer audit, independent verification and limitations into a technical report without new experiments or claims; CPU ≤2 core-h; GPU 0; storage ≤1 GB.

- **Explicitly deferred/not proposed now:** tokenizer-only/partially pretrained LaBraM control (P6-C primary control is fully random downstream encoding; LaBraM released forward does not instantiate/load VQ-NSP tokenizer; any tokenizer-only control would be a separate hypothesis with fresh freeze), F3 EEGPT / F4 REVE (technical/license blockers unchanged), new external/confirmatory cohorts (development CLOSED; former locked-test EXPOSED/unavailable; ACM MM isolated), P7 (P7-A1a `TECHNICAL_NO_GO` preserved).

## Mandatory guards for any future stage

- No P6-D/P7 execution without explicit researcher authorization recorded in `CURRENT_STAGE.md` before real-data access; preserve all P6-B1/P6-C artifacts byte-identically; keep private arrays/predictions/targets/logs outside Git; zero downloads/new checkpoints/neural training/shared-env edits/ACM MM modifications unless separately authorized; report all seeds/negative/contradictory findings without rescue. **STOP at P6-C.**
