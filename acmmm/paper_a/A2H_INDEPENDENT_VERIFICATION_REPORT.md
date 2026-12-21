# A2-H H4 — Independent Verification Report

**Date:** 2026-12-20  
**Base HEAD:** `d2525577713c2daaa6600d3db9af402ba18765d2`  
**Independent Replay Receipt:** `acmmm/paper_a/receipts/A2H_INDEPENDENT_REPLAY_RECEIPT.json` SHA-256 `32bf6e56dd066193cd7c7b09163db4b6b515e16acee76cbbb3eb85aaa08d285e`  
**Status:** **`VERIFIED`**  
**Final classification recomputed:** **`PARTIALLY_READY`**

## 1. Independent Zero-Production-Import Replay

`acmmm/paper_a/a2h_independent_replay.py` imports only stdlib and NumPy; AST inspection confirms zero imports of `acmmm`, `a2h`, `a2m`, `a2l`, `a2p` or `a1e1c` production modules (`replay_zero_production_imports=true`). It independently re-reads and validates:

- Scope preflight receipt hash, live metadata snapshot, supplemental metadata, fetch ledger, official source manifest (all 53,929 bytes/file hashes), pinned repository commits and license texts, all 29 SynIB HM source/config/script/doc hashes, and unchanged preserved historical receipts (`A1Q`, `A1E1C`, `A2P`, `A2L`, `A2M`).
- H0 canonical protocol hash and tier structure; every tier has name/summary, ≥3 evidence items, permitted/non-permitted claims and tier-prefixed abstention rules; no universal domain-disjointness requirement; R3 optional and not validly required universally; historical A2-L/A2-M/Gate statuses preserved; OCR-control guards present.
- H1 blocked access route/DLA non-acceptance, no payload/checkpoint bytes, blocked `img_clean` provenance, no fabricated provider manifest/checksums, live-vs-A1Q page hash recheck, MMF/fine-grained license facts, direct source evidence (`hm_utils` OCR warning; default config/phase script `img`; phase-A three-split script; converter manual DLA/`--bypass_checksum`/no `img_clean`; fine-grained README/tree no `img_clean`; no annotation payload downloaded; transfer upper bound ≤100 MB).
- H2 zero rows audited, zero observed groups/components, no fabricated identifiers, confirmation unestablished/unaccessed, unknown-physical-provenance caveat, fail-closed block status, schema evidence.
- H3 pipeline static checks all true (≥30 plus required keys), official extraction/fusion/architecture/config facts, SynIB discrepancies (img vs img_clean; seed list), MMF/fine-grained distinctions, adapter fail-closed semantics, synthetic-only 12 positive + 25 negative results with real rows/confirmation/fit-score all zero.
- H3 proposed protocol canonical hash, blocked status flags, R0–R3 mapping/OCR control, researcher-action/anti-fabrication prerequisites, role/sealing feasibility, official-vs-adapted distinctions, bounded future estimates/manifest placeholders (`null` provider manifest and `img_clean` manifest), `Delta_nonadd`, interaction-positive gate, diagnostic distinctness, `Regret_rule`/bootstrap/thresholds, estimator abstention including LSMI `NOT_QUALIFIED`/no refit, and stop boundary.

### Replay counts

- **Total checks:** `218`
- **Provenance checks:** `151`
- **Numeric checks:** `33`
- **Fail-closed tamper checks:** `34` — all rejected mutated receipts (e.g., protocol executed/missing R3/universal domain disjoint/A2L changed/canonical hash/OCR guard removed; access agent accepted DLA/unblocked status/fabricated manifest/img_clean unblocked/payload bytes nonzero/transfer cap exceeded/registration true/page hash recheck tamper/EMAP license overclaim; partition rows/groups/fabrication/confirmation/isolation/stop/schema overclaim; pipeline static check failed/synthetic negative failed/missing OCR guard/`img` discrepancy missing/real rows nonzero; proposed A2L changed/scoring executed/`img` allowed primary/fabricated manifest/regret threshold/LSMI abstention removed/stop boundary removed/canonical hash tamper).
- **Recomputed classification:** `PARTIALLY_READY` (rubric: `BLOCKED` if protocol/pipeline/adapter/proposal audit fails; `READY` only if H1 access/authorized manifest+`img_clean` provenance and H2 roles/sealed confirmation feasible; otherwise `PARTIALLY_READY`).
- **Recomputed blockers:** access `BLOCKED_ACCESS_ROUTE_AUTHORIZATION_UNRESOLVED`; `img_clean` `PROVENANCE_UNRESOLVED_NO_PINNED_OFFICIAL_IMGCLEAN_ASSETS_FOUND`; partition `BLOCKED_NO_AUTHORIZED_ROW_METADATA_AND_MISSING_GROUP_IDENTITIES`; `confirmed_roles_feasible=false`; `confirmation_role_established=false`; `strict_group_disjoint_roles_feasible=false`.
- **Preserved:** A2-L `NOT_QUALIFIED`, Gate I `GATE_I_DESCRIPTIVE_SCREENING_NOT_MET`, Gate D `false`, A2-M `PARTIALLY_READY`.

## 2. Receipt Linkage and Public-Safe Scrub

Replay independently verifies SHA-256 linkage: H1 scope/snapshot/supplemental/ledger/source manifest hashes; H2 access receipt hash; H4 proposed protocol upstream hashes of H0/H1/H2/H3 receipts; historical preserved hashes; no HM JSONL/annotation/JSON payload or image/archive/checkpoint file present in the stage; transfer upper bound ≤100,000,000 B. Public receipts contain no private absolute `/panfs/` path, username, credential/password string, or DrivenData account URL (verified by A2-H tests). No private HM row data, credentials, or private manifests were committed.

## 3. Test Suites

| Suite | Result | Log (private external `logs_v1/`) |
|---|---|---|
| Paper A complete suite (`acmmm/paper_a/tests`, including 7 additive A2-H tests; total 97) | **97/97 PASSED**, `11.362 s`, exit 0 | `a2h_paper_a_complete_tests__v0002.log` |
| Legacy `acmmm/tests` | **164/164 PASSED**, `18.239 s`, exit 0 | `a2h_legacy_acmmm_tests__v0002.log` |
| Legacy `acmmm/til/tests` (using `venv-nifti` Python with NumPy 2.4.2 as in prior legacy runs) | **99/99 PASSED**, `239.414 s`, exit 0 | `a2h_legacy_til_tests__v0002.log` |

**Preserved environment failure:** two attempts to run the legacy TIL suite under `native_preproc` Python (NumPy 1.26.4) failed 11 TIL error checks with `AttributeError: module 'numpy' has no attribute 'trapezoid'` in `til1h_synthetic_replay.py`; this is a legacy environment mismatch, not a code change. The failed logs are preserved (`a2h_legacy_til_tests__v0001.log` time log exit 1; `a2h_legacy_til_tests_retry__v0001.log` full traceback log), and the suite passes 99/99 under the correct prior environment (`venv-nifti`). No production/TIL code was modified.

## 4. Resource Accounting

Canonical `A2H_RESOURCE_ACCOUNTING_RECEIPT.json` SHA-256 `4c2617bce48c8d7860cbe702f1f332fc23c90b0104780ecfa3496491537d6aaa` status **`WITHIN_A2H_CEILINGS`**. Caps: `6` CPU-core-hours, `0` GPU-hours, `100,000,000 B` metadata/source transfer, `1 GiB` storage. Actual accounting: `8` attempts incl `1` failed/non-completed partition attempt (failed log preserved) -> CPU `0.084107976` core-hours (including conservative 300 s allocation for tests/reports/closeout), GPU `0.0/0.0`, metadata/source transfer upper bound `868,763/100,000,000 B`, stage storage `209,464 B/<1 GiB`, benchmark payload/image bytes `0`, checkpoint weight bytes `0`, new packages `0`, feature extraction/inference `false`, real-data fitting/scoring `false`, confirmation modeling access `0`. All CPU cross-checks matched public receipts (6 completed formal receipts). Stop boundary and preserved historical statuses verified.
