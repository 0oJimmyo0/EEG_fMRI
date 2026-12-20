# A2-M MUStARD Benchmark Qualification — Adapter and Non-Scoring Feature Report

**Date:** 2026-12-20  
**Base HEAD:** `ae771b4f8f48213ba91904127bd4f80a761dcf24`  
**Public Receipt:** `acmmm/paper_a/receipts/A2M_ADAPTER_QUALIFICATION_RECEIPT.json` SHA-256 `3bcfbe772da4ce094378d0eb29771f1c5cc9ba13b73006b202f983b66e73091b`  
**Status:** **`A2M_SYNTHETIC_ADAPTER_QUALIFIED_NONSCORING_FEATURE_CHECKS_COMPLETED`**; classification **`PARTIALLY_READY`**

## 1. Adapter Specification and Reuse

New qualification-only adapter `acmmm/paper_a/a2m_adapter.py` (`MUSTARDAdapter`, schema `paper_a_a2m_mustard_adapter_v1`) converts role-scoped, group-disjoint manifests/features into Paper A `PaperABundle` via reused `make_q0_bundle`/Q0 safeguards and `make_role_safe_bundle`; no production changes to existing adapters, no model code. Required record fields: `id, utterance, label (integer 0/1), role, split (official train/valid/test), show, speaker, episode_id`. Required role/group families pairwise disjoint across all roles: `show`, `speaker`, `episode_id`, `normalized_utterance`; `PaperABundle` also enforces group/role disjointness, unique sample IDs, finite numeric 2-D features, valid roles, class coverage, and development bundle excludes `confirmation_assess` (`Q0_REQUIRED_ROLES`). Missing/empty episode_id, speaker, show, or role/group overlap fails closed.

## 2. Synthetic Adapter Qualification

All synthetic tests passed (`all_passed=true`): **6 positive checks** (valid synthetic 5-role conversion, all five roles, group/role disjointness validated, development bundle excludes confirmation, manifest/feature hashes recorded, role/class coverage reported) and **19/19 negative fail-closed checks** (all `ValueError`):
`missing_episode_id_field`, `empty_episode_id`, `missing_speaker_field`, `duplicate_id`, `duplicate_normalized_utterance`, `cross_role_show_leakage`, `cross_role_speaker_leakage`, `cross_role_episode_leakage`, `label_outside_binary`, `bool_label_rejected`, `string_label_rejected`, `invalid_role`, `invalid_split`, `nonfinite_feature`, `feature_row_identity_drift`, `feature_row_count_mismatch`, `nonnumeric_feature`, `missing_source_version`, `official_metadata_missing_episode_fails_closed`. Synthetic stand-ins only (20 rows, synthetic dims 4/3); no real-data fitting/scoring.

## 3. Non-Scoring Development-Feature Checks (Official Acquired Cache)

Restricted unpickler inspection only; no model fitting or scoring (`fit_or_score_calls=0`, `confirmation_modeling_access=0`):
- Official pickle SHA-256 `dc92424f98f1ac4adca3ec50291f442b08efbad0d741307ed06c50eec74c95d5`; **690 rows**; all modalities `float64` and **all finite**; shapes per split `(N,50,D)` with vision `371-D`, audio `81-D`, text `300-D`; all columns nonconstant across time/rows.
- Non-scoring label counts by official split: train `{0:208,1:206}`, valid `{0:58,1:80}`, test `{0:79,1:59}`; missingness/extreme counts and loader filter differences are detailed in the M1 leakage receipt.
- **Official adapter conversion fails closed:** official `data/sarcasm_data.json` lacks `episode_id`; attempting official-schema validation returns `ValueError` (`missing required fields ['episode_id']`). Therefore `official_adapter_conversion_status=FAILED_CLOSED_MISSING_EPISODE_ID_AND_UNRESOLVED_STRICT_ROLE_ISOLATION`, `official_role_manifest_created=false`; no official Paper A evaluation bundle exists and no scoring is performed.

**No fitting/scoring/confirmation access**, GPU `0.0 h`. Proposed comparator pool, calibration, EMAP, PID and replay reuse details are in `A2M_PROPOSED_EVALUATION_FREEZE.md`.
