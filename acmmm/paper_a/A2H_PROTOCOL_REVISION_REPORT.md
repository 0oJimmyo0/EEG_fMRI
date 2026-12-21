# A2-H H0 — Versioned Evaluation-Tier Protocol Revision (R0–R3)

**Date:** 2026-12-20  
**Base HEAD:** `d2525577713c2daaa6600d3db9af402ba18765d2`  
**Public Receipt:** `acmmm/paper_a/receipts/A2H_PROTOCOL_REVISION_RECEIPT.json` SHA-256 `96dd5f40f63dde42319f846c03529f2409c7af5effa3406b96d996aee80a031e`  
**Canonical Protocol SHA-256:** `9f44149484834a63b1d977d2544c9379154c208a412e75550a2aeb52475649ac`  
**Status:** **`PROPOSED_VERSIONED_PROTOCOL_REVISION_FROZEN_NOT_EXECUTED`**

## 1. Objective and Scope

H0 defines a versioned four-tier evaluation contract distinguishing **R0 official reproduction**, **R1 known dependency/duplicate-group isolation**, **R2 independent source-group confirmation**, and **R3 domain-disjoint generalization**. Each tier specifies evidence requirements, permitted claims, non-permitted claims and tier-prefixed abstention codes. The revision is protocol-design only: no fitting, scoring, payload acquisition, checkpoint download, feature extraction or confirmation access occurred.

## 2. Tier Contract Summary

| Tier | Name | Core Evidence | Permitted Claim | Key Abstention Triggers |
|---|---|---|---|---|
| **R0** | Official reproduction | Pinned official source/README/config/requirements/license; verified access/release manifest/checksums/row identity; exact preprocessing/encoder revision/processor/tokenizer/architecture/optimizer/scheduler/seeds/early-stop/metric parity; official splits/folds or explicit deviation; independent replay | Claim official reproduction only for components with all evidence; label partial/released-code bridge/adapted otherwise; compare only within matching official task/split/metric/version | `R0_ABSTAIN_OFFICIAL_SOURCE_UNPINNED_OR_MODIFIED`, `R0_ABSTAIN_ACCESS_OR_RELEASE_UNRESOLVED`, `R0_ABSTAIN_CONFIG_OR_METRIC_PARITY_UNVERIFIED`, `R0_ABSTAIN_DOCUMENTATION_CONFLICT` |
| **R1** | Known dependency/duplicate-group isolation | Authorized row metadata; deterministic versioned dependency graph (IDs, normalized text/image hash/template/phrase/source families, confounder pairs, duplicates, connected components); whole-component role assignment; zero cross-role family leakage; sealed confirmation negative tests; role power/coverage and residual unknown-provenance disclosure | Claim known-dependency/duplicate-group-isolated evaluation for declared observed families; report residual unknown dependency caveats and observed-group uncertainty | `R1_ABSTAIN_NO_AUTHORIZED_ROW_METADATA`, `R1_ABSTAIN_DEPENDENCY_COMPONENT_CROSS_ROLE`, `R1_ABSTAIN_CONFIRMATION_EXPOSURE_OR_SEAL_FAILURE`, `R1_ABSTAIN_PARTITION_INFEASIBLE` |
| **R2** | Independent source-group confirmation | R1 audit plus reliable higher-level source-group identities; source-group families role-disjoint between development/confirmation; predeclared frozen protocol/code/manifest/candidate pool/metric/seed/seal; one authorized confirmation pass; group power/intervals/controls; independent replay | Claim independent source-group confirmation only for declared source-group families, frozen protocol and one-pass results; report group counts, seals, regret/uncertainty/abstention and boundary limits | `R2_ABSTAIN_SOURCE_GROUP_IDENTITY_MISSING`, `R2_ABSTAIN_SEAL_OR_PROTOCOL_UNVERIFIED`, `R2_ABSTAIN_SINGLE_PASS_OR_REPLAY_FAILURE`, `R2_ABSTAIN_INSUFFICIENT_GROUP_POWER` |
| **R3** | Domain-disjoint generalization | Predeclared reliable domain labels/groups with source/target domains disjoint; target rows/features never used for fitting/adaptation/normalization/calibration/selection/tuning; source-only adaptation protocol; target group support, confound/control/negative results and replay | Claim domain-disjoint generalization only for the predeclared domain shift, task, metric and source-only adaptation; combine explicitly with R0/R1/R2 labels | `R3_ABSTAIN_DOMAIN_IDENTITY_MISSING_OR_AMBIGUOUS`, `R3_ABSTAIN_TARGET_LEAKAGE_OR_TUNING`, `R3_ABSTAIN_INSUFFICIENT_DOMAINS_OR_POWER`, `R3_ABSTAIN_REPLAY_OR_CONTROL_FAILURE` |

## 3. Cross-Tier Rules

- **No universal domain-disjointness requirement:** `no_universal_domain_disjointness_requirement=true`; R3 is explicitly optional and applies only to explicit domain-disjoint generalization claims. R1/R2 evaluations are valid without R3, and a random/duplicate-isolated split must not be labeled R3 merely because it withholds rows.
- **No automatic tier upgrade:** R0–R3 are independently labeled and combinable only when each component's evidence is verified; successful execution or favorable scores never substitute for evidence.
- **Abstention behavior:** any unmet hard evidence/abstention trigger stops dependent acquisition/scoring/claim, preserves failure logs and names the exact abstention code. Estimator-specific abstention remains continuous: **LSMI preserves A2-L final classification `NOT_QUALIFIED` and no refit**; A2-M strict-group-isolation block is preserved; no benchmark is assumed interaction-positive.
- **Historical decisions preserved:** A2-L final `NOT_QUALIFIED`, Gate I `GATE_I_DESCRIPTIVE_SCREENING_NOT_MET`, Gate D `gate_d_scientifically_established=false`, A2-M benchmark classification `PARTIALLY_READY`, A2-M strict group-disjoint roles infeasible and confirmation role unestablished. Receipt hashes match preserved historical receipts.
- **Hateful Memes OCR control:** official reproduction `img` (text baked into pixels) is separate from Paper A OCR-controlled evaluation, which requires verified `img_clean` or verified text removal; interaction-positive claims require OCR control and the appropriate tier.

## 4. Validation and Resources

All protocol validation checks pass (four tiers; name/summary; ≥3 evidence items per tier; permitted and non-permitted claims; ≥3 tier-prefixed abstention rules per tier; explicit R0–R3 definitions; no universal domain-disjointness; R3 optional; no automatic upgrade; abstention stops dependent work; A2-L/A2-M and Gate I/D preservation; OCR-control distinction). The protocol is frozen as a proposal only. This work consumed `0.129576` CPU-s self, `0.0` GPU-hours, zero payload/checkpoint bytes, zero extraction/fitting/scoring and zero confirmation access.
