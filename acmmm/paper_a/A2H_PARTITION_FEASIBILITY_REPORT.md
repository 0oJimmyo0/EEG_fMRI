# A2-H H2 — Hateful Memes Partition-Feasibility Audit

**Date:** 2026-12-20  
**Base HEAD:** `d2525577713c2daaa6600d3db9af402ba18765d2`  
**Public Receipt:** `acmmm/paper_a/receipts/A2H_PARTITION_FEASIBILITY_RECEIPT.json` SHA-256 `8d7edea2c4875564cd9dbf07883665af526f9dc28eef0544d1c9736d866d3f3e`  
**Status:** **`A2H_PARTITION_FEASIBILITY_AUDIT_BLOCKED_NO_AUTHORIZED_ROW_METADATA`**  
**Partition feasibility:** **`BLOCKED`** (`BLOCKED_NO_AUTHORIZED_ROW_METADATA_AND_MISSING_GROUP_IDENTITIES`)  
**Overall classification hint:** `PARTIALLY_READY`

## 1. Audit Scope — No Authorized Row Metadata Present

H2 was required to use authorized metadata only to audit HM image IDs, normalized text, image/template families, confounder pairs, duplicates and connected dependency components, and to verify feasible development and independent-confirmation isolation before proposing execution. Because gated access/DLA and `img_clean`/row-metadata acquisition are unresolved (H1), **no authorized row-level metadata or image payload exists locally**: `authorized_row_level_metadata_present=false`, `authorized_image_payload_present=false`, `rows_available_to_audit=0`, `rows_audited=0`.

Consequently the audit **fails closed** and reports zero observed counts rather than inventing values: image IDs audited `0`, normalized text audited `0`, image/template families observed `0`, confounder pairs observed `0`, duplicate edges observed `0`, connected dependency components observed `null`, observed dependency groups `[]`.

## 2. Observed Dependency Groups vs Unknown Physical Provenance

- **Observed dependency groups:** cannot be computed without authorized row metadata/image payload; if later computed, they are deterministic graph components over declared observed relations (exact IDs, normalized text, image SHA-256, provider-supplied template/phrase/source families, confounder pairs, near-duplicate overlaps). They must **not** be equated with unknown physical provenance (e.g., shared creator/source/collection/template-generating process beyond observed fields).
- **Unknown physical provenance:** remains unobserved and must be disclosed as a residual limitation even after a future observed-dependency audit. No group identifier, family, split assignment or checksum was fabricated.

## 3. Public Official Schema Evidence (No Row Payload Read)

Static inspection of public official documentation/code shows:

- Fine-grained public README schema fields are `img, text, set_name, pc, gold_pc, attacks, gold_attack, gold_hate, id` covering protected-category/attack annotations; it **does not supply** template/phrase/source/group family identifiers.
- MMF phase-2 artifact list is the five JSONL splits; MMF dataset builder consumes `img`, `text`, `id`, `label` and no template/phrase/source/group fields.
- SynIB `hm_utils.py`/`HMDataset.py` consume only `img`, `text`, `id`, `label` (and `img` relative paths) with no template/phrase/source/group fields.

Therefore the official schema does **not** itself provide all Paper A required group families (`group_id`, `template_group_id`, `phrase_group_id`, `source_group_id`, `image_sha256`, `normalized_text`, confounder/dependency edges and connected components). Any future audit must derive/document them deterministically from authorized metadata (plus approved image payload for image hashes) or block.

## 4. Partition Feasibility and Confirmation Isolation — Blocked

- `authorized_metadata_only_audit_possible=false`; `official_schema_supplies_all_required_group_families=false`.
- Missing/underived families: `group_id`, `template_group_id`, `phrase_group_id`, `source_group_id`, `image_sha256`, `normalized_text`, `confounder/dependency edges and connected components`.
- `development_roles_and_confirmation_isolation_verified=false`; `confirmation_role_established=false`; `confirmation_rows_accessed_for_modeling=0`; `stop_before_execution=true`.
- No split/family was placed across roles; no fabricated groups; no confirmation exposure.

## 5. Required Future Procedure Before Any Execution

1. After explicit separate approval and fresh scope/resource receipts plus resolved access/DLA/terms: acquire authorized row metadata/JSONLs (and separately approved image payload only after manifest/checksum verification) with exact provider revision, size, SHA-256, license/access provenance.
2. Build a deterministic versioned dependency graph: exact IDs, normalized text, image SHA-256, provider-supplied groups/template/phrase/source IDs if present, fine-grained confounder pairs, near-duplicate/template text-image overlaps; union-find connected components with hashed versioned component IDs.
3. Assign whole connected components and every declared family **atomically** across `source_train`, `source_select`, `source_assess`, `development_assess`, `confirmation_assess`; require zero cross-role edges/family overlap and preserved class/group coverage; freeze role-group manifest hash before any model/feature/score access.
4. Physically/cryptographically seal the confirmation role and build role-scoped hashed caches so confirmation features/labels never enter modeling code; fail-closed negative tests required (wrong role, confirmation mutation/access, cross-role group/edge leakage, duplicate/edge injection, stale hash).
5. If group fields cannot be honestly derived, components are too large/overlap, class/group coverage fails, or role families cannot be separated, report the limitation and **ABSTAIN/BLOCK** (`HM_GROUP_PARTITION_INFEASIBLE_ABSTAIN_STOP_BEFORE_SCORING`) rather than fabricating groups or splitting families. Proposed minimum criteria (subject to future freeze): all five roles nonempty, both classes each role, at least 20 rows and 5 rows/class per role, at least 2 dependency/source groups per role, strict family/component role disjointness, sealed unaccessed confirmation.

## 6. Validation and Resources

All partition-audit checks pass (H1 blocked verified; no local payload/rows; no fabricated groups; public schema evidence verified; observed-dependency vs unknown-physical-provenance distinguished; fail-closed blocked; confirmation unestablished/unaccessed; stop before execution; future procedure documented; historical A2-L/A2-M/Gate statuses preserved). This audit consumed `0.101202` CPU-s self, zero GPU-hours, zero payload/image/checkpoint bytes, zero extraction/fitting/scoring and zero confirmation access; one earlier script-only check failure is preserved in private logs and counted in resource accounting.
