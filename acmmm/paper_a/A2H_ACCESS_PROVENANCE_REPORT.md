# A2-H H1 — Hateful Memes Access, Provenance and Terms Audit

**Date:** 2026-12-20  
**Base HEAD:** `d2525577713c2daaa6600d3db9af402ba18765d2`  
**Public Receipt:** `acmmm/paper_a/receipts/A2H_ACCESS_PROVENANCE_RECEIPT.json` SHA-256 `a1fa55b49f30bbfad19c8e5f077f568bb39aee57246f1d1303ede2f080e87daf`  
**Status:** **`A2H_ACCESS_PROVENANCE_AUDIT_COMPLETED_ACCESS_BLOCKED_STOP_ACQUISITION`**  
**Overall classification hint:** `PARTIALLY_READY` (H0/H3/H4 qualification artifacts ready; H1 access/provenance blocked)

## 1. Access Route — Blocked, Acquisition Stopped

Authorized public metadata re-verification on 2026-12-20 (HTTP 200) confirmed the official route: Meta Hateful Memes page → DrivenData Hateful Memes Phase 2 competition registration and **Dataset License Agreement** → gated data download page → password-protected archive. Meta page, DrivenData phase-2 rules page `/page/267/`, and phase-2 root all still contain DrivenData/terms-or-agreement/Hateful terms.

- **No registration was performed; no Dataset License Agreement was accepted; no password or gated manifest was obtained.** The agent did not accept legal terms on the researcher’s behalf.
- Access status: **`BLOCKED_ACCESS_ROUTE_AUTHORIZATION_UNRESOLVED`**; decision: **`STOP_ACQUISITION_PENDING_RESEARCHER_REGISTRATION_DLA_AND_EXACT_PROVIDER_MANIFEST`**.
- Live page hashes differ from the preserved A1-Q snapshots for all three pages (`meta_hateful_memes_page`, `drivendata_phase2_rules_page_267`, `drivendata_phase2_root`); both live and A1-Q hashes are recorded rather than claiming unchanged hashes.

## 2. Official Revisions, Licenses and Provenance

| Reference | Pinned revision | License evidence |
|---|---|---|
| SynIB | `3f3d3b86b7487a51175fe362e3b911ddd4c06e16` | MIT license text verified (LICENSE SHA-256 verified) |
| MMF | `8dbafaeadd60d66867d682752e005eb3daf3bf61` | GitHub API license `NOASSERTION`; fetched LICENSE is Facebook BSD-style license text |
| fine_grained_hateful_memes | `845c5f8628209ae6f8d2f391aeb6eea2bb007a07` | Apache-2.0 license text verified; GitHub releases/tags empty |
| PID | `a4d9eef88a389da8ac75bd6376c76404988332d0` | MIT (preserved reference reuse) |
| EMAP | `b14bed3dbb4b2bba417fa4974f113506e596483c` | No license file; reference-only, no public license claim |
| `microsoft/deberta-v3-base` HF | `8ccc9b6f36199bec6961081d44eb72fb3f7353f3` | HF cardData `license: mit`; no weights downloaded |
| `openai/clip-vit-base-patch16` HF | `57c216476eefef5ab752ec549e440a49ae4ae5f3` | No HF API license tag and README lacks explicit license section; GitHub `openai/CLIP` MIT observed; README states research-output intended use / deployment out of scope. License/use-terms resolution required before any weights/use; no weights downloaded. |

Official public source docs/configs/converters were fetched into private `acmmm-data/paper_a-a2h/official_sources/` (manifest SHA-256 `c75e85c7…c7e1`, `53,929` bytes across selected files). No annotation/JSONL/image/checkpoint payload was fetched.

## 3. File Allowlist and Checksum Status

- MMF `hm_convert.py` expects DrivenData phase-2 files `train.jsonl`, `dev_seen.jsonl`, `test_seen.jsonl`, `dev_unseen.jsonl`, `test_unseen.jsonl` plus `img.tar.gz` or `img/`, with a password-protected zip. Source embeds four **whole-zip checksum candidates** (`d8f1073f…3a77`, `a424c003…b572`, `6e609b8c…5f80f`, `c1363aae…367c`) and a `--bypass_checksum` flag (must not be used). These candidates are **not** a verified provider per-file manifest.
- **Exact gated provider file sizes/checksums: unavailable (`null`)** because registration/DLA is not accepted and gated resources were not accessed; no checksums/sizes/row IDs were fabricated.
- Public fine-grained annotation tree paths (`train.json` ~2.23 MB, `dev_seen.json` ~133.7 KB, `dev_unseen.json` ~137.3 KB, `test.jsonl` ~101.5 KB) were observed only as repository tree metadata; **annotation payloads were not downloaded** in A2-H because access/authorization for HM row data is unresolved.

## 4. Existing Local Assets

Existing local A1-Q/A2-P assets include the pinned SynIB source tree (all 29 listed HM source/config/script/doc hashes verified), A1-Q metadata-only JSON (no HM rows), A1-Q synthetic HM replay state (synthetic stand-in only), A2-P audit receipt, and the new A2-H public source snapshot. **No HM JSONL/annotation payload, image files, or checkpoint weights are present locally** (`payload_bytes_acquired=0`, `checkpoint_bytes_acquired=0`). The private stage scan found no payload/image/archive/checkpoint files.

## 5. Official Image Variant `img` vs `img_clean` and Paper A OCR Control

- **Official MMF/challenge `img` arm:** original memes with text baked into pixels; MMF converter supports only `img.tar.gz`/`img`, not `img_clean`. SynIB `default_config_hm.json` sets `"image_subdir": "img"` and `phase_a_small_tf_deberta.sh` passes `--image_subdir img`. Access status blocked. This arm is **OCR-leaking** and permitted only as a separately labeled R0 official-reproduction arm if access/terms/checksums are later verified; it can never be Paper A’s OCR-controlled primary or interaction-positive evidence.
- **Paper A OCR-controlled `img_clean` arm:** SynIB `HM_CodeBook.py`, `hm_utils.py`, and `build_cache.sh` default to `img_clean`; `hm_utils.py` explicitly warns that only-original `img` “leaks text via OCR.” However, **provenance is unresolved:** SynIB’s docstring claims an inpainted variant from `fine_grained_hateful_memes`, while the pinned fine-grained commit tree and releases contain **no `img_clean` assets**, its README points to DrivenData phase-1 original data, and MMF has no `img_clean` support. Status: **`PROVENANCE_UNRESOLVED_NO_PINNED_OFFICIAL_IMGCLEAN_ASSETS_FOUND`** / **`BLOCKED_PROVENANCE_AND_ACCESS_UNRESOLVED`**. Do not fabricate or substitute an `img_clean` directory/image set; obtain an authoritative release/version/license/manifest with sizes/checksums before acquisition or feature extraction, otherwise abstain from OCR-controlled evaluation.
- **Discrepancy resolution:** SynIB official scripts are internally inconsistent (`img` in default config/phase-A script vs `img_clean` in codebook/build-cache/hm-utils defaults). Both variants must be tracked separately and explicitly labeled; never silently substitute one for the other.

## 6. Resource Accounting and Checks

All access/provenance checks pass. Metadata/source transfer upper bound `868,763 B` (snapshot reported `714,834 B` + official sources `53,929 B` + `100,000 B` live-query allowance) `<=100,000,000 B`; persisted metadata/source bytes are recorded privately. Zero benchmark image/JSONL payload bytes, zero checkpoint weights, zero GPU-hours, zero fitting/scoring/confirmation access. `metadata_source_transfer_accounting.within_cap=true`.
