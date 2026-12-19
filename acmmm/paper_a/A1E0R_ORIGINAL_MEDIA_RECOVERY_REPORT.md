# A1-E0R R1.1 Original-Media Recoverability Report

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Status:** **COMPLETED — original audio coverage is INCOMPLETE: 716 of 4,921 clip identities (590 train, 126 validation) lack original audio in the acquired parquet files. Exact private missing-file acquisition manifest prepared from the official CREMA-D provider; no payload downloaded; no donor-audio substitution. Affected role-local Protocol-R reconstruction is therefore BLOCKED.**

## 1. Scope and Identity Verification

Only the three already-authorized `alpha_1.0` parquet files (HF `kkontras/crema-d-irony` revision `1d4499518665cca57f93483d33f288614e040fdd`) were read unchanged; file byte sizes and SHA-256 were reverified against E0 acquisition receipts. Total `4,921` rows / `4,921` unique clips (`4,043` train + `878` validation). Every row passed:
- clip ID format `speaker_sentence_emotion_intensity.wav`; filename speaker prefix, emotion code (matches `original_emotion`), and intensity code validated;
- label/donor relation: non-ironic rows have `label==original_emotion`, `audio_clip==clip`, empty `donor_clip`; ironic rows have `label==6`, `donor_clip==audio_clip`, `donor_clip != clip`;
- all `4,921` WAV payloads valid 16-bit mono PCM RIFF/WAVE headers; actual header sample rate `{16000}` Hz (provider metadata/config says 22050 Hz, E0 discrepancy preserved); audio path matches `audio_clip` identity;
- same `audio_clip` identity always maps to one payload SHA-256 (`0` conflicting identities).

**Duplicate payload relationships:** in each split, exactly one payload hash is shared across two distinct audio identities (`same_speaker=true`, `same_original_emotion=false`; train: 2 rows sharing; validation: 3 rows sharing). Donor reuse accounts for the remaining shared payloads: 1,096 train rows and 234 validation rows share a payload hash with another row, max reuse 4 rows per payload; `0` duplicate clip IDs. These are recorded as known duplicate/relationship structure for E1 safeguards, not treated as independent unique audio recordings.

## 2. Exact Recoverable vs Missing Original Audio

Original audio for clip identity `c` is recoverable if and only if some authorized row has `audio_clip == c` (either `c`'s own non-ironic row, or another row using `c`'s original audio as a donor). Coverage:

| Split | Rows / clips | Unique audio identity IDs | Recoverable original-audio clip IDs | Recoverable via own non-ironic row | Recoverable ironic-target original audio via donor use | Missing original-audio clip IDs |
|---|---:|---:|---:|---:|---:|---:|
| Train | 4,043 | 3,453 | 3,453 | 3,369 | 84 | **590** |
| Validation | 878 | 752 | 752 | 732 | 20 | **126** |
| **Total** | **4,921** | **4,205** | **4,205** | **4,101** | **104** | **716 (14.55%)** |

- All `590` train + `126` validation missing identities are ironic **target** clips (`is_ironic=1`, label `SAR`/6) whose original audio never appears as any row's `audio_clip` (never used as donor) and whose own row contains substituted donor audio. No non-ironic clip is missing own audio.
- Missing original-emotion counts: train `{NEU:134, HAP:88, SAD:81, FEA:96, DIS:90, ANG:101}`; validation `{NEU:23, HAP:23, SAD:14, FEA:16, DIS:33, ANG:17}`. Missing intensity counts: train `{HI:50, LO:26, MD:36, XX:478}`; validation `{HI:9, LO:8, MD:6, XX:103}`. Every train speaker (63) and every validation speaker (14) has at least one affected clip (per-speaker counts not committed).
- Missing original audio cannot be reconstructed from the acquired parquet without substituting donor audio or fabricating data; both are prohibited. No substitution was performed.

## 3. Exact Missing-File Acquisition Manifest (Private External)

Private manifest prepared externally (never committed; contains clip/speaker identities):
- JSON: `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r/derived/missing_original_audio_manifest_private_v1.json`, `716` rows, SHA-256 `9fea8cffbf0804fc67f3bc7501e92891f21e7607e3caa0284a570c5dfdd3f35d`.
- CSV: same stem `.csv`, SHA-256 `eff6d8d018be34590a63368722053e5dd7b44f5a0aec022fbf73928f383892b5`.
- Each row records split, fold, clip, speaker ID, original emotion, original-emotion name, acquired label, acquired is_ironic, required audio identity (equals clip), `audio_identity_missing_from_parquet=true`, provider repo, provider commit, provider path `AudioWAV/<clip>`, provider tree blob SHA / pointer size, and provider-path verification flag.
- **Original provider pinned:** `CheyneyComputerScience/CREMA-D` (`https://github.com/CheyneyComputerScience/CREMA-D`) commit `1658cd342dff90010aa843eaeebd53610a08b1dc` (live master matched at formal run). Provider tree metadata (no payload) returned `22,347` entries, `7,442` `AudioWAV/` entries, `truncated=false`; all `4,921` acquired clip paths and all `716` missing paths verified in the provider tree (`716/716`). Provider tree metadata saved externally under `derived/provider_tree_metadata_v1.json`.
- **Expected byte sizes:** not known from pointer-blob metadata; recorded `expected_bytes=null`. No payload was downloaded or fetched in this stage. **Required before role reconstruction:** researcher approval and acquisition of these exact 716 original CREMA-D `AudioWAV` files (590 train, 126 validation) from the pinned provider, with fresh scope/quota/receipt; until then the affected Protocol-R task stops.

## 4. Receipts and Preserved Failures

- Public receipt: `acmmm/paper_a/receipts/A1E0R_MEDIA_RECOVERY_RECEIPT.json` SHA-256 `0040866075727731ee55a8fd50b6cc64eb64ec914f91e9d3d27f0be66dd082b1` (aggregate counts/hashes/provider metadata only; no clip or speaker IDs).
- Script: `acmmm/paper_a/a1e0r_media_recovery.py`. Logs: `e0r_r1_media_recovery_formal_run__v0002.log` COMPLETED_BLOCKED; `v0001.log` preserved exit-code handling issue (`original_audio_coverage_complete=false` was treated as script error even though audit passed; corrected gate semantics without changing data); `e0r_r1_media_recovery_failed__v0001.log` preserved type error (`set` vs `list` in recoverability mechanism check).
- No additional dataset payload bytes were acquired; no donor substitution; no role reconstruction executed.
