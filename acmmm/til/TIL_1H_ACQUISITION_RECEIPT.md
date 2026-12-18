# TIL-1H H1.1/H1.2 — HAC Acquisition, Extraction, and Frozen Partition Receipt

**Date:** 2026-12-18
**Authorized Data Root:** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data`
**Private Namespace:** `acmmm-data/til1h-hac/` (`16,838,901,430` B apparent allocated content; zips + extracted non-flow media + derived features/receipts; no private manifest committed to Git)

---

## 1. Dataset Identity, Terms, and Pre-Transfer Checks

| Item | Verified value |
|---|---|
| Dataset | `https://huggingface.co/datasets/hdong51/Human-Animal-Cartoon` |
| Pinned revision | `799cccce4d335a6ff44654ee7d18220802edefb4` (HF API tree returned exact SHA) |
| Access / gating | Public repository, `private=false`, `gated=false` |
| License metadata | `apache-2.0`; README citation to SimMMDG (NeurIPS 2023) |
| Authorized objects present/sizes | `9/9` exact names and expected sizes verified before transfer (`6` CSVs + `3` ZIPs); all other HF objects (`EPIC-KITCHENS-*`, `HAC-C-*`, split pickles, etc.) excluded |
| Total authorized payload | `10,778,069,648` B exact (`<= 10,778,069,648` B cap) |
| Checksums | ZIP SHA-256 verified against HF LFS oids; CSV git-blob SHA-1 verified against HF tree oids and SHA-256 recorded |
| Storage/quota precheck | `panfs://accrepfs.vampire` available `2,036,857,050,628,096` B at precheck; projected zip+extract `16,788,113,701` B `<= 30 GiB` additional storage cap; sufficient quota |
| Remote archive inventory | HTTP Range central-directory (ZIP64) scan before download: `1,884,829` B metadata/range bytes; did not download archives to inspect |

### 1.1 Downloaded Objects and Checksums

| Object | Bytes | Verified checksum |
|---|---:|---|
| `HAC_train_only_human.csv` | `36,663` | git blob SHA-1 `4187adacc3dfbc1a1dae0c097fc1e1f74aaa8eeb`; SHA-256 `4592505e84ae0061306cf3b44593330be30de4dc57c11481b49601db3ab2e456` |
| `HAC_test_only_human.csv` | `9,108` | git blob SHA-1 `98470d7d5dd65f14ae8462e5040fc71df3bf20ea`; SHA-256 `fa8a6b0dc35ef87d5d1f5eec3f04850abf67809f6c72579f206b9c64d6ed63a5` |
| `HAC_train_only_animal.csv` | `14,522` | git blob SHA-1 `52028900b4b36e6c7b6200605bf3783168f5362e`; SHA-256 `cd6b5e5328b908932fe02f6ba9723df10ff80d06657b876c3a170ce15eb4666c` |
| `HAC_test_only_animal.csv` | `3,467` | git blob SHA-1 `a5a79a0fd011c7c11954343ebca523033fdab765`; SHA-256 `28e2c2482f7fef6a2412bd4acd19e5f13a7d132186b6d00b0d85fd8bcf7770d4` |
| `HAC_train_only_cartoon.csv` | `17,043` | git blob SHA-1 `658d9d5cdd6811f2fac7cdd19a60b4c0b79146b1`; SHA-256 `2df289fe434ece5871ca77868f0f56be82c37400d12722e36b39667541acdf48` |
| `HAC_test_only_cartoon.csv` | `4,266` | git blob SHA-1 `e0876dbaa1844440beda164ebc12397783029dd6`; SHA-256 `06227ea1d45de2e2de033450f1fa684f69af193fa907c92cc7f7f316b7524729` |
| `human.zip` | `5,169,481,226` | SHA-256 `22b2b3fdf9f79cdfb841b9caff4b55b11e0e1a6f492ff647e0b5382fd29fd64a` |
| `animal.zip` | `4,116,532,239` | SHA-256 `fe6ae283c00957dc167266d760c04b90fe325071acf34cb09e7f83d4b384ad3b` |
| `cartoon.zip` | `1,491,971,114` | SHA-256 `436caf28664e66291d70f7320d50477b08d563a21d4d05d7214ff5a818568805` |
| **Total** | **`10,778,069,648`** | **9/9 verified; resumable `.part` download policy; 0 missing/failed** |

Download receipt: `acmmm-data/til1h-hac/acquisition/download_receipt_v1.json`; pre-transfer receipt: `pre_transfer_receipt.json`.

---

## 2. Remote Archive Inventory and Safe Extraction

All three ZIPs embed optical flow alongside RGB videos and WAV audio. Optical flow was **not** avoidable in archive transfer and was **excluded from extraction and never processed**.

| Archive | Size B | Files | Videos | Audios | Flow entries | Flow compressed bytes | Flow compressed fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cartoon.zip` | `1,491,971,114` | `4,444` | `1,134` | `1,134` | `2,176` (`1,088` pairs) | `659,745,466` | `44.22%` |
| `animal.zip` | `4,116,532,239` | `4,042` | `1,115` | `1,115` | `1,812` (`906` pairs) | `1,786,495,686` | `43.40%` |
| `human.zip` | `5,169,481,226` | `6,086` | `1,649` | `1,649` | `2,788` (`1,394` pairs) | `2,531,744,850` | `48.97%` |
| **Total** | **`10,777,984,579`** | **`14,572`** | **`3,898`** | **`3,898`** | **`6,776`** | **`4,977,986,002`** | **`46.20%` of compressed archive payload** |

- Unavoidable optical-flow transfer overhead: `4,977,986,002` compressed bytes (`46.20%` of archive bytes; uncompressed flow `4,983,911,353` B). Archive container overhead `~3.37 MB`; total payload `10,778,069,648` B including 6 CSVs.
- Safe extraction verified: all member paths relative under `<domain>/`, no `..`/absolute/backslash paths, duplicates rejected, ZIP central-directory inventory matched `zipfile.namelist()`, CRC checked on extraction, every extracted file size matched inventory, no extraction failures.
- Extracted only non-flow video/audio members + copies of verified CSVs into official layout `HAC_Splits/{domain}/{videos,audio}/` and `HAC_Splits/HAC_*.csv`.
- Extracted: `7,796` files (`3,898` video + `3,898` audio), `6,010,044,053` B; `0` flow paths extracted. Detailed private receipt includes per-file manifest: `acquisition/extraction_receipt_v1.json`.
- Official CSV splits reference `3,357` unique clip files (`human 1,363`, `animal 906`, `cartoon 1,088`); the archives contain `541` additional non-flow clip pairs not referenced by the official split CSVs, which are not used in manifests (documented, not silently dropped from extraction inventory).

---

## 3. Frozen Partition Contract (H1.2)

- Three LODO configurations frozen exactly:
  - `HAC_LODO_AC_TO_HUMAN`: sources `animal + cartoon` -> target `human`
  - `HAC_LODO_HC_TO_ANIMAL`: sources `human + cartoon` -> target `animal`
  - `HAC_LODO_HA_TO_CARTOON`: sources `human + animal` -> target `cartoon`
- Grouping rule: within each domain, union connected components of raw source-video key (human YouTube prefix before `_dddddd_dddddd`; animal prefix before `-NNN`; cartoon/other stem) and exact identical video-content SHA-256 links; `group_id = HAC::{domain}::{lexicographically smallest raw source key in component}`. This merges repeated segments of same source video and exact duplicate video content (e.g., cartoon `swimming_141`/`swimming_94`). Audio-only duplicates (7 groups, including 2 degenerate reused audio tracks across many human clips and labels) were audited but not used to merge unrelated video recordings.
- Source partition per source domain:
  1. Official train split and official test split audited for duplicates/overlaps.
  2. Official-test `source_assess` kept as complete official test split.
  3. Any official-train row whose group appears in official test was explicitly excluded from source train/select (recorded privately in manifest exclusions; not silent).
  4. Remaining unique source-train groups ranked deterministically by `SHA-256("til1h-hac-partition-v1::{group_id}")` hex then `group_id`; first `floor(0.70*n)` groups -> `source_train`, remainder -> `source_select`.
- Target partition: official test split only -> `target_assess`; target official train split never used in training/selection/assessment for that configuration.

### 3.1 Identity, Duplicate, and Overlap Audit

| Domain | Official train/test rows | Official train/test groups | Group overlap train-test | Excluded train rows | Mixed-label groups | Multi-clip groups | Exact video duplicate merged links |
|---|---:|---:|---:|---:|---:|---:|---:|
| `human` | `1,111 / 276` | `1,110 / 276` | `24` groups (`25` train rows, `24` test rows; `24` same clip IDs in both splits, same labels) | `25` | `0` | `24` | `0` extra beyond source IDs |
| `animal` | `730 / 176` | `671 / 158` | `3` source-video groups (`22` train rows, `10` test rows) | `22` | `3` | `35` | `1` exact duplicate pair merged (`door_opening_36`/`55`, both train) |
| `cartoon` | `870 / 218` | `870 / 218` | `1` group (exact duplicate video `swimming_141` train / `swimming_94` test) | `1` | `0` | `1` | `1` exact duplicate pair merged (`swimming_141`/`94`, across train/test) |

- Duplicate sample IDs within each official split: `0`; duplicate sample IDs across official train/test: `24` (`human`, all same filename/content/label), `0` (`animal`, `cartoon`).
- Exact content hashing over `6,714` CSV-referenced video/audio files: `9` duplicate-hash groups total (`2` video groups: animal train-train duplicate & cartoon train-test duplicate; `7` audio groups, 5 cross-split, 3 with conflicting labels—reflecting reused/degenerate audio tracks; all human large audio duplicates). No exact video cross-domain duplicate.
- All `3,357` unique official CSV clip files exist for both video and audio; all non-empty; all labels in `0..6`; all 7 classes present in every role of every configuration; `0` missing modality; `0` manifest-link/label errors.
- Feature-to-label identity verified against catalog: all manifest records map to feature rows with matching domain/filename/label/group-hash; `0` mismatches (`derived/feature_link_verification_v1.json`).

### 3.2 Frozen Manifest Aggregate Counts

| Config | `source_train` samples/groups | `source_select` samples/groups | `source_assess` samples/groups | `target_assess` samples/groups | Excluded source-train rows |
|---|---:|---:|---:|---:|---:|
| `HAC_LODO_AC_TO_HUMAN` | `1,103 / 1,075` | `474 / 462` | `394 / 376` | `276 / 276` | `23` |
| `HAC_LODO_HC_TO_ANIMAL` | `1,368 / 1,368` | `587 / 587` | `494 / 494` | `176 / 158` | `26` |
| `HAC_LODO_HA_TO_CARTOON` | `1,255 / 1,227` | `539 / 527` | `452 / 434` | `218 / 218` | `47` |

- All roles group-disjoint in every config (verified); `target_train_used=False`; public aggregate audit `acmmm-data/til1h-results/hac_partition_audit_v1.json`.
- Private manifest: `acmmm-data/til1h-hac/derived/partition_manifest_v1.json` (not committed).
- Class counts per role/config and per-domain 70/30 counts are in the public aggregate audit; all seven classes covered in every role.

### 3.3 Partition Limitations (Must Be Carried Forward)

1. **Development qualification, not untouched final benchmark:** domain test sets rotate between `source_assess` and `target_assess` across the 3 LODO configurations, so no HAC domain test partition is an untouched final confirmatory set.
2. **Recording independence is approximate:** group IDs cluster source-video identifiers and exact duplicate video content; re-uploads/transcodes or other shared physical recordings beyond these clusters are not guaranteed ruled out. `human`/`animal` source groups include clips from same source videos; `animal` has 3 mixed-label groups from same source video segments. Do not claim independent recording-level inference beyond documented clusters; evaluator must report limitation if source/target physical independence cannot be established.
3. **Official split overlap exclusions:** `23–47` official-train rows per config share groups with kept official-test `source_assess` and were explicitly excluded from source train/select to enforce group-disjointness; this is a documented data-hygiene exclusion, not silent sample dropping.
4. **Archive extras:** `541` archive video/audio pairs not referenced by official CSVs were extracted for inventory completeness but are not part of any frozen LODO manifest.
