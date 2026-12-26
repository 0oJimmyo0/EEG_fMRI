# P7-A1a — Bounded Payload Acquisition Report

Status: **verified PASS for exact frozen allowlist; public-safe report.** Stage P7-A1a is complete with final scientific/technical decision **`TECHNICAL_NO_GO`** (see `P7A1A_SCIENTIFIC_DECISION.md`). This report contains only aggregate public-safe acquisition facts: no participant identifiers, object-specific private paths, private allowlist hashes, raw signals or per-object private checksums.

## 1. Pinned dataset identity and selection

- **Dataset:** OpenNeuro `ds003768`, snapshot tag `1.0.13`, snapshot commit `a3b1ccbc491ab764618bda8611311eb710ebbe38`, DOI `10.18112/openneuro.ds003768.v1.0.13`, license **CC0**.
- **Deterministic metadata-only selection:** from the 33 sorted pinned-manifest participant IDs, ascending `SHA-256("p7a1a-pilot|20261220|" + participant_id)`, first three distinct participants; one `rest run-1` per participant. No neural signal, preprocessing metric, prediction or outcome entered selection. Public pseudonymous codes are `pilot_A`, `pilot_B`, `pilot_C`.
- **Exposure role:** all three selected participants are **technical-pilot exposed** and **permanently ineligible for untouched external evaluation**; they may later be considered for a training core only under frozen eligibility rules. Identifiers remain private and are not committed.

## 2. Exact allowlist and verification result

| Item | Contract | Measured/verified |
|---|---|---|
| Allowlist objects | 31 (3 participants × 9 + 4 root metadata) | 31/31 present, exact set match |
| Payload bytes | 836,738,141 B decimal | 836,738,141 B decimal (0.837 GB; cap 2,000,000,000 B) |
| Per-participant objects | rest `.eeg/.vhdr/.vmrk`, BOLD `.nii.gz/.json`, T1w `.nii.gz/.json`, fieldmap `.nii/.json` | exact allowlist only |
| Root metadata | README, CHANGES, dataset_description.json, task-rest_eeg.json | exact allowlist only |
| Pre-transfer provider verification | pinned identity, exact path, size, single pinned URL | PASS 31/31 |
| Post-transfer verification | size + checksum per object, exact allowlist re-scan | PASS 31/31 |
| Transfer elapsed | measured wall time | 21.03 s |
| Excluded data | sleep runs, eye-tracking, `sourcedata/fMRI_processed_file_1` (217 GB), unrelated participants, full derivatives, 436-object cohort, checkpoints | none acquired or opened |

Private allowlist/freeze/acquisition receipts were created before transfer and remain outside Git. Frozen pre-payload protocol/config/source-audit bytes were preserved; their public hashes are recorded in `P7A1A_SOURCE_MANIFEST.json`. Independent verification re-read all 31 raw objects and freshly recomputed sizes and MD5/SHA-256 against the private frozen allowlist: PASS.

## 3. Storage/quota note

The pre-acquisition read-only quota snapshot recorded in the private freeze receipt showed home `52.7G/186.3G soft/232.8G hard`, `298,864` files, group `/data/neurogroup` `24.2T/25.5T quota/25.9T limit` (last reported `2026-12-19 20:43:10`), and global panfs `4.0/5.8 PiB (69%)`. Raw allowlisted payload occupies 836,738,141 B apparent. No unrelated active jobs were touched. Full measured storage/CPU/GPU ledger is in `P7A1A_RESOURCE_LEDGER.md`.
