# MM-2A public acquisition manifest (proposal only)

**No files acquired.** This public-safe metadata manifest deliberately uses a subject placeholder and omits participant-level identifiers/checksums. It is not a download allowlist or permission receipt.

## CineBrain minimum candidate

Provider: [Hugging Face dataset](https://huggingface.co/datasets/Fudan-fMRI/CineBrain), repository listing revision `bb3afbd08cb391445aa8cc92e6b3c72f4645945b`, dataset card tagged Apache-2.0.

| Provider path pattern | Listed bytes for one example participant | Purpose | State |
|---|---:|---|---|
| `sub-<subject>/EEG_preprocessed_data.tar` | 11,952,926,720 | Candidate EEG product | Not downloaded; archive members/continuity unknown |
| `sub-<subject>/fMRI_preprocessed_data.tar` | 4,119,562,240 | Candidate fMRI product | Not downloaded; archive members/space/lag unknown |
| **Pair total** | **16,072,488,960** | Minimum participant-level pair by provider listing | Below 20 GB transfer cap; extracted/temporary size unverified |
| `sub-<subject>/fMRI_raw_data.tar` | 20,691,783,680 | Not required for the first candidate | Excluded; would exceed cap when paired with EEG archive |
| `sub-<subject>/fMRI_CIFTI` product | Unknown | Possible UBM input | Separate ModelScope listing inaccessible in this audit; no size, revision, or license verified |

The archive paths are participant-level, not run-level. Do not fetch both preprocessed TARs until permission conflict, exact product manifest, safe member listing, CIFTI pathway and project quota pass. Provider LFS metadata exposes per-file SHA-256 OIDs; the exact participant-level OIDs are intentionally not stored in this tracked document. No local hash exists because no payload was acquired.

## NATVIEW / NEMAR alternative

NEMAR v1.0.0 has a public file-selection mechanism by subject/session/task/run/datatype, but a current exact matched-run file allowlist, sizes and license receipt were not established. Its catalog license field is null. No download manifest is approved or generated. NITRC’s official CSV can be filtered, but available portal metadata points to participant archives and does not itself prove a one-run extraction path.

## Storage and transfer

`df` showed 1.9 PB free on the shared PanFS mount, but that is filesystem-wide capacity. `quota -s` returned no quota record and `lfs` is unavailable; the project/user 50 GB quota is therefore **unverified**. The current shell is `gw01.vm.accre.vu`, and public Git/HF metadata requests succeeded, but an approved data-transfer-node policy was not verified. No data-transfer test was attempted.
