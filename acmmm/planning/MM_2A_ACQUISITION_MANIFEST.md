# MM-2A public-safe acquisition manifest

**Proposal only. No payload downloaded, no signal header inspected, and no participant-level manifest committed.** Exact subject and object keys, per-object ETags/Last-Modified, and source-list hashes are in an owner-only private JSON allowlist outside the repository worktree.

## Selected metadata-only candidate

Original provider: [NATVIEW NITRC/INDI](https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html), S3 bucket prefix `s3://fcp-indi/data/Projects/NATVIEW_EEGFMRI/`. The selection rule is the first lexicographic public manifest entry with a complete session-01/task-inscapes matched 600-second EEG/fMRI product set plus scanner timing sidecars. Selection used metadata, not signal content or model performance. The candidate is technical-development only.

## Core exact products (subject token redacted)

| Product path below provider prefix | Bytes | Purpose |
|---|---:|---|
| `preproc_data/{subject}/ses-01/eeg/{subject}_ses-01_task-inscapes_eeg.set` | 41,484,056 | Processed EEG recording candidate |
| matching `{subject}_ses-01_task-inscapes_eeg.json` | 553 | EEG acquisition/preprocessing metadata |
| matching `{subject}_ses-01_task-inscapes_channels.tsv` | 2,670 | Channel descriptions |
| matching `{subject}_ses-01_task-inscapes_events.tsv` | 67,074 | Event/time metadata |
| `preproc_data/{subject}/ses-01/func/{subject}_ses-01_task-inscapes_bold/func_preproc/func_pp_nofilt_sm0.mni152.3mm.nii.gz` | 86,591,107 | Preprocessed 3-mm MNI152 volumetric BOLD candidate |
| `raw_data/{subject}/ses-01/func/{subject}_ses-01_task-inscapes_bold.json` | 1,910 | fMRI acquisition metadata |
| matching raw EEG `recording-trigger_physio.json` + `.tsv.gz` | 1,639 | EEG-side scanner/physiology markers |
| matching raw fMRI `recording-trigger_physio.json` + `.tsv.gz` | 1,639 | fMRI-side scanner/physiology markers |
| **Core total (10 objects)** | **128,150,648** | **0.1282 GB decimal** |

The core objects each had provider `Content-Length`, ETag and Last-Modified metadata in the private allowlist. Multipart ETags are not cryptographic checksums; no provider SHA-256 for these objects was established. Source CSV manifest SHA-256 fingerprints are private. On a later authorized acquisition, verify each downloaded byte count and record a local SHA-256; that local hash establishes local identity only.

## Optional QC and comparison products

| Product class | Bytes |
|---|---:|
| Session electrodes TSV and JSON | 4,036 |
| Task events JSON and channels JSON | 2,381 |
| Session scans TSV | 502 |
| fMRI nuisance `func_mcdt.1D` | 12,721 |
| Schaefer-400 seven-network BOLD ROI TSV | 949,906 |
| **Optional total (7 objects)** | **969,546** |
| **Core plus optional (17 objects)** | **129,120,194** |

The Schaefer-400 TSV alone does not satisfy Brain-JEPA's Tian-S3-50 plus Schaefer-400 input. The manifest excludes T1 anatomy, all other runs, raw EEG/BOLD payloads, videos/stimuli, whole-subject archives, atlas downloads and all checkpoints.

## Footprint and caps

- Proposed payload: 128,150,648 bytes core, or 129,120,194 bytes with all optional QC; both below 20,000,000,000 bytes.
- Files are individually addressed BIDS-style objects, not an archive, so no extraction expansion is expected. Preserve `.nii.gz` compressed.
- Proposed maximum for staging plus one verification copy: 258,240,388 bytes, plus filesystem allocation overhead; this is a planning margin. Group quota is separately verified in `NATVIEW_ACQUISITION_CONTRACT.md`; the dedicated child destination is not yet created.
- The 50 GB cap is not the limiting factor. Read-only `accre_storage` reports group storage usage/quota/limit of 24.0/25.5/25.9 TiB (last updated 2026-12-13); the existing project directory is writable under the group PanFS `/data` storage. A dedicated owner-only child destination must be created after external permissions and the fresh receipt pass. The current ACCRE gateway has working HTTPS metadata access and `curl`/`wget` installed. No signal transfer has occurred.

No dataset payload may be transferred until the approved scope exception's provider registration/terms and applicable institutional determination are confirmed, the exact destination is prepared, current provider metadata are revalidated, and a fresh private receipt validates the exact 17-object allowlist.
