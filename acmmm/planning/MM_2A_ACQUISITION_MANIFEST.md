# MM-2A public-safe acquisition manifest

**Acquisition complete (2026-12-14).** The exact approved 17-object allowlist was acquired; no participant-level manifest, object keys, source-list hashes or local paths are committed. Private local SHA-256 and provider object metadata are retained in the owner-only acquisition record outside Git.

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

## Original pre-acquisition footprint estimate

- The initial estimate was 128,150,648 bytes for the core or 129,120,194 bytes with optional QC; the approved optional-QC-inclusive 17-file allowlist was subsequently acquired at exactly 129,120,194 bytes.
- Files are individually addressed BIDS-style objects, not an archive, so no extraction expansion is expected. Preserve `.nii.gz` compressed.
- The initial staging estimate was at most 258,240,388 bytes plus filesystem allocation overhead. The actual files remain compressed in owner-only persistent project storage outside Git. Fresh receipt, destination permission, quota and transfer outcomes are recorded in `MM_2A_ACQUISITION_VERIFICATION.md`.

## Actual transfer and storage outcome

- Researcher confirmed active NITRC/INDI registration and noncommercial academic research use. The current repository scope authorizes only this one run and exact 17 objects. No separate institutional approval requirement was found in governing repository policy; the researcher stated there is no IRB concern.
- All 17 object identities were rechecked by HTTPS HEAD against the existing private manifest (size, ETag and Last-Modified matched), and the fresh private pre-transfer receipt passed before GET.
- Exact-object HTTPS through the official public S3 virtual-hosted endpoint was used with verified TLS. AWS CLI was unavailable; no package/module workaround was attempted. The direct HTTPS GET succeeded on an allowlisted metadata sidecar before the full transfer.
- Acquired bytes: **129,120,194**; exact 17-file set verified by expected path, byte count and locally recorded SHA-256. No provider cryptographic SHA-256 was available; local SHA-256 verifies local file identity only.
- Files are stored in owner-only persistent ACCRE project storage outside all Git worktrees. The NIfTI remained compressed; no extraction occurred. Observed additional storage is the file payload plus filesystem allocation, within the 50 GB cap.
- No other participant, run, dataset, stimulus, atlas or checkpoint was acquired. GPU-hours and Slurm jobs: zero.

See `MM_2A_ACQUISITION_VERIFICATION.md` and `MM_2A_RECORDING_VERIFICATION.md` for source, timing and methodological limitations.
