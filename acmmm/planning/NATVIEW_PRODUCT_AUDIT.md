# NATVIEW product audit — MM-2A.1

**Status: PARTIAL; no signals inspected.** Public source and catalog metadata checked 2026-12-13. No acquisition is authorized by this audit.

## Sources and release identity

- [Scientific Data paper](https://www.nature.com/articles/s41597-023-02458-8): Telesford et al. (2023), simultaneous naturalistic-viewing EEG–fMRI.
- [Official NITRC/INDI portal](https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html) lists raw and preprocessed participant archives, `subj-01` through `subj-22`. The official download guide says its CSV can be reduced to selected files before using the provided AWS script; it does not establish one-run archive granularity.
- [Official preprocessing repository](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI), current `HEAD` `a7ac63d526e13817e1031e8a910cc58b46a18ae7`. Its README requires BIDS organization and documents EEGLAB/FMRIB-plugin preprocessing for gradient and pulse artifact removal; repository source inspected via filtered no-checkout clone.
- [NEMAR release](https://www.nemar.org/dataset/nm000254), v1.0.0, DOI `10.82901/nemar.nm000254.v1.0.0`; [catalog API](https://api.nemar.org/datasets/nm000254) identifies the upstream repository `nemarDatasets/nm000254`. The NEMAR-derived release is a separate versioned product and must not be silently equated with the 2023 NITRC archives.

## Public metadata findings

The NEMAR page reports 22 participants, 64-channel acquisition, three sessions and tasks including `dme`, `dmh`, `inscapes`, `monkey1`, `monkey2`, `monkey5`, `peer`, and `tp`. Its catalog API gives raw EEG sampling frequency 5000 Hz and FCz reference, and reports 8,696 files / 274,868,366,536 bytes. The webpage rounds the release to 255.9 GB (GiB-like display), so the exact byte count is taken from the API response, not the rounded card.

The release page allows subject/session/task/run/datatype filtering through NEMAR CLI, and file-level `get`; the provider also documents a Zarr index and window slicing. However, the current catalog reports `license: null`, so research reuse terms are not verified. Its API metadata also reports 942 recordings but only 471 measured and 471 unavailable/`companion_missing` Zarr entries, despite other status fields suggesting the Zarr conversion is ready. This inconsistency prevents treating every EEG/fMRI run as a verified pair.

NEMAR’s updated public README notes that the older INDI preprocessed EEG `preproc_data` is not a continuous copy: it has an unlogged initial crop and EEGLAB boundary events for removed stretches; timing markers can be more reliable than cumulative boundary durations. This is a warning about that derivative, not proof that every NEMAR v1.0.0 file has the same processing.

## Native and acquisition implications

- The public run-level selection path is promising, but exact paired file manifests, fMRI spatial derivatives, source timing, license and per-run sizes remain unresolved.
- The official preprocessing scripts support an artifact-corrected EEG route but require MATLAB/EEGLAB/FMRIB tooling not present in the inspected environment. This is unnecessary only if a suitable authorized derivative is confirmed.
- The current environment lacks `aws`, `datalad`, `nibabel`, `nilearn`, `zarr`, `pyedflib`, `mne_bids`, and separate NIfTI/CIFTI command-line tools. `curl`, `tar`, `unzip`, `7z`, `pigz`, Python, NumPy, SciPy, MNE, h5py and pandas are present. No packages were installed.
- NEMAR’s latest release is not selected for acquisition while licensing and paired Zarr/run availability remain unresolved. NATVIEW remains a conditional fallback, not a qualified confirmation cohort.
