# NATVIEW product audit — MM-2A.1

**Status: PARTIAL; no signals or signal headers inspected.** Public source, file-list and object-HEAD metadata checked 2026-12-13. No acquisition is authorized by this audit.

## Sources and release identity

- [Scientific Data paper](https://www.nature.com/articles/s41597-023-02458-8): Telesford et al. (2023), simultaneous naturalistic-viewing EEG–fMRI.
- [Official NITRC/INDI portal](https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html) lists raw and preprocessed products for 22 participants. The official download guide says its CSV can be reduced to selected files before using the provided AWS script; it does not establish one-run archive granularity.
- [Official preprocessing repository](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI), current `HEAD` `a7ac63d526e13817e1031e8a910cc58b46a18ae7`. Its README requires BIDS organization and documents EEGLAB/FMRIB-plugin preprocessing for gradient and pulse artifact removal; repository source inspected via filtered no-checkout clone.
- [NEMAR release](https://www.nemar.org/dataset/nm000254), v1.0.0, DOI `10.82901/nemar.nm000254.v1.0.0`; [catalog API](https://api.nemar.org/datasets/nm000254) identifies the upstream repository `nemarDatasets/nm000254`. The NEMAR-derived release is a separate versioned product and must not be silently equated with the 2023 NITRC archives.

## Public metadata findings

The NEMAR page reports 22 participants, 64-channel acquisition, three sessions and tasks including `dme`, `dmh`, `inscapes`, `monkey1`, `monkey2`, `monkey5`, `peer`, and `tp`. Its catalog API gives raw EEG sampling frequency 5000 Hz and FCz reference, and reports 8,696 files / 274,868,366,536 bytes. The webpage rounds the release to 255.9 GB (GiB-like display), so the exact byte count is taken from the API response, not the rounded card.

The release page allows subject/session/task/run/datatype filtering through NEMAR CLI, and file-level `get`; the provider also documents a Zarr index and window slicing. However, the current catalog reports `license: null`, so research reuse terms are not verified. Its API metadata also reports 942 recordings but only 471 measured and 471 unavailable/`companion_missing` Zarr entries, despite other status fields suggesting the Zarr conversion is ready. This inconsistency prevents treating every EEG/fMRI run as a verified pair.

NEMAR’s updated public README notes that the older INDI preprocessed EEG `preproc_data` is not a continuous copy: it has an unlogged initial crop and EEGLAB boundary events for removed stretches; timing markers can be more reliable than cumulative boundary durations. This is a warning about that derivative, not proof that every NEMAR v1.0.0 file has the same processing.

## MM-2R update: original provider and rights

The [original NITRC/INDI dataset page](https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html) says the release contains raw and preprocessed data, that 22 participants gave explicit consent for open-science sharing, and that data and code are shared under CC BY 4.0. The [central FCP/INDI access statement](https://fcon_1000.projects.nitrc.org/) separately says individuals must register on NITRC to access INDI and describes unrestricted use for noncommercial purposes after registration. Treat NITRC registration and noncommercial scope as required gates. Public S3 access without AWS keys is a transport fact, not a substitute for registration or permission. No dataset-specific signed DUA/application was found in the pages reviewed; confirm institutional registration/use before downloading. Do not infer unrestricted redistribution from public access. The naturalistic movie files have separate third-party copyright concerns and are excluded.

The [original per-file instructions](https://fcon_1000.projects.nitrc.org/indi/retro/NAT_VIEW/Instructions_Download_Neuroimaging_EEGFMRI_NATVIEW.pdf) point to raw and processed CSV manifests and explicitly allow selecting only desired rows. The published file index lists `raw_file_list.csv` and `processed_file_list.csv`; metadata-only downloads were inspected and source-manifest hashes recorded privately. Exact `HEAD` metadata for a deterministic candidate Inscapes run established a 10-object core allowlist of 128,150,648 bytes and a 17-object core-plus-QC allowlist of 129,120,194 bytes. Full subject identifiers, S3 keys, ETags and manifest hashes remain in the private owner-only allowlist and are excluded from Git. No S3 object body, archive member or signal header was read. ETags are not assumed to be cryptographic checksums.

The official data statement says CC BY 4.0 for data and code; the separate [official preprocessing repository](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI) at `a7ac63d526e13817e1031e8a910cc58b46a18ae7` has a CC BY-SA 4.0 license file. Keep data reuse and code reuse terms separate. The mismatch between those license notices is not a finding that data reuse is prohibited; it is a reason to retain the exact source-specific terms.

The original download guide documents the official bash/AWS CLI route and says no AWS keys are needed. It also offers a firewall workaround that disables TLS certificate validation; this project will not use that workaround. Current ACCRE shell is `gw01.vm.accre.vu`, public metadata access succeeded, but `aws` is absent, no approved transfer-node status was established and `quota -s` provided no user/project quota. These are pre-transfer blockers.

## MM-2R native and acquisition implications

- The original provider supports row-filtered individual-object acquisition and an exact metadata-only paired run manifest; this supersedes the earlier claim that only an unqualified participant archive path was available. Actual signals, continuity, timing, fMRI headers and lag convention remain uninspected.
- The proposed fMRI derivative is MNI152 3-mm volumetric BOLD with a Schaefer-400 ROI sidecar. It does not provide Brain-JEPA's additional Tian-S3-50 regions or establish the model's 450-region order. Atlas extraction and model-native normalization remain unverified.
- The official preprocessing scripts support an artifact-corrected EEG route but require MATLAB/EEGLAB/FMRIB tooling not present in the inspected environment. This is unnecessary only if a suitable authorized derivative is confirmed.
- The current environment lacks `aws`, `datalad`, `nibabel`, `nilearn`, `zarr`, `pyedflib`, `mne_bids`, and separate NIfTI/CIFTI command-line tools. `curl`, `tar`, `unzip`, `7z`, `pigz`, Python, NumPy, SciPy, MNE, h5py and pandas are present. No packages were installed.
- The NEMAR-derived catalog remains a separate release; its `license: null` field is not used to override the original provider's statements. NATVIEW is now the preferred *technical acquisition candidate* if repository authorization, registration, transfer-host and quota gates pass; it is not yet a qualified confirmation cohort or final primary paper dataset.
