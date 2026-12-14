# MM-2A.2 actual recording verification

**Date:** 2026-12-14
**Scope:** CPU inspection of one approved NATVIEW development recording only.
**Result:** PARTIAL. Files are readable and metadata are characterized, but exact EEG–volume timing and native fMRI spatial compatibility are not established. No model was loaded.

## EEG recording

The processed EEGLAB `.set` file opened with existing MNE-Python 1.12.1 without a separate `.fdt` companion. It contains 60 EEG channels, 250 Hz, 159,867 samples and 639.468 seconds. All 60 channel labels matched an available electrode-coordinate row; the electrode table contains 64 rows total. MNE reported a montage for the 60-channel file. The BIDS channel table labels all 60 as `uV`; MNE's standard in-memory unit is volts. Values were finite and no channel was constant under a numerical near-zero variance check. Raw sample values and detailed per-channel statistics are kept outside Git.

The EEG sidecar reports average reference. Its channel-level filter fields are empty; MNE header high/low-pass fields (0/125 Hz) do not document the applied preprocessing. The pinned [official NATVIEW EEG pipeline](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI/blob/a7ac63d526e13817e1031e8a910cc58b46a18ae7/eeg/natview_eeg_preprocess_pipeline.m) applies R128-triggered gradient correction, QRS/pulse correction, resampling to 250 Hz, removal of ECG/EOG channels, 0.3–50-Hz filtering, bad-channel cleaning/ASR, average reference and ICA/ICLabel. This source establishes intended processing, not per-run execution; no pipeline log was among the authorized files.

Ten EEGLAB boundary events mark discontinuities. Their clipped union is about 14.876 seconds, leaving a longest boundary-free interval of about 356.86 seconds. A nominally 600-second task therefore does not provide a continuously valid 600-second EEG series. The EEG is not concatenated across these boundaries in any analysis.

## fMRI recording

The acquired product is a readable, gzip-compressed single-file NIfTI-1 four-dimensional volume series with shape 61×73×61×288, float32 values, 3-mm spacing and TR 2.1 seconds. All stored voxels were finite. The raw BOLD JSON reports `RepetitionTime=2.1`; the optional motion file contains 288 rows and six finite columns. No brain mask or atlas series sufficient for a foundation-model input was acquired. No spatial preprocessing or atlas extraction was performed.

The product path and voxel grid suggest MNI152 3 mm, but its NIfTI qform and sform codes are both 1, which NIfTI defines as scanner-anatomical coordinates; MNI152 is code 4. The affine grid resembles the advertised space, yet the header does not encode that standard-space claim. Per NIfTI's [qform/sform recommendations](https://nifti.nimh.nih.gov/nifti-1/documentation/nifti1fields/nifti1fields_pages/qsform_brief_usage.html), spatial transform semantics must be resolved before applying standard-space atlases. Thus this is a preprocessed continuous volumetric BOLD candidate, not a verified MNI atlas input.

## Recording correspondence and timing

The provider task is simultaneous Inscapes EEG–fMRI, and the selected EEG events contain 286 `R128` events over approximately 25.34–623.32 seconds. The median inter-event interval is 2.1 seconds, but there are 286 markers for 288 fMRI volumes; two marker intervals deviate from 2.1 seconds by more than 50 ms. The official pipeline passes `R128` into FMRIB gradient correction, supporting a scanner-related interpretation, but the approved files do not establish a one-to-one event-to-volume index, dummy-volume count or initial volume offset.

The two approved `recording-trigger_physio` sidecars are byte-identical. Each has 452 rows, declares 62.5-Hz sampling and `StartTime=0`, but the explicit timestamp column spans about 606.88 seconds with median row spacing around 2.08 seconds, and the trigger value is constant. BIDS describes `SamplingFrequency`, `StartTime` and `Columns` as defining the recording sampling/time relation ([physiological recordings specification](https://bids-specification.readthedocs.io/en/stable/modality-specific-files/physiological-recordings.html)); these observed sidecars do not describe a complete uniform 62.5-Hz trigger stream. They cannot resolve the scanner/EEG offset.

Conclusion: the data products are strongly identified as the same task/session recording, but exact sample-to-volume correspondence is **UNRESOLVED**. No physiological lag was applied or estimated. No alignment or retrieval calculation was performed.

## Foundation-model compatibility

| Model | Actual recording pathway | Classification |
|---|---|---|
| CBraMod | Continuous EEG exists but is 250 Hz; official model path uses 200-Hz patches. Channel ordering/layout, resampling, unit and boundary-aware windows require explicit validation. | CONDITIONAL NATIVE PATH; no inference |
| LaBraM | Same 250-Hz input issue; NATVIEW derivative is filtered to 0.3–50 Hz per source, unlike the documented 0.1–75-Hz 200-Hz recipe. | NON-NATIVE ADAPTATION REQUIRED; no inference |
| Brain-JEPA | Requires source-defined 450 ROI series (Tian-S3-50 then Schaefer-400), exact ordering/gradient mapping and valid standard-space transform. Only a Schaefer-400 network summary is present. | BLOCKED |
| BrainLM | Requires source-defined AAL-424 and coordinates; NATVIEW spatial transform is unresolved and 200×2.1-s temporal support exceeds the longest EEG continuous segment. | BLOCKED / unsuitable as drop-in |
| Brain-OF | Requires validated ROI extraction, ordering and temporal preprocessing. | BLOCKED pending coordinate/ROI provenance |
| UBM | Requires fs_LR CIFTI with documented 91,282 grayordinate ordering; acquired file is volumetric NIfTI. | INCOMPATIBLE without substantial conversion |

These classifications are source-plus-data compatibility assessments, not native forward-pass verification. No checkpoint or model environment was acquired.

## Reproducibility and privacy

Full private paths, participant identifier, file-level hashes, exact object keys, private allowlist and detailed signal statistics remain in owner-only ACCRE storage outside Git. The public audit reports only non-identifying metadata and aggregate checks. The standalone private recording report links to the private transfer evidence by hash. One development participant has now influenced feasibility decisions and must not be described as untouched confirmation.

Source references: [MNE EEGLAB reader](https://mne.tools/1.12/generated/mne.io.read_raw_eeglab.html), [MNE raw units](https://mne.tools/1.12/generated/mne.io.Raw.html), [NIfTI transform code definitions](https://nifti.nimh.nih.gov/nifti-1/documentation/nifti1fields/nifti1fields_pages/qsform.html/document_view.html), [NATVIEW paper](https://www.nature.com/articles/s41597-023-02458-8).
