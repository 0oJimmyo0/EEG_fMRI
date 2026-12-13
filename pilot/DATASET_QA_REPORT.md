# NeuroBOLT primary cohort dataset QA — P0

Status: **passed for the authorized train/development cohort, with QC flags reported below**. This report was generated before P0 model scoring. All signal-derived QC values use only the 15 training scans and six development scans in the existing NeuroBOLT release. The five test participants/eight test scans were excluded before file reads and remain locked.

## Cohort and provenance

The verified release is NeuroBOLT dataset revision `dcec0d2c7fb2e8902b54f5b0245e847667937ea4` (Apache-2.0). The official NeuroBOLT source is commit `b51b966516a9b0c0a87e6ee6a7b997101a443394`. The private P0 manifest records the participant/scan allowlist, four grouped folds, per-file source and cache hashes, code hashes, and configuration hash. Every one of the 63 permitted EEG set/data and DiFuMo source files matched the SHA-256 in the release metadata. The existing independent audit also verified the split and all 21 context/LaBraM cache hashes.

| Role | Participants | Scans | Aligned windows | Window exposure at TR 2.1 s |
|---|---:|---:|---:|---:|
| Training | 12 | 15 | 8,505 | 297.68 min |
| Development | 5 | 6 | 3,402 | 119.07 min |

Roles are participant-disjoint. Each scan has 575 source scanner events and 575 BOLD rows; 567 events per scan have a full 16-second EEG history and are retained. Trigger spacing is 420 samples at 200 Hz (2.1 s), within the established two-sample tolerance. The 21 scans have a common 26-channel order and 64-ROI label order. All target arrays are finite, shape `(567, 64)`, and have no constant/near-constant ROI. Source arrays, frame indices, trigger indices and cached BOLD values matched exactly on every permitted scan.

## Preprocessing and target definitions

The official raw loader in `NeuroBOLT/dataset_maker/get_datasets.py` reads the EEGLAB source and the paired DiFuMo pickle. The EEG source rate is 250 Hz in all scans; it is resampled to 200 Hz, the same 26 scalp channels are selected in the locked order, and scanner events are read from `R149`. Inputs are converted to microvolts, passed through the upstream 0.5 Hz high-pass and 16-second epoch-centering path, then divided by 100 exactly once for the neural encoders. The prior all-scan comparison to the authors' `preproc.epoching_seq2one` implementation had maximum absolute difference `0.000601 µV`.

P0's **release-direct** target is the 64-ROI array read from each checksum-verified release pickle. It is not raw BOLD acquired from the scanner: the stored release target already has scan-level SD near 1 (training scan range 0.9965–1.0045; development 0.9793–1.0050) and median ROI absolute-amplitude q95 near 1.97. P0 uses those arrays as stored and does not apply another target normalization or filter.

The separate paper-native target path in the authors' loader selects the ROI, applies a fifth-order zero-phase low-pass at 0.15 Hz, then calls `normalize_data`: subtract each run/ROI's temporal mean and divide by that run/ROI's 95th-percentile absolute centered amplitude plus `1e-8`. This is an additional retrospective per-run transform. It is **not** the P0 target and its results must remain a separate sensitivity protocol. It also uses each evaluated run's own target statistics, so it is not available for causal online prediction.

## Signal quality and annotations

Across the training scans, the median of channel RMS values ranges from 23.6 to 47.9 µV (scan median 39.1 µV); development ranges from 31.4 to 51.8 µV (median 39.7 µV). No channel-by-one-second segment was flat by the exact-zero-range QC check. Adjacent repeated samples are at most `6.4e-7` of samples after resampling. Samples above 500 µV are rare (maximum fraction per scan: `1.49e-4` training, `4.32e-4` development). One permitted training scan contains a brief, approximately 5.05 mV excursion at the start of its record; the private plot shows it. This is retained and flagged for interpretation; no score-driven or post-hoc sample exclusion was made. Amplitude thresholds here are descriptive QC summaries, not trained-model criteria.

Each scan carries one literal `boundary` annotation (21 total); its onset/duration intervals overlap 281 training and 132 development windows. MNE annotations represent time spans by onset and duration; annotation-aware rejection is keyed to descriptions beginning with `BAD`/`bad`. These labels are `boundary`, and the authors' epoching implementation does not reject them. We therefore preserve the original 567-window coverage and record boundary-overlap counts instead of silently changing the training/evaluation sample set. See the [MNE annotation documentation](https://mne.tools/stable/auto_tutorials/raw/30_annotate_raw.html).

All 64 BOLD ROIs have nonzero temporal variance. The median across scans of the per-ROI q95 absolute amplitude is 1.9715 for training and 1.9669 for development. The release contains no synchronized EOG/ECG, head-motion traces or physiological regressors in the selected 26-channel arrays; residual gradient/ballistocardiographic and motion contamination cannot be independently quantified from these files. These are limitations, not grounds for development-scan exclusion.

De-identified EEG examples, scanner-interval overlays, BOLD time courses and scan-level QC plots are saved privately at `.work/runs/primary-cohort-p0/qa-overview-private.png`. Private scan-level checksums and measurements are in `.work/runs/primary-cohort-p0/`; they are not committed.

## Decision

No release-checksum, role-disjointness, channel/ROI-order, frame/trigger, finite-value or cache-provenance blocker was found. P0 may proceed with the fixed release-direct cohort and all 567 aligned windows per scan. Preserve the brief large EEG excursion and boundary annotations in the report and artifacts; do not exclude windows based on development outcomes. This QA does not unlock the test cohort or authorize later-stage experiments.
