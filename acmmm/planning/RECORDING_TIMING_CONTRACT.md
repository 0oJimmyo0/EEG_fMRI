# Recording timing contract — MM-2A

**Status: recording inspected; exact EEG-volume map remains unresolved.**

## Terms

- **Acquisition synchronization:** mapping scanner acquisition time/volume triggers to EEG samples and stimulus markers.
- **Physiological delay:** the relationship between neural activity and delayed, temporally integrated BOLD response.
- **Encoder support:** samples each pretrained representation can depend on through input window, patching, attention, and pooling.
- **Dataset shift:** any timestamp reassignment or actual array shift already made during preprocessing.

These are separate. A documented 4-second BOLD lag is not scanner-clock synchronization, nor does a model’s 5-second input offset prove the dataset has no prior shift.

## Source facts and unresolved fields

| Dataset | Reported source facts | Must verify on authorized actual recording |
|---|---|---|
| CineBrain | Paper: simultaneous EEG/fMRI; EEG 1000 Hz; fMRI TR 0.8 s; five fMRI volumes and five EEG segments per four-second clip; paper reports fMRI lag handling of 4 s. | EEG sample-to-volume offset; clock drift; exact trigger logs; dummy volumes; first sample/volume timestamps; clip/run boundaries; whether preprocessing shifted arrays or only labels; lag direction/sign; whether HF and CIFTI releases apply the same transform. |
| NATVIEW | BIDS source and scanner markers; NEMAR metadata reports raw EEG 5000 Hz and FCz reference. Public README notes marker/boundary complications in one older preprocessed EEG product. | Exact session/task/run pair; initial discarded volumes; `R128`/`S 1`/other event times; boundary duration and missing stretches; run-specific TR; clock drift; whether any fMRI/EEG derivative already shifted. |

## No-shift rule

Do not shift or lag-correct any signal until the exact release preprocessing and event timing are verified. Preserve original acquisition timestamps and report any release-level transformation separately. A future diagnostic must predeclare lag sign, candidate support, and calibration-only selection. Similarity maximization on evaluation signals is prohibited.

## NATVIEW actual recording evidence (MM-2A.2)

- The inspected EEG event table contains 286 `R128` events spanning about 25.34–623.32 s. The median inter-event interval is 2.1 s; 283 of 285 intervals are within 50 ms of 2.1 s, with two outliers. The official NATVIEW preprocessing code at `a7ac63d526e13817e1031e8a910cc58b46a18ae7` passes `R128` to the FMRIB gradient-correction routine. This supports interpreting `R128` as a scanner-related marker, but does not prove exact one-to-one correspondence to every volume in this derivative.
- The fMRI NIfTI has 288 timepoints, TR 2.1 s, and 288 corresponding rows in the six-column motion file. There are two more fMRI volumes than EEG `R128` events. No dummy-volume count, omitted-volume mapping, or explicit per-volume acquisition timestamp was in the approved files. The BOLD sidecar is acquisition metadata, not a volume-onset schedule.
- Ten EEG boundary annotations indicate data interruptions; their clipped interval union is 14.876 s. The longest boundary-free interval is 356.86 s. Thus a 600-second nominal task does not provide 600 seconds of continuous EEG support in this derivative.
- Each scanner-trigger physio TSV has 452 rows and metadata `SamplingFrequency=62.5`, `StartTime=0`; its explicit time column spans about 606.88 s with median spacing 2.08 s, while the trigger channel is constant and the two files are byte-identical. BIDS specifies `StartTime` relative to the first sample of the corresponding neural acquisition and a single sampling frequency for the rows; the observed timestamp spacing and count do not support interpreting these as complete uniform-rate trigger recordings. They were not used to fabricate a clock map.
- The available evidence supports same-session/task simultaneous acquisition at the dataset/run level, but exact volume-to-EEG correspondence and initial-volume handling remain **UNRESOLVED**. No physiological lag was applied or estimated, and no data shift was made.

Relevant source: [official NATVIEW preprocessing source](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI/blob/a7ac63d526e13817e1031e8a910cc58b46a18ae7/eeg/natview_eeg_preprocess_pipeline.m) and [BIDS physiological-recording specification](https://bids-specification.readthedocs.io/en/stable/modality-specific-files/physiological-recordings.html).
