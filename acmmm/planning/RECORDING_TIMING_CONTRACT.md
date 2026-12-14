# Recording timing contract — MM-2A

**Status: SOURCE-LEVEL; recording-level timing remains unverified.**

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
