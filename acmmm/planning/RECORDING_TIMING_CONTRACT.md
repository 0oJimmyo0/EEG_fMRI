# Recording timing contract — MM-2D

**Status: source-supported retained-volume event map reconstructed; run-specific dummy-volume provenance remains conditional.** The private row-level map and file identities remain outside Git.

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

## NATVIEW actual recording evidence (MM-2D)

The previous MM-2A.2 interpretation is superseded where the original EEGLAB event provenance is available. The acquired `.set` retains `urevent` entries that MNE's current `event` table alone did not expose. Across removed intervals, the original-event table contains 288 `R128` events at regular 2.1-s spacing; the BOLD derivative contains 288 volumes at TR 2.1 s. The original NATVIEW EEG pipeline passes `R128` to FMRIB gradient-artifact correction, and the paper describes scanner-trigger synchronization. Together, this supports an ordinal one-to-one mapping of the 288 retained event sequence to output volume indices 0–287. It is a source-consistent mapping, not proof from a run-specific preprocessing log of the initial-volume setting.

The processed EEG retains 286 of those 288 markers as sample-linked events. Two original markers lie inside EEGLAB removed intervals. For 1,906 retained event links, adding the durations of preceding `boundary` events reconstructs the corresponding original `urevent` latency with maximum residual below 1e-9 s. Ten removed intervals total 18.12 s. The longest uninterrupted acquired EEG segment is **358.168 s**, correcting the prior 356.86-s estimate (which incorrectly subtracted initial-boundary duration from a continuous segment). Keep the two gap-contained trigger times in the private timeline; they do not represent measured EEG samples.

The provider paper reports removal of five initial fMRI volumes and the official CCS script accepts `ndvols` and drops that many volumes. However, the authorized files contain neither a run-specific invocation/log with `ndvols=5` nor explicit volume onset sidecars. The 288-marker/288-output-volume count and spacing support mapping the retained derivative to the observed trigger sequence without subtracting five. Do **not** subtract five markers or shift this sequence. The statement “five initial volumes removed” is a paper-level protocol fact, not independently verified for this exact run. The relationship to any scanner dummy volumes before the first recorded task marker remains a bounded uncertainty.

Accordingly, the reconstructed map is suitable as a documented *candidate retained-volume timeline* for a future bounded single-context smoke after its acquisition authority and spatial inputs are addressed. It does not establish full-run continuous EEG correspondence: the two gap-contained volumes lack EEG samples, and eligible contexts must avoid them and all boundaries. Do not use signal similarity to resolve an offset or physiological delay.

The original source reports the scanner trigger at each TR onset; the original preprocessing pipeline takes `R128` as its gradient-artifact trigger. Scanner-clock correspondence and hemodynamic delay are distinct. No HRF/physiological lag was estimated or applied, and no signal was shifted.

Sources: [NATVIEW paper](https://www.nature.com/articles/s41597-023-02458-8); [pinned official preprocessing source](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI/tree/a7ac63d526e13817e1031e8a910cc58b46a18ae7); [EEGLAB event and boundary semantics](https://eeglab.org/tutorials/ConceptsGuide/Data_Structures.html); [BIDS physiological-recording specification](https://bids-specification.readthedocs.io/en/stable/modality-specific-files/physiological-recordings.html).

## MM-2T source reconciliation (2026-12-14)

The permitted review of the existing 17-file recording and official source did not find a run-specific CCS invocation, raw BOLD volume count, or explicit discarded-volume sidecar. The public BOLD sidecar states TR=2.1 s and task=Inscapes but has no `NumberOfVolumesDiscardedByScanner` or `VolumeTiming`. The processed run has 288 BOLD volumes; the original EEGLAB provenance has 288 regular R128 triggers, including two whose EEG samples fall inside removed intervals. The source’s 2.1-s trigger definition supports a trigger-index correspondence, but the precise raw-to-derivative starting index is not proven for this run.

The remaining uncertainty is finite and source-supported:

| Convention | Proposed mapping for a future sensitivity analysis | Status |
|---|---|---|
| C0: no initial volume drop | retained BOLD volume `j` maps to observed R128 ordinal `j` | Consistent with the pinned wrapper default `numDropping=0`; run-specific invocation is unknown. |
| C5: five initial volumes dropped | retained BOLD volume `j` maps to observed R128 ordinal `j+5`, only where that trigger exists | Consistent with the paper-level five-volume discard; the run-specific invocation and marker coverage are unknown. |

These are not competing offsets to tune. Any future paired result must report both mappings, use each convention’s eligible pairs, and must not select the better result. For C5, do not extrapolate beyond observed triggers; trailing BOLD volumes without a mapped observed trigger are excluded. Under either mapping, retain the original EEG gaps: a 20-frame SwiFT input uses its full 42-s acquisition support, and any EEG input window touching a removed interval is ineligible. The private timeline arithmetic yields 226 C0 and 222 C5 rolling 20-frame starts before nonoverlap restriction, and at most 13 disjoint full-context candidates under each convention on this one run. This is support arithmetic only; no model output, cross-modal score, retrieval metric, or lag was computed.

**MM-2T decision: B — bounded timing uncertainty.** Gate B is not declared fully qualified. A prespecified C0/C5 sensitivity protocol is the smallest defensible path forward; an author clarification could narrow the convention but is not required to proceed under the sensitivity set if that set is explicitly accepted in a later stage authorization. Do not use representation similarity to resolve it.

### MM-3A candidate timing contract (proposal only)

Use each participant/run’s scanner trigger events and BOLD volume sequence to form C0 and C5 mappings independently. Freeze the mapping rules before reading evaluation outcomes. Use only pairs whose complete EEG and fMRI encoder supports lie within one continuous interval and whose trigger correspondence is observed. Use identical windows, candidate galleries, participants and model outputs wherever both conventions permit. Report gallery size and excluded windows separately for C0 and C5. Treat the two event markers inside removed EEG intervals as unavailable EEG observations. Do not apply a physiological HRF correction in this synchronization step; physiological delay is a separate prespecified RQ2 factor. A future timing-pipeline receipt must bind each participant’s run-specific event map and all exclusions before inference or scoring.
# MM-2B gate interpretation

**Gate A (independent model qualification):** CBraMod's one-modality EEG input and frozen forward were verified in `../audits/MM_2B_EEG_VERIFICATION_REPORT.md`; this requires a valid EEG interval and does not rely on fMRI start-time correspondence.

**Gate B (synchronized representation alignment): BLOCKED.** The prior reconstruction supports 288 original R128 event ordinals corresponding in sequence to 288 retained BOLD volumes; two markers lie within EEG intervals removed during processing. The run-specific initial-volume discard invocation is unavailable. Preserve the conditional ordinal mapping and unresolved time origin. Do not infer or tune physiological lag from either raw signals or model representations. No crossmodal comparison, retrieval or alignment occurred in MM-2B.
# MM-2F timing-gate note (2026-12-14)

The existing 288-marker/288-volume source-consistent ordinal mapping remains conditional on run-specific dummy-volume history. This remains a hard stop for paired alignment, lag search and retrieval. The independent Brain-JEPA fMRI Gate A may use one deterministic fMRI-only 160-frame interval without claiming any EEG acquisition-start correspondence. No cross-modal result may be computed under MM-2F.
