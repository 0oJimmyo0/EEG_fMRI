# MULTI-CLARID (ds005795 v1.0.0) — Independent EEG–BOLD Synchronization Audit

**Stage:** ICME-R9 Task 1 (methodology audit only)
**Status:** **SYNCHRONIZATION GATE FAILED — scientifically indefensible as released**
**Decision:** `TASK1_SYNCHRONIZATION_INDEFENSIBLE_STOP_MULTI_EXPANSION`. Task 2 external protocol freeze and Task 3 selective cohort acquisition/preparation are **SKIPPED**. No new MULTI-CLARID payload, participant acquisition, preprocessing, predictive fitting or offset selection was performed.

Source evidence: existing R2A technical-pilot artifacts only (three exposed pilots `multiclarid_pilot_A/B/C`, public aliases), their BIDS metadata/sidecars, `events.tsv`, BrainVision `.vhdr/.vmrk/.eeg` headers/sizes, `scans.tsv`, `physio.json` and `*_physio.tsv.gz`; audited by `r9_multi_timing_audit.py` and stored in `R9_MULTI_SYNCHRONIZATION_AUDIT.json`. No actual participant labels or private raw paths appear in this report.

## 1. Question and distinction of quantities

Two quantities must not be conflated:

1. **Unknown discarded/dummy volumes** acquired before the first released EEG/BOLD volume (a release-provenance question).
2. **Physical relative EEG–BOLD clock offset** between the released BOLD volume index `k` and the corresponding EEG/scanner marker (a timing-identifiability question).

The released data provide neither a documented dummy/discard convention nor an independent subject-specific cross-modal timing reference. Count matching alone cannot establish either quantity, and identical exported event/marker tables cannot independently validate synchronization.

## 2. Cross-pilot evidence (all three pilots)

| Evidence item | Observed result (A / B / C) | Audit meaning |
|---|---|---|
| `func/*_task-rest_events.tsv` vs `eeg/*_task-rest_events.tsv` | **Byte-identical within and across all three pilots**: same SHA-256 `b16df4f26c15b2caad2f5f997035f1ae32461d649385f3c28d6149274938a31c`, 10,700 bytes, 302 lines, 300 `Scanner` rows + 1 `New Segment` row | An exported subject-specific event table cannot be identical at the byte and `sample` level across distinct participants/modalities if it were an independent cross-modal timing record; it is non-independent/copied or template-derived |
| Event values | Onsets `0..598 s` step `2 s`; samples `1..299001` step `1000` (500 Hz) | Regular trigger grid is self-consistent, but identical `sample` column across subjects/modalities provides no subject-specific offset evidence |
| BrainVision `.vmrk` markers | 301 markers each: `New Segment=1` + 300 `Scanner`; scanner sample positions identical across all pilots: `1,1001,…,299001`; normalized marker-table hashes identical | Marker table is byte/position-identical across pilots and exactly equals the copied `events.tsv` sample column; it is not an independent scanner-log source |
| BrainVision `.vhdr/.eeg` | SamplingInterval `2000 µs` (500 Hz), DataPoints `300000`, 72 channels, binary size `43,200,000 B` = `72×300000×2 B` | Internal BrainVision header/data-size consistency is acceptable as released, but does not establish cross-modal clock offset |
| BOLD geometry/TR | `[80,80,37,300]`, TR `2.0 s`, 300 volumes | 300 scanner markers = 300 BOLD volumes; count equality is necessary, not sufficient |
| BOLD JSON `EstimatedAcquisitionDuration` | **613.893 s** for all three pilots vs nominal `300×2.0 = 600.0 s` (**+13.893 s ≈ 6.95 TR**) | Contradictory/unexplained duration; `299×2.0 + last SliceTiming (1.9459459 s) = 599.946 s` also does not reproduce 613.893 s. This is consistent with several unmodeled extra acquisitions/dummy TRs or a sidecar derivation error, but the release does not document which |
| `scans.tsv` `acq_time` | All rows `1970-01-01T00:00:00.000000` in all pilots | Absolute acquisition timing has been zeroed/de-identified; no cross-modal epoch/timestamp anchor |
| Release documentation (`README`,`CHANGES`, `dataset_description.json`, `scans.json`, `physio.json`, `task-rest_bold.json`, `task-rest_events.json`) | No dummy/discard/equilibrium/pre-roll/steady-state statement; README states the MR scanner generates a trigger used to synchronize, but gives no dummy count or discard rule; `TriggerChannelCount:0` | Required synchronization contract is undocumented |
| `*_task-rest_physio.tsv.gz` + root `physio.json` | Root sidecar states `SamplingFrequency: 496 Hz`; each pilot file contains **three concatenated blocks with repeated `time\tcardiac\trespiratory` headers** (two repeated outer blocks of 59,564 / 60,182 / 59,886 rows and a middle block of 63,470 / 63,178 / 62,794 rows); observed median time step ≈ `0.01008 s` with mixed `0.002016–0.04032 s` steps and >2,900 rows after 600 s in the middle block | Additional provenance/sampling contradiction; physio channel is not an independent clock anchor |

No local release document mentions dummy/discard/equilibrium/steady-state/pre-roll conventions. No independent trigger log, acquisition timestamp, phase/B0 timing, or cross-modal alignment record exists in the release.

## 3. Limitation classification

| Severity | Limitation | Evidence | Consequence / remediation |
|---|---|---|---|
| **FATAL (for current external replication)** | No documented dummy/discard convention or independent subject-specific EEG–BOLD offset | Identical exported events/vmrk across pilots; zeroed `acq_time`; no trigger log; counts alone do not identify physical offset | Cannot map released BOLD volume `k` to EEG sample with defensible certainty; **stop MULTI-CLARID expansion**; requires authoritative acquisition/trigger/timing documentation and a newly frozen protocol |
| **FATAL (contradictory timing evidence)** | BOLD `EstimatedAcquisitionDuration=613.893 s` contradicts `300×TR=600 s` by `+13.893 s` (~6.95 TR) | All BOLD sidecars and NIfTI shapes | Could reflect dummy volumes or sidecar error; choosing an offset/trim to reconcile it would be outcome-free guesswork and is prohibited |
| **FATAL (non-independent timing record)** | `func` and `eeg` event TSVs byte-identical across subjects/modalities; all scanner markers identical across pilots | SHA-256 identity and exact sample equality | Cannot treat marker/event equality as independent synchronization verification; could be a copied/template export bug |
| **REMEDIABLE (requires external evidence)** | Absence of absolute timestamps and unknown leading/trailing discarded volumes | `scans.tsv` 1970 zeros; no dummy metadata | Author/provider could supply original scanner/trigger logs, acquisition start/stop times, dummy/discard counts, or a corrected release; then a new prospective synchronization protocol could be frozen |
| **REMEDIABLE (provenance anomaly)** | Physio sidecar/sampling/block-header inconsistency | Repeated concatenated headers, 3 blocks, 496 Hz sidecar vs observed median step | Obtain provenance/clean physio export; not used for timing decisions |
| **ACCEPTABLE with disclosure (not sufficient)** | Internal BrainVision header/size consistency; 300 markers = 300 volumes; TR=2.0 s spacing regular in exported markers | `.vhdr` 72 ch×300000×2 B matches file; 300=300; exported grid step 2 s | Necessary consistency checks pass but carry no independent offset information; any future protocol must disclose these remain non-authoritative until cross-modal evidence exists |

## 4. Synchronization gate verdict

The gate fail is driven by evidence, not by model outcomes: the physical relative offset and dummy-volume convention are **unidentified** and the release contains **contradictory, non-independent timing evidence**. Exported event equality cannot be used as synchronization proof, and no offset was selected using prediction performance. The pass rule in `R9_FROZEN_TECHNICAL_SPEC.json` is therefore violated.

**Task 1 gate: FAIL.** Task 2 (external analysis protocol/budget freeze) and Task 3 (selective ds005795 acquisition/preparation for remaining participants) are skipped. The versioned synchronization qualification protocol `MULTI_CLARID_SYNCHRONIZATION_QUALIFICATION_PROTOCOL_V1.md` is retained only as a prospective evidence contract, not as a cohort-analysis protocol freeze. The concise unsent author clarification request is in `MULTI_CLARID_AUTHOR_CLARIFICATION_REQUEST.md` (`PREPARED_NOT_SENT`).
