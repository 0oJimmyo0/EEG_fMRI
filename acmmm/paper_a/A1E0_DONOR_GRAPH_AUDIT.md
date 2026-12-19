# A1-E0 Donor Graph, Metadata, and Role-Partition Audit

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Status:** **COMPLETED — metadata/media audit passes; three-role partition from the 63 official training speakers is BLOCKED by the acquired donor graph (single donor-connected speaker component).** Role-local donor reconstruction is proposed only and **not executed**. No fitting, scoring, or confirmation access occurred.

## 1. Scope and Artifacts

Streaming audit of only the three acquired `alpha_1.0` parquet files (all 4,921 rows read row-group by row-group; no full raw media stored in Git). Public receipt: `acmmm/paper_a/receipts/A1E0_DONOR_GRAPH_AUDIT_RECEIPT.json` SHA-256 `012faf4725a5988be6fe3ef3eb597ee2b9ccff9e73c1cdd7a2504e2204b71057`. Private authorized-development metadata CSV (external only): `acmmm-data/paper_a-a1e0/derived/authorized_development_metadata_private_v1.csv`, SHA-256 recorded in receipt (`private_metadata_sha256`). Private audit JSON: `derived/donor_graph_audit_private_v1.json`. Script: `a1e0_donor_graph_audit.py` SHA-256 `970164d128349c0ec9ac1f6b1ceb8f0ee147e20ea654a3450e188974de0369ec`. Formal log `e0c_donor_graph_formal_run__v0002.log`.

**Serialization correction before commit:** the first formal run (`v0001`) generated an aggregate public receipt whose `speaker_component_details` inadvertently included a `speakers_private` list of speaker IDs. Before any commit, the generator was corrected to omit that field, the receipt was regenerated (`v0002`), the per-script hash updated, independent replay was rerun, and `tests/test_a1e0_qualification.py` now asserts the field is absent from the public receipt. Only aggregate counts/label sets remain public; speaker IDs remain only in external private metadata.

## 2. Identity, Split, and Label Verification

- **Rows/clips:** 4,921 rows, 4,921 unique clips; train `4,043`, validation `878`; official split clip overlap `0` across train/val and against official test; acquired clip set exactly matches official SynIB fold-1 (`data_splits_val.pkl["1"]`) train+validation (`clip_acquisition_matches_official_fold1_train_validation=true`).
- **Speakers:** train `63` video speakers / `63` audio speakers; validation `14` / `14`; speaker overlap train∩validation `0`.
- **Errors:** label errors `0`, audio-relation errors `0`, cross-split donor rows `0`, donor-contradiction errors `0`. Donor edges total `820` (`674` train ironic edges, `146` validation ironic edges).
- **Label counts (7 classes):**
  - Train: `NEU 571, HAP 689, SAD 484, FEA 521, DIS 527, ANG 577, SAR 674`; ironic fraction `0.166708`.
  - Validation: `NEU 127, HAP 155, SAD 95, FEA 119, DIS 116, ANG 120, SAR 146`; ironic fraction `0.166287`.
  - Original-emotion counts also recorded in receipt for all six base emotions; ironic label = `SAR` (id 6).
- **Speaker/donor frequency:** train video-speaker clips per speaker min 47 / max 76 / mean 64.17; audio-speaker min 38 / max 81 / mean 64.17; donor clip frequency min 1 / max 3 / mean 1.178 (572 unique donor clips). Validation video-speaker min 51 / max 73 / mean 62.71; audio min 45 / max 78; donor min 1 / max 3 / mean 1.177 (124 unique donor clips).

## 3. Media and Metadata Findings

- **Audio sample-rate discrepancy:** all 4,921 WAV payloads are valid 16-bit mono PCM (header format `1`, channels `1`, bits `16`, `wav_invalid_count=0`, `empty_audio_bytes=0`), but the actual header sample rate is **16,000 Hz for every file**, whereas provider/SynIB metadata/config declares **22,050 Hz**. This is a real discrepancy affecting official preprocessing (`torchaudio.functional.resample` 16k→22.05k in official loader) and is carried into E0d/E1.
- **Video frames:** `non_jpeg_frames_total=0`; **one train row has zero frames** (`empty_frames=1`, `empty_frames_bytes=0`); validation has none. Frame-count distributions:
  - Train: `{0:1, 1:1, 3:96, 4:1102, 5:1650, 6:877, 7:237, 8:61, 9:12, 10:5, 124:1}`.
  - Validation: `{3:19, 4:180, 5:369, 6:201, 7:72, 8:26, 9:9, 10:1, 11:1}`.
  - Official model config uses `num_frame=3` truncation (`frames[:3]` with zero-padding for shorter clips); the zero-frame row and 124-frame outlier require an explicit frozen E1 handling rule, not silent dropping.
- **Signal/duration summary (aggregate only):**
  - Train duration mean `2.4973 s` (`min 1.268`, `max 4.872`), RMS mean `0.04239` (`min 0`, `max 0.3035`), zero-crossing-rate mean `0.08623`; WAV bytes mean `79,958`, frames total bytes mean `98,728`.
  - Validation duration mean `2.5908 s` (`min 1.335`, `max 4.771`), RMS mean `0.03801` (`min 0.00539`, `max 0.2341`), ZCR mean `0.08373`; WAV bytes mean `82,950`, frame total bytes mean `103,604`.
  - All 4,043 train and 878 validation rows have audio/WAV metadata; frames bytes min `0` for the single train empty-frames row.

## 4. Donor Graph Components and Obstruction

- **Clip-level donor graph:** train `4,043` clip nodes, `674` donor edges, `3,369` connected components (`2,881` singletons; largest component size `6`, fraction `0.001484`); validation `878` clip nodes, `146` edges, `732` components (`628` singletons; largest `6`, fraction `0.006834`).
- **Speaker-level donor graph:** train `63` speaker nodes, `572` unique donor speaker-pair edges, **1 connected component of all 63 speakers** (largest fraction `1.0`, all 7 labels present); validation `14` nodes, `74` unique speaker-pair edges, **1 connected component of all 14 speakers** (all 7 labels present).
- **Partition feasibility:** `partition_feasible_three_roles_7class_coverage=false`; `single_component_covers_all_train_speakers=true`; `obstruction_confirmed_single_component=true`. Because every one of the 63 official training speakers is donor-connected through the acquired ironic-donor edges, **no partition of the 63 official training speakers into nonempty `source_train` / `source_select` / `source_assess` roles can simultaneously preserve video-speaker, audio-speaker/donor, and clip disjointness with 7-class coverage**. Validation speakers (`14`) remain available only as `development_assess`. No speakers/rows were discarded, regenerated, re-grouped, or relabeled; no donor graph was silently altered.
- **Proposed (not executed) role-local reconstruction:** if separately approved, freeze a deterministic reconstruction assigning speakers to roles first, then applying the official SynIB `Irony_Cremad` donor-pair algorithm separately within each already speaker-disjoint role (frozen seed/ironic_rate/contradiction map); preserve original labels as pre-irony source labels and document that the resulting donor graph differs from the acquired `alpha_1.0` manifest. Do not mix with the acquired donor graph; requires separate approval and fresh manifest hash. `requires_separate_approval=true`, `executed=false`.

## 5. Nuisance / Shortcut Control Specification (Frozen for E1)

The public receipt records mandatory controls/observations for each nuisance axis:

- **Marginal emotion frequency:** per-class/cell counts; class-prior-only baseline; macro/group vs micro metrics; source-only class weighting/calibration; label-prior-shift reporting.
- **Speaker/donor frequency:** group-aware paired uncertainty with speaker/donor-connected component as unit; per-video-speaker and per-audio-speaker metrics/consistency; no row-level independence; speaker/donor-frequency metadata predictors and leave-one-speaker/donor sensitivity.
- **Duration:** metadata-only duration predictor/control baseline; duration-stratified/matched analysis and source-fit residualization sensitivity without target leakage; correlation of predictions/errors with duration.
- **Frame count:** metadata frame-count baseline/strata; `num_frame=3` truncation note; verify frame count invariance within compared interfaces; report missing/corrupt frames.
- **Audio construction artifacts:** audio-only/video-only strong source-selected unimodal comparators; metadata-only baseline using `is_ironic`/donor/label/original_emotion/speaker/duration/frame count; audio construction-shortcut features (WAV header/sample rate/bytes, RMS, ZCR, duration) tested for train→val generalization/importance; audit `audio_clip != clip` donor-swap leaks; source-only fitting and source-local donor/role reconstruction only if later approved.

## 6. Preserved Failures

- `e0c_donor_graph_failed__v0001.log`: official split key lookup used `validation` instead of `val`; fixed to use the official fold mapping.
- `e0c_donor_graph_failed__v0002.log`: initial fail-closed missingness gate aborted on the one empty-frames train row; corrected to record missingness explicitly as a data finding (not silently impute) while preserving `empty_frames=1` in receipt.
- `e0c_donor_graph_formal_run__v0001.log` superseded by `v0002` after the public-receipt speaker-ID scrub described above. All logs remain versioned externally.
