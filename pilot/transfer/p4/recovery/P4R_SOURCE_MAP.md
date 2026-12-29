# P4-R — Source Map and Official Semantics Audit

Status: CPU-only, pre-outcome source/implementation audit; no new data transfer,
feature/target extraction, model fitting, role assignment or GPU job. Base
research commit: `9006631a915f4d46324db657c6026cf27e3c17ad` (P4-B1 original
`BLOCKED_ELIGIBILITY_GATE` preserved unchanged).

## 1. Frozen P4-A/P4-B1 authorities inspected

| Document / receipt | Role | SHA-256 |
|---|---|---|
| `pilot/transfer/p4/P4_PROPOSED_PROTOCOL.md` | P4-A eligibility, B_ext=360, support/placement design | preserved, not edited |
| `pilot/transfer/p4/P4B_CONFIG.json` | frozen B0/B1/external contract | `52d58f82ca30da91accd8b15407262c7a2677c298c65be8810e927434ab4e5d8` |
| `pilot/transfer/p4/P4B_PROTOCOL_AMENDMENT_V1.md` | additive protocol amendment | preserved, not edited |
| `pilot/transfer/p4/P4B_SOURCE_AUDIT.md` | exact P0/P3 feature/target/source contract | preserved, not edited |
| `pilot/transfer/p4/P4B_STATISTICAL_AMENDMENT.md` | power/uncertainty wording | preserved, not edited |
| `pilot/transfer/p4/P4B_B1_QUALIFICATION_RECEIPT.json` | original P4-B1 verdict/receipt | `49177cc42e5f67425778639d3385c9f931ec20f845a8f6785df2bf0c45b4ad75` |
| `pilot/transfer/p4/p4b_qualify.py` | original implementation under audit | `85753596f25359d765d869c07703da292ba1b35991a5f4c7b0f83e1ef7b4a625` |
| `pilot/transfer/p4/P4B_ACQUISITION_RECEIPT.json` | 436-object acquisition accounting | `520daa306b907d9b17fba7e155306ccca65483d3f05c25e81e32d327a84ea1dd` |

Original P4-B1 code and receipt were not modified in P4-R. The independent
audit is `pilot/transfer/p4/recovery/p4r_qualify.py` with synthetic fixtures in
`test_p4r_qualify.py`.

## 2. Official NATVIEW preprocessing sources

Repository: `https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI`, pinned
commit `a7ac63d526e13817e1031e8a910cc58b46a18ae7` (same revision frozen in P4-A).

| Source path | Bytes | SHA-256 | Relevant semantics |
|---|---:|---|---|
| `README.md` | 4391 | `d14d59c9c8604f3d12422bc8f013c4017b6c2a5dbc016d09ceea4c5766ee678f` | Dataset/cap/preprocessing repository overview; no dummy-volume policy documented |
| `eeg/README.md` | 2488 | `eed50ed3ac7f5da1d1924ad4bd6171deee0e718d08fdeb83e3d054ca5d0060eb` | EEGLAB/FMRIB pipeline invocation |
| `eeg/natview_eeg_preprocess_pipeline.m` | 10643 | `bb3b757545ba82f9101019a9887550c609b9a35aa0cfdc3ef1aa7946d1306216` | `pop_fmrib_fastr(...,'R128',...)`; downsample to 250 Hz; remove ECG/EOGL/EOGU; 0.3–50 Hz filter; `pop_clean_rawdata` bad-channel removal; ASR burst rejection (`BurstRejection','on'`); average reference; ICA/ICLabel |
| `natview_cleaning_pipeline.m` | 6001 | `c9de3a3687256fcdd60b5ac129875851996af8cd9fd32e4a591241676d6e2749` | Alternate/raw BIDS EEG cleaning script; confirms R128/FMRIB pipeline family and variable bad-channel/ASR processing |
| `eeg/BC-MR-64-X52.bvef` | 9166 | `de85f95f907f5deb74156f9696bd40239b136156c24351153ce7c138ad5a8575` | 66 names total = GND, REF, ECG, EOGL, EOGU + **61 EEG positions**; **no FT9/FT10 positions** |
| `fmri/README.md` | 917 | `e264b61c1134234d093edd8f93d4d265efe039f6c589277c003c37e8b30f71cd` | Points to customized CCS pipeline; no dummy/`ndvols` rule in repository |
| `fmri/preprocessing/ccs_prep_bids_json2txt.py` | 1486 | `0bda8cc71e027347b3d65564f04f351342f1cf31de76eaac9ff9568ec1978042` | JSON-to-TXT helper only; no retained-volume/dummy handling |

Conclusions backed by these sources:
- FT9/FT10 are **physically absent from the NATVIEW cap**, not merely dropped in
  one session. The full 61-position cap covers all other frozen-26 electrodes,
  so per-run missing required electrodes beyond FT9/FT10 are preprocessing bad-
  channel omissions.
- Official EEG preprocessing includes `pop_clean_rawdata` channel removal and
  ASR `BurstRejection` on, which explains variable 45–61 retained channels and
  boundary gaps; no raw EEG re-preprocessing is needed or authorized for P4-R.
- Official NATVIEW sources do **not** specify dummy-volume/`ndvols` handling.
  They therefore do not independently establish C0 vs C5.

## 3. Official EEGLAB event/boundary semantics

Repository: `https://github.com/sccn/eeglab`, inspected commit
`ba5c6645c49e04a883365d2485359f006ba4a22f`.

| Source path | Bytes | SHA-256 | Semantics used in audit |
|---|---:|---|---|
| `functions/popfunc/eeg_eegrej.m` | 8907 | `169e7d7484afb01455a82b29dbd554cbbcb283bb938b459b5cde67d4ea77a8ff` | Calls `eegrej` + `eeg_insertbound`; updates event latencies and inserts boundary events; New Segment events are metadata |
| `functions/popfunc/eeg_insertbound.m` | 5043 | `9619f2be6131a293a3e0c3444bbbd86dc21ec0f1e56ed4595e8e4b3536404f23` | Boundary latency `region_start - prior_lengths - 0.5`; duration `length + nested_boundary_duration`; event shifted only when original latency `> region_start` (strict); removed/nested events deleted; Boundary `New Segment` NaN duration is not a removal duration |
| `functions/sigprocfunc/eegrej.m` | 6611 | `4d356300a0910e18488606216f6b02349c85f18f79d0d87bfaf5efd3b2a8bbe3` | Rejects `regions(beg:end)` (1-based inclusive); durations are `end-beg+1`; boundary onset is `begin - 1 + 0.5` before compaction; nested boundary durations added |

Audit consequence: boundary restoration must shift a retained event only for
boundary deletions whose region starts strictly before the event; using the
official half-sample convention a boundary with latency `b` corresponds to
`region_start = b + 0.5` and shift condition `event_latency > b + 0.5`. The
deletion cut lies at compacted raw sample-grid coordinate `b - 1.0` (between
native samples). The original P4-B1 code used `b < t` rather than the official
condition and did not enforce reconstruction residuals (see
`P4R_IMPLEMENTATION_AUDIT.md`).

## 4. MNE 1.12.1 installed reference semantics

Environment: isolated `.work/env/p4-external/bin/python`, PyTorch/Python stack
unchanged; MNE `1.12.1` (`mne.io.read_raw_eeglab`, `events_from_annotations`,
`Raw.resample`, `mne.filter.create_filter`).

- EEGLAB event latency `L` at 250 Hz becomes annotation onset
  `(L - 1) / 250`; `events_from_annotations` sample is
  `round(onset * 250)`.
- `Raw.resample(200, events=events)` maps events by
  `np.round(events[:,0] * (200/250)).astype(int)` capped at final resampled
  sample index; final length is `max(int(round(0.8 * n_native)), 1)`
  (`mne.filter._resamp_ratio_len`).
- The frozen upstream/inclusive window is `windows(eeg, ends + 1, 3201)` at
  200 Hz: samples `[end-3200, end]` inclusive (3201 samples), feature epoch
  `[end-3200, end-1]`, mean over the 3201-sample extended window; valid bounds
  require `end >= 3200` and `end <= n200 - 1`.
- MNE default zero-phase FIR high-pass `0.5 Hz` at `200 Hz` with auto filter
  length has length **1321 samples** on synthetic/max-length arrays in this
  pinned MNE; zero-phase half-length = **660 samples = 3.3 s**. P4-R uses this
  as the required preprocessing-edge half-width (plus 0.05 s timing tolerance
  and 0.008 s = 2 native-sample resampling rounding guard; total
  `3.358 s`) for the conservative support audit. No filtering or resampling of
  NATVIEW data was executed in P4-R.

## 5. Official model channel semantics

| Model | Official revision / checkpoint | Verified source facts |
|---|---|---|
| CBraMod | `b9e961003214326972c567eff390e75b0287e32a`; checkpoint `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178` | `models/cbramod.py`: no `input_chans` argument, no per-electrode identity embedding; `PatchEmbedding` treats channel axis as CrissCross sequence dimension; state key `patch_embedding.positional_encoding.0.weight` shape `(200,1,19,7)` with `groups=200` is a channel/time positional convolution (kernel height 19 spans the channel axis with padding, not a fixed 19-electrode vocabulary); variable channel count is mechanically accepted; `models/criss_cross_transformer.py` splits channel/time halves and mixes across channel and time axes. |
| LaBraM | `c431221e6cfd23dbfa9950e0180682fb322b0548`; checkpoint `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c` | `utils.py:standard_1020` has 136 unique names; `modeling_finetune.py:NeuralTransformer` has `pos_embed` `(1,129,200)` (CLS + 128 electrode slots) and `time_embed` `(1,16,200)`; `forward_features` selects `self.pos_embed[:, input_chans]`; caller must supply `[0] + [standard_1020.index(channel)+1 ...]` in exact tensor channel order. All frozen-26, standard-19 and standard-19+Oz labels are present; maximum candidate index is 83 ≤ 128. |

Interpretation: neither model's cached 26-channel pooled features can be
converted into reduced-montage features. A new montage requires fresh frozen
forward extraction on the canonical montage order (and a matched discovery
bridge if a revised external contract is ever approved). No model forward or
feature extraction on NATVIEW data was run in P4-R.

## 6. Acquired-data and private-evidence source map

- NATVIEW provider objects: private root `.work/runs/p4-external-validation/raw/`
  (436 objects, 4,808,204,848 bytes); contents remain outside Git.
- Private local acquisition manifest (content kept outside Git): SHA-256
  `bbf0b82e0d60137d88ce351d49d37db29ce70dd53679b637ca5369e6a7ec04cf`;
  independently rehashed 436/436 objects in P4-R (`P4R_JOINT_ELIGIBILITY.json`
  records aggregate hashes/matches only).
- P4-R private diagnostics/source copies/logs:
  `.work/runs/p4-external-validation/recovery/` (not committed); public-safe
  aggregate results are in `P4R_JOINT_ELIGIBILITY.json`.

No locked/development NeuroBOLT signals, trial-level outcomes, ACM MM reserved
data, or new dataset files were accessed in P4-R.
