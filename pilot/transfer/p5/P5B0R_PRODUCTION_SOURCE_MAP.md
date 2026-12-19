# P5-B0-R — Production Source Map and Feature/Target Contract

Status: **production loader and source-contract map implemented; verification
on synthetic fixtures only; no real locked-test/development source object
opened.** Dedicated module: `pilot/transfer/p5/p5b1_production_loader.py`.
Production evaluation config:
`P5B0R_EVALUATION_CONFIG.json` (status
`PROPOSED_NOT_AUTHORIZED_LOCKED_TEST_ACCESS_PROHIBITED`, SHA-256
`055adc75dabf7f5ece58106a8c030530feaaaaa46f217e12b65c9985fa4c7698`).

## 1. Contract-to-source-to-implementation map

| Contract item | Official / P0/P3 source contract | P5-B1 production implementation | Synthetic verification |
|---|---|---|---|
| Release revision and release metadata checksum | NeuroBOLT release `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`; official NeuroBOLT code `b51b966516a9b0c0a87e6ee6a7b997101a443394`; release sibling LFS SHA-256 | `verify_release_metadata`: requires actual release metadata bytes SHA-256 equal `authorization/readiness.release_metadata_sha256`, metadata `sha == dataset_revision`, frozen official revisions, safe unique siblings with 64-hex LFS SHA-256 | `test_p5b0r.py::test_01`, `test_03`, `test_15` |
| Source-object checksum before decode | Release `.set`/`.fdt` and target pickle checksums; checksum verification distinguished from value decoding | `resolve_source_paths` uses safe source-root child paths and virtual release keys; Stage C verifies EEG `.set`/`.fdt` SHA-256 before decoder call; Stage E verifies target pickle SHA-256 before `pandas.read_pickle`; no target path is resolved/opened in Stage C (`include_target=False`) | `test_02`, `test_10`, `test_13`, `test_15` |
| Exact 26-channel vocabulary and order | Verified P0/P3 channel order (26 names, order digest `0a805e…66d`); `pilot/extract.py` channel normalization | `CHANNELS_26` in loader; names upper/strip `'`; selected channels must be exactly the 26 locked names in locked order; channel digest recorded | `test_01`; wrong electrode-order failure in `test_10` |
| EEG units and event-preserving resampling | MNE `get_data(units="uV")`; 250→200 Hz with R149 events; `pilot/extract.py` | `_extract_raw_eeg` requires source sampling exactly 250 Hz, `mne.events_from_annotations`, R149 filter, `raw.resample(200, events=events)`, resampled first-sample subtraction, `get_data(units="uV")` once | `test_01`, `test_03`, `test_15` |
| R149 trigger mapping, spacing and frame indices | `R149` scanner triggers; 420±2 samples; TR 2.1 s; `protocol.frame_indices(history=3200, interval=420)`; 567 frames/scan | `_frame_indices` verifies regular trigger spacing and selects valid frames; loader requires exact configured frame count (production 567), contiguous frame indices, strictly increasing selected triggers spacing 420±2; support indices bounds; Stage C records `source_trigger_count` and selected frames/triggers | `test_01`, `test_10` (trigger/frame failure), `test_15` |
| High-pass and inclusive-endpoint centering | P4B/P0/P3 upstream contract: full-scan `mne.filter.filter_data(eeg.astype(float64), 200, 0.5, None)`; `windows(ends+1, 3201)`; retain 3200 samples and subtract 3201-sample mean | `_extract_raw_eeg` applies exact MNE full-scan 0.5-Hz zero-phase FIR high-pass; `_centered_windows` stacks `eeg[:, end-3200:end+1]` (3201 inclusive), returns `extended[..., :-1] - extended.mean(axis=-1)`; checks bounds/finiteness | `test_01` exact synthetic window check; `test_03`, `test_15` |
| Band-power Welch, bands, flattening | P0/P3: 4 ordered 4-s blocks (800 samples), `scipy.signal.welch(... fs=200, nperseg=400, axis=-1)`, bands `(0.5–4,4–8,8–13,13–30,30–45 Hz)`, sum density `freq>=lo & freq<hi`, `log(max(sum,1e-12))`, raw `(n,26,4,5)` then transpose `(0,2,1,3).reshape(n,520)` = `[time_block,channel,band]` | `band_power_features`: exact reshape/Welch/band-sum/log/transpose order; validates `(n,520)` and finiteness; Stage C saves float64 | `test_01` independent direct Welch reference; `test_03` `test_15` |
| Official CBraMod source/checkpoint/inference/scaling/pooling | Official revision `b9e961003214326972c567eff390e75b0287e32a`, checkpoint `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`; `pilot/cbramod/model.py`, P0 `extract_cbramod_missing.py`, P0 feature verification | `load_official_cbramod`: verifies checkpoint SHA-256, git `HEAD == official_revision`, `models` tree clean, imports CBraMod under pinned root, loads checkpoint `weights_only=True` strict, sets `proj_out=Identity`, moves/sets CPU eval, `requires_grad_(False)`, records state hash/dev flags. `encode_cbramod_features`: `torch.inference_mode`, input `µV/100` once, tokens `(b,26,16,200)`, channel mean then `reshape(b,4,4,200).mean(2).flatten(1)` → float32 `(n,800)` finite | `test_01` official source/checkpoint/inference/pooling flags + synthetic shape; `test_03` complete EEG/CBraMod feature path; `test_15` production-format path |
| Frame indices and common 501-frame support | Production config exact: `frame_count_per_scan=567`, support frames 33–533 inclusive (501), feature dimensions 520/800 | Guard `_validate_config_envelope` enforces exact production counts/support/dimensions/budgets/families/arms; Stage C/D/E support slices use config; synthetic fixture uses explicit 4-frame/2-support contract to keep tests synthetic/tiny while production config remains exact | `test_01` production constants + 567-frame trigger test; `test_14` production fail-closed |
| Release-direct target ROI identity/order and target QA | Release pickle: two global columns + 64 ordered DiFuMo ROI columns; canonical ROI digest `4dfb892b…443`; no extra filter/normalization; P0/P3 target shape 567×64 finite | `load_and_decode_targets` is reachable only with valid `PredictionFreezeToken`; verifies target source SHA-256 before decode; decodes pickle; requires exactly `global signal clean`/`global signal raw` + 64 unique ROI columns matching config digest; pickle row count equals Stage C `source_trigger_count`; selects Stage C `frames` rows; validates `(frame_count,64)` finite, trigger order/spacing, support bounds; returns private targets/provenance | Wrong ROI order failure `test_10`; checksum-before-decode `test_13`; order trace `test_03`; production config digest `test_01` |
| Training-only common-reference and budget-local denominators | Accepted run_04 reference variances (universes × mean/variance over 501 support frames) SHA-256 `41c7d4…2991`; budget-local secondary denominator from allocated fit segments (P1/P3 convention) | Guard/provenance verifies accepted reference-variance file hash/keys/shapes/variance floor; Stage E loads it before target decode and uses it only in scoring. Production budget-local mode computes per-allocation fit-segment mean/variance from accepted allocations + verified training-role targets via `compute_budget_local_variances`; never enters fitting/predictions/primary classification. Synthetic fixture uses a frozen fixture archive of synthetic local variances | Accepted reference hash verification `P5B0R_REGRESSION_REPORT.md`; budget-local pure helper test `test_01`; secondary metric check `test_03` |
| Source/local path layout | Production release layout from `pilot/extract.py`: root `EEG/{scan}_eeg.set`, `.fdt`; `fMRI_difumo/{scan}_difumo64_roi.pkl`; release metadata keys `EEG_set/{scan}_eeg.set`, `.fdt`; `fMRI_difumo64/{scan}_difumo64_roi.pkl` | Production config records these keys/local templates; guard requires production source format `neurobolt_eeglab_release_v1`; synthetic fixture config (status `SYNTHETIC_FIXTURE_NOT_AUTHORIZATION`, only under temp private root) uses `synthetic_raw_fixture_v1` with raw NPZ I/O boundary while exercising all preprocessing/feature/target code | `test_15` production-format path with synthetic `.set/.fdt` checksum files + MNE parser boundary monkeypatch; `test_03` synthetic complete path |

## 2. Source checksum verification vs target value decoding

- **Hardware/source check:** `_sha256` reads file bytes only. `_verify_source_checksum`
  refuses any malformed/mismatched expected hash before a decoder is invoked.
- **Stage C:** verifies release metadata bytes and EEG `.set/.fdt` object
  checksums, then decodes only EEG source; it never resolves/opens target pickle
  paths (`include_target=False`), never imports/read target arrays and never
  creates a target archive. `qualification_receipt_private.json` records
  `target_source_opened=false`, `target_values_decoded=false`,
  `target_archive_present=false`.
- **Stage D:** no target source argument or path; consumes only Stage C
  EEG-only archive/receipt and accepted run_04 fit artifacts; writes all 768
  prediction files, re-verifies every file SHA-256/size, then writes the frozen
  manifest with explicit target-false flags.
- **Stage E:** after complete prediction freeze and token issuance, target
  loader verifies release metadata hash mismatch fail, resolves target source
  path safely, emits `target_source_read_started`, verifies target pickle
  SHA-256 before `pandas.read_pickle`, then emits
  `target_values_decode_started`/`target_values_decode_completed`, performs
  target technical QA, and scores. Trace-derived flags distinguish source hash
  check from value decoding; no unconditional target-read claim exists.

## 3. Production-path fidelity notes and explicit limitations

1. **Actual production EEGLAB binary decoding:** `_raw_from_eeglab` uses
   `mne.io.read_raw_eeglab(set_path, preload=True)` after checking `.set`/`.fdt`
   source-object SHA-256. Because `eeglabio` is not installed in the shared
   environment and no real locked-test/development source object may be opened
   during P5-B0-R, synthetic verification exercises the production-format path
   with synthetic checksum-bound `.set/.fdt` files and an in-memory `RawArray`
   at the MNE parser boundary (`test_15`); all downstream processing is the
   production code. This parser-boundary limitation is recorded as a remaining
   production-readiness item, not hidden.
2. **CBraMod CPU vs historical GPU autocast:** production loader explicitly runs
   official CBraMod on CPU in `eval`/`inference_mode` with float32 scaling and
   pooling; real GPU parity against the historical CUDA-autocast P0/P3 feature
   cache was not executed during this CPU-only repair. If future review requires
   bit/numerical parity to historical GPU-extracted training features, a
   separately authorized GPU parity verification should be proposed; no GPU job
   is executed in P5-B0-R.
3. **Production source root and release metadata:** no real release metadata
   file/source root was opened during P5-B0-R. Future P5-B1 authorization/
   readiness must provide and bind the exact release metadata SHA-256 and
   authorized source root; production config remains a proposed, non-authorized
   contract (`PROPOSED_NOT_AUTHORIZED_LOCKED_TEST_ACCESS_PROHIBITED`).
4. **Budget-local production denominator:** production Stage E mode
   `verified_training_role_from_allocations` reads accepted allocations and
   verified training-role targets only to compute the secondary budget-local
   normalization; it does not fit, retune, or alter primary predictions. This
   production mode was not executed on real training caches during repair; the
   pure allocation/target computation helper is synthetic-tested, while
   complete synthetic Stage E uses a frozen fixture local-reference archive.
   Future P5-B1 authorization must explicitly permit and verify that training-
   only reference read (or provide an approved bound auxiliary archive).
