# P5-B0-Q — Real Training-Only EEGLAB Parser and Reference Extraction Verification

Status: **PASS — real EEGLAB `.set/.fdt` parsing and historical reference
extraction comparison completed on the 3 frozen training-role scans only; no
locked-test/development source object or target was opened in this stage.**
Machine-readable public aggregate receipt:
[P5B0Q_VERIFICATION_RECEIPT.json](P5B0Q_VERIFICATION_RECEIPT.json).
Private detailed receipt:
`.work/runs/p5b0-confirmatory/p5b0q/parser_targets_reference_receipt_private.json`
(owner-only, outside Git; public reports contain only aggregate hashes/counts).

## 1. Scope, selected scans and input binding

- Authorization: `CURRENT_STAGE.md` P5-B0-Q (bounded training-role only).
- Starting commit: `e52686d8b0469f519d9de9591957ea0d7d777f35`.
- Data role: existing discovery training role only (12 participants / 15 scans;
  sealed P0 role manifest SHA-256
  `dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120`).
  Locked-test/development access: `false`.
- Selection: deterministic metadata-only rule frozen in
  `P5B0Q_PRE_EXECUTION_FREEZE.md` / `P5B0Q_CONFIG.json` (SHA-256
  `1ada13fa1db61e9f648ae75b8c9d09b4d11647bdc29f02c002be83ddc656afa8`):
  **3 training scans / 3 distinct participants**, covering both available
  recording lengths `301874` and `301875` samples at 250 Hz (and both selected
  last-trigger values `241079`/`241080`; first trigger is identically `3360`
  across all 15 training scans, so first-trigger variation is unavailable).
  Anonymized private index hashes:
  `6de89c2d0ec6`, `f19c6e30496a`, `90452816af9b`.
- Private selection record SHA-256
  `35fb66f98397bf936cb14be0bdb9d46d5315082d1f5dfaaaf6623487db3171f2`;
  training-only filtered release metadata SHA-256
  `42a61519bcc9e816bf7bde0108d5f58bb01b2945b2aaac72f7d4ab4282ff7590`;
  all-15 training-only filtered metadata SHA-256
  `9adac3fa04bc14e3005e3f4eb7945ace6e0cd728028ef55eabe962e31fdd781c`.
  No locked-test/development entries appear in the filtered metadata.

## 2. Real production parser and extraction primitives exercised

The training-only qualification driver reused the actual production primitives
in `p5b1_production_loader.py` (not a synthetic raw-array adapter):

1. `verify_release_metadata` verified the bound training-only filtered release
   metadata bytes/hash and revision
   `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`;
2. `resolve_source_paths` + `_verify_source_checksum` verified each `.set` and
   `.fdt` source-object SHA-256 against the sealed P0 release-record metadata
   **before parser invocation**;
3. `_raw_from_eeglab` invoked real
   `mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")` on the
   training release files (no MNE parser mock, no synthetic fixture adapter);
4. `_extract_raw_eeg` enforced source rate 250 Hz, exact locked 26-channel
   order `CHANNELS_26`, `R149` annotation extraction via
   `mne.events_from_annotations`, MNE event-preserving resampling 250→200 Hz
   with remapped events, trigger sample subtraction of `first_samp`,
   `raw.get_data(picks=picks, units="uV").astype(np.float32)`, regular trigger
   spacing `420 ± 2`, exact frame indices count 567, support bounds 33–533,
   full-scan `mne.filter.filter_data(eeg.astype(float64), 200, 0.5, None)`
   high-pass, and inclusive 3201-sample extended-window centering with
   retained 3200 samples (`extended[..., :-1] - extended.mean(...)`).

## 3. Historical reference code path comparison

An independent reference path was executed from the sealed historical source
files (module paths/hashes verified at runtime):

- `pilot/extract.py` SHA-256 `5ad9002f73870b0774d44ad1bb9aec217327b83c84a48a3738c42b94a458c3a5`
- `pilot/icme/extract_frozen.py` SHA-256 `f5ffcc58dccf2589c40a62e522a666cd7be69f7ecaf8bbdec0c710e5a25904b0`
- `pilot/stage_d/tokens.py` SHA-256 `3bd52c41ce6c3de979179aad68e315f58e7461cf6d2f86e005a0b28861359729`

The historical reference path performed its own EEGLAB parse/extract flow for
the same verified source objects (26-channel locked selection, R149 events,
250→200 Hz event-preserving resample, `uV` float32 data, trigger/frame
selection) and called historical
`extract_frozen.preprocess(..., "upstream")`,
`extract_frozen.epochs(..., "upstream")`, and
`tokens.band_power(waves)`. Results on the 3 selected training scans:

| Check | Result |
|---|---|
| Source `.set`/`.fdt` SHA-256 verified before decode | PASS, all 3 |
| Real `mne.io.read_raw_eeglab` parser executed | PASS, all 3 (not mocked) |
| Locked 26-channel vocabulary/order digest `0a805ee4…66d` | PASS, exact all 3 |
| Source sampling 250 Hz / target resampling 200 Hz | PASS, exact all 3 |
| R149 event mapping and trigger spacing 420 ± 2 | PASS, exact all 3 |
| Source trigger count (575) and source samples (241500/241499) | PASS, exact all 3 |
| Selected frame indices count/contiguity (567 frames, support 33–533) | PASS, exact all 3 |
| Discrete raw metadata/frames/triggers/channels equal historical reference | PASS, all 3 |
| Centered waves shape/dtype `(567,26,3200)` float32 equal historical reference | **exact equality, max abs diff `0.0`** |
| Band-power from waves shape `(567,520)` float32 equal historical reference | **exact equality, max abs diff `0.0`** |

No discrete metadata/frame/trigger/channel difference was observed; exact
equality was required for those fields and held for all 3 scans. Filtering,
inclusive-window centering, and band-power computation also matched the
historical sealed functions bit-for-bit (`0.0` max absolute difference). This
closes the real-EEGLAB-parser execution limitation recorded in P5-B0-R §3.1 for
the authorized training-role sources; no locked-test/development source was
opened.

## 4. Public-safe resource and stop notes

This stage executed CPU-only (`wall_seconds` 52.63 in-process; `/usr/bin/time`
elapsed 59.83 s including process startup; no GPU, no new checkpoints/training,
no data transfer). It did not create a production `PredictionFreezeToken` and
did not touch any locked-test/development data. Full target-parser and
budget-local reference verification for the same training-only scope are
reported in [P5B0Q_TARGET_AND_REFERENCE_VERIFICATION.md](P5B0Q_TARGET_AND_REFERENCE_VERIFICATION.md).
