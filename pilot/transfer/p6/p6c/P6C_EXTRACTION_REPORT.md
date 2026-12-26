# P6-C — Target-Free Random Feature Extraction Report

Status: **PASS — extraction complete; target-free.** Created `2026-12-20T22:16:40Z`. Config SHA-256 `8b756135af0822361abe73dd50dd14c26ed57bc33cdfa0da1755c4820c8e77b8`; pre-access freeze SHA-256 `3e5f8d7d0ad1f2d21ef9b1fd90c765d230b95d5e69e37b074c68ad22d914c511`.

- Extracted 10 architecture-matched fully random downstream encoders (F1 CBraMod × seeds [11,23,47,89,137]; F2 LaBraM Base × same five seeds) on all 15 authorized training-role scan aliases: **150 feature cache files / 241,160,700 B**, each ordered19ch 800-d float32 support frames 33–533 inclusive (501 frames), finite, prefix-free, bound to Task-1/predeclared state fingerprints. No checkpoint, tokenizer/quantizer, pretrained tensor, or target value was loaded/opened in the random extraction path.

- Fresh-decode repeat extraction was performed on every scan/encoder; worst ordered4 repeat max abs `0.000e+00` / max rel `0.000e+00` within frozen tolerances; all repeated raw/support waveforms identical; every extraction support-geometry check (ordered 19 channels, 250 Hz→200 Hz timing, frames 8–574, support labels 41–541, finite source) passed; model states unchanged after inference; full independent cache verification follows before any readout.

- Random cache dispatch uses explicit `encoder_id = <architecture>_random_seed<seed>` in every directory, file name, metadata and fit record, with predeclared model-state fingerprints; pretrained/random and cross-seed overlap is rejected (addresses historical P0 mixed-cache dispatch defect). All seeds were extracted and retained without selection.
