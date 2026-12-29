# P6-C — Random Feature Cache Verification Report

Status: **PASS — decision `CACHE_VERIFICATION_PASS`**. Independent pre-scaling verification of complete random feature caches after target-free extraction. Created `2026-12-20T21:28:08Z`. Config SHA-256 `8b756135af0822361abe73dd50dd14c26ed57bc33cdfa0da1755c4820c8e77b8`; pre-access freeze SHA-256 `3e5f8d7d0ad1f2d21ef9b1fd90c765d230b95d5e69e37b074c68ad22d914c511`. Checks: 1787; failures: 0.

- Coverage: 10 architecture-matched random encoders (F1 CBraMod ×5 seeds; F2 LaBraM Base ×5 seeds) ×15 training-role scan aliases = **150 cache files / 241,160,700 B**; every npz/meta hash, bytes, shape `(501, 800)`, dtype float32, finiteness, support frames 33–533 inclusive, encoder id, architecture/seed/variant and state fingerprint matched predeclared/Task-1 identities; no unexpected files; no duplicate/overwritten attempt.

- Determinism: fresh-decode repeat extraction recorded on every scan/encoder; worst ordered4 max abs `0.000e+00` / max rel `0.000e+00` within frozen F1/F2 repeat tolerances (atol `1e-4`, rtol `1e-3`); all repeated raw waveforms/support waveforms identical; model state fingerprints unchanged after extraction.

- Independent alignment/geometry check: fresh EEG-only raw loader (no target access) recomputed source checksum verification, 250 Hz→200 Hz timing, frames 8–574 contiguous, support rows 33–533, support labels 41–541, ordered 19-channel contract and finite source data for all 15 training-role scans; support checks matched every extraction receipt exactly.

- Role/provenance: training-role allowlist exactly 15 scans, development CLOSED and locked-test EXPOSED/unavailable disjoint, extraction target-free, target arrays never opened/persisted, zero checkpoint/tokenizer load in random arm, zero downloads/shared-env edits. Full P6-C readout pilot remains gated on this PASS; no methodology changes.
