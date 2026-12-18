# P4-B Verification Report

Status: living stage report; P4-B0 bridge **PASS** (this revision).
P4-B1/B2/B3 updates appended after their gates. No external outcome access at
P4-B0; P4-A documents preserved untouched.

## P4-B0 — protocol amendment, source audit and B360 bridge

- Amendment/source/statistical documents frozen before bridge fitting:
  `P4B_PROTOCOL_AMENDMENT_V1.md`, `P4B_SOURCE_AUDIT.md`,
  `P4B_STATISTICAL_AMENDMENT.md`, `P4B_CONFIG.json`.
- Source audit verified actual P0/P3 band-power and pooled-encoder contracts,
  D1 waveform equivalence/non-equivalence (same centered/filter formula,
  different token cache/autocast; D1 not reused), release-direct target
  definition (official masker detrend/standardize/motion confounds), the three
  separate normalization layers, signal-access ledger, and statistical
  correction (nominal nonzero-effect detection power vs joint gate; conditional
  evaluation vs training uncertainty; overlapping-universe descriptive only).
- Bridge readiness receipt (`P4B_BRIDGE_READINESS_RECEIPT.json`): **PASS**;
  8/8 synthetic unit tests passed; 7/7 modules compiled; config consistency
  17/17; design 192 labels/192 unique units; 96 allocation configurations,
  0 held-overlap/role/budget/support violations; 432 temporal-nesting checks;
  192 inner-budget checks; independent Ridge/DF parity (DF diff 0, Ridge diff
  `1.73e-16`, target rel error `2.96e-16`); synthetic profile 0.256 s wall /
  0.255 s CPU / 498,868 KB RSS.
- Bridge execution receipt (`P4B_BRIDGE_EXECUTION_RECEIPT.json`): 192 units
  run (0 resumed), 192 archives (41,109,243 bytes), 192 private results,
  13.6 s wall, 52.7 unit CPU seconds (0.0146 CPU core-hours), parent max RSS
  897,732 KB. Readiness-receipt SHA-256 matches current
  `P4B_BRIDGE_READINESS_RECEIPT.json`.
- Independent bridge postverify (`P4B_BRIDGE_POSTVERIFY.json`): **PASS
  192/192**, 0 failures; 192/192 alpha matches; max abs prediction diff
  `2.10e-7`, rel `5.80e-8`, metric diff `0.0`, curve diff `0.0`, DF diff
  `0.0`, target rel error `3.70e-16`, alpha-map diff `0.0`; execution receipt
  check passed; common-reference variance counterfactual invariance verified
  in unit test (predictions/selected alpha unchanged, only NMSE scale
  changes).
- Bridge public results (`P4B_BRIDGE_RESULTS.json`/`.md`): arm A interaction
  `-0.03875` (10/12 negative, descriptive screen pass); C-fixed `-0.00516`
  (8/12 negative, descriptive screen magnitude/consistency fail). No external
  protocol change.
- P4-B0 repair event R1 recorded in `P4B_REPAIR_LEDGER.md` (aggregate script
  missing `json` import after fit/postverify; fixed, receipt refreshed,
  0 refits on idempotent resume, postverify rerun PASS). No scientific output
  changed.

Resource ledger: `P4B_RESOURCE_LEDGER.json` (cumulative P4-B usage to date
well within caps; GPU 0 h, transfers 0 bytes, bridge CPU ≈0.015 core-hours
measured execution plus verification).
