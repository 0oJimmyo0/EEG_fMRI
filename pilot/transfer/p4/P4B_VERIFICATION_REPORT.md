# P4-B Verification Report

Status: living stage report; P4-B0 bridge **PASS**; P4-B1 acquisition and
pre-outcome qualification **BLOCKED_ELIGIBILITY_GATE — STOP REQUIRED** (this
revision). P4-B2/P4-B3 not started. No external outcome access at P4-B0/B1;
P4-A documents preserved untouched.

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

Resource ledger: `P4B_RESOURCE_LEDGER.json` (P4-B0 stage: cumulative usage
within caps; GPU 0 h, transfers 0 bytes, bridge CPU ≈0.015 core-hours
measured execution plus verification).

## P4-B1 — environment/atlas pin, bounded acquisition and pre-outcome qualification

- Isolated overlay `.work/env/p4-external` pinned `nilearn==0.12.1` (0.14.1
  rejected: removed `nilearn.input_data` used by official `making_difumo.py`),
  `nibabel 5.5.0`, `lxml 6.1.1`, `requests 2.34.2`; verified P3 interpreter
  unchanged/no nilearn; synthetic `NiftiMapsMasker` smoke PASS. DiFuMo-64 2mm
  maps/labels pinned and label-order digest `4dfb892…` matches release ROI
  order; CBraMod/LaBraM checkpoint SHA-256 and source revisions verified.
  Details in `P4B_B1_ENVIRONMENT_ATLAS_PIN.md`.
- Acquisition readiness receipt (`P4B_ACQUISITION_READINESS_RECEIPT.json`):
  **PASS** (SHA-256 `2ad9fbe…`), fresh provider HEAD revalidation 436/436
  unchanged, 4,808,204,848 bytes, projected transfer 4,812,185,468 bytes
  ≤6.5 GB; code/config/allowlist/atlas/checkpoint/reused hashes bound; no
  outcomes examined.
- Acquisition (`P4B_ACQUISITION_RECEIPT.json`): **436/436 objects acquired**,
  4,808,204,848 bytes, 0 failed/extra/missing, 33.3 s wall, local SHA-256
  manifest hash bound; private root 4,868,410,807 bytes; GPU jobs 0;
  `acceptance_state = ACQUIRED_PENDING_QUALIFICATION`.
- Qualification (`p4b_qualify.py` under isolated overlay; py_compile exit 0,
  fresh run exit 2 by design for blocked gate, wall 3.157 s, RSS 67,236 KB):
  `P4B_B1_QUALIFICATION_RECEIPT.json` **BLOCKED_ELIGIBILITY_GATE**,
  `stop_required=true`. Results: 0/40 sessions complete frozen 26 channels
  (FT9/FT10 absent in all 40; additional bad-channel omissions in 25/40;
  processed channels 45–61); 40/40 units uV and 250 Hz metadata, BOLD
  `(61,73,61,288)` 3 mm/TR 2.1 s expected MNI affine and 40/40 motion
  288×6 finite; 39/40 sessions have trigger sidecars (39/39 with 288
  clusters), 37/40 timing valid (failures: 1 missing sidecars, 1 session with
  550 R128 markers/288 unique latencies, 1 clock residual 0.488 s); only 3/40
  sessions reach ≥120 contiguous valid frames (2/37 timing-valid: 122, 124);
  0 eligible sessions / 0 eligible participants (minimum 20 with ≥10
  evaluation required). Target extraction, role freeze, feature extraction,
  fitting, predictions and outcome scoring were not executed. Report:
  `P4B_TECHNICAL_QUALIFICATION_REPORT.md`.
- Resource ledger updated: cumulative transfer 4,812,185,468 bytes (remaining
  1,687,814,532), storage 4,868,410,807 bytes, GPU 0 h/0 jobs, checkpoints 0,
  CPU conservative total 0.166 core-h (remaining 23.834) including bridge.
  Stop here pending reviewer decision; no automatic fallback/cohort switch.
