# P7-A1a — Independent Verification Report

Status: **independent verifier PASS — 212 checks / 0 failures; public-safe receipt `P7A1A_VERIFICATION_RECEIPT.json`.** Independent verification PASS verifies implementation/fidelity/hash/allowlist/role-boundary/synthetic/unit/resampling/synchronization/support-arithmetic/fMRI-geometry/resource/public-safety and report/decision consistency. It does **not** convert failing technical gates into GO. The rule-consistent final decision documented in `P7A1A_SCIENTIFIC_DECISION.md` is **`TECHNICAL_NO_GO`**.

## 1. Independent verifier and checks executed

- **Script:** `p7a1a_independent_verify.py` (public-safe, run with the task-local MNE/numpy environment and the private pilot root argument; no participant identifiers, private paths, private allowlist hashes or raw values are written to the receipt/report).
- **Fresh run result:** `verification_passed = True`, **checks = 212**, **failures = 0**. Category check counts: `{"decision": 7, "deliverables": 36, "frozen_hashes": 24, "private_acquisition": 8, "private_eeg": 39, "private_fmri": 6, "private_processing": 1, "private_support": 21, "private_sync": 9, "public_processing": 9, "public_safety": 1, "real_criteria": 3, "resource": 7, "synthetic": 41}`.
- **Synthetic reference pass:** `True`; all seven fixtures' individual checks and thresholds were independently re-evaluated (gradient AAS residual/retention, BCG synthetic residual/retention, QRS count/pulse matching, EOG blink reduction/retention, resampling passband/alias/bitwise/units, spatial transform centroid/identity, ordered DiFuMo-64 synthetic recovery).
- **Frozen/public hash consistency:** pre-payload protocol/config/source-audit byte sizes and SHA-256 hashes match `P7A1A_SOURCE_MANIFEST.json` with known pinned values; implementation/amendment/summary hashes match manifest entries. Historical P1–P7-A0 artifacts are untouched.
- **Public-safety scan:** all public files in `pilot/transfer/p7/p7a1a/` scanned clean for participant identifiers, private absolute paths, private run paths, private processing file names, private allowlist checksum values, raw/private data file types and credential-like blocks. Receipt excludes participant IDs/private paths/private hashes/raw values.

## 2. Private-root deep verification (aggregate booleans only)

- Fresh acquisition allowlist/checksum recomputation: `True`; exact 31-object / 836,738,141 B allowlist: `True`; acquisition/pre-post/exact-set verification: `True`.
- Exactly three private pilot runs A/B/C and public/private summary consistency: `True` and `True`.
- Cleaned-array 30-channel finite checks: `True`; fresh channel QC recomputation in microvolts after the documented V1 §4 staging-unit repair matches JSON: `True`.
- Synchronization arithmetic recomputed (counts, TR, spacing jitter, unique mapping, dummy provenance rule): `True`.
- Support masks and longest-contiguous/total valid arithmetic independently recomputed from trigger/contamination arrays and matched saved results: `True`.
- fMRI geometry/QC internal metric coherence: `True`; full real fMRI preprocessing not claimed (`full_real_fmriprep_executed=false`).
- Resource caps (payload, source/dependency, storage, CPU including failed attempts, GPU 0, checkpoints 0) independently rechecked from aggregate manifest/receipt measurements: `True`.

## 3. Findings confirmed by independent verification

The verifier independently confirms the hard immutable failures reported in the scientific decision: cardiac/BCG evoked-template RMS ratios `0.5086 / 0.5801 / 0.6478` all above `0.30`; `pilot_B` required-19 channel flatline failure (`required19_all_good=false`; no interpolation); contiguous valid support longest `115 / 0 / 238` frames (all `<240`) and total valid `228 / 0 / 256` (A/B `<240`); frozen v1 synthetic BCG retention failure preserved while V2 synthetic fixtures pass 7/7 and V2 real cardiac fails. It also confirms the passing acquisition, synthetic, gradient, synchronization, geometry and resource checks. The recomputed decision rule (`TECHNICAL_NO_GO`) matches the artifact decision.

## 4. Limitations / boundary

- Verification PASS is publication/implementation/consistency verification, not scientific validation, not cohort qualification and not authorization for any later stage.
- Private detailed arrays/logs/failed attempts remain outside Git; public report/receipt contain aggregate counts/booleans and approved public artifact hashes only.
- Post-payload Amendments V1/V2 are documented without fresh researcher authorization for V2; the independent verifier checks their presence/consistency and that no threshold/budget was relaxed. Final decision `TECHNICAL_NO_GO` holds under frozen v1 and V2.
- **STOP after P7-A1a closeout.** Proposed P7-A1b remediation scope in `P7A1A_NEXT_STAGE_PROPOSAL.md` is **NOT AUTHORIZED**.
