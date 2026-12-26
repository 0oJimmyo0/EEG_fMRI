# ICME-R2A — Repair Record (Implementation Defects Only)

Status: public-safe record of implementation defects found during ICME-R2A qualification, corrections applied, and preserved failed attempts. **No threshold, contract, methodology, exclusion rule, selection rule or scientific decision was relaxed or changed. Frozen pre-access artifacts (`ICME_R2A_FROZEN_CONFIG.json`, original `icme_r2a_lib.py`, `icme_r2a_synthetic_tests.py`, `ICME_R2A_SYNTHETIC_TEST_REPORT.json`, `ICME_R2A_PREACCESS_RECEIPT.json`) remain byte-identical.**

## 1. Generate/compute / metadata acquisition

- Task-1 metadata inspection and allowlist construction: read official pinned GitHub snapshot tree/raw metadata, OpenNeuro GraphQL snapshot identity, S3 ListObjectsV2 release manifest, and official MNE/nibabel references. No payload downloaded before `ICME_R2A_PREACCESS_RECEIPT.json` (`preaccess_freeze_passed=true`; synthetic tests 43 checks/0 failures).
- Private allowlist: 60 objects / 387,783,761 bytes; 21 annexed files with expected SHA-256+size from git-annex `SHA256E` keys at pinned snapshot commit; 39 non-annexed metadata files with expected SHA-256+size from official GitHub raw at pinned commit; S3 ETag/MD5 secondary check 39/39 match pre-acquisition. No checksum mismatch occurred.

## 2. Synthetic test development (before acquisition; pre-access artifacts preserved)

- Initial synthetic test attempts during development failed on implementation/test harness issues before acquisition (outlier QC config key missing during a fixture call; resample fixture expected-length formula used 120000 instead of n_in=10000; H1/H2 fixture count/degenerate trigger construction wrong; window/support clean fixture used near-constant sinusoid causing filter-edge frame outliers). Each was root-caused and corrected in the test implementation; final frozen synthetic run passed **43/43** before acquisition. Failed test attempts were synthetic-only and are counted conservatively in the resource ledger; no payload or real data was touched before freeze.
- Frozen pre-access synthetic report SHA-256 is preserved and matches the pre-access receipt.

## 3. Qualification attempt 1 — implementation defects in helper library v1 (failed; preserved privately)

- **Symptom:** all pilots failed `channels_units_identity` (`units_ok=False`), and physio diagnostic parse failed with `ValueError: could not convert string to float: 'time'`.
- **Root cause (systematic debugging):**
  1. `channels.tsv` uses Greek small letter mu `μ` (U+03BC) in `μV`/`μS`; v1 unit check accepted only ASCII `u` and micro-sign `µ` (U+00B5). Units are semantically valid µV/µS; the check was an implementation glyph-normalization defect, not a dataset unit failure.
  2. `task-rest_physio.tsv.gz` has no header at row 0 but contains two embedded header rows (`time\tcardiac\trespiratory`) later in the file; v1 assumed either a single header at row 0 or headerless only, and its float conversion failed on the embedded header.
  3. v1 header parser also included `[Coordinates]` `ChN=x,y,z` lines (3 fields) as channel-info lines; corrected before final run to parse only 4-field `[Channel Infos]` lines.
- **Correction (versioned):** `icme_r2a_lib_v2.py` — accept equivalent micro unit glyphs (U+00B5/U+03BC/ASCII u) and parse BIDS headerless physio TSV by sidecar columns. Original `icme_r2a_lib.py` and pre-access receipt preserved unchanged. No thresholds changed. Failed public outputs and script copied to private `attempts/failed_qualification_attempt_1/`. Resource use counted (wall 9.225 s, CPU 9.052 s, max RSS ~1.09 GB).

## 4. Qualification attempt 2 — physio structural inconsistency diagnosis (partial; preserved privately)

- **Symptom:** after v2, units gate passed, but physio still reported generic parse failure because embedded header rows were encountered mid-file.
- **Root cause:** all three selected physio TSV.gz files are structurally inconsistent: two embedded header rows separating three numeric segments, one duplicated numeric segment, and median time step `0.010080645 s` (~99.2 Hz) vs sidecar `SamplingFrequency=496.0` (~5× mismatch). This is a **genuine dataset metadata/physio-file limitation**, not a parser threshold issue. Silently skipping headers/concatenating/resampling physio would hide provenance and was not done.
- **Correction (versioned):** `icme_r2a_lib_v3.py` reports physio fail-closed with structured diag (`parse_ok=false`, issues: embedded header rows, multiple segments, sidecar sampling-frequency mismatch, duplicate numeric segment, segment summaries) and does not use physio for gating/timing offset. No thresholds/methodology changed. Attempt-2 outputs preserved privately in `attempts/qualification_attempt_2_lib_v2/`. Resource use counted (wall 6.235 s, CPU 6.145 s, max RSS ~1.09 GB).
- **Regression tests:** `icme_r2a_repair_regression_tests.py` / `ICME_R2A_REPAIR_REGRESSION_REPORT.json` — **12 checks, 0 failures** covering Greek/ASCII units, valid headerless physio parse, inconsistent physio fail-closed structured diagnosis, core support/window/alignment sanity, and preservation of frozen pre-access hashes.

## 5. Qualification attempt 3 — final public-safe outputs

- `icme_r2a_qualify.py` imports `icme_r2a_lib_v3.py`; final run completed wall 7.176 s / CPU 7.085 s / max RSS 1.098 GB (single core), producing `ICME_R2A_QUALIFICATION_RESULTS.json`, `ICME_R2A_TECHNICAL_QC_TABLE.csv`, `ICME_R2A_SUPPORT_ELIGIBILITY.csv`. No hard-fail gate changed by repairs; final results: pilot_A `TECHNICAL_NO_GO` (B720 support fail due real contamination), pilot_B/C `TECHNICAL_BLOCKED` (no hard fail; provenance blocked). No participant replacement, threshold relaxation, repeated parameter tuning, signal-based alignment offset or outcome access occurred. STOP after ICME-R2A.
