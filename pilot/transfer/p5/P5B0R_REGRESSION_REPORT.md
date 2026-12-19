# P5-B0-R — Regression and Verification Report

Status: **PASS — all synthetic/adversarial tests and accepted-artifact
preservation checks pass.** Scope: CPU-only bounded evaluation repair; no real
locked-test/development data access, no GPU jobs, no new checkpoints/training,
no scientific outcome scoring, no 768-fit rerun.

## 1. Fresh verification commands and results

Executed from `.work/t0-transfer` using the verified interpreter
`.work/env/neurobolt-replication/bin/python` with
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` and `-B`:

1. **Compile changed/new evaluation modules/tests**
   - Command: `py_compile` on `p5b0_guard.py`, `p5b0_statistics.py`,
     `p5b0_stage_c_test_qualification.py`, `p5b0_stage_d_prediction.py`,
     `p5b0_stage_e_scoring.py`, `p5b0r_provenance.py`,
     `p5b1_production_loader.py`, `test_p5b0.py`, `test_p5b0r.py`.
   - Result: **PASS** — 9 files compiled, exit 0.
2. **Full synthetic/regression test suite**
   - Command: `python -B -m unittest discover -s pilot/transfer/p5 -p 'test_p5b0*.py' -v`.
   - Result: **PASS — Ran 23 tests in 59.718s, OK** (8 preserved P5-B0
     training tests + 15 new P5-B0-R adversarial tests; 0 failures/errors).
   - Conservative `time` measurement: `WALL=61.95 CPU_USER=22.05 CPU_SYS=3.10`
     seconds for that final run. Including development/iteration test runs and
     read-only provenance/diagnostics, conservative additional CPU allocation
     is **< 0.15 CPU-core-hours** (cap ≤2 additional CPU-core-hours; 0 GPU,
     allocated 1 worker single-threaded). No new persistent private files were
     written; private tree remained after all checks at **829,421,413 bytes**
     (cap 5,000,000,000 B).
3. **Accepted P5-B0 run_04 provenance and byte-identical artifact check**
   - Read-only call:
     `verify_training_provenance(PRIVATE_ROOT, P5B0R_EVALUATION_CONFIG_JSON)`
     using the new config/provenance implementation; elapsed `1.009 s`.
   - Result: **PASS** — verified all **768/768** fit artifact files against
     their fit-manifest SHA-256 and byte sizes, exact fit-artifact coverage,
     and actual accepted binding files:
     - public training execution receipt: `8ffde69661f037847a7682d70a887d0eced4909e77bcf86e6847500cdda0b9b0`
     - private execution receipt: `67d1b3686438aa0cb2c63f9181f2150bd974e12fff1d6e2f088be9c42abf7bb2`
     - fit manifest: `ec83c7dca039f23ce0a3fae14d330f1a45274574b013e347d1016809ec667e6d`
     - independent Stage B report: `450cc92a6fd506a3888bcdb5c5ff317b9dc95526482d85dd1bbbfcd4a74acbf7`
     - reference variances: `41c7d4b3709061f55ade131a86a574b61710fdb034988ac03bd57961ab772991`
     - allocations: `abde39d6f78d2b73fbb3a46c952b8246de13709d5c98bb555caf0a7fbdfaaa89`
     - preserved original readiness receipt: `67a8819347d710eb31ff5e635f742301e5abff05d960b6b13f87a7481b03c57d`
   - No training fit was executed; no accepted artifact/private attempt was
     modified/deleted. Original public P5-B0 files/config/protocol/receipts
     remain unchanged; only evaluation code/tests and documentation changed.
4. **Superseding code/config hash record**
   - Generated `P5B0R_EVALUATION_CODE_HASHES.json` separately from original
     P5-B0 evaluation code hashes at `af16587…` (computed via `git show` without
     touching private receipts) and current superseding hashes/config hash.
   - Key superseding config hash:
     `055adc75dabf7f5ece58106a8c030530feaaaaa46f217e12b65c9985fa4c7698`.

## 2. Adversarial requirement-to-test matrix

| Required adversarial property | Test method(s) | Result |
|---|---|---|
| Stage C succeeds without any target arrays/source files and creates no target archive | `test_02` (removes target source dir, reruns Stage C, checks output file set/receipt flags/keys), template C/D setup also ran with targets quarantined | PASS |
| Attempted target decoding before prediction freeze fails | `test_05` direct `load_and_decode_targets(freeze_token=None)`, invalid token, token binding mismatch; `test_11`/`test_12` freeze failures before target loader | PASS |
| Stage D cannot consume target-bearing/unknown archives | `test_06` adds target key to feature archive and updates receipt hash; Stage D rejects before output | PASS |
| Missing or incorrect fit-artifact hashes fail | `test_07` corrupts artifact bytes (provenance hash fail) and removes mandatory `artifact_sha256` (validator fail) | PASS |
| Stale or fabricated receipt declarations fail against actual artifacts | `test_08` edits accepted public receipt bytes; separately mutually-agreeing bogus declarations differ from accepted/actual chain | PASS |
| Unauthorized roles and incorrect split membership fail | `test_09` role changed to development; fabricated non-split scan ID; wrong split source hash; all fail closed | PASS |
| Incorrect electrode, trigger, frame and ROI ordering/identity fail | `test_10` swapped electrodes, irregular trigger spacing, wrong frame count, swapped ROI columns target QA; `test_15` corrupted `.fdt` checksum before parser | PASS |
| Altered predictions fail before target decoding | `test_11` modifies prediction bytes and hides target files; fails prediction hash before target access/state/output | PASS |
| Invalid/incomplete prediction coverage fails | `test_12` drops manifest entry leaving extra prediction file; fails exact coverage before target access/state/output | PASS |
| Repeated scientific scoring is blocked (including different output dir) | `test_04` successful scoring then second call different output dir fails; state unchanged; `test_10` failure state also blocks retry | PASS |
| Participant-macro metrics and exact tests match independent reference | `test_03` independently recomputes secondary metrics, primary interaction, exact sign-flip counts, t-CI and deterministic bootstrap draws from fixture arrays/predictions/targets | PASS |
| Complete production-oriented C/D/E sequence on synthetic fixtures | Template builds/runs C/D with targets absent; `test_03` runs E and validates entire result/state/trace; `test_02` reruns C; `test_15` production-format path | PASS |
| Target QA failure stops without substitution/outcome exclusions | `test_10` target ROI QA failure writes `TECHNICAL_INVALID_OR_BLOCKED` failure receipt, no summary, `outcome_dependent_exclusions=false`, `no_substitution=true`, consumed state blocks retry | PASS |
| Source-object checksum failure distinguished from target value decoding | `test_13` corrupts pickle bytes after metadata; failure receipt shows read started/checksum not verified/decode not attempted/values not decoded; `test_03`/`test_10` show checksum verified before decode events | PASS |
| Production envelope/private-root/authorization fail closed | `test_02`/`test_15` synthetic fixture constraints; `test_14` production status not authorized and no auth/readiness/allowlist files present; default C/D/E calls raise `PermissionError` | PASS |
| Preserved P5-B0 training regression tests | `test_p5b0.py` all 8 tests (config, roles, BIBD/seed/budget/design, scaler/Ridge/effective-df parity, alpha selection, common reference, exact tests/classification, default fail-closed/guarded loader) | PASS |

## 3. Synthetic fixture and scope notes

- New fixture is synthetic-only: 8 synthetic scans/5 synthetic participants,
  4 triggers/support frames with 16 tiny accepted-fit artifacts, synthetic raw
  NPZ EEG source arrays (26 channels, 250 Hz, annotations R149), synthetic target
  DataFrames, synthetic accepted-provenance files and synthetic split. It uses
  the real pinned official CBraMod source checkout and official checkpoint on
  CPU (`test_01`, template Stage C, `test_03`, `test_15`), but no real
  locked-test/development source or private test manifest.
- `test_15` additionally exercises the production EEGLAB-format path with
  synthetic checksummed `.set/.fdt` files and an in-memory `RawArray` at the MNE
  `read_raw_eeglab` parser boundary (no `eeglabio` writer/real source data).
  The MNE binary EEGLAB parser on real release files and GPU/autocast parity
  against historical P0/P3 caches are not executed in this repair and remain
  explicitly noted production-readiness limitations in
  `P5B0R_READINESS_DECISION.md`.
- No real scientific scoring occurred: tests use synthetic predictions/targets
  in temporary directories only; production default authorization files are
  absent and all real Stage C/D/E calls fail closed.

## 4. Public safety / preservation

Public files contain only aggregate counts/hashes, code/config hashes and
synthetic fixture identifiers (generic synthetic `sub01`-style fixture roles in
unit tests only). No real participant identifiers, raw signals, private
manifests, real predictions, targets or coefficients were committed. Original
P5-B0 receipts/docs/configs/remain preserved; superseding hashes are recorded
separately in `P5B0R_EVALUATION_CODE_HASHES.json`.
