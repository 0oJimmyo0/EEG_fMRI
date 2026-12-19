# P5-A — Locked-Test and Role Exposure Audit

Status: **P5-A read-only documentation/authorized-training-role audit only**
(2026-12-18). No locked or development NeuroBOLT signals, features, targets,
predictions, outcomes or private manifests were opened. No dataset acquisition,
extraction, role release, fitting or scoring occurred. This audit informs the
proposed internal protocol in
[P5A_PROPOSED_INTERNAL_PROTOCOL.md](P5A_PROPOSED_INTERNAL_PROTOCOL.md) and
the decision in [P5A_SCIENTIFIC_DECISION.md](P5A_SCIENTIFIC_DECISION.md).

## 1. Original role provenance

| Role | Participants | Scans | Window/frame contract | Public provenance |
|---|---:|---:|---|---|
| Training / discovery | 12 | 15 | 567 aligned frames/scan; 8,505 aligned windows; 297.68 min | Pinned NeuroBOLT release `dcec0d2c7fb2e8902b54f5b0245e847667937ea4` (Apache-2.0; official code `b51b966516a9b0c0a87e6ee6a7b997101a443394`); sealed P0 role manifest SHA-256 `dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120`; `pilot/p0/prepare.py` and `pilot/p0/guard.py` enforce the immutable 15-scan/12-participant partition |
| Development | 5 | 6 | 567 aligned frames/scan; 3,402 aligned windows; 119.07 min | Same immutable split and role-manifest digest; participant-disjoint from training and locked test |
| Locked test | 5 | 8 | 567 aligned frames/scan expected per release schema; not inspected | Same immutable split/guards; metadata count only (8 scans) verified in public docs; no test payload opened |

- **Public-safe provenance facts verified from committed docs:** role counts
  (15/6/8 scans; 12/5/5 participants), participant-disjointness, immutable split
  identity, dataset revision, and P0 role-manifest SHA-256 are consistently
  recorded in [DATASET_QA_REPORT.md](../../../pilot/DATASET_QA_REPORT.md),
  [PRIMARY_COHORT_BASELINE_REPORT.md](../../../pilot/PRIMARY_COHORT_BASELINE_REPORT.md),
  [TRANSFER_SOURCE_MANIFEST.json](../TRANSFER_SOURCE_MANIFEST.json),
  [TRANSFER_DATA_FEASIBILITY.md](../TRANSFER_DATA_FEASIBILITY.md), and
  [TRANSFER_PROGRESS.md](../TRANSFER_PROGRESS.md).
- **Private split provenance:** the P0 sealing script
  `pilot/p0/prepare.py` read the private split file
  `.work/runs/neurobolt-round2/split.json` before decoding signals, hashed it
  into the P0 manifest, and recorded only role counts/hashes publicly. The
  exact participant/scan identifiers and private manifest contents were not
  opened in P5-A and are intentionally not committed.
- **Original paper split is separate:** the NeuroBOLT paper reports a 18/5/6
  scan intersubject split; committed docs repeatedly record that the paper
  split intersects the project's locked test cohort and therefore exact
  paper-split reproduction is **BLOCKED** under the lock (e.g.
  [BASELINE_FIDELITY_AUDIT_REPORT.md](../../../pilot/BASELINE_FIDELITY_AUDIT_REPORT.md),
  [BASELINE_NEUROBOLT_REPORT.md](../../../pilot/BASELINE_NEUROBOLT_REPORT.md)).
  P5-A does not weaken or reinterpret that lock.

## 2. Historical exposure of the development partition

The five development participants/six scans are **previously exposed** and are
**not** eligible as untouched confirmation. Recorded historical uses include:

| Historical stage/docs | Documented development use | Consequence |
|---|---|---|
| Four-participant pilot/bridges ([ICME_PILOT_REPORT.md](../../../pilot/ICME_PILOT_REPORT.md), [BASELINE_NEUROBOLT_REPORT.md](../../../pilot/BASELINE_NEUROBOLT_REPORT.md), [BASELINE_NEUROBOLT_SCALING_REPORT.md](../../../pilot/BASELINE_NEUROBOLT_SCALING_REPORT.md), [BASELINE_UNEBOLT_REPORT.md](../../../pilot/BASELINE_UNEBOLT_REPORT.md), [BASELINE_CBRAMOD_REPORT.md](../../../pilot/BASELINE_CBRAMOD_REPORT.md)) | Repeated scoring/evaluation on the unchanged five-participant/six-scan development cohort after calibration selection; preprocessing/view diagnostics and method comparisons were iterated on these development participants | Development outcomes influenced historical research decisions and hypotheses; development is not independent and must not be used for confirmation or new selection |
| P0 correction-v2 and F0/F0.1/F0.2 ([PRIMARY_COHORT_BASELINE_REPORT.md](../../../pilot/PRIMARY_COHORT_BASELINE_REPORT.md), [BASELINE_FIDELITY_AUDIT_REPORT.md](../../../pilot/BASELINE_FIDELITY_AUDIT_REPORT.md), [F0_2_LABRAM_CACHE_REPORT.md](../../../pilot/F0_2_LABRAM_CACHE_REPORT.md)) | All six development scans scored after calibration freeze; feature replay/audits inspected all 21 permitted train+development scans; feature identity/parity verification loaded development EEG/features but not locked test data | Development features and targets already exposed across audits; no pristine held-out status remains |
| Feature/model QA, preprocessing/factorial diagnostics and later exploratory work | Development scans used for timing/alignment/shift controls, feature-provenance checks, and exploratory report diagnostics; P0 registry explicitly records `locked_test_access: false` but exposes development metrics | Development cannot be promoted to evaluation or used to choose the confirmatory condition; P5-B must not load development signals/targets |

**Development conclusion:** treat the five development participants/six scans
as permanently exposed historical development material. They may remain in
preserved reports but are excluded from the proposed P5-B confirmatory fit,
selection, QA gating and evaluation.

## 3. Historical exposure of the locked-test partition

**Audit finding:** no committed report, verified receipt, public result or
authorized pipeline record shows access to locked-test signals, features,
targets, predictions, outcomes or private test manifests. Specifically:

- `pilot/p0/guard.py` roles/`require_scans` fail closed on any role not in
  `("train", "dev")`: `raise ValueError("P0 cannot read locked test scans")`.
  `pilot/p0/prepare.py` builds the allowlist from `split["train"]` and
  `split["dev"]` only, records `locked_test_scan_count` without reading test
  paths, and seals `roles` excluding test contents.
- Committed P0/verified registry/P1/P2/P3/P4-B0/T1/D1/F0.2 reports repeatedly
  record `locked_test_access: false`, `test_access: false`,
  `development_access: false` / `development_read: false` where applicable,
  and state that five test participants/eight scans were excluded before file
  reads. A repository-wide search of committed docs/results found **no** JSON
  flag `true` for locked-test/test/development access.
- P4-B1/P4-R NATVIEW and P4-S0 ds006040 work used separate cohorts/metadata or
  closed private NATVIEW qualification, not NeuroBOLT locked-test signals.
  P4-S0 was metadata/source-only and did not access NeuroBOLT data.
- F1a NeuroBOLT anchor was blocked before data/model execution and explicitly
  recorded no access to locked participants; ICLR/ICML/D0/T1 diagnostics were
  training-role only; P1–P3/P4-B0 used verified training-role caches only.
- No committed document reports any held-out locked-test score, prediction,
  outcome, feature cache or performance comparison from the five locked test
  participants/eight scans.

**Residual limitation:** committed Git/receipt history cannot prove a
negative about unlogged private filesystem access outside authorized/recorded
pipelines. The defensible statement is: **no prior experiment in the
authorized, documented history accessed locked-test outcomes; the lock remains
intact and must be enforced by fresh scoped access, receipt and guard checks
before any future test evaluation.** P5-A records this as a bounded audit
statement, not a claim of omniscient negative proof.

## 4. Existing feature and target contract reproducibility audit

| Contract element | Verified implementation/source | Can be reproduced exactly for locked test? |
|---|---|---|
| EEG source/preprocessing | NeuroBOLT release `.set`/`.fdt`, 26-channel locked order, 250→200 Hz event-preserving resampling, `R149` scanner triggers, 0.5-Hz zero-phase FIR high-pass, centered inclusive 16-s window using 3201-sample extended mean, 501 common support frames 33–533 inclusive, TR 2.1 s, µV units and `/100` encoder scaling | **YES, with fresh pinned extraction** from the exact release files and frozen code/hash receipt; no new preprocessing/filter design. Historical P0/F0.2 audit established the contract and the executive code paths; exact P4B_SOURCE_AUDIT documents formulas/order |
| Band-power feature | 520-d: 4 ordered 4-s Welch blocks (`nperseg=400`, 0.5–45 Hz five bands, log max density 1e-12) × 26 channels, exact `[time_block, channel, band]` transpose/order | **YES** CPU determination from frozen EEG windows; existing verified training-role cache; test extraction uses same code after frozen protocol |
| Pretrained CBraMod feature | Official CBraMod revision `b9e961003214326972c567eff390e75b0287e32a`, checkpoint `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`; `proj_out=nn.Identity()`, `/100`, tokens mean over channels then 4×4-s time bins → 800-d | **YES in principle** via frozen inference only, with code/checkpoint state hashes and synthetic/real parity gates. Historical cache provenance caveat (older revision constant in one historical script) was resolved through P0 correction-v2 official replay; locked test extraction must use only official `b9e9610…` + verified checkpoint hash; no training/fine-tuning |
| Secondary controls (if later authorized) | Random CBraMod seed 12345 state hash; pretrained LaBraM official `c431221…` + checkpoint `7c505838…bc57c37c`, 26-channel vocabulary/pooling | **YES in principle** via frozen extraction after recorded state hashes; F0.2 verified Stage D LaBraM features exactly on 21 permitted scans but README environment mismatch and historical cache caveats remain documented; not part of primary confirmatory test in this proposal |
| Target | Release-direct ordered DiFuMo-64 BOLD pickles, 64 ROI columns (two global columns dropped), 567 frames/scan, no extra target filter/normalization; publisher checksum verification | **YES** directly from pinned release pickles after checksum validation; release-direct target already includes official masker detrend/standardize/motion processing per run; no new target extraction/normalization proposed. Paper-native 0.15-Hz/per-run scaling path remains separate and retrospective, not part of P5-B |
| Role/access enforcement | P0 role manifest digest `dc542c4f…9bc120`, guard/fail-closed loader, private manifests | **YES** with fresh scoped P5-B locked-test allowlist/readiness receipt; no current access authorized |

**Important limits carried forward:** exact official paper reproduction remains
partial/blocked (paper split intersects locked test; NeuroBOLT README
environment mismatch; historical CBraMod/LaBraM cache caveats documented). The
P5-B confirmatory test targets the verified **project-matched P0/P3
release-direct feature/readout contract**, not a paper-native reproduction.
P5-A did not load any model, checkpoint, feature or signal array.

## 5. Audit conclusion

- Roles are immutable, participant-disjoint and documented by a sealed P0
  manifest digest: 12 discovery participants/15 scans, 5 exposed development
  participants/6 scans, 5 locked test participants/8 scans.
- Development is historically exposed and cannot serve as confirmation or
  selection data.
- No authorized/recorded prior experiment accessed locked-test outcomes; the
  lock remains protected and is treated as unexposed in recorded history with
  the stated documentation-only limitation.
- Existing feature/target/role contracts are reproducible with pinned official
  sources, code, checkpoints and fresh readiness/evaluation-isolation receipts;
  P5-A itself performed no extraction or access.
