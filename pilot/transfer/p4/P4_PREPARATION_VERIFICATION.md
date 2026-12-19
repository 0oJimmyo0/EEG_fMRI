# P4-A — Preparation Verification Report

Status: **PASS** for P4-A preparation artifacts. This is a
preparation/documentation audit only; it does **not** authorize or claim
P4-B execution. Base commit: `64ac489568fe40ee58287077c9ac0e78bfb64454`.
No external data transfer, raw-signal access, feature extraction, fitting,
GPU job, checkpoint change, ACM MM modification or locked NeuroBOLT access
occurred.

## 1. Verification commands and observed evidence

1. `PYTHONDONTWRITEBYTECODE=1 ../env/neurobolt-replication/bin/python -m py_compile pilot/transfer/p4/p4_verify_prep.py`
   → exit code **0**.
2. `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ../env/neurobolt-replication/bin/python pilot/transfer/p4/p4_verify_prep.py`
   → exit code **0**, `schema: p4-preparation-verification-v1`, `passed: true`:
   - required public P4 files present: **10/10**;
   - `config_consistency: true` (`PROPOSED_NOT_AUTHORIZED`,
     `execution_authorized=false`, seed 20261220, base commit, NATVIEW target
     22/min 20, 10 training-core/12 evaluation, TR 2.1, DiFuMo-64, primary
     families BP/pretrained CBraMod, secondary random CBraMod/LaBraM,
     `B_ext=360`, frames `{3:120, 9:40}`, support 120, 12 draws, ratio 3:1,
     inner fit/validation 240/120, arm A/C-fixed targets 3.6/2.4, 960 units,
     unchanged threshold 0.01 and 75% consistency, no downloads/GPU in P4-A);
   - synthetic design arithmetic: N3/N9 total frames **360/360**, inner
     fit/validation **240/120**, synthetic AG(2,3) BIBD **12 blocks/12
     distinct/each participant 4×/36 pairs each 1×**, **108** common-quantile
     checks all in `[0,1)` with N9 starts 0–80 and N3 start 0;
   - P3 closeout evidence: `p3_commit=64ac489…`, **32 cells**, **960 unique
     units**, **1,536 labels**, **4 arms**, P3 postverify **PASS 960/960**, and
     all current P3 code/config SHA-256 hashes match the P3 readiness receipt;
   - public-safety scan: no private participant/scan identifier or
     secret-like token patterns in P4 public files and no raw/prediction
     payload files under `pilot/transfer/p4/`.
3. `git diff --name-only 64ac489568fe40ee58287077c9ac0e78bfb64454 -- pilot/transfer/p1 pilot/transfer/p2 pilot/transfer/p3`
   → empty (P1/P2/P3 untouched).
4. JSON syntax checks: `P3_CONFIG.json` and `P4_PROPOSED_CONFIG.json` both
   valid JSON.
5. Scope check: `git status` shows only the new P4-A public files plus
   `MEMORY.md` and `pilot/transfer/TRANSFER_PROGRESS.md`; no private data,
   caches, predictions, checkpoints, manifests with participant IDs, or
   credentials are present.

## 2. P3 closeout audit evidence

Read-only audit recorded in `P4_P3_CLOSEOUT_AUDIT.md` verified:
- repaired pipe-joined inner-partition seed payload (`p3-inner3|20261219|` +
  sorted participant IDs) in fitting, verifier, protocol, config and explicit
  regression test;
- 960 unique units, 1,536 labels, 4 arms, 32-cell aggregation, 240 units/fold,
  label multiplicity `{1:384, 2:576}`;
- runner readiness-receipt enforcement (fail-closed missing/stale/audit/
  reused/dependency checks) and exact current receipt match;
- final independent postverify 960/960 PASS with zero selection/metric/curve/
  DF differences beyond numeric tolerances;
- reporting-only Markdown corrections separately recorded; no implementation
  defect and no P3 rerun.

## 3. Known limitations and unverified P4-B items (blockers)

- P4-A did **not** inspect any NATVIEW signal files; all NATVIEW details
  derive from official paper/provider/repository documentation and read-only
  ACM MM audit notes. Exact rest-run manifest, volume counts, boundary gaps,
  dummy-volume (`ndvols`) provenance, channel availability after ASR/ICA
  cleanup, provider allowlist bytes and NITRC/institutional confirmation
  remain P4-B pre-outcome gates.
- Exact B1440/N3 (480 contiguous frames, 1008 s) is arithmetically infeasible
  in NATVIEW (10-min rest run ≈286 frames) and in both screened alternatives;
  the proposed `B_ext=360` duration-scaled estimand is a documented change of
  estimand, not exact replication. No concatenation is permitted.
- `nilearn` is absent from the verified P3 interpreter; P4-B target extraction
  requires an approved pinned environment/asset addition and fresh receipt.
- Participant-level power is limited for small effects (nominal MDD80 ~0.030
  at n=12 using P3 median SD 0.03752; ~15% power at the 0.01 threshold);
  therefore the unchanged 0.01 threshold plus CI-excluding-zero rule is
  mandatory, and failure/underpowered interpretation is pre-registered.
- No P4 readiness/execution receipt is generated in P4-A because no P4-B
  execution is authorized; P4_PROPOSED_CONFIG.json is a proposal, not an
  execution receipt. P4-B must not begin without separate authorization.

## 4. P4-A public artifact set

`P4_P3_CLOSEOUT_AUDIT.md`, `P4_DATASET_QUALIFICATION.md`, `P4_SOURCE_MAP.md`,
`P4_PROPOSED_PROTOCOL.md`, `P4_PROPOSED_CONFIG.json`,
`P4_STATISTICAL_ANALYSIS_PLAN.md`, `P4_RESOURCE_AND_ACQUISITION_PLAN.md`,
`P4_PREPARATION_VERIFICATION.md`, `P4_SCIENTIFIC_DECISION.md`,
`p4_verify_prep.py`; plus updated `MEMORY.md` and
`pilot/transfer/TRANSFER_PROGRESS.md`. All public-safe; stop after commit/push
and remote PR verification.
