# P5-A — Resource and Authorization Plan (Proposal Only)

Status: **PROPOSED ONLY — NOT AUTHORIZED, NOT SPENT.** P5-A performed only
lightweight local CPU read-only documentation/source/static inspection. It
used **zero** dataset payload transfer/access, **zero** GPU/Slurm jobs, **zero**
feature/target extraction, **zero** role release/fitting/scoring and **zero**
new checkpoints. No locked/development NeuroBOLT data and no private/sealed ACM
MM data were opened. P4-S0 NO-GO remains in force; this document proposes
resource envelopes for a future separately authorized P5-B stage and retains
conditional external figures for reference only.

## 1. P5-B proposed NeuroBOLT locked-test internal confirmation envelope

| Resource | Proposed cap | Basis / exact bounded scope |
|---|---:|---|
| New dataset/access scope | **5 locked-test participants / 8 locked-test scans only** from pinned release `dcec0d2c7fb2e8902b54f5b0245e847667937ea4` | Exact private 8-scan allowlist/role manifest binding P0 manifest digest `dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120`; **0 development-role access**, no external dataset, no ds006040/ds003768, no ACM MM private/sealed data |
| Test source objects / transfer | Estimated **354,483,104 B** for 24 source objects if not already local (8 scans × [5,516,104 B `.set` + 38,640,000 B `.fdt` + 154,284 B release-direct DiFuMo-64 target pickle]); **cap ≤1,000,000,000 B** decimal | Single-scan sizes are from committed `F1a` metadata-only availability check; fresh private manifest must verify actual release checksums/sizes/file names before access. Only locked-test files needed for frozen contract; no full-dataset acquisition, no dev scans, no provider payload in P5-A |
| New feature extraction | CPU band power + **frozen GPU inference only** for primary `pretrained_cbramod`; optional secondary random CBraMod/LaBraM only if explicitly included in P5-B authorization | Existing verified training-role caches reused after hash checks; test features freshly extracted with frozen P0/P3 contract and official checkpoint/source hashes; no model training/fine-tuning, **0 new checkpoints**. Historical D1 rate: 3 models ×15 scans ×501 frames =22,545 rows in 197 s ≈114.4 rows/s; test 8 scans ×567 rows ×3 models =13,608 rows ≈119 s compute (primary CBraMod alone 4,536 rows much smaller). Cap includes load/overhead |
| GPU | **≤0.5 A6000 GPU-hour**, at most one bounded frozen-inference job | Zero training; existing verified CBraMod/LaBraM checkpoints only; if only primary CBraMod is authorized, actual expected compute is well below cap; no GPU in P5-A |
| CPU | **≤8 CPU-core-hours** total including readiness/tests, 768 outer Ridge fits, 1,152 Arm-A inner folds, independent postverify/replay and aggregation | P3 ran 960 unique units in 332.4 s wall on 12 workers with 1,703.6 MB archives (conservative CPU cap here); P5-B has 768 outer/1,152 inner configs at fixed B=1440/B=720, 4 universes×12 draws×2 budgets×2 N×2 families×2 arms; no 32-cell sweep |
| Peak private storage | **≤5 GiB** (5,000,000,000 B decimal cap proposed) | Test raw ≈0.354 GB if transferred + feature arrays/caches small (<0.2 GB) + 768 fit archives compared with P3 1.70 GB/960 units + logs/readiness/private predictions; no duplicate training raw/caches; owner-only private namespace outside Git |
| New checkpoints / training | **0** | Frozen linear Ridge readouts only; no neural training/fine-tuning, no new weights; existing verified source/checkpoints reused |
| Slurm/GPU in P5-A | **none** | P5-A is CPU static/documentation only; P5-B one bounded GPU job only after fresh readiness receipt and separate authorization |
| Failure/replay overhead | Within caps | Preserve failed attempts and logs; abort on stale/missing receipt, unauthorized role/file, checksum/parity/shape/finite/trigger/ROI failure, or resource breach; no retuning after test outcome |

## 2. P5-B compute composition and resource rationale

- **Outer fit configurations:** 4 discovery universes × 12 BIBD draws × 2
  budgets (B=1440/B=720) × 2 N conditions (N=3/N=9) × 2 primary families
  (band power/pretrained CBraMod) × 2 arms (A/C-fixed) = **768** prespecified
  outer Ridge fits; Arm A uses 3-fold inner partitions per
  dataset-family → 4×12×2×2×2×3 = **1,152** inner fit partitions (alpha grid
  11 shared-SVD); Arm C-fixed uses outer SVD/bisection only. Each fit uses
  ≤B=1440 allocated rows and 520/800 features/64 ROI outputs; no neural
  training. `P3` 960 units provides a conservative empirical CPU/archive
  reference; the proposed caps leave headroom for readiness tests, independent
  replay/postverify, and one GB-scale test feature extraction.
- **Common-reference/prediction archives:** private only, outside Git; public
  outputs aggregate/anonymized. If predeclared technical QA fails or locked
  test files do not match frozen release checksums, stop before fitting/scoring
  and do not substitute development participants.
- **Environment:** reuse existing verified project interpreter/package stack
  from P3/P0 (Python 3.11.5, NumPy 2.4.2, SciPy 1.17.0, scikit-learn 1.8.0,
  MNE 1.12.1, PyTorch 2.12.1 etc.) without shared-environment mutation; any
  new dependency requires separate approval/receipt. Existing verified
  CBraMod/LaBraM source/checkpoints only; exact code/config/state hashes bound
  in fresh P5-B readiness receipt before test access.

## 3. Conditional external ds006040 resource reference (not requested now)

If a future cross-project release and separate authorization ever revisit
Strategy B, P4-S0 conditional figures remain the reference baseline (not
authorized or re-spent here): Q0 metadata/header screen **644 objects /
466,843,377 B**; Q1 minimal qualification payload **224 objects /
16,190,249,905 B**; optional ECON expansion **+224 / +16,201,233,574 B**;
proposed peak storage ≤40 GB for Q1 (≤75 GB optional combined); ≤4 CPU-hours
for technical qualification, zero GPU during qualification; future matched
19-channel discovery bridge + external test ≤24 CPU-core-hours and ≤0.5 A6000
GPU-hour, zero new checkpoints. These figures require fresh independent
provider-manifest verification and independent source-level/empirical checks
because `p4s0_verify.py` only checked documentation consistency/hardcoded
arithmetic/stop records, not independent manifest truth or actual technical
eligibility (see [P5A_VERIFICATION_REPORT.md](P5A_VERIFICATION_REPORT.md) §5).
Strategy C discovery-only submission requires **zero** new data/compute
resources beyond existing verified artifacts and public-safe documentation.

## 4. Authorization and privacy controls

- P5-A itself has **no** authorization for locked/development data access,
  feature/target extraction, fitting/scoring, GPU/Slurm, external dataset
  acquisition, ACM MM modification/private/sealed data or new checkpoints. It
  stops after P5-A commit/push.
- A future P5-B needs a new explicit reviewer authorization and fresh
  `CURRENT_STAGE.md` transition; only then may a fresh readiness receipt be
  minted and the 8 locked-test scans accessed through fail-closed guards. All
  raw test objects, private allowlists, per-participant mappings, predictions,
  targets, archives and logs remain outside Git; only validated public-safe
  aggregate documentation may be committed.
- Current budget ceilings from earlier stages do **not** automatically carry
  forward or authorize P5-B; the proposed caps in §1 are requests for separate
  approval, not spent resources. No active jobs/shared environments/existing
  private runs were modified in P5-A.
