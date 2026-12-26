# P6-B0 — Verification Report and Readiness Decision

## Decision

**`READY_FOR_P6_B1`** — protocol/configuration/allocation-manifest freeze and synthetic readiness are independently verified (planning readiness only). **P6-B1, P6-C, P6-D and all later stages remain NOT AUTHORIZED.** No real participant-level feature extraction, model execution/inference, BOLD target decoding, scientific Ridge fitting/scoring, GPU job, payload acquisition, checkpoint download or shared-environment modification occurred in P6-B0.

## 1. Frozen plan, contract and manifest identity

- **Frozen config:** `P6B0_FROZEN_CONFIG.json`, 44,658 B, SHA-256 `3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92`.
- **Public-safe anonymized allocation manifest:** `P6B0_ALLOCATION_MANIFEST.json`, SHA-256 `692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b`; 432 canonical allocations (`4 folds ×12 draws ×3 budgets ×3 N`), 100 unique inner partition sets, exact slot-rank segments/incidence/pair-balance/temporal-nesting arithmetic, no real participant/scan identifiers.
- **Implementation/reference/test/verifier scripts:** `p6b0_protocol.py` SHA-256 `38353e5073a7abbee0612a109b6597208ca46796422059fda157b8060bd7bf99`; `p6b0_reference.py` SHA-256 `d0c9fd5cb1a2f2d2c137982daa9c00c2b1e29b687e87c64e8a63e58a370946e5`; `test_p6b0.py` SHA-256 `a7ccff97ebb5fea6d8183bffedb884f8ea07d63e55744b0365cbb31b219f5ee4`; `p6b0_independent_verify.py` SHA-256 `0169eed42e546a264f7722d78cea3c56f86ad3571268b6a1365ab78522db792f`.
- **Preserved P6-A1/P5/P3/P4B/P7-A1a contracts:** P6-A1 config SHA-256 `983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b`; P6-A1 protocol SHA-256 `cb92ebf6aa3573ea35dbcbf01f14b9f7c05187f795313ce79dd4ab57da460bcd`; P6-A1 matrix hash matches config reference; P5-B0 config SHA-256 `21cb2b42eea3189db97af3ccf2d8428e220ce9965d9d3863fe4f86e3afd1063d`; P3 config SHA-256 `ddab431aa42f23357e011935ff0b4a718739b563a1d5cc6e58e1c3a78c1e70d1`; P4-B config SHA-256 `52d58f82ca30da91accd8b15407262c7a2677c298c65be8810e927434ab4e5d8`; P7-A1a scientific decision remains `TECHNICAL_NO_GO`. All six qualified families and blocked F3/F4 statuses match P6-A1 matrix exactly; no historical artifact was modified.

## 2. Fresh verification evidence executed

### 2.1 Production synthetic and contract suite (`test_p6b0.py`)

- Command: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 pilot/transfer/p6/p6b0/test_p6b0.py`
- Result: **Ran 29 tests in 0.169 s, OK, exit 0**; measured process CPU ~1.01 s; peak RSS ~143 MB. Test suite uses only synthetic arrays and read-only config/historical hash checks.
- Coverage: config/manifest hash & schema; 432 allocations exact budgets/contiguity/bounds/slot distinctness; temporal nesting across lengths `{40,60,80,120,160,240,480}`; AG(2,3) 2-(9,3,1) BIBD and N6 complements 2-(9,6,5) incidence/pair balance; N3/N6 disjoint partition same draw; 100 unique inner partition sets, 3-fold participant-disjoint sizes/frame budgets/identical across budgets/arms; exact scan-metric formulas/no self-normalization/budget-local NMSE/failure cases; positive/negative/null estimand signs and sign convention; exact sign-flip n=5/n=12 minima and null behavior/failure cases; Holm golden test; bootstrap/paired-t diagnostics; synthetic positive/negative/null/progression proxy; Ridge reference vs scikit-learn StandardScaler+Ridge(solver="svd") parity; effective-df trace identity/monotonicity/300-step bisection; zero-variance/rank-deficient/failure cases; PCA training-only fit/no held-out leakage/explained-variance parity vs official sklearn PCA/rank-cap fail-closed; historical P6-A1/P5/P3/P4B/P7A1a preservation checks; six family dimensions/contracts and blocked statuses.

### 2.2 Manifest deterministic check

- Command: `python3 pilot/transfer/p6/p6b0/p6b0_protocol.py --check`
- Result: **PASS** — regenerated manifest equals shipped `P6B0_ALLOCATION_MANIFEST.json` exactly; `allocations=432`, `inner_sets=100`.

### 2.3 Fresh independent verifier (`p6b0_independent_verify.py`)

- Command: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 pilot/transfer/p6/p6b0/p6b0_independent_verify.py`
- Result: **`P6B0 VERIFICATION PASS checks=130 failures=0 decision=READY_FOR_P6_B1`** (receipt `P6B0_VERIFICATION_RECEIPT.json`); independent verifier process CPU ~2.16 s, wall ~2.89 s, peak RSS ~150 MB.
- Independent category counts: config 24; representation 34; historical 8; synthetic 18; resource 11; allocation 15; deliverables 16; decision 3; public safety 1. All checks PASS, 0 failures. Production synthetic test suite fresh PASS=True; production deterministic manifest check fresh PASS=True.
- Independent checks include an independently written AG(2,3)/N3/N6/N9 slot allocation, temporal-start, inner-partition and full-manifest reconstruction compared against all 432 shipped allocations/100 inner sets; independent balance/pair-cooccurrence/temporal-nesting checks; P6-A1 matrix-to-config exact variant/checkpoint/precision/status comparisons; independent synthetic common-reference/Pearson/sign-convention/exact sign-flip/Holm/Ridge-SVD/df-trace/bisection/PCA/constant-target-failure tests; exact P6-B1/C resource count/cache/prediction arithmetic; public-safety scan over all public files (no participant/scan IDs, private paths, credentials, private manifests/hashes or binary/private file types); deliverable/decision consistency; historical contract hash preservation.
- First verifier attempt failed only on two non-methodological issues: a missing self-generated receipt on first invocation and a case-sensitive substring check on the historical sign-interpretation sentence. Logs preserved privately; verifier check fixed, protocol/config/manifest/methodology unchanged; subsequent fresh run PASS 130/0.

## 3. Task/contract readiness checklist

| Requirement | Verification evidence | Status |
|---|---|---|
| Exact budget/participant-allocation arithmetic, balance, matched contiguous windows, identical allocation manifests across representations | 432 allocations recomputed exactly; all budget sums exact; BIBD/complement pair balance and 12-draw marginal balance; temporal nesting zero violations; manifest shared by all six 19ch + four 26ch families and arms | PASS |
| Matched observation support and representation comparability | All families share 501-frame support 33–533, release-direct DiFuMo-64 target, 16-s pre-trigger/centering contract, allocation/inner manifests; P6-A1 qualified Track A dimensions/precision/checkpoints preserved | PASS |
| Partition isolation and leakage prevention | 4 participant-disjoint outer folds (9 fit/3 held); outer-held never in allocation/inner/scaling/α/complexity/PCA/reference variance; inner 3-fold participant-disjoint partitions depend only on universe+allocated set; 26ch/19ch results separated; decomposed/target access rules frozen | PASS |
| Nested-validation and regularization semantics | 3-fold inner fit `2B/3`/validation `B/3`; extended 13-point α grid; historical 11-point sensitivity; Arm C `rho=0.01` 300-step df bisection; tie rule corrected lowest-α; PCA ranks64/128 fold-local/train-only/rank-cap; Ridge parity vs official sklearn | PASS |
| Estimand signs, aggregation, uncertainty, multiplicity | Synthetic positive/negative/null validation of `G=NMSE(N3)−NMSE(N9)`, `I=G_r−G_C1`; negative-I interpretation preserved; participant-macro/ROI-macro common-reference formula/no self-normalization; exact 2^12 sign-flip and Holm 10-test family; 12-participant units/no fold/draw/ROI/seed inflation; training-universe/draw descriptive reporting | PASS |
| Synthetic positive, negative, null and failure cases | 29-test production suite + independent synthetic checks PASS; constant/nonfinite/target-variance/rank-cap/sign-flip failure cases fail closed | PASS |
| Historical results and frozen P6-A1 contracts preserved | P6-A1 config/protocol/matrix hashes and all six qualified family contracts/blocked statuses match; P5-B0/P3/P4B config hashes preserved; P7-A1a NO_GO decision preserved; no historical file modified | PASS |
| Recalculated P6-B1/C/D compute/storage/cache/runtime/resources | Exact counts/caches/predictions/fit artifacts/re-derivations in resource plan/config checked independently; caps proposed separately, old projections superseded by erratum | PASS (planning; caps not authorized) |
| Public/private safety and no execution in P6-B0 | Public-safety scan clean; no participant/scan IDs, private paths/hashes, raw data/predictions/targets/checkpoints; zero GPU/payload/features/fits; P6-B0 private root 18,873 B apparent/≤496 KiB block ≪500 MB, conservative CPU accounting <0.25 core-h ≪4.0, GPU0 | PASS |
| P6-B1/C/D authorization boundary | Config/research plan/SAP/next-stage proposal explicitly state NOT AUTHORIZED; decision is planning readiness only; stop after P6-B0 | PASS |

## 4. P6-B0 resource accounting (actual)

- **Caps:** ≤4.0 CPU-core-hours; ≤500,000,000 B new private storage; 0 GPU; 0 neural payload; 0 checkpoints; 0 shared-env edits.
- **Observed/conservative accounting:** private planning root `18,873 B` apparent (`496 KiB` block usage reported by `du -sh`), containing logs/receipts/read-only literature API check summary only (all private, outside Git; no raw/feature/target/checkpoint files). Synthetic test run measured ~1.01 CPU-s, independent verifier run ~2.16 CPU-s; add conservative interactive/source/read/config-generation overhead and failed test/verifier attempt reserve => conservative total **<0.25 CPU-core-hours** (cap4.0) and storage **<0.5 MB** (cap500 MB). GPU **0**, new payload **0 B**, new checkpoints **0**, shared-env edits **0**. Failed first test-run attempt (two test-script assertion issues: exact-float check and PCA rank-cap fixture dimensionality) and first verifier attempt (missing self-receipt/case-sensitive check) are preserved privately; no methodology/implementation defect in the frozen protocol/manifest/data semantics remained after correction.
- **Fresh quota snapshot:** home `52.7G/186.3G` soft/`232.8G` hard, `297,213` files; group `/data/neurogroup` `24.3T/25.5T` quota/`25.9T` limit (last reported 2026-12-19 21:43:07); global panfs `4.0/5.8 PiB` (69%, `1.9 PiB` available); unrelated active job `15455151` untouched. Existing task-local P6-A1 artifacts/environments not modified.

## 5. Unresolved blockers, limitations and conditions

- **Authorization:** P6-B1/C/D are **not authorized**; proposed caps (P6-B1 CPU24/GPU6/storage40GB; P6-C CPU12/GPU4/storage10GB; P6-D CPU12/GPU1/storage10GB) require explicit researcher approval and fresh pre-access protocol/readiness receipts. No stage progression is automatic.
- **Execution gaps:** full 12-participant P6-B1 pooled feature caches and scientific fits/results do not exist yet; future P6-B1 must extract/verify features under frozen contracts, profile one batch/scan before scaling and enforce fresh feature/target/role/source/checkpoint/environment receipts.
- **Known scientific/source limitations:** no independent cohort confirmation (discovery cohort only; P7-A1a NO_GO; P7-A1a-R/P7-A1b deferred; ds003768 not permanently retired); no causal claim; UBM overlap `UNKNOWN_INSUFFICIENT_DISCLOSURE`; Brain-OF dataset-count discrepancy unresolved; UBM/Brain-OF CC BY-NC weights; M1/M2 isolated minimal env/CUDA runtime notes; M1 official Ampere bf16 varlen-attention path pinned; M2 deterministic fp32 differs from official bf16 training/eval; F3 EEGPT `CONDITIONAL_TECHNICAL_GATE_FAILED`; F4 REVE `BLOCKED_PENDING_LICENSE_ACCEPTANCE`; UBM Track B not qualified/not run; full-record preprocessing/context dependence documented, no strict isolated-window claim; 12-participant discovery cohort may be underpowered and folds/universes/draws overlap.
- **Erratum:** resource-report discrepancies (P6-A1 pre-correction receipt summary, P7-A1a pre-payload vs final source/dependency snapshot, superseded P6-B1/C/D projections) are recorded prospectively in `P6B0_RESOURCE_REPORT_ERRATUM.md` without modifying historical artifacts.

## 6. Stop statement

**STOP after P6-B0 closeout.** Decision `READY_FOR_P6_B1` is synthetic/protocol readiness only; do not start P6-B1, P6-C, P6-D, P6-A1b, P7-A1a-R/P7-A1b or any P7 stage without separate explicit researcher authorization, fresh caps and fresh readiness gates. Preserve P4-S0 NO-GO, NATVIEW infeasibility, ds006040 restrictions, NeuroBOLT development CLOSED / former locked-test EXPOSED, ACM MM isolation, EEGPT/REVE blockers and all historical P1–P7-A1a artifacts.
