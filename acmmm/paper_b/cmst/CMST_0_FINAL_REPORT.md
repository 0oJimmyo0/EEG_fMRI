# CMST-0 Final Report — Counterfactual Representation Ranking under Partial Supervision

**Date:** 2026-12-19 (UTC receipts 2026-12-20)
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Final Decision (exactly one):** **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`**

**Stop state:** CMST-0 is complete. Stop for researcher review; do **not** initiate CMST-1, real-data scoring, architecture development, literature/novelty expansion, OOG-1, or modify `TIL-2`. `OOG-1` remains blocked; `TIL-2` remains blocked. All B0/B1A/OOG-0 historical decisions/artifacts remain preserved.

---

## 1. Scope, Caps, and Deliverables

- Bounded synthetic mathematical-fidelity and practical-informativeness qualification only: CPU only, 0 GPU, ≤2 CPU-core-hours, ≤500 MB additional private storage, zero new dataset/checkpoint downloads, no real-data scoring/CMST-1, no literature review/research directions/new neural architectures. Work stayed in the authorized worktree and private root `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/`; no historical worktrees/main/ICME/Paper A/B0/B1A/OOG-0 artifacts were altered.
- Required public-safe deliverables under `acmmm/paper_b/cmst/`:
  - `CMST_0_PROTOCOL_FREEZE.md` — CMST-0A frozen contract/fixtures/screen/gates (committed before scoring).
  - `CMST_0_IMPLEMENTATION_AUDIT.md` — analytical contract, fixtures, provenance, repairs.
  - `CMST_0_SYNTHETIC_RESULTS.md` — CMST-0C frozen 30-seed results, small exhaustive support gaps, runtime/memory.
  - `CMST_0_INDEPENDENT_REPLAY.md` — CMST-0D independent replay/verification receipt.
  - `CMST_0_FINAL_REPORT.md` — this final report/decision.
- Versioned public-safe implementation/tests: `acmmm/cmst/__init__.py`, `acmmm/cmst/cmst0_core.py`, `acmmm/cmst/cmst0_runner.py`, `acmmm/cmst/cmst0_replay.py`, `acmmm/tests/test_cmst0.py`. No private caches, hidden labels, credentials, or restricted artifacts were staged/committed.

---

## 2. Frozen Protocol and Source Provenance

- **Protocol freeze:** `CMST_0_PROTOCOL_FREEZE.md`, SHA-256 `7b8e8c46611adee8513d4dffd3403156e1cc53a31b68f1a4bba6d674e9fa5d75`; protocol commit `fcd20dfa043cb356eb1cd2efae2422656ab50b7a`; frozen before any frozen-seed CMST-0C screen scoring. Freeze receipt private `cmst0_freeze_receipt_v1.json` binds protocol hash/commit and pre-screen HEAD `0a86eac2dac6efdda3787c9ef9c6be42cd384f67`.
- **Frozen math:** fixed affine ridge readout `H_j` with unpenalized intercept and train-only standardization; observation-major/target-fastest vector targets and `n_test*T` loss normalization; exact partial measurements via SVD (`rcond=1e-10`) min-norm `a` + orthonormal nullspace `N` with fail-closed inconsistent rejection; quadratic contrast `c0+2b^Tw+w^TMw`; exact trust-region energy-ball extrema/witnesses/KKT certificates; test-test-cancellation low-rank equivalent to literal dense extended gap; support-derived radius `r²=Σ_blocks(k+f²−bm²)` from observed block means and `[0,1]` support; conservative direct bound; separately sharp individual energy-ball risk bounds; deterministic finite-cohort certificates only (not population inference); minimum-norm point ranking not a certificate; exhaustive sharp binary-support extrema only on dedicated small cases.
- **Narrow reference provenance (inspection only):** read-only private shallow copies under `cmst0/refs/`: `felipemaiapolo/wsbounds` commit `0f540b7fbd4fc6276df12dde9279d2fe64d2b094` (README, `wsbounds/bound_expectation.py`; weak-supervision/partial-identification performance bounds for classifier metrics, different target) and `thuml/LogME` commit `56551ca94a3295bcc37e6a01b1291911af985f07` (README, `LogME.py` head; Bayesian evidence/transferability ranking, not fixed-split quadratic risk contrast). Both inspected only for provenance/terminology; neither method was forced into the quadratic regression contract or reproduced; no novelty claim. All CMST-0 mathematics is independently derived NumPy/SciPy float64 linear algebra/trust-region code.

---

## 3. Numerical Evidence

### 3.1 CMST-0B analytical/implementation verification

All 19 unit/analytical tests pass in fresh single-thread CPU runs (~1.1 s), covering all 10 required fixture groups: fully observed point identification; identical-predictor zero contrast; positive fixture exact `[0.15,1.35]` with witnesses `(-0.5,0)`/`(0.5,0)`; ranking reversal `[-0.10,0.20]` and ambiguous `[-0.10,0.10]`; singular/heterogeneous operators and simultaneous inconsistent-measurement rejection; dense vs low-rank coefficient/extrema/witness parity with vector targets; trust-region interior/boundary/negative-curvature hard case/linear/duplicate-extreme/`r=0`/zero-dim with KKT and primal feasibility; exhaustive binary enumeration across all 8 frozen small cases and both conditions/blocks; outer intervals never excluding any feasible completion; hidden-label isolation API/AST/swap-invariance; frozen parameter hashes/non-nested views. CMST-0B milestone commit `6216aef9b636e407f03ee46d27a484faac767a32` preserves documentation of the pre-screen `H_j` matrix-order implementation bug repair (`B@G@A^T@P` double-counted the `A^T` factor and was corrected to `B@G@P`; no screen scoring existed before repair).

### 3.2 CMST-0C frozen 30-seed screen

720 cells = 30 fresh seeds `30000..30029` × 3 scenarios × 2 conditions × 4 block sizes; plus 32 dedicated small exhaustive cells (`86,414` feasible binary completions). All technical checks pass:

- **Zero incorrect deterministic certificates** and **zero containment violations** across all 720 screen cells × 4 deterministic methods (2,880 intervals) and all 32 small cells × 4 methods (128 intervals); every deterministic interval contained the hidden full-label contrast, and every small feasible binary completion lay inside every outer interval.
- **Dense vs low-rank parity:** max absolute endpoint difference `3.9968e-15`, max witness-objective difference `1.0880e-14`, certificate mismatches `0` (tolerance `PARITY_TOL=1e-7`). No claim of identification-accuracy superiority; exact mathematical equivalence.
- **KKT/primal/witness:** all pass; production max stationarity `1.7347e-16`, complementarity `6.3867e-18`; replay maxima `1.6556e-16`, dual-min-eigen violation `6.9604e-17`, complementarity `2.9742e-16` (tolerance `KKT_TOL=1e-7`).
- **Hidden-label isolation:** production representative check 6 mutated/2 unique configurations, max `c`/`L`/`U` change `0.0`, certificates identical; independent replay full coverage 540 non-unique cells mutated (max `c`/interval change `0.0`, 0 failures), 180 unique/no-alternative cells skipped; no hidden tensor persisted or passed to certificate functions.
- **Frozen primary cell (`informative_view1_better`, `partial_train_partial_test`, `b=2`, 30 seeds):** `R_joint` dense = low-rank = **0.000** (0/30), `R_separate` = **0.000** (0/30), improvement = **0.0 pp**; mean widths direct `1.9017`, separate `2.0507`, joint `1.7593` (joint narrower than separate by `0.2915`, ratio `0.8579`; dense=low-rank). Minimum-norm point ranking (not a certificate): accuracy `0.967` (29/30), 1 incorrect.
- **All 24 cells:** every `b≥2` cell across all scenarios/conditions had deterministic certificate rate 0/30 and abstention 30/30, with zero incorrect certificates; `b=1` fully identified controls had radius 0, interval width 0, certificate rate 30/30, zero errors, min-norm accuracy 30/30. Small exhaustive support-relaxation width gaps were nonnegative for every method (dense/low-rank joint min/mean/max `0.0163/0.1457/0.3761`; direct `0.0163/0.1903/0.4505`; separate `0.4782/1.1281/2.2191`); exact binary-support extrema themselves excluded zero in 11/32 small cells, showing the `ℓ2` energy-ball relaxation is strict/conservative, while exhaustive enumeration is not scalable.
- **Frozen gates:** G1 `R_joint≥0.20` **FAIL** (`0<0.20`); G2 `100*(R_joint−R_sep)≥10.0 pp` **FAIL** (`0.0<10.0`); G3 zero incorrect deterministic certificates/containment violations **PASS**. Thresholds frozen and non-retroactive.

### 3.3 CMST-0D independent replay

- Independent replay module `acmmm/cmst/cmst0_replay.py` (no production scoring imports; AST guard `production_imports_found: []`) independently regenerated parameters, data, `H_j` operators, observed `c`/radii, coefficients, trust-region extrema/witnesses/KKT checks, all 720 cells, 24 aggregates, 32 small records/86,414 completions/345,656 completion-method containment checks, and 540 hidden mutation checks. Replay self-checks on analytical fixtures (positive `[0.15,1.35]`, reversal `[-0.10,0.20]`, ambiguous `[-0.10,0.10]`, hard case `-13/6`) all pass.
- Replay receipt `cmst0_replay_receipt_v1.json`: **`status: VERIFIED`**, `failure_count: 0`, decision matches screen exact decision. Max replay-vs-production differences: operator `H` `5.76e-16`, observed `c`/radius `0.0`, hidden contrast `1.67e-16`, direct bound `1.02e-14`, separate `8.88e-15`, dense joint `6.0e-15`, low-rank joint `7.55e-15`, witness objectives `≤9.77e-15`, coefficient norms `≤1.67e-16`, replay dense/low-rank endpoints `8.44e-15`, hidden mutation changes `0.0`, small support extrema `0.0`, small width gap `8.88e-16` — all far below frozen tolerances.
- Two implementation-only failed replay attempts (`M_fro` vs `M_fro_norm` key-name mismatch; aggregate key `"b1"` parse) were preserved privately under `failed_runs/` and repaired without changing screen artifacts, data, math, tolerances, or gates; successful replay ran after fixes. Details are in `CMST_0_INDEPENDENT_REPLAY.md`.

---

## 4. Exact Decision Mapping and Interpretation

The frozen protocol decision mapping gives: if any technical/parity/fixture/replay/zero-incorrect/isolation/resource gate fails → `IMPLEMENTATION OR VERIFICATION BLOCKED`; else if technical verification passes and G1+G2+G3 pass → `TECHNICALLY VERIFIED AND PRACTICALLY INFORMATIVE`; else → `TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`. Technical verification and replay passed, G3 passed, but G1 and G2 failed at 0/30 and 0.0 pp. Therefore the exact final decision is:

**`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`**

This is a synthetic feasibility/engineering qualification result only: it is not population inference, not a confidence-interval claim, not evidence of methodological novelty, and not a real-data performance claim. Deterministic intervals certify finite-cohort sign conditionally on frozen representations/split/observed measurements and `[0,1]`-support energy-ball radius; they do not account for cohort sampling uncertainty. Exact energy-ball intervals are outer bounds for bounded/binary completions; they are not guaranteed equal to sharp binary-support extrema (confirmed on the 32 small cases, where exhaustive support widths were generally much smaller). The practical screen found that the joint energy-ball bound improved width over separate individual bounds and direct bounds in partial-both cells but still contained zero for every seed at all `b≥2`, so it produced no nonzero-sign practical certificates under the frozen primary cell. No threshold or protocol parameter was altered post hoc, and no CMST-1/real-data/architecture pivot was undertaken.

---

## 5. Resource Actuals and Verification Receipts

- **GPU:** `0 GPU-hours` (cap `0`). **Dataset/checkpoint downloads:** `0`. **CMST-1 launched:** No.
- **Screen run:** wall `250.06 s`; CPU `248.59 s = 0.06905 CPU-core-hours`; peak RSS `256,636 KB`.
- **Verified independent replay:** wall `557.58 s`; CPU `553.39 s = 0.15372 CPU-core-hours`; peak RSS `152,656 KB`.
- **Exact combined screen + successful replay:** `801.98 CPU s = 0.22277 CPU-core-hours` (cap `2.0`). Preserved failed replay attempts were implementation-key/parse checks; even conservatively including an estimated second-attempt cost (~`0.15 CPU-core-hours`; first attempt failed immediately) total CMST-0 CPU is well below `0.4 CPU-core-hours` and far below cap `2.0`. Pre-screen/protocol/reference inspection/test CPU is small; no training/neural architecture ran.
- **Private storage:** final private root under designated `cmst0/` directory is ~`22.66 MB` apparent (`~33 MB` disk blocks), including ~`11.05 MB` read-only reference clones, screen results/configs/observed measurements/operator arrays, replay receipt, and preserved failed-run receipts; cap `500 MB` (`500,000,000 B`). Raw full hidden label tensors are **not** stored (b=1 observed `c` is hash-only because exact block means would equal full labels; b≥2 observed block means and `H1/H2` feature-derived operators are stored privately for replay).
- **Private artifact bindings (SHA-256):**
  - `cmst0_freeze_receipt_v1.json` (protocol SHA `7b8e8c46...`, protocol commit `fcd20df...`, pre-screen HEAD `0a86eac...`)
  - `cmst0_private_results_v1.json` `182b722c146828db586a4cd4f5e48297044f461181747cdb5d1562b3440baeda`
  - `cmst0_public_summary_v1.json` `39947bac03a66ffb9af4fe8b351449371d900dfc09ecce4309b41650cf317c22`
  - `cmst0_private_arrays_v1.npz` `f52eed1412c95dcf8773eded6819b804aef1e3ea8485fa4e4379c7b65c2c7eea`
  - `cmst0_resource_receipt_v1.json` `4a28a0763290651aabc857d962e136c28e233cda49780c03a63e1fd8b0c71c13`
  - `cmst0_replay_receipt_v1.json` status `VERIFIED`, failure_count `0`; replay source SHA-256 `06277441a1aa43680d8dd348ab9cda893c618f58c03e31ba14894090fa1af2dd`
- **Public-safe verification:** fresh single-thread unit tests `19/19 pass` (~`1.1 s`); whitespace/`git diff --check` clean; only public-safe code/tests/docs/planning changed; private artifacts and failed receipts remain outside Git; historical B0/B1A/OOG-0 artifacts untouched.

---

## 6. Git Sync State and Stop Instruction

Verified commits on `origin/codex/acmmm-robust-fusion`:
- Start / OOG-0 closeout: `3d5fc51ca66af2a0c1390373bf7bc182fee2d796`
- CMST-0A protocol freeze: `fcd20dfa043cb356eb1cd2efae2422656ab50b7a`
- CMST-0B implementation/audit: `6216aef9b636e407f03ee46d27a484faac767a32`
- CMST-0C/0D pre-screen runner+replay implementation: `0a86eac2dac6efdda3787c9ef9c6be42cd384f67`
- Replay key/aggregate parsing fixes: `d14a1e289ee7fe5331928b715038e5e100deb474`
- This reports/planning milestone is committed on top and pushed to `origin/codex/acmmm-robust-fusion` with remote HEAD verified equal after push (see `DECISION_LOG.md`/`PROGRESS_TRACKER.md` closeout entries for final doc-milestone SHA).

**Remaining limitations and stop state:** synthetic finite-cohort screen only; energy-ball bounds not sharp support-constrained extrema; practical informativeness failed frozen gates because no nonzero-sign certificates were produced for any `b≥2` cell; point ranking errors exist and point ranking is not a certificate; low-rank is mathematically equivalent to dense with no identification-accuracy advantage claim; no population-level/real-data/novelty conclusion is made. Stop after CMST-0 for researcher review; do not launch CMST-1/OOG-1 or alter `TIL-2`.
