# CMST-0C Synthetic Results — Frozen 30-Seed Practical-Informativeness Screen

**Date:** 2026-12-19 (UTC artifact receipts 2026-12-20)
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Frozen protocol:** `acmmm/paper_b/cmst/CMST_0_PROTOCOL_FREEZE.md` (protocol commit `fcd20dfa043cb356eb1cd2efae2422656ab50b7a`; SHA-256 `7b8e8c46611adee8513d4dffd3403156e1cc53a31b68f1a4bba6d674e9fa5d75`)
**Pre-screen implementation commit:** `0a86eac2dac6efdda3787c9ef9c6be42cd384f67` (freeze receipt `current_head_at_receipt_creation`; receipt created before any frozen-seed screen scoring)
**Status:** Technical verification **PASS** — zero incorrect deterministic certificates, zero containment violations, dense/low-rank parity pass, KKT/primal/witness pass, small exhaustive containment pass, hidden-label isolation pass. Frozen primary practical gates **G1 FAIL, G2 FAIL, G3 PASS** → decision mapping gives **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`** (confirmed by CMST-0D independent replay; see `CMST_0_INDEPENDENT_REPLAY.md`). Thresholds were frozen before scoring and were not changed.

---

## 1. Scope and Freeze Binding

- Bounded synthetic CPU-only qualification of the frozen counterfactual representation-ranking contract; 30 fresh seeds `30000..30029`, 24 groups × 4 observations (16 train groups = 64 observations; 8 test groups = 32 observations), `T=8` binary temporal occupancy, latent `r=6`, equal non-nested views `d1=d2=12`, ridge `λ=1.0`, train-only standardization, fixed unpenalized-intercept affine ridge readout `H_j`.
- Scenarios: `informative_view1_better` (`σ1,σ2=0.30,1.50`), `reversed_view2_better` (`1.50,0.30`), `no_signal` (`0.90,0.90`, Bernoulli 0.5 labels). Conditions: `full_train_partial_test`, `partial_train_partial_test`. Block sizes `b ∈ {1,2,4,8}`. Frozen seeds/parameters/SHA-256 hashes matched protocol and replay; total 720 screen cells = 30 seeds × 3 scenarios × 2 conditions × 4 block sizes.
- Methods per cell: minimum-norm point ranking (not a deterministic certificate), conservative direct contrast bound, separately sharp individual energy-ball bounds, dense joint trust-region, exact low-rank/test-test-cancellation joint trust-region. Dedicated small exhaustive support-constrained reference: 8 seeds `31000..31007` × 2 conditions × block sizes `{2,4}` = 32 cells, 86,414 total feasible binary completions enumerated.
- Freeze receipt: private `cmst0_freeze_receipt_v1.json` binds protocol SHA-256, protocol commit `fcd20df...`, pre-screen HEAD `0a86eac...`, branch/worktree, and resource caps; no frozen-seed scoring preceded receipt creation. No protocol parameters, seeds, methods, metrics, or gates were changed after scoring.
- Private artifact hashes (SHA-256): `cmst0_private_results_v1.json` `182b722c146828db586a4cd4f5e48297044f461181747cdb5d1562b3440baeda` (6,780,705 B); `cmst0_public_summary_v1.json` `39947bac03a66ffb9af4fe8b351449371d900dfc09ecce4309b41650cf317c22` (109,737 B); `cmst0_private_arrays_v1.npz` `f52eed1412c95dcf8773eded6819b804aef1e3ea8485fa4e4379c7b65c2c7eea` (4,711,586 B); `cmst0_resource_receipt_v1.json` `4a28a0763290651aabc857d962e136c28e233cda49780c03a63e1fd8b0c71c13` (2,083 B). All private artifacts remain outside Git under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/`.
- Hidden-label isolation: hidden full binary labels existed only in generator/reference-verification paths to form observed `c=A z_hidden`, the reference scalar hidden contrast, and correctness checks. Certificate/solver APIs accept only `H_j`, `A,c`, block metadata/radius and observed supervision object; hidden tensors were not passed to certificate functions, not persisted as full tensors, and not committed. Raw observed `c` vectors are stored privately only for `b ∈ {2,4,8}`; for `b=1` exact block means would reveal full hidden labels, so only SHA-256 hashes are stored. Only reference-only scalars appear in private seed records; public-safe aggregate results contain none.

---

## 2. Primary Practical-Informativeness Cell and Frozen Gates

Frozen primary cell: `scenario=informative_view1_better`, `condition=partial_train_partial_test`, `block_size=2`, 30 fresh seeds.

| Quantity | Result | Frozen gate / interpretation |
|---|---:|---|
| `R_joint` (dense exact joint energy-ball certificates) | **0.000** (0/30) | G1 requires `≥ 0.20` → **FAIL** |
| `R_joint` (low-rank exact joint energy-ball certificates) | **0.000** (0/30) | identical to dense interval |
| `R_separate` (separately sharp individual energy-ball bounds) | **0.000** (0/30) | — |
| `100*(R_joint − R_separate)` | **0.0 pp** (0.0 < 10.0) | G2 requires `≥ 10.0 pp` → **FAIL** |
| Incorrect deterministic certificates (all 720 cells × 4 methods + small cases) | **0** | G3 zero-incorrect → **PASS** |
| Containment violations (all deterministic intervals contain hidden contrast; small completions contained) | **0** | technical/G3 pass |
| Dense vs low-rank primary max endpoint difference | `1.11e-15` min / `1.67e-15` max | `≤ PARITY_TOL=1e-7` → pass |
| Primary mean interval widths: direct / separate / joint | `1.9017` / `2.0507` / `1.7593` | joint narrower than separate by `0.2915` (ratio `0.8579`), the same width improvement on reversed view2_better (`0.2828`), but no nonzero-sign certificates |
| Minimum-norm point ranking (not a certificate) | 29/30 nonzero-sign accuracy = `0.967`; **1 incorrect** | point ranking not a deterministic certificate; incorrect point rankings are not gate failures, whereas any incorrect deterministic certificate would block |

**Primary conclusion:** all deterministic outer bounds (direct, separate, dense joint, low-rank joint) had certificate sign `0` on all 30 primary seeds; the exact energy-ball interval excluded zero in 0/30 seeds while containing the hidden contrast in 30/30. The joint energy-ball interval improved mean width over separate individual bounds by 14.2% (`0.2915`), but the frozen practical gates require nonzero-sign certification rate `≥ 20%` and improvement over separate certification rate `≥ 10 pp`; both fail at `0` and `0 pp`. `R_joint` is mathematically identical for dense and low-rank (no identification-accuracy superiority claim).

---

## 3. All 24 Frozen Configuration Cells (30 Seeds Each)

Cert = nonzero-sign deterministic certificate rate; width = mean `U−L` over all 30 seeds. MinNorm acc is nonzero-sign point-ranking accuracy vs `sign(Δ_hidden)` with incorrect count in parentheses; it is a point baseline and **not** a deterministic certificate. `Joint` values equal dense and low-rank (max endpoint agreement `≤ 4.0e-15` across all cells); Direct and Joint widths coincide for `full_train_partial_test` `b≥2`, while Joint is narrower than Direct and Separate for `partial_train_partial_test` `b≥2`.

| Scenario | Condition | b | MinNorm acc (err) | Direct cert / width | Separate cert / width | Joint cert / width | Joint−Separate width |
|---|---|---:|---:|---:|---:|---:|---:|
| `informative_view1_better` | `full_train_partial_test` | 1 | 1.000 (0) | 1.00 / 0.0000 | 1.00 / 0.0000 | 1.00 / 0.0000 | 0.0000 |
| `informative_view1_better` | `full_train_partial_test` | 2 | 0.867 (4) | 0.00 / 0.3162 | 0.00 / 0.5614 | 0.00 / 0.3162 | 0.2452 |
| `informative_view1_better` | `full_train_partial_test` | 4 | 0.533 (14) | 0.00 / 0.5048 | 0.00 / 0.8906 | 0.00 / 0.5048 | 0.3858 |
| `informative_view1_better` | `full_train_partial_test` | 8 | 0.400 (18) | 0.00 / 0.6211 | 0.00 / 1.1011 | 0.00 / 0.6211 | 0.4799 |
| `informative_view1_better` | `partial_train_partial_test` | 1 | 1.000 (0) | 1.00 / 0.0000 | 1.00 / 0.0000 | 1.00 / 0.0000 | 0.0000 |
| `informative_view1_better` | `partial_train_partial_test` | 2 | 0.967 (1) | 0.00 / 1.9017 | 0.00 / 2.0507 | 0.00 / 1.7593 | 0.2915 |
| `informative_view1_better` | `partial_train_partial_test` | 4 | 0.967 (1) | 0.00 / 2.9876 | 0.00 / 3.2224 | 0.00 / 2.7647 | 0.4576 |
| `informative_view1_better` | `partial_train_partial_test` | 8 | 0.933 (2) | 0.00 / 3.6145 | 0.00 / 3.8991 | 0.00 / 3.3451 | 0.5539 |
| `no_signal` | `full_train_partial_test` | 1 | 1.000 (0) | 1.00 / 0.0000 | 1.00 / 0.0000 | 1.00 / 0.0000 | 0.0000 |
| `no_signal` | `full_train_partial_test` | 2 | 0.767 (7) | 0.00 / 0.3156 | 0.00 / 0.5629 | 0.00 / 0.3156 | 0.2474 |
| `no_signal` | `full_train_partial_test` | 4 | 0.667 (10) | 0.00 / 0.4738 | 0.00 / 0.8402 | 0.00 / 0.4738 | 0.3664 |
| `no_signal` | `full_train_partial_test` | 8 | 0.800 (6) | 0.00 / 0.5600 | 0.00 / 0.9892 | 0.00 / 0.5600 | 0.4292 |
| `no_signal` | `partial_train_partial_test` | 1 | 1.000 (0) | 1.00 / 0.0000 | 1.00 / 0.0000 | 1.00 / 0.0000 | 0.0000 |
| `no_signal` | `partial_train_partial_test` | 2 | 0.767 (7) | 0.00 / 2.0918 | 0.00 / 2.2175 | 0.00 / 1.9043 | 0.3132 |
| `no_signal` | `partial_train_partial_test` | 4 | 0.633 (11) | 0.00 / 3.1579 | 0.00 / 3.3487 | 0.00 / 2.8760 | 0.4728 |
| `no_signal` | `partial_train_partial_test` | 8 | 0.667 (10) | 0.00 / 3.7122 | 0.00 / 3.9358 | 0.00 / 3.3807 | 0.5550 |
| `reversed_view2_better` | `full_train_partial_test` | 1 | 1.000 (0) | 1.00 / 0.0000 | 1.00 / 0.0000 | 1.00 / 0.0000 | 0.0000 |
| `reversed_view2_better` | `full_train_partial_test` | 2 | 0.867 (4) | 0.00 / 0.3194 | 0.00 / 0.5577 | 0.00 / 0.3194 | 0.2384 |
| `reversed_view2_better` | `full_train_partial_test` | 4 | 0.633 (11) | 0.00 / 0.4986 | 0.00 / 0.8812 | 0.00 / 0.4986 | 0.3827 |
| `reversed_view2_better` | `full_train_partial_test` | 8 | 0.267 (22) | 0.00 / 0.6198 | 0.00 / 1.0938 | 0.00 / 0.6198 | 0.4740 |
| `reversed_view2_better` | `partial_train_partial_test` | 1 | 1.000 (0) | 1.00 / 0.0000 | 1.00 / 0.0000 | 1.00 / 0.0000 | 0.0000 |
| `reversed_view2_better` | `partial_train_partial_test` | 2 | 1.000 (0) | 0.00 / 1.9051 | 0.00 / 1.9991 | 0.00 / 1.7163 | 0.2828 |
| `reversed_view2_better` | `partial_train_partial_test` | 4 | 0.900 (3) | 0.00 / 2.9905 | 0.00 / 3.1391 | 0.00 / 2.6947 | 0.4444 |
| `reversed_view2_better` | `partial_train_partial_test` | 8 | 0.933 (2) | 0.00 / 3.6172 | 0.00 / 3.7964 | 0.00 / 3.2589 | 0.5375 |

Summary observations:
- `b=1` cells are fully observed by the exact-entry/block-1 constraints (point identification, radius 0): all deterministic intervals collapse to the point value, certificate rate 1.00 (sign nonzero, zero incorrect), width 0.0000; minimum-norm point ranking matches hidden sign in 30/30. These serve as point-identification controls and do not drive primary gates.
- For every partially supervised `b≥2` cell (all three scenarios, both conditions), all four deterministic outer-bound methods had certificate rate `0.00` (0/30) and abstention rate `1.00` (interval contains zero); zero incorrect certificates and 30/30 hidden-contrast containment in every cell/method. The energy-ball interval width grows with block size (~`0.32` full-train `b2` to `0.62` full-train `b8`; ~`1.76` partial-both `b2` to `3.35` partial-both `b8` for joint informative), while the sharp small-case support widths are far smaller (Section 4), illustrating the conservativeness of the `ℓ2` support-relaxation ball.
- Minimum-norm point ranking is never claimed to be a deterministic certificate; it can have nonzero error counts (e.g., 22/30 incorrect in `reversed_view2_better`, full-train, `b8`) even when deterministic bounds remain valid (`0` incorrect certificates, all containing the hidden value).
- Direct vs joint width: in `full_train_partial_test` `b≥2`, direct interval width equals the exact joint energy-ball width (the quadratic error radius is tight there); in `partial_train_partial_test` `b≥2`, joint is narrower than direct by ~`0.14–0.27` width units, and narrower than separate by ~`0.28–0.55`. This width reduction did not translate into any nonzero-sign certificate in this screen.

---

## 4. Small Exhaustive Binary-Support Reference (32 Cells, 86,414 Completions)

- Eight dedicated frozen small cases (`SMALL_SEEDS=31000..31007`; 2 train + 1 test observations, `T=8`) × both conditions × block sizes `{2,4}`: 32 cells enumerated all feasible binary completions consistent with `A z=c`; total completions **86,414** (matches replay enumeration and independent feasibility/binary checks).
- Zero containment violations/incorrect certificates across all four outer methods and all cells; every feasible binary completion (and the true hidden completion) lies in every dense/low-rank/direct/separate interval. Support-relaxation width gaps `(U−L) − (support_max−support_min)` are all nonnegative:

| Method | Min width gap | Mean width gap | Max width gap |
|---|---:|---:|---:|
| Conservative direct contrast bound | 0.016304 | 0.190253 | 0.450493 |
| Separate individual energy-ball bounds | 0.478216 | 1.128065 | 2.219144 |
| Dense joint trust-region | 0.016304 | 0.145680 | 0.376114 |
| Low-rank joint trust-region | 0.016304 | 0.145680 | 0.376114 |

- Dense/low-rank small-case endpoint parity max difference `4.44e-16` (via replay). Exact binary-support extrema themselves would exclude zero in 11/32 small cells (support width `0.0551–0.3275` in those; 21/32 support intervals include zero; one support width 0), but the scalable screen methods only form energy-ball outer bounds and are not claimed to equal sharp support-constrained extrema; exhaustive enumeration is not scalable and was not used for screen certificates.

---

## 5. Technical Verification Fingerprint (Production Screen)

- **Zero incorrect deterministic certificates:** 0 across 720 screen cells × 4 deterministic methods = 2,880 cell-method intervals, and 0 across 32 small cells × 4 methods; compendium with replay small checks below. **Zero containment violations** across all deterministic intervals and small support extrema.
- **Dense vs low-rank parity (all 720 cells):** max absolute endpoint difference `3.9968e-15` (min endpoint) and `3.9968e-15` (max endpoint); max witness-objective difference `1.0880e-14`; certificate-sign mismatches `0`; all `≤ PARITY_TOL=1e-7`.
- **KKT/primal/witness checks:** all pass for dense, low-rank, and separate individual trust-region extrema; max stationarity residual `1.7347e-16`; max complementarity `6.3867e-18`; tolerance `KKT_TOL=1e-7`.
- **Hidden-label isolation representative check (seed 0 informative, all 8 condition/block configurations):** 6 configurations had mixed blocks and were mutated within observed blocks preserving `c`; 2 had no alternative mixed block (exact/unique blocks). Max change in `c`, `L`, `U` was `0.0`; certificates identical; passed. Full all-cell mutation test (540 mutated, 180 unique skipped, 0 failures) is reported in `CMST_0_INDEPENDENT_REPLAY.md`.
- **Finite outputs:** true; **small exhaustive pass:** true; **technical_pass:** true.

---

## 6. Runtime, Memory, Storage, and Resource Accounting

Single-thread CPU (`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=1`), 0 GPU, no dataset/checkpoint downloads.

- Screen run: wall `250.06 s`, CPU user `245.84 s` + system `2.75 s` = `248.59 s` (`0.06905 CPU-core-hours`), peak RSS `256,636 KB`. Measurement-system SVD cache setup `1.357 s`; 720 screen cells loop `242.72 s`.
- Per-method accumulated wall / CPU times over all 720 cells: min-norm `0.046 s / 0.046 s`; direct `21.783 s / 21.665 s`; dense joint `54.404 s / 54.099 s`; low-rank joint `51.486 s / 51.200 s`; separate individual `108.883 s / 108.254 s`. Total method wall ≈ `236.60 s` (rest overhead).
- `tracemalloc` peaks measured on the 8 seed-30000 informative cells (one cell per condition/block size): direct max `11,508,696 B` (mean `3,864,857 B`); dense joint max `18,124,026 B` (mean `8,515,747 B`); low-rank joint max `18,157,474 B` (mean `5,378,322 B`); separate max `21,754,002 B` (mean `9,573,957 B`). Memory is measured during each method call with SVD parameter cache precomputed; dense `Gap_ext` is `768×768×8 = 4.72 MB` at full label width, while low-rank avoids that matrix but still stores nullspace/tensor intermediates (basis size up to `768×672`); no memory-superiority claim beyond measured peaks.
- Private storage: apparent total under designated `cmst0/` root after screen+replay+preserved failure receipts = `22,658,577 B` (~`21.61 MiB`; disk usage `~33 MB`), including read-only reference clones (~`11.05 MB` apparent), private artifacts, and two small preserved failed-replay receipts; cap `500 MB`; huge headroom. Raw full hidden labels were never persisted.
- **Decision mapping (frozen):** technical verification passes; G1 fails (`0 < 0.20`), G2 fails (`0.0 < 10.0 pp`), G3 passes (zero incorrect/containment violations) → **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`**. Independent replay confirmation and full resource totals including replay are in `CMST_0_INDEPENDENT_REPLAY.md` and `CMST_0_FINAL_REPORT.md`.
