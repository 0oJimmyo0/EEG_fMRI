# CMST-0V Protocol Freeze — Exact Binary-Support Bounds and Constructive Non-Identifiability

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Verified Start HEAD:** `679a8b51b8495d75ee88c579d20e19cad6f89d25` (remote synchronized; CMST-0 preserved)
**Stage:** CMST-0V protocol freeze for Task A (exact binary-support bounds), Task B (constructive non-identifiability search), and Task C (verification/documentation). **This search procedure is frozen and committed before any CMST-0V Task A/B analysis or Task B search execution.**
**Scope:** bounded synthetic follow-up only. Preserve CMST-0's frozen decision **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`** and all historical artifacts/decisions. No literature review, new methodology/architecture, real-data scoring, dataset acquisition, CMST-1, OOG-1, or `TIL-2` unblocking.
**Hard caps:** CPU only, maximum **1 CPU-core-hour**, maximum **100 MB new private storage**, **0 GPU-hours**, zero dataset/checkpoint downloads, no real-data/architecture work. Use only the authorized worktree and separate designated private directory `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0v/`; never modify historical artifacts under `cmst0/` or historical CMST-0 public files.

---

## 0. Inputs and Historical Preservation

- Read-only historical inputs from `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/`:
  - `cmst0_private_arrays_v1.npz` (SHA-256 `f52eed1412c95dcf8773eded6819b804aef1e3ea8485fa4e4379c7b65c2c7eea`): original feature-derived operators `H1_all`/`H2_all` indexed by historical `seeds` and `scenario_names`, raw observed `c` vectors for `b≥2` cells (`c_values`, `c_offsets`, `c_cell_indices`).
  - `cmst0_private_results_v1.json` (SHA-256 `182b722c146828db586a4cd4f5e48297044f461181747cdb5d1562b3440baeda`): historical cell keys/order, observed-c hashes, historical energy-ball intervals/certificates, small exhaustive fixture records, frozen constants.
  - `cmst0_public_summary_v1.json` and replay/resource receipts: historical verification binding only.
- Original CMST-0 operators, observed measurements, seeds, and splits are reused **without modification**. No historical private/public artifact is overwritten. Task A/B do not regenerate or inspect hidden fine labels; they use only stored `H1,H2`, observed measurement vectors `c`, block rows `A`, and observed block constraints. The Task A applicability check against historical small exhaustive fixtures uses the original frozen small-fixture generator/observed-measurement construction solely to instantiate those historical fixtures (never to initialize/guide Task B search).
- **Kronecker erratum (Task C):** The historical freeze text writes `L_j = I_T ⊗ L_{j,obs}` while specifying observation-major/target-fastest stacking; the correct extension is `L_{j,obs} ⊗ I_T`. The historical freeze is **not rewritten**. A separate public-safe erratum records the correction and verification that historical production/replay implementations already use the correct ordering. No mathematical result changes.

---

## 1. Task A — Exact Binary-Support Bounds (`full_train_partial_test`, b≥2)

### 1.1 Applicable cells and observed data

- All **270** cells: 30 seeds `30000..30029` × 3 scenarios (`informative_view1_better`, `reversed_view2_better`, `no_signal`) × block sizes `b∈{2,4,8}` for condition `full_train_partial_test` (90 cells per block size).
- Reconstruct only observed constraints from stored `c` and original block-row structure:
  - Training entries (`64×8=512`) are observed exactly (identity rows); form binary `Y_train` from observed training entries, verifying each value is in `{0,1}` within `CONSTRAINT_TOL=1e-9`.
  - Test entries (`32×8`) have exact observed contiguous block means of size `b`; for each block mean `m`, `k = round(b*m)` must satisfy `|b*m-k| ≤ CONSTRAINT_TOL` and `k∈{0,...,b}`. Fixed binary positions are reconstructed from observed sums only.
- Linear exact objective:
  `Δ = (||p1||_F^2 − ||p2||_F^2 + 2⟨p2−p1, Y_test⟩_F)/(n_test·T)`, with `p_j = H_j Y_train`, `n_test=32`, `T=8`, `y` observation-major/target-fastest.
- For fixed `Y_train`, compute constant `C = ||p1||_F^2 − ||p2||_F^2` and linear coefficient matrix `K = 2(p2−p1)`. For each observed test block of size `b` with `k` positives, exact minimum assigns positives to the `k` smallest `K` entries in that block and exact maximum assigns positives to the `k` largest entries. Sum across independent blocks and divide by `n_test·T=256`.
- Deterministic tie rule: use stable ascending `np.argsort`; minimum selects first `k` entries (smallest), maximum selects last `k` entries (largest). Ties produce identical objective values; record tie diagnostics.
- Verification for every cell: binary support of min/max test labels; exact observed-measurement parity `A z = c`; formula-vs-direct risk contrast parity (`||Y_test−H_j Y_train||_F^2`) ≤ `ALG_TOL=1e-10`; and independent exhaustive enumeration of every block's feasible binary patterns (block size ≤8, binomial patterns) confirming sorted-choice extrema for every block. Historical small-fixture check: all 16 applicable `full_train_partial_test` small cells (`SMALL_SEEDS 31000..31007`, `b∈{2,4}`) must match stored historical exact support extrema within `ENUM_TOL=1e-9` and contain every historical feasible completion.

### 1.2 Comparison with historical energy-ball bounds and reporting

- Compare exact support interval `[L_exact,U_exact]` against all historical stored outer-bound intervals (`dense_joint_trust_region`, `lowrank_joint_trust_region`, `conservative_direct_contrast_bound`, `separate_individual_energy_ball_bounds`), with primary focus on exact energy-ball joint interval (dense/low-rank identical).
- Historical containment checks: every historical interval must satisfy `L_hist ≤ L_exact + ENUM_TOL` and `U_hist ≥ U_exact − ENUM_TOL`; report zero violations (fail closed if any).
- Certificate sign uses frozen `CERT_EPS=1e-9`: `+1` if `L > CERT_EPS`, `-1` if `U < -CERT_EPS`, else `0` (abstain).
- Per-cell exact support category:
  1. `positive_certificate`: `L_exact > CERT_EPS`;
  2. `negative_certificate`: `U_exact < -CERT_EPS`;
  3. `genuine_opposite_sign_ambiguity`: `L_exact < -CERT_EPS` and `U_exact > CERT_EPS` (both robust signs genuinely feasible);
  4. `numerical_tie_or_zero_touch`: otherwise (zero-containing with endpoint(s) within `CERT_EPS`, including exact zero/ties). Also report strict raw sign counts (`L_exact<0<U_exact`), endpoint ties (`|L_exact|≤CERT_EPS` or `|U_exact|≤CERT_EPS`), and minimum absolute endpoint margins as secondary diagnostics.
- Report by block size and scenario: exact-support certification rate (`#nonzero signs / cells`), historical certificate rates, recovered-certificate counts (exact nonzero where historical interval abstained), genuine opposite-sign ambiguity counts/rates, numerical tie counts, mean/median/min/max support width, interval-width gaps `(U_hist−L_hist)−(U_exact−L_exact)`, lower endpoint gaps `L_exact−L_hist`, upper endpoint gaps `U_hist−U_exact`, and exact/historical widths by method. Preserve per-cell private records.

---

## 2. Task B — Constructive Non-Identifiability Search (Primary 30 Cells)

### 2.1 Cells, feasibility, and no hidden-label rule

- **30 primary cells:** seeds `30000..30029`, frozen primary scenario `informative_view1_better`, condition `partial_train_partial_test`, block size `b=2`. Reuse original `H1,H2` and observed `c` for these cells read-only.
- Observed constraints: 64 training observations × 8 target entries in contiguous blocks of size 2 (256 blocks), and 32 test observations × 8 entries in blocks of size 2 (128 blocks). For each block observed mean `m∈{0,0.5,1}`, `k=round(2m)`; `k=0` fixed `(0,0)`, `k=2` fixed `(1,1)`, `k=1` mixed with two feasible orientations:
  - orientation `o=0`: pattern `(1,0)` (positive first);
  - orientation `o=1`: pattern `(0,1)` (positive second).
- A feasible binary completion is any assignment of `o∈{0,1}` to mixed training blocks and mixed test blocks (fixed blocks unchanged); every completion shares identical observed measurements `A z = c`.
- **No hidden fine labels** are read, initialized from, or used to guide/select search states, swap order, stopping, or classification. Search inputs are restricted to `H1,H2`, `A,c`, block metadata, frozen seeds/indices, and constructed feasible training assignments. Code/tests enforce hidden-label isolation (signature/AST guard: no hidden generator/reference helper imports in search path).

### 2.2 Predetermined 16 feasible training-label initializations per seed

For each seed, mixed training blocks are ordered deterministically by ascending global block index (`obs_idx*4 + local_block_idx`, obs-major, local blocks `0..3`). Let `n_mixed_train` be their count. The 16 initializations `r=0..15` are generated only from observed block structure/indices and frozen RNG seed:

- `r=0`: all mixed training blocks `o=0` (`(1,0)`).
- `r=1`: all mixed training blocks `o=1` (`(0,1)`).
- `r=2`: global block index parity: `o = block_idx % 2` (`0→(1,0)`, `1→(0,1)`).
- `r=3`: observation index parity: `o = obs_idx % 2` for all mixed blocks of that observation.
- `r=4..15` (12 seeded-random initializations): `CMST0V_INIT_SEED = 20261223`; `rng = np.random.default_rng([CMST0V_INIT_SEED, seed, 4000 + r])`; draw `bits = rng.integers(0, 2, size=n_mixed_train)` in the ascending mixed-training-block order above; map `0→(1,0)`, `1→(0,1)`.

Fixed blocks are always filled from observed `k`. All 16 initializations are feasible binary completions satisfying observed training block sums.

### 2.3 Exact conditional test-label optimization

For any fixed feasible binary training matrix `Y_train`:

1. Compute `p1 = H1 Y_train`, `p2 = H2 Y_train` (shape `32×8`), constant `C=||p1||_F^2−||p2||_F^2`, coefficient matrix `K=2(p2−p1)`.
2. For every test observed block of size 2 with `k` positives:
   - minimum-Δ test assignment places ones on the `k` smallest `K` entries;
   - maximum-Δ test assignment places ones on the `k` largest `K` entries;
   - stable ascending `np.argsort` tie rule: minimum selects first `k`, maximum selects last `k`; ties give equal objective values.
3. Assemble `Y_test_min`, `Y_test_max`, compute conditional extrema exactly as `Δ_min=(C+⟨K,Y_test_min⟩)/(n_test·T)` and `Δ_max=(C+⟨K,Y_test_max⟩)/(n_test·T)` with `n_test=32,T=8`. Verify direct risk-contrast parity ≤`ALG_TOL=1e-10` and observed test block parity.

### 2.4 Deterministic feasible within-block swap sweeps

For each of the 16 initializations per seed independently:

1. Evaluate exact conditional test optimization at the initial training state. Record both conditional min/max feasible witness completions in the global witness pool; set current state objectives `cur_min`, `cur_max` and current best training state.
2. Perform **up to three deterministic sweeps** (`s=1,2,3`):
   - Sweep over all mixed **training** blocks in ascending global block index order. Flipping a mixed block's orientation swaps its two labels within that observed block and preserves observed training measurements exactly.
   - For each block, evaluate the conditional test min/max of the flipped candidate training state using the exact conditional optimization above (all candidate conditional min/max feasible completions are added to the global witness pool). Let candidate objectives be `cand_min`, `cand_max`.
   - Accept the flip for the current state if and only if `cand_min < cur_min − SWAP_TOL` **or** `cand_max > cur_max + SWAP_TOL`, with frozen `SWAP_TOL=1e-12`; when accepted update current state/labels/predictions and `cur_min=cand_min`, `cur_max=cand_max`, and mark `improved=True`; otherwise revert the flip. (If both conditions hold, accept; deterministic ascending block order gives unique tie handling; equal improvements within tolerance are not accepted.)
   - If no flip was accepted during a sweep, stop early (fewer than three sweeps allowed); otherwise continue up to three sweeps.
3. Record every evaluated feasible completion's conditional min/max objective in the tracking pool (no hidden-label pruning); track the seed's global best minimum-Δ witness and global best maximum-Δ witness, with their constructed binary `Y_train,Y_test` label matrices and source initialization/sweep provenance.

A found witness pair is valid regardless of whether the two opposite-sign witnesses came from the same or different initializations/sweeps, because every feasible binary completion shares the same observed `A,c`. Deterministic algorithm details (incremental prediction updates are algebraically identical to recomputing `H_j Y_train`; implementation may use incremental updates but replay verifies parity) are fixed by this freeze.

### 2.5 Classification, ambiguity certificate, and 25/30 criterion

- Per seed primary cell:
  - **`PROVABLY AMBIGUOUS`** if the tracked global best minimum witness has `Δ_best_min < -CERT_EPS` **and** the global best maximum witness has `Δ_best_max > +CERT_EPS` (`CERT_EPS=1e-9`). These two feasible binary completions have identical observed measurements and opposite robust risk-contrast signs; no deterministic finite-cohort ranking certificate is possible.
  - **`UNRESOLVED`** otherwise (not certified; do not claim ambiguity). Report best achievable searched `Δ_best_min`, `Δ_best_max`, margins, strict raw-sign diagnostics (`Δ<0<Δ'`), numerical ties (`|Δ|≤CERT_EPS`), searched initialization/sweep/candidate counts, and why unresolved. Preserve all unsuccessful/searched cases; unresolved is a limitation of constructive search, not evidence of unambiguity.
- Opposite-sign witnesses are stored privately for all `PROVABLY AMBIGUOUS` seeds (constructed feasible binary label matrices, not hidden ground-truth labels) for independent verification; public-safe reports include only safe aggregate/seed-level scalar findings and hashes, never full hidden-label tensors.
- **Ambiguity gate:** count seeds classified `PROVABLY AMBIGUOUS`. If **at least 25 of 30** primary cells are provably ambiguous, the original frozen 20% certificate-rate gate (G1, `R_joint≥0.20`) is **mathematically unattainable on those 30 primary cohorts**: on an ambiguous cell any valid deterministic certificate must abstain, so at most `30−N_ambiguous` cells could certify; when `N_ambiguous≥25`, maximum possible rate is `≤5/30=16.67% < 20%` (and lower if more ambiguous).
- Every witness is independently verified for: binary values; exact observed training/test block sums `A z=c` within `CONSTRAINT_TOL`; direct refitted risks from `H1,H2,Y_train,Y_test` yielding opposite signs; formula parity; and search reproducibility without hidden labels.

---

## 3. Task C — Verification, Erratum, Replay, and Exact Decision Mapping

### 3.1 Kronecker-ordering erratum

- Add a separate public-safe erratum file (`CMST_0_ERRATUM_KRONECKER_ORDERING.md`) next to the historical protocol, without editing `CMST_0_PROTOCOL_FREEZE.md` or historical code/results. State the notation correction `I_T⊗L_{j,obs}` → `L_{j,obs}⊗I_T` required by observation-major/target-fastest stacking.
- New test must verify historical production `cmst0_core` dense/low-rank and independent `cmst0_replay` dense/risk coefficient paths implement the correct ordering: construct literal `L_j = L_{j,obs}⊗I_T`, verify its action equals per-target test residual `(Y_test−H_jY_train)` flattened row-major; verify dense extended gap from literal `L_j` equals historical `kron(G_obs,I_T)`; verify wrong `I_T⊗L_{j,obs}` does not equal the intended prediction operator for non-scalar vector targets; and confirm historical replay/interval parity remains intact.

### 3.2 Tests, independent replay, and requirements

- New public-safe modules/tests under `acmmm/cmst/cmst0v_*.py` and `acmmm/tests/test_cmst0v.py`; historical CMST-0 files remain untouched. New tests cover Task A exact block-sorting assignment, block exhaustive parity, small historical fixture fixture parity, containment vs historical bounds, direct risk formula; Task B 16-init construction/feasibility, exact conditional test optimization, swap sweep determinism, witness binary/observed-parity/opposite-sign verification, no hidden-label AST/API guard, unresolved handling; Task C Kronecker ordering and replay guards.
- Independent replay (no production `cmst0v` scoring imports) regenerates/verifies original stored inputs hashes, independently recalculates Task A exact support bounds/gaps/categories and all 16 historical small fixture checks, re-executes the frozen Task B search from stored `H1,H2`/observed `c` (and verifies stored witness completions for binary support, exact observed-measurement parity, and direct refitted risk contrasts), checks all 30 classifications/25-of-30 criterion, verifies erratum ordering, exact decision mapping, zero incorrect-certificate/containment conditions, and resource/storage caps. Any verification failure blocks acceptance (do not claim completion).
- Preserve failed/unresolved searches and implementation failures privately; fix only root-caused implementation defects via `$systematic-debugging`, rerun affected verification, and document repairs. Never silently modify experimental methodology or proceed past a failed verification gate.

### 3.3 Exact final conclusion mapping

Report exactly one decision in the final report, in this precedence order:

1. **`FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED`** if the Task B 25/30 provably-ambiguous criterion passes (regardless of Task A exact test-only certificates); establish the G1 unattainability statement.
2. Else **`RELAXATION FAILURE ESTABLISHED IN EXACT TEST-ONLY CASES`** if exact binary-support bounds on the 270 `full_train_partial_test`, b≥2 cells yield at least one nonzero deterministic certificate (`CERT_EPS=1e-9`) where the corresponding historical energy-ball bounds abstained (historical dense/low-rank joint certificate sign 0; all historical methods report separately).
3. Else **`MIXED OR UNRESOLVED FAILURE MECHANISM`**.

These are bounded synthetic findings only; no real-data/population/novelty/architecture claim. Stop after CMST-0V.

---

## 4. Persistence, Caps, and Stop State

- Public-safe code/tests/docs only in Git; private artifacts under designated `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0v/` (freeze/resource receipts, private Task A/B results, witness completions if any, replay receipt, failure logs). New private storage must stay ≤**100 MB**; no historical `cmst0/` files modified/deleted; no full hidden fine labels persisted or committed; no raw/private data/credentials committed.
- CPU only, ≤**1 CPU-core-hour** total CMST-0V; **0 GPU**; **0 dataset/checkpoint downloads**; no Slurm, real-data scoring, architecture development, literature review, CMST-1, OOG-1, or `TIL-2` changes. Update root `MEMORY.md`, branch `HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md`; commit/push each verified milestone and verify remote HEAD; preserve CMST-0 decision `TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`.
- **Stop immediately after CMST-0V final report and verification; await researcher review.**
