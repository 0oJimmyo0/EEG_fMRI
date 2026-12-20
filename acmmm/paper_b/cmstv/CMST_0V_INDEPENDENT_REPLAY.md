# CMST-0V Independent Replay and Verification Report

**Date:** 2026-12-19 (UTC private receipts 2026-12-20)
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Frozen protocol:** `CMST_0V_PROTOCOL_FREEZE.md` (commit `84d99d137f7bbf62bfbae455134b36c579175bfb`; SHA-256 `c301d3e9ac5a6bd38adda20ba2985da4d9567c8ab8eb4d587022dfa6b9c545c5`)
**Independent replay implementation:** `acmmm/cmst/cmst0v_replay.py` (committed at `603a33d34b98b9b91d9be230219669ba5b5093ec`; source import guard `production_imports_found: []`)
**Replay receipt:** private `cmst0v_replay_receipt_v1.json` (SHA-256 `6ace2be55f4a72ecc9cbb4207eaf6e0d0b1132495de6c89871b588009214903f`); **status `VERIFIED`, failure_count `0`**.
**Decision:** **`FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED`** (matches production runner/public summary).

---

## 1. Independence, Inputs, and Freeze Binding

- `acmmm/cmst/cmst0v_replay.py` imports only standard-library modules plus NumPy; AST import guard recorded `production_imports_found: []`, `passed: true` (no `acmmm`/production `cmst0v_core`/`cmst0v_runner` imports).
- Independent replay regenerated original frozen feature parameters and all 90 seed×scenario H1/H2 operator combinations from the frozen generative formulas and compared to stored historical NPZ operators; did not modify historical inputs.
- Input artifact hashes verified: historical results `182b722c...`, historical arrays `f52eed14...`, historical public summary `39947bac...`, historical resource receipt `4a28a076...` (all equal expected immutable hashes; no historical modification). Protocol SHA matches freeze receipt; protocol commit matches git log; production results/public summary/resource receipt match freeze receipt and resource-receipt artifact hashes; freeze receipt source hashes match committed `cmst0v_core.py`/`cmst0v_runner.py`; preserved CMST-0 decision matches `TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`.
- Production artifact bindings verified: results JSON `047f5f923c6abf9c8d128abcf095abdd5e3c697212f8115db0fe5cf665ee1f56`; public summary `c5cf9c201bc8a2c4f66cd6cbab62f56d2612776a9d8d1c195feb8f0ff82ab9dd`; witness NPZ `6515f684b2db4ff3c611776565fc720c80eb2084a79562bab68efb3d686c65a2`; resource receipt `7069ee84f7205ed2e6f5ee2f4105ad42b8bfaa3e873956dc12a5c6ba7eb793a9`; freeze receipt `78ec47b6ba4f2a68265bf511bebb147efe2583bac309e0a57fdb9a9a23ece520`. Witness NPZ keys verified to be exactly the expected 120 arrays (30 seeds × 4 constructed witness arrays) and no hidden-label tensors.

---

## 2. Replay Coverage and Counts

| Verification item | Replayed result |
|---|---:|
| Original H1/H2 operator combinations regenerated/compared | **90 / 90**; max abs difference `5.7593e-16` |
| Task A cells independently recomputed | **270 / 270**; max exact bound difference `0.0` vs production |
| Task A block exhaustive cross-checks / observed & formula parity | embedded in independent bounds; max formula parity `1.6653e-16`, observed parity `0.0` |
| Applicable historical full-train small fixtures | **16 / 16 pass**; **206** feasible completions enumerated/recomputed; all contained/matched |
| Task B primary seeds independently re-searched via direct recomputation | **30 / 30** |
| Task B stored witnesses independently verified | **60 / 60** (30 negative + 30 positive) |
| Task B provably ambiguous / unresolved | **30 / 30** / **0** |
| Task B candidate states total replay vs production | **168,384 / 168,384** exact match |
| Task B accepted swaps total replay vs production | **106,082 / 106,082** exact match |
| Task B sweep total replay vs production | **1,440 / 1,440** exact match |
| Witness binary / observed-parity / direct-formula / classification violations | **0 / 0 / 0 / 0** |
| Kronecker erratum ordering checks | **2 / 2 pass** (`T=2,3`) |
| Decision mapped independently | **`FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED`** (matches production & public summary) |
| Replay status / failure count | **`VERIFIED` / `0`** |

### 2.1 Numeric reproduction maxima (all far below frozen tolerances)

| Quantity | Max abs difference |
|---|---:|
| Original feature-derived operator H1/H2 (replay vs stored historical) | `5.7593e-16` |
| Task A exact support bounds (replay vs production) | `0.0` (exact match) |
| Task A observed measurement parity / formula parity | `0.0` / `1.6653e-16` |
| Task B best-minimum / best-maximum witness Δ (replay direct search vs production) | `0.0` / `0.0` |
| Stored witness direct refitted Δ vs reported production Δ | `0.0` |
| Stored witness observed parity / formula parity | `0.0` / `1.1102e-16` |
| Witness pair observed-measurement parity | `0.0` |
| Small fixture support extrema replay vs stored/exhaustive | `1.1102e-16` |
| Erratum correct-ordering parity | `2.2204e-16` |

Replay independently confirmed all production Task A counts/ambiguity/tie rates and width-gap summaries, all Task B per-seed classifications/best endpoints/candidate-accepted-sweep totals, all 60 witness completions (binary support, exact observed parity `Az=c`, direct refitted risk contrasts and opposite robust signs), the exact decision precedence, and resource/storage caps. No verification discrepancies occurred in the accepted replay.

---

## 3. Replay Verification of Exact Decision Precedence

- Replay independently recomputed: Task B provably ambiguous count `30/30` → criterion 1 **true**; Task A recovered exact test-only certificates where historical joint bounds abstained count `1` (seed 30012, informative b2) → criterion 2 also true. By frozen precedence, criterion 1 wins; exact conclusion **`FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED`**.
- Replay confirmed the G1 unattainability statement: with 30/30 primary cells provably ambiguous, maximum possible certificate rate is `0/30=0.00% < 20%`, so the original 20% certificate-rate gate is mathematically unattainable on those primary cohorts.
- Replay confirmed preserved CMST-0 decision `TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE` and historical artifacts unchanged.

---

## 4. Resource Accounting and Storage Caps

- **Production accepted execution:** wall `7.099 s`, CPU `6.994748 s = 0.0019430 coreh`, peak RSS `112,972 KB`.
- **Independent replay:** wall `6.5748 s`, CPU `6.518901 s = 0.0018108 coreh`, peak RSS `113,000 KB`.
- **Combined production + replay CPU:** `13.513649 s = 0.0037538 CPU-core-hours` (cap `1.0`); even including initial failed pre-execution aggregation attempt/test/setup overhead total remains far below `0.01 coreh`. **GPU-hours `0`; dataset/checkpoint downloads `0`.**
- **New private storage under separate `cmst0v/` root:** `1,245,286 B` apparent (`~1.19 MiB`; cap `100 MB`) including freeze/results/public-summary/witnesses/resource/replay receipts and preserved failed-attempt directory; no modification to historical `cmst0/`. No raw/private hidden labels committed or persisted.

---

## 5. Preserved Failures and Repairs

- **Initial runner execution attempt:** completed in-memory Task A bounds calculation, then failed during aggregation due key mismatch (`historical_width` expected vs stored key `width`); no Task B execution and no results artifact were produced. Failed receipt `cmst0v_failed_receipt_v1.json` and its pre-fix freeze receipt were preserved privately under `failed_runs/attempt1_failed_aggregation_keyerror/`; aggregation key was fixed in commit `d9ce4f9fa851be48241d727e4fcb03455a2fb5d1`. Accepted run executed fresh after a new freeze receipt bound to `d9ce4f9...`; no frozen protocol/search procedure changed.
- **Early unit-test fixture issues (pre-execution):** test-only tuple unpacking of `measurement_matrix` return values and use of nonexistent test helper `_symmetric` were root-caused and fixed in `acmmm/tests/test_cmst0v.py`; fresh combined unit tests pass **27/27**. No experiment/method changes.
- No failed independent replay attempts occurred in CMST-0V; the accepted replay receipt is `VERIFIED` with `failure_count: 0`.
- All searches were successful for the 30 primary cells (`30/30 PROVABLY AMBIGUOUS`, `0 UNRESOLVED`); per-seed search records (all initialization/sweep/candidate statistics, best endpoints, margins, provenance) are preserved privately even though no unresolved search needed quarantine.

---

## 6. Verification Commands (Fresh)

- Unit/analytical tests: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -m unittest acmmm.tests.test_cmst0 acmmm.tests.test_cmst0v -q` → **27 tests OK**.
- Accepted production execution: `... python -m acmmm.cmst.cmst0v_runner` → Task A 270 cells/small fixtures passed; Task B 30/30 ambiguous; decision `FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED`; no errors.
- Independent replay: `... python -m acmmm.cmst.cmst0v_replay` → `status: VERIFIED`, `failure_count: 0`, decision matches; max differences as tabulated above.
- Git state: protocol freeze commit `84d99d13...`; implementation/erratum commit `603a33d3...`; aggregation fix commit `d9ce4f9f...`; final reports/planning milestone committed on top and pushed with remote HEAD verified equal after push.
