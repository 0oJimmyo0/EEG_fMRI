# CMST-0D Independent Replay and Verification Report

**Date:** 2026-12-19 (UTC private receipts 2026-12-20)
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Frozen protocol:** `CMST_0_PROTOCOL_FREEZE.md` (commit `fcd20dfa043cb356eb1cd2efae2422656ab50b7a`; SHA-256 `7b8e8c46611adee8513d4dffd3403156e1cc53a31b68f1a4bba6d674e9fa5d75`)
**Independent replay implementation:** `acmmm/cmst/cmst0_replay.py` (SHA-256 `06277441a1aa43680d8dd348ab9cda893c618f58c03e31ba14894090fa1af2dd`; committed at `d14a1e289ee7fe5331928b715038e5e100deb474`; fixes-only commit after screen, see §6).
**Replay receipt:** private `cmst0_replay_receipt_v1.json`; **status `VERIFIED`, failure_count `0`**.
**Replayed decision:** **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`** (matches frozen screen decision mapping and stored provisional decision; gates G1 FAIL, G2 FAIL, G3 PASS).

---

## 1. Independence and Freeze Binding

- `acmmm/cmst/cmst0_replay.py` imports only standard-library modules plus NumPy (AST recorded imports: `__future__`, `ast`, `datetime`, `hashlib`, `itertools`, `json`, `numpy`, `pathlib`, `resource`, `subprocess`, `time`, `traceback`, `typing`). AST import guard result: **`production_imports_found: []`**, `passed: true`. It does **not** import `acmmm.cmst.cmst0_core`, `cmst0_runner`, or any production scoring module.
- Replay independently re-derives frozen parameter matrices `L1,L2,B,bias` and SHA-256 hashes, all per-seed RNG streams/data/labels/views, explicit centered ridge operators `H1,H2`, measurement matrices `A`, observed `c`/support radii, SVD min-norm/nullspace parameterizations, literal dense extended `L_j` gap coefficients, independent test-test-cancellation low-rank coefficients, individual risk coefficients, independent trust-region solver (bisection/Newton secular root + hard-case/interior handling + KKT checks), direct/separate bounds, small exhaustive binary enumeration, hidden-label mutation checks, and frozen gate/decision logic from the protocol formulas.
- Replay self-checks on analytical fixtures all pass: positive fixture exact `[0.15,1.35]` and witnesses `±0.5e1`; reversal exact `[-0.10,0.20]`; ambiguous exact `[-0.10,0.10]` with abstention; hard-case analytic minimum `-13/6 = -2.1666666666666665` with hard-case flag true and KKT pass.
- Protocol/freeze checks: replay protocol SHA matches freeze receipt (`7b8e8c46...`); protocol commit matches git log for `CMST_0_PROTOCOL_FREEZE.md` (`fcd20dfa...`); freeze receipt matches results/public summary/resource receipt; resource receipt SHA binds results JSON, public summary JSON, and private arrays NPZ:
  - `cmst0_private_results_v1.json`: `182b722c146828db586a4cd4f5e48297044f461181747cdb5d1562b3440baeda`
  - `cmst0_public_summary_v1.json`: `39947bac03a66ffb9af4fe8b351449371d900dfc09ecce4309b41650cf317c22`
  - `cmst0_private_arrays_v1.npz`: `f52eed1412c95dcf8773eded6819b804aef1e3ea8485fa4e4379c7b65c2c7eea`
  - `cmst0_resource_receipt_v1.json`: `4a28a0763290651aabc857d962e136c28e233cda49780c03a63e1fd8b0c71c13`
- Frozen constants and parameter hashes matched exactly; `[L1,L2]` rank 12, `L1^T L1=L2^T L2=I6`, plus per-row unit-norm task loading checks passed.

---

## 2. Replay Coverage and Counts

| Verification item | Replayed result |
|---|---:|
| Screen cells independently regenerated/compared | **720 / 720** (30 seeds × 3 scenarios × 2 conditions × 4 block sizes) |
| Aggregate configuration cells compared (cert rates, counts, widths, sign counts, parity, joint−separate metrics) | **24 / 24** exact within tolerance |
| Small exhaustive records | **32 / 32** |
| Feasible binary completions enumerated independently | **86,414** (matches stored per-cell counts and total) |
| Small completion × outer-method containment checks | **345,656** (86,414 × 4 methods; plus hidden completion checks; min/max containment implies every completion inside interval) |
| Hidden-label mutation cells checked preserving `A,c` | **540** mutated cells; **180** unique/no-alternative skipped (all `b=1` exact cells and homogeneous-block unique patterns); total coverage 720/720; **0 mutation failures** |
| Incorrect deterministic certificates (screen) | **0** |
| Containment violations (screen) | **0** |
| Incorrect deterministic certificates (small) | **0** |
| Containment violations (small) | **0** |
| Production KKT summary all pass / replay KKT all pass | **true / true** |
| Production-import guard | **passed** (`production_imports_found: []`) |
| Replay status / failure count | **`VERIFIED` / `0`** |

Replay KKT maxima across all regenerated trust-region solves (dense/low-rank joint and separate individual, plus mutated hidden checks): max stationarity residual `1.6556e-16`; max dual-min-eigenvalue violation `6.9604e-17`; max complementarity `2.9742e-16`; all well below `KKT_TOL=1e-7`. Production screen KKT maxima reported by runner: stationarity `1.7347e-16`, complementarity `6.3867e-18`.

- **Hidden isolation:** in every one of the 540 non-unique cells, replay swapped a 0/1 pair inside a mixed observed block preserving `A z=c`, recomputed all four deterministic bounds/certificates from the mutated observed vector, and confirmed max change in `c` `0.0`, max change in intervals `0.0`, and identical certificate signs; `0` failures. For the remaining 180 cells, every binary completion was unique from the observed constraints (no alternative feasible hidden completion exists), so no mutation was possible; coverage accounts for all 720 cells. This satisfies the protocol requirement that recomputation after feasible hidden-label mutation holding observed `A,c` fixed be invariant.
- **No hidden tensor persistence:** replay verified private NPZ keys are exactly `{c_values, c_offsets, c_cell_indices, H1_all, H2_all, seeds, scenario_names}` (no `allow_pickle`); raw observed `c` is stored only for `b≥2` (540 cells), while `b=1` cells (180; exact block means would reveal full hidden labels) are hash-only. Private results JSON contains no hidden-label tensor key; only reference-only scalar contrasts appear in private seed records. `H1_all/H2_all` are feature-derived operators (shape `30×3×32×64`) stored privately for replay numeric comparison.

---

## 3. Numeric Reproduction Differences (Replay vs Production)

All differences are far below frozen tolerances (`ALG_TOL=1e-10`, `PARITY_TOL=1e-7`, `CONSTRAINT_TOL=1e-9`, `KKT_TOL=1e-7`, `ENUM_TOL=1e-9`). Actual maxima from replay receipt:

| Quantity | Max absolute difference |
|---|---:|
| Operator `H1,H2` vs stored private NPZ | `5.7593e-16` |
| Observed measurement vectors `c` (b≥2) | `0.0` (all hashes matched for all cells) |
| Support radius / binary completion norm minus radius | `0.0` / `0.0` |
| Hidden reference contrast `Δ_hidden` vs isolated reference scalar | `1.6653e-16` |
| Minimum-norm point estimate | `1.6653e-16` |
| Direct bound min / max | `1.0214e-14` / `1.0214e-14` |
| Separate individual bound min / max | `8.8818e-15` / `6.8834e-15` |
| Dense joint endpoint min / max | `5.9952e-15` / `5.3291e-15` |
| Low-rank joint endpoint min / max | `7.5495e-15` / `7.5495e-15` |
| Dense witness objective min / max | `7.1054e-15` / `9.7700e-15` |
| Low-rank witness objective min / max | `9.3259e-15` / `6.8834e-15` |
| Coeff `c0` / `b` norm / `M` Frobenius norm | `1.6653e-16` / `2.4600e-17` / `4.8572e-17` |
| Replay dense-vs-low-rank endpoint / coefficient max | `8.4377e-15` / `6.7654e-17` |
| Hidden mutation `c` / interval change | `0.0` / `0.0` |
| Small support extrema / hidden contrast | `0.0` / `0.0` |
| Small support-relaxation width gap | `8.8818e-16` |
| Small dense-vs-low-rank endpoint difference | `4.4409e-16` |

The replay reproduced all 24 aggregate cells' certificate rates, counts, width means/medians, min/max means, sign counts, dense/low-rank parity fields, and joint−separate width/certification metrics; recomputed technical checks and practical gate values matched stored values; and recomputed exact decision mapping equaled the stored provisional decision and public summary decision.

---

## 4. Replayed Frozen Practical Gates and Final Decision

Primary cell: `informative_view1_better | partial_train_partial_test | block_size=2` (30 seeds):

| Gate / quantity | Replay value | Stored value | Result |
|---|---:|---:|---|
| `R_joint_lowrank` / `R_joint_dense` | `0.000` / `0.000` | `0.000` / `0.000` | G1 `≥0.20` → **FAIL** |
| `R_separate` | `0.000` | `0.000` | — |
| `improvement_pp = 100*(R_joint−R_separate)` | `0.0` | `0.0` | G2 `≥10.0 pp` → **FAIL** |
| Zero incorrect deterministic certificates + zero containment violations | Zero | Zero | G3 → **PASS** |
| Primary joint mean width (low-rank/dense) | `1.75928` | `1.75928` | matches |
| Primary separate mean width | `2.05075` | `2.05075` | joint−separate `0.29146` |
| Primary direct mean width | `1.90171` | `1.90171` | matches |

Technical verification passed; G1/G2 failed with G3 true; therefore exact final decision: **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`**.

No claim is made that low-rank achieves better identification accuracy than exact dense: they are mathematically equivalent and agree to `≤8.44e-15` endpoints / `≤1.09e-14` witness objectives across all 720 cells. Exact energy-ball intervals remain valid deterministic outer bounds (zero incorrect certificates, all hidden contrasts contained) but were too wide to exclude zero on any `b≥2` screen cell. Small exhaustive binary-support extrema are sharper on 11/32 small cells, but exhaustive enumeration is not scalable and the frozen screen gates apply to the specified energy-ball joint method; no post-hoc threshold change was made.

---

## 5. Replay Resource Accounting

From private replay receipt (`cmst0_replay_receipt_v1.json`, created 2026-12-20T03:09:09Z):

- Screen run: CPU `248.589732 s` (`0.0690527 CPU-core-hours`), wall `250.060372 s`, peak RSS `256,636 KB`, 0 GPU.
- Successful independent replay: wall `557.577570 s`, CPU user `551.207170 s` + system `2.183877 s` = `553.391047 s` (`0.1537197 CPU-core-hours`), peak RSS `152,656 KB`, 0 GPU.
- Combined exact screen + verified replay: `801.980779 CPU s` = **`0.2227724 CPU-core-hours`** (cap `2.0 CPU-core-hours`); peak RSS max `256,636 KB`; GPU `0`; downloads `0`.
- Private storage before replay receipt: `22,652,412 B` (cap `500,000,000 B`); final private root after receipts and preserved failed-run snapshots ≈ `22.66 MB` apparent (`~33 MB` disk), far below cap. No dataset/checkpoint downloads. No raw/full hidden tensors stored. `CMST-1` not launched; OOG-1/`TIL-2` remain blocked.

---

## 6. Preserved Failed Replay Implementation Runs and Repairs

Per fail-closed/systematic-debugging policy, both failed replay attempts were preserved read-only under private `failed_runs/` and are not accepted as final evidence:

1. `failed_runs/cmst0_replay_receipt_v1_keyerror_M_fro.json` (status `BLOCKED`): initial replay script compared the production `coeff_norms` key `M_fro_norm` using the replay-local key name `M_fro`, raising `KeyError` on the first cell. Root cause was an implementation-only key-name mismatch; no math/data/interval/screen mismatch occurred. Fixed to read `cn["M_fro_norm"]` while retaining replay internal `M_fro`; no production results or protocol parameters changed.
2. `failed_runs/cmst0_replay_receipt_v2_aggregate_keyerror.json` (status `BLOCKED`): second replay run completed all 720 cell comparisons with `failures=0`, then `_aggregate_replay` parsed aggregate key suffix `"b1"` with `int(bstr)` instead of stripping the `"b"` prefix, raising `ValueError`. Root cause was implementation-only aggregate-key parsing; fixed with `block_size_int = int(bstr[1:]) if bstr.startswith("b") else int(bstr)`. No cell comparison, operator, interval, tolerance, or gate was altered.

The successful third replay (current receipt `VERIFIED`, `failure_count: 0`) ran after these fixes with the committed public-safe replay source SHA-256 `06277441...`; screen artifacts were unchanged throughout (their hashes still match resource and replay receipts). A pre-screen replay self-check hard-case fixture expectation was also corrected before screen execution (`-13/6` exact minimum; solver result was already correct); no frozen-seed screen scoring was affected. Unit tests after fixes: `19/19 pass` (~`1.1 s` single-thread). Failed replay attempts are counted conservatively in overall CMST-0 resource accounting in `CMST_0_FINAL_REPORT.md`; even with an estimated full second-attempt cost (~`0.15 CPU-core-hours`), total task CPU remains far below the `2.0 CPU-core-hours` cap.
