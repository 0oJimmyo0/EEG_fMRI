# CMST-0V Analytical Findings — Exact Binary-Support Bounds and Constructive Non-Identifiability

**Date:** 2026-12-19 (UTC private receipts 2026-12-20)
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Start / CMST-0 Closeout HEAD:** `679a8b51b8495d75ee88c579d20e19cad6f89d25`
**Frozen search/analysis protocol:** `acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md` (protocol commit `84d99d137f7bbf62bfbae455134b36c579175bfb`; SHA-256 `c301d3e9ac5a6bd38adda20ba2985da4d9567c8ab8eb4d587022dfa6b9c545c5`)
**Exact Final Conclusion (one, frozen precedence):** **`FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED`**
**CMST-0 preserved decision:** **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`** (unchanged)
**Status:** Task A/B/C executed and independently replayed (`cmst0v_replay_receipt_v1.json` status **`VERIFIED`**, failure_count `0`); all assertions below verified by new unit tests/replay; historical CMST-0 artifacts unmodified.

---

## 0. Scope, Inputs, and No-Hidden-Label Rule

- Bounded CMST-0V synthetic follow-up only: CPU only, ≤1 CPU-core-hour, ≤100 MB new private storage, 0 GPU, zero dataset/checkpoint downloads, no real-data scoring, architecture development, literature review, CMST-1, or OOG-1/TIL-2 unblocking. Work only in the authorized worktree and separate private root `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0v/`; historical `cmst0/` private artifacts and historical CMST-0 public files read-only and unchanged (hashes re-verified).
- **Inputs reused read-only:** historical original `H1_all/H2_all` (90 seed×scenario operator pairs) and raw observed `c` for persisted `b≥2` cells from `cmst0_private_arrays_v1.npz` (SHA-256 `f52eed14...`) plus historical results/certificates/small fixture records from `cmst0_private_results_v1.json` (SHA-256 `182b722c...`). No historical seed/split/operator/observed measurement was regenerated from altered settings.
- **Task B no hidden-label rule:** search inputs are restricted to historical `H1,H2`, observed `c`, observed block structure, frozen seeds/indices, and constructed feasible training orientations. No hidden fine labels were read, initialized from, or used to guide/select states, swaps, stopping, or classification. `hidden_label_search_guard()` AST/signature guard passed (`passed: true`, all 7 restricted search functions checked, no suspicious hidden-label references/args). Private witness NPZ stores only constructed feasible binary completions from the search (not hidden ground truth).
- Freeze receipt: private `cmst0v_freeze_receipt_v1.json` binds protocol SHA/commit, pre-execution HEAD `d9ce4f9fa851be48241d727e4fcb03455a2fb5d1`, branch/worktree, source hashes, historical input hashes, preserved CMST-0 decision, and resource caps. The accepted execution occurred after this receipt; an earlier implementation-only aggregation key error (`historical_width` vs `width`) was preserved privately under `failed_runs/attempt1_failed_aggregation_keyerror/`, repaired in commit `d9ce4f9...` before accepted execution with no Task B execution or results produced by the failed attempt.

---

## 1. Task A — Exact Binary-Support Bounds (`full_train_partial_test`, b≥2; 270 Cells)

### 1.1 Exact test-only computation and verification

- Applicable cells: all **270** `full_train_partial_test`, `b∈{2,4,8}` cells (30 seeds × 3 scenarios × 3 block sizes; 90 per block size). For these cells all training entries are observed exactly and test labels vary only within observed contiguous binary blocks of size `b`.
- Reconstructed observed training binary labels from observed `c`; for each test block with observed mean `m`, `k=round(b·m)` validates integrality (`|b·m−k|≤CONSTRAINT_TOL=1e-9`, `k∈{0,…,b}`). With `p_j=H_j Y_train`, the linear objective used is exactly
  `Δ=(||p1||_F²−||p2||_F²+2⟨p2−p1,Y_test⟩_F)/(n_test·T)`, `n_test=32`, `T=8`.
- For each test block, exact minimum assigns positives to the `k` smallest contrast coefficients (`K=2(p2−p1)`) and exact maximum assigns positives to the `k` largest (stable ascending sort tie rule). Per-block sorted-choice extrema were independently verified against exhaustive enumeration of every feasible binary pattern in the block: **183,241** block patterns checked across 270 cells, **0 extrema mismatches**; `0` coefficient cutoff tie blocks.
- Verification over all 270 exact bound witnesses: binary support true; observed parity `max|A z−c|=0.0`; direct risk-vs-linear formula parity max `1.6653e-16`; linear-vs-direct contrast parity max `1.3656e-16`; all well within frozen tolerances (`CONSTRAINT_TOL=1e-9`, `ALG_TOL=1e-10`).
- **Applicable historical exhaustive small fixtures:** all **16/16** `full_train_partial_test` small cells (`SMALL_SEEDS 31000..31007` × `b∈{2,4}`) passed; exact support bounds matched historical stored support extrema and independent exhaustive completion extrema within `ENUM_TOL=1e-9` (206 feasible small completions checked, 0 containment violations, completion counts equal). The 16 `partial_train_partial_test` small fixtures are not applicable to the fixed-training test-only formula (their training labels are also partial).

### 1.2 Exact support categories, certification rates, ambiguity, and ties (270 cells)

Using frozen `CERT_EPS=1e-9`: `+` if `L_exact>1e-9`, `-` if `U_exact<−1e-9`, else abstain; **genuine opposite-sign ambiguity** iff `L_exact<−1e-9` and `U_exact>1e-9`; **numerical tie/zero-touch** otherwise.

| Metric (270 cells) | Count | Rate / value |
|---|---:|---:|
| Exact positive certificates | 0 | 0.0000 |
| Exact negative certificates | **1** | 0.003704 (1/270) |
| Exact certified total | **1** | **0.003704 (0.3704%)** |
| Genuine opposite-sign ambiguity (`L<−ε` and `U>ε`) | **269** | **0.996296 (99.6296%)** |
| Numerical tie / zero-touch | **0** | 0.0000 |
| Strict raw opposite-sign (`L<−1e-12` and `U>1e-12`) | 269 | 0.996296 |
| Endpoint tie (`|L|≤ε` or `|U|≤ε`) | 0 | 0.0 |
| Zero-width exact interval | 0 | 0.0 |
| Exact interval width mean / min / max | — | `0.31269` / `0.11838` / `0.57608` |
| Minimum absolute endpoint margin mean / min / max | — | `0.13669` / `0.001141` / `0.25708` |
| Historical dense/low-rank joint certificates in these 270 cells | 0 | 0.0000 (all 270 abstained) |
| Recovered certificates vs historical joint/direct/separate bounds | **1** | 0.003704 |

The single exact-support certificate is **seed `30012`, scenario `informative_view1_better`, block size `b=2`, condition `full_train_partial_test`**: exact support interval `[−0.1541935297725851, −0.0024733356735547607]` (`width 0.151720`), a robust **negative** certificate (favors representation 1), while historical dense/low-rank joint (and direct/separate) energy-ball intervals all contained zero and abstained: historical dense/low-rank joint interval `[−0.2403745835766133, 0.08370771813047352]` (`width 0.324082`), historical width gap `0.172362`, lower gap `0.086181`, upper gap `0.086181`, exact support contained. No genuine opposite-sign ambiguity or numerical tie occurred in this cell (exact max `−0.00247` has margin `> CERT_EPS`).

### 1.3 By block size and scenario (30 seeds per scenario×block cell)

| Block | Cells | Exact cert (pos/neg) | Genuine opp. sign | Ties | Exact width mean | Historical joint width mean | Joint−exact width gap mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| b=2 | 90 | 1 (0/1) | 89 | 0 | 0.1729 | 0.3170 | 0.1442 |
| b=4 | 90 | 0 | 90 | 0 | 0.3255 | 0.4924 | 0.1669 |
| b=8 | 90 | 0 | 90 | 0 | 0.4397 | 0.6003 | 0.1606 |

| Scenario | Cells | Exact cert | Genuine opp. sign | Ties | Exact width mean | Historical joint width mean |
|---|---:|---:|---:|---:|---:|---:|
| `informative_view1_better` | 90 | 1 | 89 | 0 | 0.3195 | 0.4807 |
| `reversed_view2_better` | 90 | 0 | 90 | 0 | 0.3171 | 0.4792 |
| `no_signal` | 90 | 0 | 90 | 0 | 0.3014 | 0.4498 |

Per scenario×block cells (30 each) all had 0 ties and 0 exact positive certs; only `informative_view1_better|b2` had exact cert count 1 (1 negative, 29 genuine opposite-sign ambiguity); all other 8 cells had 0 certs and 30 genuine opposite-sign ambiguity. Exact/historical joint widths by scenario×block: informative `0.1693/0.3162` (b2), `0.3334/0.5048` (b4), `0.4558/0.6211` (b8); reversed `0.1729/0.3194`, `0.3267/0.4986`, `0.4518/0.6198`; no-signal `0.1764/0.3156`, `0.3164/0.4738`, `0.4114/0.5600`.

### 1.4 Comparison with all historical energy-ball outer bounds

All historical bounds contain exact support everywhere (**0 containment violations** across all 4 methods × 270 cells). Historical certificate counts = **0/270** and historical abstention = **270/270** for every method (`dense_joint_trust_region`, `lowrank_joint_trust_region`, `conservative_direct_contrast_bound`, `separate_individual_energy_ball_bounds`). Recovered exact-support certificates where each historical method abstained = **1/270** for every method.

Mean interval-width gaps `(U_hist−L_hist)−(U_exact−L_exact)` across 270 cells: dense joint `0.157227`, low-rank joint `0.157227` (identical; dense/low-rank parity), direct `0.157227` (direct and joint widths coincide in full-train partial-test), separate individual `0.518226`. Joint lower/upper endpoint gaps mean `0.078377` / `0.078850` (min `0.044425` / `0.044425`, max `0.110279` / `0.109627`); separate lower/upper gaps mean `0.259377` / `0.258849` (min `0.147084` / `0.143266`). Historical joint width range `0.246904–0.756408` (mean `0.469914`), direct identical; separate mean `0.830912`; exact support width mean `0.312687` (min `0.118382`, max `0.576080`).

**Task A interpretation:** exact test-only binary-support bounds are substantially tighter than historical energy-ball bounds (mean width gap ~`0.157` vs joint), but still produce only **1** deterministic certificate among 270 cells; **269/270** cells have genuine robust opposite-sign feasible completions. Thus relaxation failure is also established in exact test-only cases (criterion 2 passes), but the Task B 25/30 fundamental-ambiguity criterion also passes and takes frozen precedence.

---

## 2. Task B — Constructive Non-Identifiability on 30 Primary Cells

### 2.1 Frozen search execution and provenance

- Cells: all **30** primary cells (seeds `30000..30029`, `informative_view1_better`, `partial_train_partial_test`, `b=2`). Search used only historical stored `H1,H2` and observed `c`; no hidden fine labels. All historical observed-c hashes matched; search guard passed.
- Frozen initializations: 16/seed = 4 deterministic (all `(1,0)`, all `(0,1)`, global block-index parity, observation-index parity) + 12 seeded-random `default_rng([20261223, seed, 4000+r]).integers(0,2,size=n_mixed_train)` in ascending mixed training-block order. All 16/seed feasible (binary and matching observed training block sums); 480 total initializations executed.
- Exact conditional test-label optimization used for every evaluated training state (stable ascending sort, per test block `k` positives to `k` smallest/largest contrast coefficients). Up to 3 deterministic feasible within-block training swap sweeps per initialization in ascending global block index order; accept flip iff `cand_min < cur_min−SWAP_TOL` or `cand_max > cur_max+SWAP_TOL` (`SWAP_TOL=1e-12`); all evaluated conditional min/max feasible completions tracked globally; no early-stop occurred (all 480 initializations ran 3 sweeps). Totals: **168,384** candidate states evaluated; **106,082** accepted swaps; **1,440** sweeps. Incremental-vs-direct prediction parity max `1.4433e-15`; tracked-search-vs-witness direct parity max `1.6653e-16`.
- **Per-seed classification (frozen rule):** `PROVABLY AMBIGUOUS` iff global best minimum `Δ < −CERT_EPS` **and** global best maximum `Δ > +CERT_EPS`; else `UNRESOLVED`.

### 2.2 Results: 30/30 primary cells PROVABLY AMBIGUOUS

| Metric | Result |
|---|---:|
| Primary seeds searched | 30 |
| **`PROVABLY AMBIGUOUS`** | **30 / 30 (100%)** |
| **`UNRESOLVED` (not certified)** | **0 / 30** |
| 25/30 provably-ambiguous criterion | **PASS** |
| Raw opposite-sign seeds | 30 / 30 |
| Numerical tie endpoint seeds | 0 / 30 |
| Best-minimum witness `Δ` range across 30 seeds | `[−0.285479, −0.160470]` |
| Best-maximum witness `Δ` range across 30 seeds | `[+0.075130, +0.244961]` |
| Guaranteed robust margins over `CERT_EPS` | min-side margin `≥0.16047`, max-side margin `≥0.07513` (all ≫ `1e-9`) |

Per-seed `(best_min_delta, best_max_delta)` for the 30 primary seeds (all `PROVABLY AMBIGUOUS`, no unresolved/unsuccessful seeds to preserve; complete scalar/per-seed search records are retained privately in `cmst0v_private_results_v1.json`):

| Seed | best_min Δ | best_max Δ |
|---:|---:|---:|
| 30000 | −0.203996 | 0.112095 |
| 30001 | −0.228512 | 0.155035 |
| 30002 | −0.167037 | 0.150752 |
| 30003 | −0.221716 | 0.093905 |
| 30004 | −0.273697 | 0.147121 |
| 30005 | −0.193002 | 0.144812 |
| 30006 | −0.233162 | 0.118513 |
| 30007 | −0.230664 | 0.160602 |
| 30008 | −0.205828 | 0.244961 |
| 30009 | −0.233181 | 0.124750 |
| 30010 | −0.209113 | 0.109674 |
| 30011 | −0.160470 | 0.146678 |
| 30012 | −0.256203 | 0.075130 |
| 30013 | −0.285479 | 0.145191 |
| 30014 | −0.233450 | 0.131238 |
| 30015 | −0.215436 | 0.075346 |
| 30016 | −0.247250 | 0.177873 |
| 30017 | −0.221570 | 0.186913 |
| 30018 | −0.192791 | 0.170347 |
| 30019 | −0.200266 | 0.139281 |
| 30020 | −0.254008 | 0.150384 |
| 30021 | −0.183772 | 0.224870 |
| 30022 | −0.174017 | 0.127027 |
| 30023 | −0.211290 | 0.130497 |
| 30024 | −0.239735 | 0.146729 |
| 30025 | −0.224301 | 0.119285 |
| 30026 | −0.259853 | 0.162421 |
| 30027 | −0.239102 | 0.115144 |
| 30028 | −0.222659 | 0.144884 |
| 30029 | −0.200144 | 0.194481 |

### 2.3 Independent witness verification

- Every seed has a stored constructed feasible negative witness pair `(Y_train_neg,Y_test_neg)` with `Δ<−CERT_EPS` and positive witness pair `(Y_train_pos,Y_test_pos)` with `Δ>+CERT_EPS`; both share identical observed measurements `A z=c` for the primary cell (constructed feasible completions, not hidden ground truth). All **60 witnesses** (30 neg + 30 pos) were independently verified by production runner and replay:
  - binary support violations: `0`;
  - observed-measurement parity `max|A z−c|`: `0.0`;
  - direct refitted risk contrast vs linear formula parity max: `1.1102e-16`;
  - reported-vs-direct witness Δ mismatch: `0.0`;
  - witness-pair observed-measurement parity `max|A z_neg−A z_pos|`: `0.0`;
  - classification/opposite-sign violations: `0`.
- Private witness arrays (`cmst0v_witnesses_v1.npz`; keys exactly 30 seeds × 4 arrays; SHA-256 `6515f684...`) are constructed search outputs only; no hidden fine labels are stored.

### 2.4 Mathematical unattainability of original 20% gate on the 30 primary cohorts

With **30/30** primary cells `PROVABLY AMBIGUOUS`, any valid deterministic finite-cohort certificate on a cell must abstain because there exist feasible binary completions with identical observed `Az=c` and opposite signs `Δ_neg<0<Δ_pos`. Therefore at most `30−30 = 0` of the 30 primary cohorts can produce a nonzero-sign certificate, so maximum possible certification rate is **0/30 = 0.00%**, strictly below the frozen original CMST-0 G1 threshold `R_joint ≥ 0.20` (20%). The original 20% gate is **mathematically unattainable on these primary cohorts**; the failure is not merely an artifact of the energy-ball relaxation width.

---

## 3. Task C — Kronecker Erratum, Verification, and Decision

- Separate erratum `acmmm/paper_b/cmst/CMST_0_ERRATUM_KRONECKER_ORDERING.md` records that historical freeze notation `L_j=I_T⊗L_{j,obs}` is corrected for observation-major/target-fastest stacking to `L_j=L_{j,obs}⊗I_T`; historical `CMST_0_PROTOCOL_FREEZE.md` was **not rewritten**.
- Historical production `acmmm/cmst/cmst0_core.py` (`kron(G_obs,I_T)` in dense contrast and individual risk coefficients) and historical independent replay `acmmm/cmst/cmst0_replay.py` (`kron(L_obs,I_T)` in `coeff_dense`/`coeff_risk`) were verified behaviorally by new unit test to already implement the correct ordering; wrong `I_T⊗L_obs` residual differs substantially (`0.4684` for T=2 and `1.2829` for T=3 in CMST-0V erratum math check; literal correct parity `≤2.22e-16`, gap-Kronecker difference `0.0`). No historical result/decision changed.
- New public-safe tests `acmmm/tests/test_cmst0v.py`: fresh combined suite `python -m unittest acmmm.tests.test_cmst0 acmmm.tests.test_cmst0v -q` passes **27/27** (~`1.08 s` single-thread).
- Independent replay `acmmm/cmst/cmst0v_replay.py` (no production `cmst0v` imports; source import guard `production_imports_found: []`) receipt `cmst0v_replay_receipt_v1.json`: **`status: VERIFIED`, `failure_count: 0`**, decision matches stored exact conclusion. See `CMST_0V_INDEPENDENT_REPLAY.md`.
- **Exact conclusion precedence applied:** criterion 1 (≥25/30 primary cells provably ambiguous) **PASSES at 30/30**, taking precedence over criterion 2 (Task A also recovers 1 exact test-only certificate, so criterion 2 also holds). Exact reported conclusion: **`FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED`**.

---

## 4. Limitations and Preserved Failures

- Synthetic finite-cohort binary-label qualification only; no population/confidence claim, real-data scoring, architecture/methodology novelty, or CMST-1 extension. `OOG-1` and `TIL-2` remain blocked.
- Task A exact test-only bounds apply only where training labels are fully observed (`full_train_partial_test`); they are not generalized to partial training labels. Task A exact support bounds are outer bounds valid for all bounded/binary test completions, but certification is finite-cohort deterministic conditional on frozen operators/split/observed measurements; 269/270 cells genuinely have opposite-sign feasible completions.
- Task B search is constructive and non-exhaustive: `UNRESOLVED` would not prove unambiguity. In this frozen run all 30 seeds were resolved as `PROVABLY AMBIGUOUS` with large margins; no unsuccessful/unresolved seed searches had to be reported, but full search statistics and per-seed records are preserved. Search cannot/does not use hidden fine labels; witness construction is feasible-completion based.
- **Preserved implementation failure:** the first CMST-0V runner attempt failed after in-memory Task A computation on an aggregation key lookup (`historical_width` vs `width`); no Task B execution or results were written. Failed receipt and its bound pre-fix freeze receipt are preserved privately under `failed_runs/attempt1_failed_aggregation_keyerror/`; root cause was repaired in commit `d9ce4f9...`, accepted execution occurred fresh after the new freeze receipt bound to `d9ce4f9...`, and independent replay verified all results. Initial unit-test fixture unpacking/helper-name errors were fixed in tests only before execution; no experimental methodology changed.
- Resource actuals: production execution wall `7.10 s`, CPU `6.99 s` (`0.00194 coreh`), peak RSS `112,972 KB`; replay wall `6.57 s`, CPU `6.52 s` (`0.00181 coreh`), peak RSS `113,000 KB`; combined production+replay CPU `13.513649 s` = **`0.0037538 CPU-core-hours`** (cap `1.0`), 0 GPU, 0 downloads. New private storage under `cmst0v/`: `1,245,286 B` apparent (`~1.19 MiB`; cap `100 MB`); no hidden tensors persisted/committed.
