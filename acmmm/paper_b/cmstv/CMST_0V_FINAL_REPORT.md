# CMST-0V Final Report — Exact Binary-Support Bounds and Constructive Non-Identifiability

**Date:** 2026-12-19 (UTC private receipts 2026-12-20)
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Start / CMST-0 Closeout HEAD:** `679a8b51b8495d75ee88c579d20e19cad6f89d25`
**Final Conclusion (exactly one, frozen precedence):** **`FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED`**
**CMST-0 Preserved Decision:** **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`** (unchanged)
**Stop State:** CMST-0V complete; stop immediately for researcher review. Do not launch CMST-1, OOG-1, real-data scoring, literature review, architecture development, or modify `TIL-2`.

---

## 1. Scope, Protocol, and Inputs

- Bounded CMST-0V synthetic follow-up only under caps: CPU only, ≤1 CPU-core-hour, ≤100 MB new private storage, 0 GPU-hours, zero dataset/checkpoint downloads, no real-data scoring/architecture/literature/CMST-1, preserving CMST-0 decision and all historical B0/B1A/OOG-0/CMST-0 artifacts.
- Frozen protocol `acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md`, committed before Task A/B execution at commit `84d99d137f7bbf62bfbae455134b36c579175bfb`, SHA-256 `c301d3e9ac5a6bd38adda20ba2985da4d9567c8ab8eb4d587022dfa6b9c545c5`. Private freeze receipt `cmst0v_freeze_receipt_v1.json` (SHA-256 `78ec47b6...`) binds protocol SHA/commit, pre-execution HEAD `d9ce4f9fa851be48241d727e4fcb03455a2fb5d1`, source hashes, historical input hashes, caps, and preserved CMST-0 decision.
- Inputs reused read-only from historical `cmst0/`: original stored `H1_all/H2_all` feature-derived operators and raw observed `c` measurements for `b≥2` cells (`cmst0_private_arrays_v1.npz` SHA-256 `f52eed14...`), historical energy-ball intervals/certificates/small fixture records (`cmst0_private_results_v1.json` SHA-256 `182b722c...`), historical public/resource receipts. Historical CMST-0 artifacts remained unmodified (hashes verified); no raw hidden fine labels were read or stored in CMST-0V; Task B search had explicit AST/signature no-hidden-label guard passing.

---

## 2. Exact Numerical Evidence

### 2.1 Task A — Exact binary-support bounds on 270 `full_train_partial_test`, b≥2 cells

- Reconstructed observed exact training binary labels and test block sums (`k=round(bm)` validated `|bm−k|≤1e-9`); computed exact extrema using `Δ=(||p1||²−||p2||²+2⟨p2−p1,Y_test⟩)/(n_test·T)`, per observed test block assigning `k` positives to `k` smallest/largest contrast coefficients; per-block sorted-choice extrema verified against exhaustive enumeration of all feasible binary block patterns (**183,241** patterns, 0 mismatches); binary support/observed parity `max|Az−c|=0.0`; direct risk-vs-formula parity `≤1.6653e-16`; linear-vs-direct contrast parity `≤1.3656e-16`.
- **All 16/16 applicable historical full-train exhaustive small fixtures** (`SMALL_SEEDS 31000..31007`, `b∈{2,4}`) matched stored historical exact support extrema and independent exhaustive completion extrema within `ENUM_TOL=1e-9`, with **206** feasible completions checked and 0 containment violations.
- **Certification/ambiguity/tie counts (270 cells, frozen `CERT_EPS=1e-9`):**
  - exact positive certificates: **0**; exact negative certificates: **1**; **exact certified total = 1/270 = 0.3704%**;
  - **genuine opposite-sign ambiguity** (`L_exact<−1e−9` and `U_exact>1e−9`): **269/270 = 99.6296%**;
  - strict raw opposite-sign: 269/270; **numerical ties/zero-touch: 0/270**; endpoint ties: 0; zero-width exact intervals: 0; minimum absolute endpoint margin mean `0.13669` (min `0.001141`, max `0.25708`).
  - The one exact certificate is **seed 30012, `informative_view1_better`, `b=2`, `full_train_partial_test`**: exact interval `[−0.1541935297725851, −0.0024733356735547607]` (negative, favors representation 1); historical dense/low-rank joint interval `[−0.2403745835766133, 0.08370771813047352]` abstained. No opposite-sign ambiguity/tie in that cell.
- **All historical energy-ball bounds contained exact support everywhere (0 containment violations across 4 methods × 270 cells)**; all historical methods had **certificate rate 0/270 (abstain 270/270)**, so each recovered **1/270** exact certificate where it abstained.
- **Widths/gaps:** exact support width mean `0.312687` (min `0.118382`, max `0.576080`); historical dense/low-rank joint mean `0.469914` (range `0.246904–0.756408`); direct mean identical `0.469914`; separate mean `0.830912`. Mean interval-width gap vs joint = **`0.157227`** (vs direct `0.157227`; vs separate **`0.518226`**); joint lower/upper endpoint gaps mean `0.078377`/`0.078850` (min `0.044425`/`0.044425`); separate lower/upper gaps mean `0.259377`/`0.258849` (min `0.147084`/`0.143266`). By block: exact cert counts b2/b4/b8 = `1/0/0`; genuine opposite sign `89/90/90`; ties `0/0/0`; exact mean widths `0.1729/0.3255/0.4397`; historical joint mean widths `0.3170/0.4924/0.6003`; joint−exact mean width gaps `0.1442/0.1669/0.1606`.
- **Intriguingly, even exact test-only binary-support bounds** produce only 1 deterministic certificate among 270 cells, and 269/270 cells have opposite-sign feasible completions (so relaxation failure is established in exact test-only cases too, criterion 2 holds).

### 2.2 Task B — Constructive non-identifiability on 30 primary cells

- Primary cells: seeds `30000..30029`, `informative_view1_better`, `partial_train_partial_test`, `b=2`; search used only stored historical `H1,H2` and observed `c`; no hidden fine labels; hidden-label search guard passed.
- Frozen search executed: 16 feasible training-label initializations/seed (4 deterministic + 12 seeded-random `default_rng([20261223, seed, 4000+r])` in ascending mixed-block order) = 480 initializations; exact conditional test-label optimization at every state; up to 3 deterministic feasible within-block training swap sweeps/init (all 3 sweeps ran per init, early-stop not triggered); **168,384 candidate states** evaluated, **106,082 accepted swaps**, **1,440 sweeps**; max incremental-vs-direct prediction parity `1.4433e-15`; max tracked-vs-witness direct parity `1.6653e-16`.
- **Classifications:** **`PROVABLY AMBIGUOUS` = 30/30 (100%)**; **`UNRESOLVED` = 0/30**; raw opposite-sign seeds `30/30`; numerical tie endpoint seeds `0/30`; **25/30 criterion PASS**.
- Per-seed witness Δ ranges: best-minimum Δ `[−0.285479, −0.160470]`, best-maximum Δ `[+0.075130, +0.244961]`; every seed has robust opposite-sign feasible completions with both margins far beyond `CERT_EPS=1e-9` (min-side margin `≥0.16047`; max-side `≥0.07513`). Full per-seed table is in `CMST_0V_ANALYTICAL_FINDINGS.md`; private scalar/provenance records and constructed witness arrays are preserved under `cmst0v/`.
- **Every witness independently verified:** 60 witnesses (30 negative + 30 positive) checked for binary support, exact observed measurement parity `Az=c` (max `0.0`), direct refitted risk contrast vs formula parity (max `1.1102e-16`), reported-vs-direct Δ mismatch `0.0`, witness-pair measurement parity `0.0`, and classification/opposite-sign consistency — `0` violations of each type. No hidden fine labels used; witness arrays are constructed feasible completions only.
- **Mathematical proof of original gate unattainability:** on each of the 30 primary cells, two feasible binary completions share identical observed measurements `Az=c` yet have opposite risk-contrast signs. Any valid deterministic finite-cohort ranking certificate on such a cell must abstain. With 30/30 provably ambiguous cells, at most `0/30 = 0.00%` can certify, strictly below the original frozen G1 gate `R_joint≥20%`. **The original 20% certificate-rate gate is mathematically unattainable on these primary cohorts**; this is fundamental ranking ambiguity, not a correctable energy-ball width artifact.

### 2.3 Task C — Kronecker erratum, tests, and independent replay

- Separate erratum `acmmm/paper_b/cmst/CMST_0_ERRATUM_KRONECKER_ORDERING.md` records historical freeze notation correction `I_T⊗L_{j,obs}` → `L_{j,obs}⊗I_T` for observation-major/target-fastest stacking; historical `CMST_0_PROTOCOL_FREEZE.md` was not rewritten (SHA-256 unchanged `7b8e8c46...`).
- Historical production `acmmm/cmst/cmst0_core.py` (`kron(G_obs,I_T)` in dense contrast/individual risk) and historical independent replay `acmmm/cmst/cmst0_replay.py` (`kron(L_obs,I_T)` in `coeff_dense`/`coeff_risk`) were verified behaviorally by new tests to already implement the correct ordering; literal correct-residual parity `≤2.22e-16`, gap-Kronecker difference `0.0`, wrong `I_T⊗L_obs` residual differs (`0.4684` at T=2, `1.2829` at T=3). No historical result/decision changed.
- Fresh unit tests: `python -m unittest acmmm.tests.test_cmst0 acmmm.tests.test_cmst0v -q` → **27/27 OK** (~`1.08 s` single-thread).
- Independent replay `acmmm/cmst/cmst0v_replay.py` (committed commit `603a33d3...`; no production `cmst0v` imports; AST guard `production_imports_found: []`) receipt `cmst0v_replay_receipt_v1.json`: **`status: VERIFIED`, `failure_count: 0`**, decision matches production:
  - 90/90 original H1/H2 operator combinations regenerated/compared max abs `5.7593e-16`;
  - 270/270 Task A cells recomputed with exact bound difference `0.0`; 16/16 small fixtures/206 completions pass;
  - 30/30 Task B primary seeds independently re-searched; 60/60 stored witnesses directly verified; candidate/accepted/sweep totals exact matches (`168,384`/`106,082`/`1,440`); max best-min/max differences `0.0`; max witness direct/formula parity `1.1102e-16`; 0 failures;
  - erratum ordering checks 2/2 pass; decision precedence replay confirmed; production + public summary + resource/freeze hashes bounded; caps respected.
- **Exact conclusion mapping applied (precedence order):** criterion 1 ≥25/30 primary cells provably ambiguous **passes at 30/30** (and criterion 2 also holds with Task A 1 recovered certificate), so exact final conclusion is **`FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED`**.

---

## 3. Verification Receipts, Resource Actuals, and Git State

- **Private CMST-0V root:** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0v/` (separate from historical `cmst0/`; historical untouched).
  - `cmst0v_freeze_receipt_v1.json` (1,862 B; SHA `78ec47b6ba4f2a68265bf511bebb147efe2583bac309e0a57fdb9a9a23ece520`)
  - `cmst0v_private_results_v1.json` (984,424 B; SHA `047f5f923c6abf9c8d128abcf095abdd5e3c697212f8115db0fe5cf665ee1f56`)
  - `cmst0v_public_summary_v1.json` (158,979 B; SHA `c5cf9c201bc8a2c4f66cd6cbab62f56d2612776a9d8d1c195feb8f0ff82ab9dd`)
  - `cmst0v_witnesses_v1.npz` (79,102 B; SHA `6515f684b2db4ff3c611776565fc720c80eb2084a79562bab68efb3d686c65a2`; constructed witness arrays only; no hidden labels)
  - `cmst0v_resource_receipt_v1.json` (3,039 B; SHA `7069ee84f7205ed2e6f5ee2f4105ad42b8bfaa3e873956dc12a5c6ba7eb793a9`)
  - `cmst0v_replay_receipt_v1.json` (14,431 B; SHA `6ace2be55f4a72ecc9cbb4207eaf6e0d0b1132495de6c89871b588009214903f`; status VERIFIED)
  - preserved failed first attempt under `failed_runs/attempt1_failed_aggregation_keyerror/` (failed receipt SHA `3eb3c51a...`, pre-fix freeze receipt SHA `8ad9eba8...`; not accepted evidence)
- **Resource actuals:** 0 GPU-hours (cap 0); 0 dataset/checkpoint downloads; production execution wall `7.10 s`, CPU `6.9947 s` (`0.001943 coreh`), peak RSS `112,972 KB`; independent replay wall `6.57 s`, CPU `6.5189 s` (`0.001811 coreh`), peak RSS `113,000 KB`; combined production+replay CPU `0.003754 coreh` (cap `1.0`; far below; failed pre-execution attempt/test overhead negligible); new private storage `1,245,286 B` apparent (~`1.19 MiB`; cap `100 MB`). No hidden labels committed/persisted.
- **Git sync (verified on `origin/codex/acmmm-robust-fusion`):**
  - CMST-0V start / CMST-0 closeout: `679a8b51b8495d75ee88c579d20e19cad6f89d25`
  - CMST-0V protocol freeze/planning: `84d99d137f7bbf62bfbae455134b36c579175bfb`
  - CMST-0V implementation/erratum/tests: `603a33d34b98b9b91d9be230219669ba5b5093ec`
  - CMST-0V aggregation-key fix: `d9ce4f9fa851be48241d727e4fcb03455a2fb5d1`
  - Final analytical findings/replay/final report/planning docs milestone committed on top and pushed with remote HEAD verified equal after push.
- **Public-safe deliverables:** `acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md`, `CMST_0V_ANALYTICAL_FINDINGS.md`, `CMST_0V_INDEPENDENT_REPLAY.md`, `CMST_0V_FINAL_REPORT.md`; `acmmm/paper_b/cmst/CMST_0_ERRATUM_KRONECKER_ORDERING.md`; code `acmmm/cmst/cmst0v_core.py`, `cmst0v_runner.py`, `cmst0v_replay.py`; tests `acmmm/tests/test_cmst0v.py`; updated root `MEMORY.md` and `HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md`.

---

## 4. Limitations and Stop Instruction

- Bounded synthetic finite-cohort binary-label result only; no population/confidence/real-data claim, no new architecture/methodology claim, no CMST-1 launch. Task A exact test-only bounds apply to fully observed training labels and are finite-cohort deterministic outer bounds; Task B search is constructive and non-exhaustive (though 30/30 seeds were resolved as provably ambiguous with large margins; no unresolved seeds in this run). Witness arrays are constructed feasible completions, not hidden ground truth.
- Initial implementation aggregation-key failure was preserved and repaired before accepted execution; no protocol/data/method changes; all results replay-verified.
- **Stop after CMST-0V for researcher review.** Do not initiate CMST-1, OOG-1, real-data scoring, architecture development, literature review, or modify `TIL-2`; preserve historical decisions including CMST-0 `TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`.
