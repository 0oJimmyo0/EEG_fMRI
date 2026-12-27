# A3-6 Scientific Report — Adversarial Novelty Audit and Exhaustive Benchmark Families

**Status:** `A3_6_COMPLETE_VERIFIED_STOP_AFTER_A3_6`  
**Recommendation:** **`SUITE_LIMITED` — systematic expansion of exact-matched 3×3/3-class benchmark families is NOT justified** under the frozen criteria; no adaptive relaxation or larger alphabet attempted.  
**Branch / Starting HEAD / Protocol freeze:** `codex/acmmm-audit` / `e1cf32d678819f0b963cd208a221ce5f056b422b` / `6b6b20bfdf43c3350f4a65c28a9e3a900e6781b49992d7f40462901156f8af69`  
**Key artifacts:** [NOVELTY MATRIX](A3_6_NOVELTY_MATRIX.md) · [FROZEN PROTOCOL](A3_6_FROZEN_PROTOCOL.json) · [PROTOCOL ERRATUM](A3_6_PROTOCOL_ERRATUM.md) · [FAILURE LOG](A3_6_FAILURE_LOG.md) · [AGGREGATE TABLES](A3_6_AGGREGATE_TABLES.md) · [ORBIT TABLE](A3_6_ORBIT_TABLE.csv) · [AGGREGATE CSV](A3_6_AGGREGATE_TABLES.csv) · receipts `receipts/A3_6_*.json`  
**Resources:** CPU-only **`~1.40 / 40.0` core-h** (conservative incl. preserved failed attempts); **`0` GPU-h**; new storage **`0.0145 / 2.0` GiB**; new literature downloads **`12,236,110` B ≤ 30 MiB** (reused existing MSCR PDF); no datasets/installs/neural training/sealed access.

---

## 1. Gate 0–1 — Adversarial Novelty & Implementation Audit

- **Preflight:** clean tracked worktree; local = remote `e1cf32d…`; skills activated/read and hashed; A3-P through A3-5 reports read; all historical artifacts preserved.
- **Primary sources read (pinned):** Olbrich et al. 2015 (`10.3390/e17053501`), Bertschinger et al. BROJA (Entropy 2014, arXiv:`1311.2852`), Hessel & Lee EMAP (EMNLP 2020), Liang et al. PID (arXiv:`2302.12247v5`; repo `a4d9eef8…`), SynIB (arXiv:`2606.09853`; repo `3f3d3b86…`), MSCR (arXiv:`2610.24395v2`; repo `bba18bae…`), Schneidman et al. connected information (PRL 2003, arXiv:`physics/0307072`). Existing CoMM (`f1fc87f8…`), PID, SynIB, EMAP (`b14bed3d…`) pins preserved. Full source-by-source matrix: [A3_6_NOVELTY_MATRIX.md](A3_6_NOVELTY_MATRIX.md).
- **Exact theoretical relationship (established vs novel):**
  - With uniform `X1,X2` and deterministic `Y=f(X1,X2)`, additive-logit conditional models `q(y|x1,x2)∝exp(α_y(x1)+β_y(x2))` form the closure of the order-2 pairwise exponential family `E^(2)`. Therefore
    **`A_add(f) = inf_θ E[-log q_θ(Y|X1,X2)] = D(p‖\bar E^(2)) = max_{q∈Δ_p^(2)} H(q) − H(p)`**,
    where `Δ_p^(2)` fixes all three pairwise marginals. Equivalently `A_add = H_{q^ME}(Y|X1,X2)` for the pairwise maximum-entropy projection `q^ME`. This equals Olbrich's maximum-entropy synergy `S^(2)` / connected information beyond pairwise interactions (Schneidman 2003).
  - **Support/boundary:** the infimum may lie at infinite logits (zero-probability label/row/column combinations); `A_add=0` iff strict additive-logit separability LP is feasible (`p` in closure); otherwise a positive finite optimum exists. On 3×3/3-class the minimum positive `A_add` is **`0.3080654136` nats**.
  - **BROJA synergy:** `S_BROJA = I_p(Y;X1,X2) − min_{q∈Δ_p^{BROJA}} I_q(Y;X1,X2) = max_{q∈Δ_p^{BROJA}} H_q(Y|X1,X2)`, where `Δ_p^{BROJA}` fixes only target–source marginals `(X1,Y),(X2,Y)` and relaxes `X1–X2`. Since `Δ_p^(2) ⊂ Δ_p^{BROJA}`, established **`A_add=S^(2) ≤ S_BROJA`**, generally strict. Units: nets/nats (1 bit = `ln 2` nats).
  - EMAP is a model/data-level L2 projection of trained logits onto additive functions, not `D(p‖E^(2))`; MSCR's synergy hinge uses a fixed average of auxiliary unimodal logits, not the additive-logit MLE/I-projection. Neither equals `A_add` or BROJA in general.
  - **Novelty verdict:** the additive-NLL ↔ connected-information/pairwise-max-entropy equivalence is **established theory, not novel**. A3-6's new contribution is limited to the exhaustive 3×3/3-class enumeration, exact matched-family supply counting, reversal/tie quantification, and the adversarial audit of A3-5.
- **A3-5 implementation audit (no re-run):**
  - **Chronology:** Gate 0/1 commit `9bfe0114` (`1798337042`) < protocol/freeze `1798337072` < Gate 2 prep `1798337152` < first run `1798337203`; last run `1798348336` < results commit `e1cf32d6` (`1798348895`); protocol SHA matches Gate 3/4. Consistent with pre-outcome freeze from available mtimes/hashes (protocol itself was committed with results, so evidence is filesystem + hash-bound receipts).
  - **Gradient routing:** `INTACT_L2` penalizes `0.5‖joint logits‖²` on the task graph (gradient reaches encoders + fusion), whereas MSCR FSR detaches `z1,z2,u1,u2` (FSR-only grads to fusion trunk/head; encoders/heads updated only by task CE). This is a structural difference beyond penalty shape.
  - **Schedule/gate/grid:** activation `[1,20]`; selected epochs >20 in `20–33%` cells per arm; mean proficiency gate `0.054` (CoMM) / `0.070` (CREMA-D); effective MSCR penalty / joint CE at selected checkpoints mean `3.43%` (CoMM FULL) / `1.82%` (CREMA-D FULL); frozen MSCR grid hit upper multiplier `16` on **`50/70` FULL (`21/40` CoMM, `29/30` CREMA-D), `44/70` DOM, `49/70` SYN**; L2 `0/70` upper hits.
  - **Multiplicity:** primary M=2 verified; secondary families M=2/4 as frozen; one unregistered calibrated-CREMA-D L2 sensitivity (M=2) not used in verdict; verdict branch 5 (`MIXED_OR_INCONCLUSIVE`) reproduces independently. These caveats qualify A3-5's null/inconclusive verdict; they do not create a new theoretical novelty claim.

## 2. Gate 2 — Frozen Exhaustive Protocol

Frozen at SHA `6b6b20bf…` before exhaustive outcomes ([protocol](A3_6_FROZEN_PROTOCOL.json)): uniform `3×3` inputs, `3` output classes, all `3^9=19,683` functions; symmetry group `G=(S_row×S_col)⋊C2_transpose×S_label` of order `432`; distinguish input permutations, output relabeling, modality exchange; report labeled (denominator `19,683`) and orbit-weighted (denominator `84` orbits) separately. Nondegeneracy hierarchy defined prospectively; primary `nondegenerate = full3 ∩ multimodal_dependent` (`70` orbits / `18,138` functions; `row_only`/`col_only` excluded from primary but reported). Exact matching key = `(sorted global counts, canonical sorted pair of row/col label-count profile multisets)`; reversal/ties, tolerances (`LP ≤1e-8/1e-9`; additive/BROJA `≤1e-7` nats; tie `1e-8`), fixed histogram bins, denominators and suite criteria frozen. **Erratum:** balanced layer wording corrected transparently in [A3_6_PROTOCOL_ERRATUM.md](A3_6_PROTOCOL_ERRATUM.md) (historical balanced all = `10` orbits/`1680`, matching A3-1; balanced+multimodal = `9`/`1668`); primary universe unaffected.

## 3. Gate 3 — Exhaustive Characterization

**Exhaustive orbit/layer summary (labeled and orbit-weighted):**

| Layer | Orbits | Labeled funcs | Labeled frac | LP-feasible orbits / labeled frac | A_add mean (labeled / orbit-wt) |
|---|---:|---:|---:|---:|---:|
| all | 84 | 19,683 | 1.0000 | 44 (50.56% labeled / 52.38% orbits) | 0.2144 / 0.2233 |
| nondegenerate primary | 70 | 18,138 | 0.9215 | 36 feasible, 34 infeasible (51.01% labeled / 51.43% orbits) | 0.2123 / 0.2275 |
| full3 | 71 | 18,150 | 0.9221 | 37 / 34 | 0.2121 / 0.2243 |
| multimodal_dependent | 81 | 19,632 | 0.9974 | 41 / 40 | 0.2150 / 0.2316 |
| balanced historical `(3,3,3)` | 10 | 1,680 | 0.0854 | 5 / 5 | 0.2433 / 0.3258 |
| balanced multimodal | 9 | 1,668 | 0.0847 | 4 / 5 | 0.2450 / 0.3620 |
| pure row/col only | 3 | 51 | 0.0026 | 3 / 0 | 0.0000 / 0.0000 |

- **Orbit counts:** Burnside `84.0` = 84 orbits; orbit sizes `{3:1, 12:2, 36:2, 54:6, 72:2, 108:13, 216:34, 432:24}`.
- **Additive gap distribution (primary nondegenerate, nats):** labeled mean `0.2123`, sd `0.2422`, median `0`, 75% `0.3081`, 95% `0.6687`, max `1.0986` (`log 3`); orbit-weighted mean `0.2275`, sd `0.2703`, median `0`, 75% `0.4243`, 95% `0.7905`, max `1.0986`. Histogram: exactly `0` = `51.01%` labeled (`51.43%` orbits); all positive values lie in `(0.2,0.4]` (`24.12%` labeled) or `(0.4,∞)` (`24.88%`) — no values in `(0,0.2]`; minimum positive `A_add=0.3080654136`.
- **Exact matched families:** primary nondegenerate has **53** exact matched strata; only **4** are mixed (contain both LP-feasible and LP-infeasible orbits), containing 9 of 70 orbits and `2,430/18,138` (`13.4%`) labeled functions. Their details:

| Mixed stratum | Orbits (feasible/infeasible) | Labeled funcs | Orbit IDs | A_add range | S_BROJA range |
|---|---:|---:|---|---:|---:|
| `[[2,3,4],...]` | 2 (1/1) | 432 | 26, 41 | 0–0.3081 | 0.3081–0.4243 |
| `[[1,4,4],...]` | 2 (1/1) | 162 | 45, 59 | 0–0.3081 | 0.3081–0.6365 |
| `[[2,3,4],...]` | 3 (2/1) | 1,296 | 60, 63, 70 | 0–0.3081 | 0.4040–0.5473 |
| `[[3,3,3],...]` (A/B stratum) | 2 (1/1) | 540 | 67, 74 | 0–0.3081 | 0.5202–0.7905 |

- **Synergy–necessity reversals & ties (mixed strata):** total unordered orbit pairs = **6** (labeled-pair weight `659,016`). Strict reversals `(ΔS)(ΔA)<0` = **5/6 orbit pairs (83.3%)**, **`472,392/659,016` labeled pairs (71.7%)**; **all 5 feasible–infeasible orbit pairs (100%) are strict reversals** (the feasible task always has higher BROJA synergy despite `A_add=0` vs `0.308065`). Ties: `1` orbit pair (the two feasible orbits in the 3-orbit stratum; `A_add=0`, S within `1e-8`), labeled weight `186,624`; no other synergy or additive ties.
- **Existing A/B pair representativeness:** Task A (orbit 67, size 108: LP-feasible, `A=0`, `S_BROJA=0.790547`, A percentile labeled 97.0% / orbit 94.3%) and Task B (orbit 74, size 432: LP-infeasible, `A=0.308065`, `S_BROJA=0.520237`, B S percentile 50.9% labeled / 48.6% orbit) share the same exact key and form a strict reversal. Their stratum is **1 of 4 mixed strata** and **1 of 5 feasible–infeasible orbit pairs**; it covers `540/18,138` primary functions (`3.0%`). Thus A/B is representative of the *direction* of every feasible–infeasible reversal found, but represents only a small fraction of matched supply. Historical balanced `(3,3,3)` subset has `9` strata / `1` mixed stratum (the A/B pair), cross-checking A3-1's `10` balanced orbits / `1,680` functions.
- **Suite feasibility (frozen criteria):** mixed strata `4 < 10`; feasible–infeasible orbit pairs `5 < 20`; strata with ≥2 feasible and ≥2 infeasible orbits `0 < 5` → **`SUITE_LIMITED`**. **Recommendation: do not pursue systematic expansion of this exact-matched 3×3/3-class suite; exact matching yields too few mixed families.** No adaptive relaxation, larger alphabet, or outcome-based selection was performed.

## 4. Gate 4 — Independent Verification

**`A3_6_GATE4_VERIFIED` (14/14 checks, zero production imports)** — [receipt](receipts/A3_6_GATE4_VERIFY_RECEIPT.json) / [verifier](a3_6_verify.py):

- Independent exhaustive enumeration: 84 orbits, Burnside `84.0`, sum sizes `19,683`, all 84 CSV reps canonical; orbit invariants/match keys exact (`max_invariant_err=0.0`); layer counts exact.
- LP certificates: all 84 orbits independently certified (`44` feasible with primal margins, `40` infeasible with verified Farkas dual `A^Tμ=0, ∑μ=1`).
- Numerical objectives: additive NLL independent reconstruction max error **`4.41e-12`**; BROJA synergy max error **`0.0`**; **maximum-entropy cross-check** `H(q^ME_pairwise)−H(p)` vs additive NLL across all 84 orbits max difference **`1.67e-10`** nats, all LP-support/structural-zero handling verified.
- **Fixtures:** binary AND (`LP feasible`, `A=0`, `S_BROJA=0.5 bit=0.346574 nats`, `A_maxent=0`) and binary XOR (`LP infeasible`, `A=ln2`, `S_BROJA=ln2`, `A_maxent=ln2`) match Olbrich 2015; historical Task A/B values match A3-1 (`A=0/.308065`, `S=.790547/.520237`, same key, reversal true).
- Headline tables/matched/reversal/tie/suite/AB conclusions independently reconstructed exactly.
- **Tamper tests:** 5 real corruptions on temporary copies rejected (CSV additive value `+0.25`; orbit-size sum `19,684`; receipt `n_orbits=85`; matrix cell change breaking canonicality; protocol hash/constraint change). Temp copies deleted; failures preserved in [A3_6_FAILURE_LOG.md](A3_6_FAILURE_LOG.md).

**Explicit STOP after A3-6.** No neural training, new datasets, installs, sealed evaluation, manuscript preparation, ICME, or Paper B work executed.
