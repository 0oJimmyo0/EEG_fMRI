# A3-6 Novelty Matrix & Adversarial Implementation Audit

**Gate 1 status:** `A3_6_GATE1_AUDIT_COMPLETE`  
**Receipt:** [A3_6_GATE1_NOVELTY_AUDIT_RECEIPT.json](receipts/A3_6_GATE1_NOVELTY_AUDIT_RECEIPT.json)  
**Script:** [a3_6_gate1_audit.py](a3_6_gate1_audit.py)  
**Reference downloads (new, excluding reused A3-5 MSCR PDF):** `12,236,110` bytes (≤ `30 MiB`); no dataset downloads; no installs; CPU only.  
**Skills activated/read (SHA-256):** source-driven-development `36d95022…`, verification-before-completion `2befe7fc…`, systematic-debugging `4dde5f76…`, execution-efficiency `24239c4c…` (file line counts and hashes in receipt).

## 1. Preserved official pins

| Reference | Pin |
|---|---|
| MSCR | `chenxinyu991-collab/MSCR` **`bba18bae0090819062a30e8b9517f2a141ca41f5`**; arXiv:`2610.24395v2` (NeurIPS 2026) |
| SynIB | `kkontras/SynIB` **`3f3d3b86b7487a51175fe362e3b911ddd4c06e16`**; arXiv:`2606.09853` |
| PID | `pliang279/PID` **`a4d9eef88a389da8ac75bd6376c76404988332d0`**; arXiv:`2302.12247v5` (Liang et al., NeurIPS 2023) |
| CoMM | `Duplums/CoMM` **`f1fc87f889892ac6d61ee31659e0f1c46c249d58`** |
| EMAP | `jmhessel/EMAP_EMNLP2020` **`b14bed3dbb4b2bba417fa4974f113506e596483c`**; Hessel & Lee, EMNLP 2020 (`2020.emnlp-main.62`, arXiv:`2010.06572`) |
| BROJA | Bertschinger, Rauh, Olbrich, Jost, Ay, *Quantifying Unique Information*, Entropy 16(4):2161–2183 (2014), arXiv:`1311.2852` |
| Olbrich et al. | Olbrich, Bertschinger, Rauh, *Information Decomposition and Synergy*, Entropy 17(5):3501–3517 (2015), DOI `10.3390/e17053501` |
| Connected information | Schneidman, Still, Berry, *Network Information and Connected Correlations*, PRL 91:238701 (2003), arXiv:`physics/0307072` |

## 2. Primary-source what-they-actually-say matrix

| Source | Exact definition / claim read | Overlap with A3-6 | Unresolved gap / novelty boundary |
|---|---|---|---|
| **Olbrich et al. 2015** | Exponential families `E^(k)` of interactions up to order `k`; rI-projection `q^(k)=p_{E^(k)}`; `D(p‖E)=inf_{q∈E}D(p‖q)` unique in closure; Pythagorean decomposition; synergy `S^(2)(S;X;Y)=D(p‖E^(2)) = max_{q∈Δ_p^(2)} H(q) − H(p)` with `Δ_p^(2)` fixing **all** pairwise marginals. Compares with BROJA complementary information `CI_f` and proves `S^(2) ≤ CI_f`; AND example has `CI_f = 0.5 bit`, `S^(2)=0`. | **Additive logits on uniform 3×3 inputs with closure/structural zeros are exactly the conditional form of the order-2 exponential family `E^(2)`**; hence additive excess NLL = `D(p‖E^(2)) = S^(2)` = pairwise max-entropy gap. | Theorems/identities are **established**, not novel. A3-6 adds only an explicit multiclass additive-NLL wording/verification and exhaustive finite-domain statistics. |
| **Bertschinger et al. 2014 (BROJA)** | Defines `Δ_P` fixing only target–source pair marginals `Q(X,Y)=P(X,Y)` and `Q(X,Z)=P(X,Z)` (source–source coupling relaxed). `U_I(X:Y\Z)=min I_Q(X:Y|Z)`, `CI_f=I_P(X;(Y,Z))−min_{q∈Δ_P}I_q`; operational decision-problem motivation. | `S_BROJA(f)` computed exactly on each orbit via coupling optimization. | BROJA relaxes `q(X1,X2)`; `Δ_P^(2) ⊂ Δ_P` gives `S^(2)≤S_BROJA`. BROJA is *not* the additive-logit MLE/NLL objective; equality is non-general. |
| **Hessel & Lee 2020 (EMAP)** | EMAP is a **post-hoc function-space L2 projection** of a trained model `f(t,v)` onto multimodally additive functions using empirical partial dependence: `f̂(t,v)=f̂_T(t)+f̂_V(v)+μ̂`; `argmin Σ‖f(t_i,v_j)−f̂(t_i,v_j)‖²` over all `N²` pairs. | Both concern additivity; EMAP degrades performance on interaction tasks and diagnoses model reliance. | EMAP is model/data-dependent and evaluated off-manifold (`f(t_i,v_j)`), not a population divergence `D(p‖E^(2))` or task-level additive-logit solvability; no PID/BROJA equality. |
| **Schneidman et al. 2003** | Maximum-entropy distributions `P̃^(k)` consistent with marginals up to order `k`; connected information `I_C^(k)=S[P̃^(k−1)]−S[P̃^(k)]`; multi-information decomposition; maximum entropy yields Boltzmann/pair-potential form. | For 3 variables, the pairwise-maxentropy gap `S[P̃^(2)]−S[P]` is Olbrich's `S^(2)` = additive excess NLL (deterministic uniform setting). | Connected-information hierarchy and max-entropy principle are established; not new. |
| **Liang et al. 2023 (PID)** | Multimodal PID using BROJA definitions: `Δ_p={q:q(x_i,y)=p(x_i,y) ∀i∈[2]}`; `R=max I_q`, `U_i=min I_q`, `S=I_p(X1,X2;Y)−min I_q(X1,X2;Y)`; CVX/BATCH estimators; dataset/model quantification. | Uses exact BROJA `S`; confirms source–source coupling is relaxed in standard PID. | Scalar PID `S` does not quantify additive-logit excess risk; no LP/Farkas/exhaustive matched-family characterization. |
| **SynIB (arXiv:2606.09853)** | Formulates synergy via BROJA Eq. (2); objective `L=CE(intact)+λ E[KL(q(·|x̃1,x2)‖r)]` with counterfactual mask; MIPD lower bound `I(X1;Y|X2)−I(X̃1;Y|X2)`; learned or random masking. | Uses synergy concept and masking; prior A3-3A/3B empirical evidence. | Does not compute additive excess NLL; surrogate loss is a perturbation-based bound, not the I-projection/connected-information divergence. |
| **MSCR (arXiv:2610.24395v2)** | Anti-dominance JSD smooth-max of fused predictions on modality-permuted inputs; synergy hinge `max(0,m+CE(joint)−CE(0.5(u1+u2)))` with detached unimodal reference; proficiency gate `σ(κ(min CE−τ))`; FSR gradients only to fusion; activation epoch interval. | Related regularizer; its additive reference is a **fixed average of unimodal logits**, not the optimum of the additive exponential family. | MSCR hinge/dominance are not additive excess NLL/BROJA; no LP certificates or matched-task analysis. A3-5 audit below documents empirical implementation/schedule caveats. |

## 3. Exact relationship: additive excess NLL ↔ pairwise maximum entropy ↔ synergy measures

Let `p(x1,x2,y)` be a distribution on a finite `3×3×3` domain with uniform inputs `p(x1,x2)=1/9`, and let deterministic `Y=f(X1,X2)` (`H_p(Y|X1,X2)=0`). Define additive-logit conditional models
`q_θ(y|x1,x2)=exp(α_y(x1)+β_y(x2))/Z_θ(x1,x2)` with extended-real closure `\bar E^(2)` allowing `±∞` logits (structural zeros), and
`A_add(f) = inf_{θ} E_p[-log q_θ(Y|X1,X2)]` (nats).

**Established equivalences (all follow from standard exponential-family / maximum-entropy theory; Olbrich 2015, Schneidman 2003, Bertschinger 2014):**

1. `A_add(f) = D(p‖\bar E^(2)) = inf_{q∈\bar E^(2)} KL(p‖q)` — the rI-projection divergence, since `p(X1,X2)=q(X1,X2)=1/9` so the conditional CE equals KL. Finite-parameter logits may not attain the infimum; `A_add=0` exactly when `p∈\bar E^(2)` (boundary case).
2. **Pairwise maximum-entropy projection:** let `Δ_p^(2)={q≥0: q(X_i,X_j)=p(X_i,X_j) ∀ pairs (i,j)}` (all three pairwise marginals of `(X1,X2,Y)`). Then
   `A_add(f) = max_{q∈Δ_p^(2)} H(q) − H(p)`.
   For deterministic uniform p, `H(p)=log 9` and `q^ME∈Δ_p^(2)` matches uniform `(X1,X2)`, so `A_add = H_{q^ME}(Y|X1,X2)`.
3. **LP support condition:** `A_add(f)=0 ⇔` strict additive-logit separability LP is feasible `⇔` `p∈\bar E^(2)`. If LP infeasible, `A_add>0`; on 3×3/3-class the minimum positive value is `0.308065413582` nats.
4. **BROJA synergy:** with `Δ_p^{BROJA}={q:q(X1,Y)=p(X1,Y), q(X2,Y)=p(X2,Y)}` (source–source coupling relaxed),
   `S_BROJA(f)=I_p(Y;X1,X2)−min_{q∈Δ_p^{BROJA}} I_q(Y;X1,X2) = H_p(Y)−min I_q = max_{q∈Δ_p^{BROJA}} H_q(Y|X1,X2)`.
   Since `Δ_p^(2) ⊂ Δ_p^{BROJA}` (BROJA fixes fewer marginals), Olbrich's established inequality is **`S^(2)(f)=A_add(f) ≤ S_BROJA(f)`**, with strict inequality generally (AND: `A_add=0`, `S_BROJA=0.5 bit`).
5. **Units:** all quantities above are in **nats** (natural log). Bit equivalents multiply by `1/ln 2`; `0.5 bit = 0.3465735903 nats`; `ln 2 = 0.6931471806 nats`; `log_2 3 = 1.58496 bits = 1.0986122887 nats`.

**Boundary/support subtleties:** finite additive logits are strictly positive on every class; the infimum sets impossible row/column label combinations to zero in the closure (extended logits). Maximum-entropy `q^ME` may also lie on the boundary with forced-zero cells; a feasible distribution with the same pairwise marginals can be non-unique at the boundary, so one must distinguish `D(p‖\bar E^(2))` (attained by `p` itself if additive LP feasible, giving 0) from `H(q^ME)−H(p)` (equal by the rI-projection/Pythagorean identity after closing `E^(2)` and using the max-entropy ε-family; verified numerically across all 84 orbits with independent LP-support reduction). Structural zeros in `p(X1,Y)` or `p(X2,Y)` induce zeros in all feasible couplings; ignoring this creates spurious non-convergence/duality gaps (A3-6 fixed both the additive solver and BROJA support handling).

**Established vs potentially novel:**
- **Established (do not claim as new):** exponential-family I-projection/Pythagorean identity; `A_add=D(p‖E^(2))`; equivalence to pairwise maximum-entropy gap/connected information `S^(2)`; `S^(2)≤S_BROJA`; AND/XOR illustrations; maximum-entropy hierarchy.
- **Potentially novel contribution of A3-6 (limited):** exact exhaustive enumeration of all `3^9=19683` 3×3 three-class deterministic tasks (84 symmetry orbits), explicit counting of exact matched strata and feasible/infeasible reversal/tie rates, and audited benchmark-supply feasibility for A/B-style pairs; plus adversarial audit of A3-5 implementation/protocol. These are empirical/benchmarking results, not new information-theoretic theorems.
- **Not claimed:** causal mechanism of neural performance; MSCR/SynIB equivalence to `A_add`; any empirical neural training; any claim that BROJA synergy is right/wrong — it measures a different coupling problem (`Δ_p^{BROJA}` vs `Δ_p^(2)`).

## 4. Gate 1 audit of A3-5 (no re-run)

**Chronology (available evidence):** Gate 0/1 commit `9bfe0114` timestamp `1798337042`; protocol mtime and freeze receipt `1798337072`; Gate 2 prep `1798337152`; first run file `1798337203`; last run `1798348336`; results commit `e1cf32d6` timestamp `1798348895`. Protocol SHA `2fa30119…` matches Gate 3 & Gate 4 receipts. `protocol_before_first_run=true`, `gate01_commit_before_protocol=true`, `no_outcomes_at_freeze=true`. Evidence is consistent with pre-outcome freeze; note the protocol was committed only with results, so git commit order alone does not prove chronology — filesystem mtimes plus hash-bound receipts provide the available evidence.

**L2 vs MSCR gradient routing:** static audit of `a3_5_run.py`/`a3_5_mscr_core.py` confirms `INTACT_L2` penalizes `0.5*mean(||joint logits||²)` on the task graph: its penalty gradient reaches both modality encoders, fusion trunk/head, and interacts with all task gradients. `MSCR` FSR branch detaches `z1,z2` and `u1,u2`, so FSR-only gradients reach only fusion trunk/head; encoders and unimodal heads receive gradients only from task CE. Therefore the "generic L2 control" differs in gradient routing as well as penalty shape.

**Schedule:** adapted inclusive activation `[1,20]` vs paper `[10,30]`/config `[3,12]`; selected best epochs >20 occurred in `20.0%` (VANILLA), `25.7%` (MSCR_FULL), `21.4%` (DOM), `20.0%` (SYN), `32.9%` (L2) of cells — for those checkpoints late epochs were task-only after FSR deactivation (possible schedule attenuation/confound; selected median epoch 4–9.5).

**Gate diagnostics:** mean eval gate `0.0543` (CoMM FULL) / `0.0695` (CREMA-D FULL); `diag_dom ≈0.0233/0.0109`, `diag_syn ≈0.0441/0.0322`; effective penalty `λdom·diag_dom+λsyn·diag_syn` as fraction of joint CE at selected checkpoint: CoMM FULL mean `3.43%` (median `2.90%`, max `11.7%`); CREMA-D FULL mean `1.82%` (median `1.71%`, max `3.56%`); DOM smaller (`0.79%/0.35%`). The proficiency gate at `gate_tau=1.5` is mostly closed on this benchmark.

**Grid saturation:** frozen MSCR multiplier grid max `16` selected in `50/70` cells FULL (`21/40` CoMM; `29/30` CREMA-D), `44/70` DOM, `49/70` SYN; L2 grid had `0/70` max hits (2/70 min). Thus MSCR strength was under-scaled; primary `MIXED_OR_INCONCLUSIVE` result must be qualified accordingly. No adaptive extension was performed.

**Multiplicity:** protocol families: primary `M=2`; secondary CoMM `M=2`; CREMA-D `M=4`; components `M=4`; L2 primary/replication/raw-CREMA-D `M=2`; primary M=2 verified numerically (`p_bonf/p_nom=2`). Unregistered secondary calibrated CREMA-D L2 contrasts were computed at `M=2` (sensitivity only; not used in verdict). Verdict branch 5 (`MIXED_OR_INCONCLUSIVE`) reproduced independently by Gate 4. No global multiplicity across exploratory tables; primary verdict uses only prespecified primary `M=2` variables.

**Disposition:** no new claim about MSCR's theoretical equivalence or novelty; A3-5 verdict stands with documented limitations (grid saturation, gate scale, schedule, L2 routing difference, low `n=5` power).
