# A3-P Qualification Report — Do Multimodal Benchmarks Require Interactions?

**Status:** `A3_P_COMPLETE_VERIFIED_STOP_AFTER_A3P`  
**Classification:** **`DISTINCT_AND_EMPIRICALLY_ACTIONABLE`**  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `c13348f1302b812eb0340435e7ad20568b97df14`  
**Frozen Protocol:** [A3P_FROZEN_PROTOCOL.json](A3P_FROZEN_PROTOCOL.json)  
**Standalone Zero-Import Verifier:** [a3p_verify.py](a3p_verify.py)  
**Verification Receipt:** [A3P_VERIFICATION_RECEIPT.json](receipts/A3P_VERIFICATION_RECEIPT.json) (**`10/10` checks passed**, `0.216 s` CPU, `0` GPU, `0` private data, `0` installs).

---

## 1. Gate 0 — Pin Resolution & Scope

- **Worktree/HEAD verified:** Clean worktree; local and remote `origin/codex/acmmm-audit` matched `c13348f1302b812eb0340435e7ad20568b97df14`.
- **SynIB pin discrepancy resolved from historical records:** The prompt noted `a4d9eef8` for SynIB if applicable. Repository records establish that:
  - **`a4d9eef88a389da8ac75bd6376c76404988332d0`** is **`pliang279/PID`** (MIT).
  - **`3f3d3b86b7487a51175fe362e3b911ddd4c06e16`** is **`kkontras/SynIB`** (`arXiv:2606.09853`, MIT), verified in `A1E0_BACKBONE_FIDELITY_REPORT.md`, `A1E0R_BACKBONE_THROUGHPUT_REPORT.md`, and `A1E1A_BACKBONE_TRAINING_REPORT.md`.
- **Other pinned references:** MultiBench `49f9be22...`, EMAP `b14bed3d...`, CoMM `f1fc87f8...`, MSCR `arXiv:2610.24395`.

---

## 2. Gate 1 — Adversarial Novelty Matrix

| Prior Work / Method | Primary Source | What It Actually Does / Claims | Exact Overlap | Unresolved Gap for A3-P |
|---|---|---|---|---|
| **SynIB** | `arXiv:2606.09853`; `kkontras/SynIB` (`3f3d3b86...`) | PID-motivated objective masking unimodal inputs to suppress unimodal shortcuts; introduces CREMA-D irony extension | Studies cross-modal synergy & contradiction benchmarks | Does **not** certify additive-logit feasibility vs infeasibility; does **not** prove CREMA-D irony's 7-class map is additively separable |
| **MSCR** | `arXiv:2610.24395` | Balances modality utilization and pushes fused predictor past an additive unimodal reference; evaluates Conditional Recovery & InterSHAP | Explicitly compares fused vs additive reference | Model/training-level regularizer, **not** a benchmark-level LP/Farkas certification or matched-task design controlling `K`, prevalence, and PID |
| **CoMM** | Dufumier et al. (ICLR 2025); `Duplums/CoMM` (`f1fc87f8...`) | Multimodal contrastive alignment capturing R/U/S; controlled trifeature share vs synergy tasks | Uses genuinely LP-infeasible synergy task (`10×10` binary match) | Does **not** provide LP/Farkas certificates or separate PID synergy from additive-logit solvability |
| **BROJA PID** | Liang et al. (NeurIPS 2023); `pliang279/PID` (`a4d9eef8...`) | Information-theoretic decomposition `I(X1,X2;Y) = R + U1 + U2 + S` | Measures *data-level* synergy `S` | `S > 0` does **not** imply additive-logit infeasibility (`CREMA-D irony`: `S ≈ 0.27–0.28` nats yet `I_emp ≈ 0`; `A2-S1`: identical PID, `0.0` vs `0.0863` additive excess risk) |
| **InterSHAP** | AAAI (2025/2026) | Shapley interaction index for local/global model-level cross-modal interaction | Measures *model* interaction share | Post-hoc model metric, not a benchmark-level additive-solvability certificate |

**Key takeaway:** No cited prior work provides LP/Farkas benchmark certification of multiclass additive-logit feasibility alongside PID-matched task pairs and selective-improvement testing of synergy-learning objectives.

---

## 3. Gate 2 — Benchmark Certification (LP Margin Feasibility & Farkas Duals)

For finite support $\Omega \subseteq \mathcal{X}_1 \times \mathcal{X}_2$ with deterministic label $y^*(i,j)\in\{0,\dots,K-1\}$, strict additive-logit separability solves:
$$\exists\, a_{i,k}, b_{j,k} \in \mathbb{R}:\quad (a_{i,y^*}+b_{j,y^*}) - (a_{i,k}+b_{j,k}) \ge 1 \quad \forall (i,j)\in\Omega,\; k \neq y^*.$$
- **Primal feasible:** Additive logits achieve `100%` accuracy **and** optimal NLL $\to 0$ as logit scale $t \to \infty$ (verified numerically at $t=1,10,50$).
- **Primal infeasible:** Farkas' lemma yields a normalized dual witness $\mu \ge 0$, $A^\top\mu = 0$, $\mathbf{1}^\top\mu = 1$ (verified independently to `<= 1e-9`).

| Benchmark Construction | `n_x × n_z` | `K` | Cells | LP Status | Certificate / Min Margin or `‖Aᵀμ‖∞` | NLL (`t=50`) |
|---|---|---:|---:|:---:|---|---:|
| **`CREMA-D irony` (14-cell contradiction map)** | `6 × 6` | `7` | `14` | **FEASIBLE** | Primal `min_margin = 1.000` | `4.96e-22` |
| **`CREMA-D irony` (FULL 36-cell Cartesian)** | `6 × 6` | `7` | `36` | **FEASIBLE** | Primal `min_margin = 1.000` | `3.21e-22` |
| `CREMA-D irony` (closed-form construction) | `6 × 6` | `7` | `36` | **FEASIBLE** | Diag `>=2.0`, off-diag `>=9.0` | `6.16e-196` |
| **Binary XOR (full `2×2`)** | `2 × 2` | `2` | `4` | **INFEASIBLE** | Farkas `‖Aᵀμ‖∞ = 0.0`, `supp = 4` | N/A |
| Binary XOR (missing corner, forest) | `2 × 2` | `2` | `3` | **FEASIBLE** | Primal `min_margin = 1.000` | `1.29e-22` |
| **CoMM Trifeatures `synergy` (binary match)** | `10 × 10` | `2` | `100` | **INFEASIBLE** | Farkas `‖Aᵀμ‖∞ = 0.0`, `supp = 20` | N/A |
| CoMM Trifeatures `share` (10-class) | `10 × 10` | `10` | `100` | **FEASIBLE** | Primal `min_margin = 1.000` | `1.74e-22` |
| `3×3` Latin square `(i+j) mod 3` | `3 × 3` | `3` | `9` | **INFEASIBLE** | Farkas `‖Aᵀμ‖∞ = 0.0` | N/A |

**Closed-form proof that FULL 36-cell 7-class CREMA-D irony requires ZERO interaction terms:** Set $a_{i,6}=b_{j,6}=0$; for $k\in\{0,\dots,5\}$, set $a_{i,k}=b_{j,k}=+1$ if $k=i$ (or $j$) and $-10$ otherwise. Diagonal $(i,i)$ gives logit `+2` for class `i` vs `0` for `SAR=6` (margin `+2`); off-diagonal $(i,j)$ ($i\neq j$) gives logit `0` for `SAR=6` vs `-9` for classes `i,j` and `-20` for others (margin `+9`). Every subset of the 36 cells (including the 14-cell contradiction map and A1-E1C's 19-cell finite-role support) is therefore strictly additively separable.

*Crucial interpretation boundary:* These certificates apply to **privileged categorical inputs** $(x_1, x_2)$ — not automatically to frozen/raw 512-D embeddings. Moreover, **classification separability** (`100%` acc) $\neq$ **finite-norm regularized NLL** (`I_raw ≈ 0.0195–0.0209` in A1-E1C vs `I_emp ≈ 0`), and both $\neq$ **BROJA PID synergy** (`S ≈ 0.266–0.280` nats in A1-E1C).

---

## 4. Gate 3 — Matched-Task Feasibility & Future Benchmark Families

1. **Verified incompatibility (deterministic balanced binary `2×2`):** By exhaustive enumeration over all `16` deterministic maps on `2×2`, **exactly `2`** balance classes and yield zero unimodal Bayes information ($H(Y|X_i)=\ln 2$), and **`0/2` are additively separable**. Thus deterministic zero-unimodal-info binary tasks *cannot* be matched with an additive twin on `2×2`.
2. **Achievable simultaneous control (stochastic `A2-S1` pair `P` vs `Q`):** Re-verified independently (`H_cond_diff = 2.78e-16`, `marginal_diff = 0.0`): identical `2×2` support, `K=2`, prevalence `0.5/0.5`, unimodal `I(X_i;Y) = 0.130812` nats, `H(Y|X_1,X_2) = 0.415587` nats, and BROJA `S = 0.146748` nats — yet **`P` has `0.0` additive excess risk** vs **`Q` has `0.086292` nats**!
3. **Two independently motivated multimedia benchmark families for future validation:**
   - **Family 1 — Audio-Visual Affective / Irony Pairs (`CREMA-D`):** On identical paired audio-video clips, compare **7-class irony** (`LP-feasible`, `S_PID > 0`) vs **binary same/different emotion mismatch** (`LP-infeasible`, Farkas-certified via any `2×2` submatrix).
   - **Family 2 — Visual-Relational Bimodal Trifeatures (`CoMM`):** On identical `10×10` image pairs, compare **`share` / additive-separable control** (`LP-feasible`) vs **binary match / synergy** (`LP-infeasible`, Farkas-certified).
4. **Proposed decisive experiment (NOT executed here):** Evaluate `SynIB` (`3f3d3b86...`) and `MSCR` (`arXiv:2610.24395`) vs matched additive (`NL_ADD`) and standard fusion baselines on **paired LP-feasible vs LP-infeasible tasks** under matched supervision budgets and speaker/group-disjoint splits. Selective improvement on LP-infeasible tasks (with null/neutral gain on matched LP-feasible twins) directly tests whether synergy-learning objectives actually target non-additive interaction requirements rather than acting as generic regularizers.

---

## 5. Verdict, Strongest Reviewer Objections & Stop Boundary

- **Verdict:** **`DISTINCT_AND_EMPIRICALLY_ACTIONABLE`**
- **Strongest ACM MM reviewer objections:**
  1. *"CREMA-D irony is only additively separable at the privileged emotion-label level; raw audio/video encoders still need to extract emotions."* — True, and explicitly separated. The claim is strictly about the **benchmark label-map construction**, showing that **zero cross-modal interaction is mathematically required once unimodal emotion cues are extracted**.
  2. *"LP feasibility allows unbounded logit scale ($t\to\infty$); regularized neural models still pay finite-norm loss."* — True; A1-E1C already showed `I_raw ≈ 0.02` vs `I_emp ≈ 0` vs `I_cal ≈ 0`. Our future experiment must report both raw/calibrated NLL and accuracy/macro-F1.
  3. *"A single positive discovery on CREMA-D irony isn't enough without real-data selective-improvement experiments."* — Agreed; that is exactly why A3-P recommends executing the paired Family 1 + Family 2 selective-improvement study next.

**Explicit STOP after A3-P.** No real-data access, model training, sealed evaluation, S10A, manuscript preparation, ICME, or Paper B work executed.
