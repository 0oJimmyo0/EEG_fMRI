# A2-S1 — Matched-PID Fusion Selection Counterexamples and Finite-Sample Verification

**Date:** 2026-12-20  
**Branch / Worktree / Starting HEAD:** `codex/acmmm-audit` / `.work/acmmm-audit` / `6f257528536408dfc8ecf692a8450b1a102b4cf2`  
**Final status:** **A2-S1 COMPLETE AND VERIFIED — STOP AFTER A2-S1**  
**Primary recommendation:** **Population non-identifiability established; symmetry-constrained finite-sample reversal established; ordinary logistic reversal established at n=32; generality confirmed across 16/16 grid pairs.**

## 1. Scope, Fidelity and Bundled Artifacts

Synthetic distributions only. No real datasets, checkpoints, packages, training, GPU work, confirmation access, LSMI refits, Hateful Memes/MUStARD/CREMA-D payloads, selector development, A2-S2 or TIL-2 were used. The historical A2-P prospective protocol was neither modified nor executed. Historical Gate I `GATE_I_DESCRIPTIVE_SCREENING_NOT_MET`, Gate D `gate_d_scientifically_established=false`, A2-L `NOT_QUALIFIED`, A2-M `PARTIALLY_READY` and A2-H `PARTIALLY_READY` are preserved unchanged.

- **Official source:** pinned `pliang279/PID` commit `a4d9eef88a389da8ac75bd6376c76404988332d0` (MIT); `synthetic/rus.py` SHA-256 `03dc6782…d622d9`, official source hashes verified. Existing E1C official PID module unchanged (`e867157d…af1077`). Official nested CVXPY problem/component functions reused unchanged; existing solver policy: ECOS max_iters=10000 primary + CLARABEL crosscheck/fallback, SCS never invoked; at least one optimal/constraints_ok, both-solver agreement ≤1e-4, constraints/identity tolerances preserved. PID worker environment: Python 3.11.4, NumPy 1.26.4, SciPy 1.11.4, CVXPY 1.4.1, ECOS 2.0.14, CLARABEL 0.11.1. Simulation environment: Python 3.11.4, NumPy 1.26.4, SciPy 1.15.2 (PCG64 deterministic draws).
- **Frozen config:** `acmmm/paper_a/A2S1_FROZEN_EXPERIMENT_CONFIG.json` SHA-256 `f2b1ced3fe2b4598c216ee2fb13591df17901f39c1c85461a3fdf2e93555bb48`; canonical hash `5282e72bc8af8007c909f9994231b16eddd7fec6e7c61acb5997e2b4c5f5675e`. Freeze receipt `A2S1_PROTOCOL_FREEZE_RECEIPT.json` (`c1881cda…55e3ed`), created before Part C scoring.
- **Implementation:** `a2s1_common.py`, `a2s1_math_verification.py`, `a2s1_official_pid_worker.py`, `a2s1_analytical_reference.py`, `a2s1_protocol_freeze.py`, `a2s1_practical_simulation.py`, `a2s1_grid_verification.py`, `a2s1_independent_replay.py`, `a2s1_resource_accounting.py`; tests `tests/test_a2s1_qualification.py`.
- **Public receipts:** `A2S1_{PROTOCOL_FREEZE,MATH_VERIFICATION,ANALYTICAL_REFERENCE,PRACTICAL_SIMULATION,GRID_VERIFICATION,INDEPENDENT_REPLAY,RESOURCE_ACCOUNTING,FINAL_VERIFICATION}_RECEIPT.json`. Private external artifacts (never committed): `acmmm-data/paper_a-a2s1/`.

## 2. Part A — Mathematical Construction and Verification

### 2.1 Distributions, entropy-matched root and uniqueness proof

With balanced binary `Y`, rows/columns `X1,X2`, define `Q` at `t=0.53,u=0.69` and symmetric `P(s)` at `t=u=s` by the prompt matrices. Both are full-support probability distributions (`min joint probability > 0`, sums `1.0`).

For symmetric `P(s)`, cell masses and conditional probabilities give

`m = 2s - 0.5 ∈ (0.5, 1]`, `a = (s-0.5)/m`, and

`H_P(Y|X1,X2) = m h(a) + (1-m) ln 2 = (m+1) ln 2 - ((2m-1)/4) ln(2m-1) - ((2m+1)/4) ln(2m+1) + m ln m`.

Differentiating: `dH/dm = 0.5 ln(4m^2/(4m^2-1)) > 0` for all `m>0.5`, since `4m^2 > 4m^2-1 > 0`. `H` is continuous and strictly increasing with endpoint values `H(s=0.5)=0.5 ln2=0.3465735903` and `H(s=0.75)=h(0.25)=0.5623351446` nats. `H_Q=0.415586972119904` nats lies strictly inside this interval; therefore a **unique root exists in `(0.5,0.75)`**. Numerically solving gives

**`s = 0.5261384521848657`**, entropy residual `2.78e-16` nats, both `P` and `Q` conditional entropy `0.415586972119904` nats. The sampled derivative is strictly positive (`min 2*dH/dm = 0.287682`), and `H` bracket/direct values verify monotonicity.

All modality-target joint marginals are exactly identical: `P(X1,Y) = P(X2,Y) = Q(X1,Y) = Q(X2,Y) = [[P(0,0)=0.375, P(1,0)=0.125],[P(0,1)=0.125, P(1,1)=0.375]]`; max absolute P–Q marginal difference `0.0`. Each modality is a symmetric binary noisy copy of `Y` with accuracy `0.75`.

### 2.2 Population BROJA PID identity (analytic, independently verified)

The BROJA redundancy distribution `Q*` minimizes `I_Q(X1,X2;Y)` over couplings preserving the observed `(Xi,Y)` marginals. Data processing gives `I_Q(X1,X2;Y) ≥ max(I(X1;Y),I(X2;Y)) = I(X;Y) = ln2 - h(1/4) = 0.130812035941137` nats. The explicitly feasible distribution `Q*` with `X1=X2=Z`, `P(Z=Y)=0.75` (i.e. `Q*(0,0,0)=0.375, Q*(0,0,1)=0.125, Q*(1,1,0)=0.125, Q*(1,1,1)=0.375`) achieves equality `I_{Q*}=0.130812035941137`; marginal/feasibility error `0.0`. It is perfectly redundant, so `U0=U1=0`. Hence for every distribution in this family with these marginals:

- `R = ln2 - h(1/4) = 0.130812035941137` nats (analytic exact; official solver gives `0.1308120265926913`)
- `U_cond_id_0 = U_cond_id_1 = 0` (analytic exact; official solver gives tiny numerical `9.9968e-9` nats, not manufactured to zero)
- `I_P(X1,X2;Y) = ln2 - H_cond = 0.277560208440041` nats
- `S = I_P - R = h(1/4) - H_cond = 0.146748172498904` nats; identity `R+U0+U1+S-I_P = 0.0`.

Official PID values for `P` and `Q` have maximum absolute difference `1.6653e-16` nats across all four components and `I_P`; official-vs-analytic maximum residual `1.0645e-8` nats (≤1e-7 required), ECOS–CLARABEL maximum crosscheck difference `2.9073e-9` nats, constraints/identity valid, SCS not invoked. Official primary Q-array feasibility/objective/component identities were independently replayed from stored arrays in replay (§6).

### 2.3 Additive conditional-logit representability vs strict non-additivity and excess risk

For `P(s)`, conditional logits have values `(-θ,0,0,+θ)` on `00,01,10,11` with `θ=ln(s/(s-0.5))` (equivalently centered additive coefficients `w1=w2=θ/2` and intercept 0), so the interaction contrast `logit p_1(11)+logit p_1(00)-logit p_1(01)-logit p_1(10)=0.0` exactly; model A fits the true conditional probabilities with excess risk `0.0` nats (gradient `4.24e-14`, Hessian min eigen `0.0498`). Model B also attains `R=0.415586972119904` with interaction coefficient `~0`, confirming no improvement.

For `Q`, the interaction contrast is strictly nonzero and equals closed-form
`ln[u(u-0.5)(0.75-t)^2 / (t(t-0.5)(0.75-u)^2)] = 4.708207249803987` (numeric `4.708207249803986`; residual `1.8e-15`). Saturated conditional prediction attains `H_Q=0.415586972119904` nats (model B reaches it to `~5.6e-17`). Unrestricted additive population minimum NLL is `0.501879279094804` nats; thus **additive excess risk `0.086292306974900` nats for Q vs `0.0` for P**, gap `0.086292306974900 ≥ 0.05` nats. Independent SciPy L-BFGS-B population fits agree with Newton fits to `≤1e-10` nats.

Attribution: BROJA PID definition follows Perrone & Ay, *Hierarchical Quantification of Synergy in Channels*, Section 5; official implementation follows Liang et al., NeurIPS 2023 / pinned PID repository. The info-geometric decomposition here uses the exact chain-rule KL/entropy identity: excess risk is expected conditional KL between the true Bernoulli conditionals and the additive-logit model. Previously established A2-P P1/A1-Q results showed positive PID synergy can coexist with zero oracle non-additive advantage; this construction extends that distinction by holding complete population PID profiles fixed while changing additive excess risk.

## 3. Part B — Finite-Sample Analytical Reference and Selector Impossibility

Reference learner **A** pools both diagonal cells by correctness, uses Beta(1,1) smoothing `theta_hat=(C+1)/(M+2)`, imposes complementary diagonal correctness predictions (`q(correct|00)=q(correct|11)=theta_hat`), and fixes off-diagonal probabilities to `0.5`. Its additional symmetry restriction is equal diagonal correctness accuracy across 00 and 11 plus a single pooled parameter and fixed off-diagonal 0.5; it is **not** a general additive learner. Reference learner **B** independently applies per-cell Beta(1,1) smoothing `q=(K+1)/(N+2)` for all four cells. Exact expectations were computed from binomial/multinomial training-count laws with stable log-sum-exp; independent Monte Carlo replay used 1,000,000 draws per condition.

| n | P A | P B | P optimal | Q A | Q B | Q optimal |
|---:|---:|---:|---|---:|---:|---|
| 32 | 0.427844740 | 0.466126971 | A | 0.515309694 | 0.459668116 | B |
| 64 | 0.421882810 | 0.441767047 | A | 0.509190671 | 0.440245392 | B |
| 128 | 0.419094807 | 0.429265500 | A | 0.505663583 | 0.429333070 | B |
| 256 | 0.417459105 | 0.422893129 | A | 0.503802137 | 0.422966654 | B |
| 512 | 0.416545010 | 0.419386012 | A | 0.502848297 | 0.419395055 | B |
| 2048 | 0.415830003 | 0.416557431 | A | 0.502122949 | 0.416557671 | B |

The preliminary n=32 values match independently to `<1e-9` (`P:A=0.427844740, B=0.466126971; Q:A=0.515309694, B=0.459668116`). All 12 Monte Carlo replays agree within `5 SE` and `≤1e-3` nats (max absolute MC error `4.80e-5` nats). Thus symmetry-constrained optimal learner choice reverses at every common `n` (`P` prefers A, `Q` prefers B).

**Selector regret lower bounds.** The selector observes **only** the exact complete population BROJA PID profile `(R,U1,U2,S)` and sample size `n` — not raw training samples, sample statistics, learner risks, or distribution identity. Since `P` and `Q` yield identical observations, a deterministic selector must pick the same learner for both. With advantage gaps `dP=R_P(B)-R_P(A)>0` and `dQ=R_Q(A)-R_Q(B)>0`, worst-case deterministic regret is `min(dP,dQ)`. Randomizing with probability `α` on A gives expected regrets `(1-α)dP` on P and `α dQ` on Q; minimizing the maximum yields `α*=dP/(dP+dQ)` and worst-case lower bound `dP dQ/(dP+dQ)`.

| n | dP | dQ | deterministic lower bound | randomized α* on A | randomized lower bound |
|---:|---:|---:|---:|---:|---:|
| 32 | 0.038282231 | 0.055641578 | 0.038282231 | 0.407588144 | 0.022678848 |
| 64 | 0.019884237 | 0.068945279 | 0.019884237 | 0.223847181 | 0.015433206 |
| 128 | 0.010170693 | 0.076330513 | 0.010170693 | 0.117578630 | 0.008974837 |
| 256 | 0.005434024 | 0.080835483 | 0.005434024 | 0.062988932 | 0.005091741 |
| 512 | 0.002841003 | 0.083453242 | 0.002841003 | 0.032922274 | 0.002747470 |
| 2048 | 0.000727429 | 0.085565279 | 0.000727429 | 0.008429782 | 0.000721297 |

## 4. Part C — Practical Unrestricted Additive Logistic Comparison

The protocol was frozen before scoring. Models use identical centered coding `z1=2x1-1,z2=2x2-1`; model A features `[1,z1,z2]`, model B features `[1,z1,z2,z1z2]`; summed training NLL plus `(λ/2)||slope||²` with unpenalized intercept; primary `λ=1.0`, sensitivity `λ∈{0.1,10.0}`. 2,000 independent draws per distribution×n generated by PCG64 `seed=20261220+10000*dist_index+n`, paired across learners and all λ; exact population NLL evaluated on all four cells (no sampled test set). Single-class fallback was predeclared identically for both learners (intercept-only Beta(1,1) smoothing, slopes zero); **0 fallbacks occurred in any condition** (frequency 0.0). Damped Newton converged for every nonfallback fit with max gradient `≤9.99e-10`; all Hessians positive definite. Independent SciPy `L-BFGS-B` parity on 504 representative fits: objective max diff `2.27e-13`, parameter max diff `2.72e-9`, raw L-BFGS-B gradient plateau max `2.97e-6` (recorded separately), SciPy root-gradient-polished max gradient `2.03e-13`, finite-difference gradient error `4.44e-10`. All positive/negative controls passed.

### 4.1 Primary λ=1 paired results (nats; simultaneous 95% CI Bonferroni across 12 comparisons)

| n | P A | P B | P B−A [sim 95% CI] | Q A | Q B | Q B−A [sim 95% CI] | optimum P/Q |
|---:|---:|---:|---|---:|---:|---|---|
| 32 | 0.461223865 | 0.471317940 | **+0.010094074 [0.008874078, 0.011314071]** | 0.545971819 | 0.466666595 | **−0.079305224 [−0.081174989, −0.077435459]** | A / B |
| 64 | 0.437413091 | 0.441927165 | +0.004514074 [0.003969964, 0.005058184] | 0.525123613 | 0.443323633 | −0.081799980 [−0.082848059, −0.080751901] | A / B |
| 128 | 0.426782319 | 0.429212256 | +0.002429937 [0.002196212, 0.002663661] | 0.513978680 | 0.430342466 | −0.083636214 [−0.084230286, −0.083042141] | A / B |
| 256 | 0.421251363 | 0.422831341 | +0.001579978 [0.001437473, 0.001722483] | 0.507846418 | 0.423268750 | −0.084577669 [−0.084885183, −0.084270155] | A / B |
| 512 | 0.418436355 | 0.419347563 | +0.000911208 [0.000824724, 0.000997691] | 0.504817171 | 0.419450618 | −0.085366553 [−0.085514686, −0.085218420] | A / B |
| 2048 | 0.416311763 | 0.416545565 | +0.000233802 [0.000212328, 0.000255276] | 0.502623920 | 0.416561792 | −0.086062127 [−0.086097913, −0.086026342] | A / B |

Mean learner is opposite at every n (A better on P, B better on Q). **Primary practical progression criterion is met at n=32**: opposite expected-risk signs, both simultaneous CIs exclude zero, and both absolute advantages `≥0.005` nats (`0.010094` and `0.079305`). For n≥64, P's advantage falls below `0.005` (so those n do not independently meet the predeclared progression threshold), while signs/CIs still show the reversal.

**Sensitivity:** fixed `λ=0.1` and `λ=10` preserve the same optimal learner ordering in all 24 sensitivity conditions (A optimal P, B optimal Q); at n=32, `P` differences are `+0.0183075` (`λ=.1`) and `+0.0034679` (`λ=10`), `Q` differences `−0.0703967` (`λ=.1`) and `−0.0394883` (`λ=10`). Full 36-condition records/intervals are in `A2S1_PRACTICAL_SIMULATION_RECEIPT.json`.

### 4.2 Reversal frequency and expected selection regret (λ=1)

| n | P(A beats B per draw) | Q(B beats A per draw) | paired reversal fraction A-better-P & B-better-Q | deterministic minimax worst-case regret | α* on A | randomized minimax worst-case regret |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.8115 | 0.9870 | 0.8010 | 0.010094074 | 0.112910 | 0.008954352 |
| 64 | 0.8215 | 0.9995 | 0.8210 | 0.004514074 | 0.052298 | 0.004277996 |
| 128 | 0.8795 | 1.0000 | 0.8795 | 0.002429937 | 0.028233 | 0.002361331 |
| 256 | 0.9205 | 1.0000 | 0.9205 | 0.001579978 | 0.018338 | 0.001551004 |
| 512 | 0.9280 | 1.0000 | 0.9280 | 0.000911208 | 0.010561 | 0.000901584 |
| 2048 | 0.9670 | 1.0000 | 0.9670 | 0.000233802 | 0.002709 | 0.000233168 |

Reversal fractions use independent P/Q draws paired only by frozen replicate index. Fixed-learner regrets and randomized equalizer values are reported in full in the public receipt.

## 5. Part D — Frozen Grid of Matched-Profile Constructions

All 16 `(t,u)` grid pairs were feasible; **0 infeasible roots** (explicit field records this; no grid value was substituted). Primary `(t=0.53,u=0.69)` reused primary analytical-reference results (recompute consistency confirmed by replay); all other 15 pairs solved independently.

| (t,u) | s root | H_cond | R | S | Q additive excess risk | official matched max residual |
|---|---:|---:|---:|---:|---:|---:|
| (0.52,0.65) | 0.532279633 | 0.425534905 | 0.130812036 | 0.136800240 | 0.058061445 | 1.11e-16 |
| (0.52,0.67) | 0.525739227 | 0.414900528 | 0.130812036 | 0.147434616 | 0.076479959 | 2.22e-16 |
| (0.52,0.69) | 0.517611802 | 0.399605980 | 0.130812036 | 0.162729165 | 0.098915777 | 0.0 |
| (0.52,0.71) | 0.508491683 | 0.378114851 | 0.130812036 | 0.184220294 | 0.126992508 | 1.67e-16 |
| (0.53,0.65) | 0.542205974 | 0.439626710 | 0.130812036 | 0.122708434 | 0.047948323 | 1.67e-16 |
| (0.53,0.67) | 0.535207104 | 0.429919518 | 0.130812036 | 0.132415627 | 0.065106059 | 0.0 |
| **(0.53,0.69)** | **0.526138452** | **0.415586972** | **0.130812036** | **0.146748172** | **0.086292307** | **1.67e-16** |
| (0.53,0.71) | 0.515484406 | 0.395099401 | 0.130812036 | 0.167235744 | 0.113114918 | 1.11e-16 |
| (0.54,0.65) | 0.552197628 | 0.451930093 | 0.130812036 | 0.110405052 | 0.039450395 | 0.0 |
| (0.54,0.67) | 0.544946452 | 0.443166727 | 0.130812036 | 0.119168418 | 0.055355031 | 1.11e-16 |
| (0.54,0.69) | 0.535136391 | 0.429816039 | 0.130812036 | 0.132519106 | 0.075291320 | 1.11e-16 |
| (0.54,0.71) | 0.523172721 | 0.410355763 | 0.130812036 | 0.151979382 | 0.100851939 | 2.22e-16 |
| (0.55,0.65) | 0.562267021 | 0.462868718 | 0.130812036 | 0.099466426 | 0.032156859 | 2.78e-17 |
| (0.55,0.67) | 0.554964667 | 0.455067355 | 0.130812036 | 0.107267790 | 0.046811924 | 1.11e-16 |
| (0.55,0.69) | 0.544595008 | 0.442720225 | 0.130812036 | 0.119614919 | 0.065494094 | 5.55e-17 |
| (0.55,0.71) | 0.531488648 | 0.424313243 | 0.130812036 | 0.138021902 | 0.089781125 | 3.33e-16 |

All pairs have P additive excess `≤1e-10` (analytic exact zero), analytic matched PID differences `≤3.33e-16`, official solver gates valid (ECOS/CLARABEL both optimal, SCS false, cross-solver max diff `2.9073e-9` nats), and analytical-reference symmetry reversal at all six common n; finite-sample risks/regrets for every pair are in the grid receipt. Additive-gap range `0.032156859–0.126992508` nats (some grid pairs have smaller Q gap than primary, but primary gap itself `0.086292307 ≥0.05` and there are 16 valid distinct matched pairs).

## 6. Independent Verification, Failures, Resources and Progression Recommendation

**Independent zero-production-import replay:** `A2S1_INDEPENDENT_REPLAY_RECEIPT.json` (`5deb751f…b7acd`) status **`VERIFIED`**, **2,010 checks** = `529` provenance + `1,438` numeric + `43` fail-closed tamper rejections. It independently re-derived P/Q/root/analytic PID/additive risks, verified official Q-array feasibility/objective/components and all grid roots/gaps/finite-sample risks, regenerated all simulation draws from seeds and checked hashes, recomputed gradients and Hessians for all 144,000 fitted draws, recomputed risks/intervals/reversal/regret, and rejected 43 mutated receipt/config/scope cases. No production imports.

**Preserved failures/corrections (all counted):** math script failed three pre-output verifier fit/shape attempts (`a2s1_math_verification_failed__v0001..v0003.log`); practical simulation failed two pre-output attempts (`…practical_simulation_failed__v0001..v0002.log`) due SciPy L-BFGS-B flat-objective gradient plateau/root-success interpretation—production fits were unchanged and results only generated by the verified run, with raw L-BFGS-B gradient recorded separately; grid script failed one pre-output attempt (`a2s1_grid_verification_failed__v0001.log`) plus worker stage-path failure (`a2s1_official_pid_worker_failed__v0001.log`) with partial dir preserved as `preserved_failed_grid_v1_worker_stage_path`; replay script failed five pre-output verifier attempts (`a2s1_independent_replay_failed__v0001..v0005.log`, all verifier-only bugs). Failed logs preserved; no threshold/protocol change after outcomes.

**Resource accounting and tests:** `A2S1_RESOURCE_ACCOUNTING_RECEIPT.json` (`036e15bb…b6e2`) status **`WITHIN_A2S1_CEILINGS`**: 19 attempts including 12 failed/non-completed -> CPU **`0.230954985 / 8.0` core-hours**, GPU `0.0/0.0`, reference source transfer `0 / 50,000,000 B` (existing local pinned references reused), stage storage `5,400,097 B < 1 GiB`, zero real data/checkpoints/packages/training/GPU/confirmation access. Complete Paper A suite **104/104 passed** (`a2s1_paper_a_complete_tests__v0001.log`, including 7 additive A2-S1 tests), legacy `acmmm/tests` **164/164 passed**, legacy `acmmm/til/tests` **99/99 passed** (`venv-nifti` NumPy 2.4.2); final closeout rerun performed after final receipt creation.

**Future correction requirements recorded (not executed/modified here):**
1. **EMAP sign interpretation discrepancy:** the historical A2-P prospective protocol text defines `SEL_EMAP` as maximizing `D_micro_cal = R_micro_cal(projected) - R_micro_cal(additive)` and states positive gap favors projected predictor, while lower NLL is better; the sign convention must be re-verified against the actual EMAP implementation/calibration objective before any future reuse. No historical protocol edit/execution or EMAP computation in A2-S1.
2. **Dataset-level PID candidate-ranking ambiguity:** official `PID/synthetic/model_selection/analysis.ipynb` applies PID decomposition to dataset-level/clustered test distributions, whereas A2-P candidate ranking mixes dataset-level PID profiles with method-level candidate scores; the exact ranked object and aggregation need clarification/freezing in a future protocol. No historical protocol edit/execution in A2-S1.

### Progression recommendation (separate judgements)

1. **Population matched-PID non-identifiability: ESTABLISHED.** Matched-profile residual `≤1e-7` (analytic exact and official `1.67e-16` primary; all four components equal), primary additive excess-risk gap separation `0.086292307 ≥0.05` nats, and **16 valid distinct matched pairs** (≥2 required), all with exact equality and positive Q additive gap.
2. **Symmetry-constrained finite-sample reversal: ESTABLISHED.** Exact analytical-reference learners A/B have opposite optimal choices at every common n (`n=32…2048`): P prefers A, Q prefers B; selector-only-PID+n lower bounds at n=32 are `0.038282` nats deterministic and `0.022679` nats randomized (nonzero for all n).
3. **Ordinary logistic reversal: ESTABLISHED.** At common `n=32` (predeclared λ=1, 2,000 paired draws), P mean `R_B−R_A=+0.010094` nats (simultaneous 95% CI `[0.008874, 0.011314]`) and Q mean `−0.079305` nats (simultaneous 95% CI `[−0.081175, −0.077435]`); opposite signs, CIs exclude zero, both absolute advantages `≥0.005` nats. Larger n retain opposite signs/CIs but P's advantage magnitude is below the predeclared `0.005` threshold; thresholds were not altered.
4. **Generality across the analytically verified grid: CONFIRMED.** 16/16 grid pairs feasible, exact analytic PID equality, positive additive gaps, analytical-reference reversals; population progression satisfied with 16 valid distinct pairs; no infeasible roots (0 recorded explicitly) and no substituted grid values.

**Limitations:** synthetic only; Part B learners are constrained symmetry/independence reference learners (not unrestricted additive learners); selector lower bounds apply to the two-distribution minimax setting and selectors observing only exact PID+n; Part C uses fixed code/penalty/sample sizes/replication and has no real-benchmark claim; practical progression is established at n=32 under the predeclared threshold while n≥64 P advantages are smaller; numerical solver deviations and failed attempts are preserved. **STOP after A2-S1** — do not initiate A2-S2, selector development, real data/checkpoint/GPU work, LSMI refit, Hateful Memes/MUStARD/CREMA-D confirmation, historical A2-P protocol execution/modification, or TIL-2 without separate explicit approval.
