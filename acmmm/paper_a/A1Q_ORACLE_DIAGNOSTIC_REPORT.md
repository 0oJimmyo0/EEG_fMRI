# A1-Q Oracle Diagnostic Report — Exact Discrete PID, Shannon, and Predictive-Risk Qualification

**Date:** 2026-12-19  
**Branch:** `codex/acmmm-audit`  
**Frozen Contract:** `A1Q_REVISED_RESEARCH_CONTRACT.md` SHA-256 `0f5cb04416af2b34a1c07b4c70fd3cc958e3f984978897e85bd994c0636bf2cf` (pre-run OR/AND criterion correction documented in contract)  
**Status:** **PASS** for all frozen Q1 oracle criteria, exact independent replay `VERIFIED`, LSMI official bounded execution `EXECUTED_PASS`; official PID CVXPY estimator **BLOCKED_DEPENDENCY** (`cvxpy`/`scs` missing) with preserved failure log. No new architecture, no dataset/checkpoint payloads, no package installs.

## 1. Frozen Extended Fixtures

Population distributions over independent uniform `X1, X2 ∈ {0,1}` (`P(X1,X2)=1/4`), binary `Y`, with `p_1[x1,x2]=P(Y=1|x1,x2)` frozen before formal execution:

| Fixture | `p_1` matrix | Semantic |
|---|---|---|
| `OR` | `[[0,1],[1,1]]` | deterministic OR |
| `AND` | `[[0,0],[0,1]]` | deterministic AND |
| `XOR` | `[[0,1],[1,0]]` | deterministic XOR |
| `NOISY_XOR_0P1` | `[[0.1,0.9],[0.9,0.1]]` | XOR with 0.1 flip noise |
| `ADDITIVE_LOGIT_SYNERGY_BETA4` | `[[0.5, sigmoid(4)], [sigmoid(-4), 0.5]]` | logits `eta = 4*x1 - 4*x2`, exactly additive |

Exact independent oracles: (i) Shannon MIs in bits; (ii) exact discrete official-construction PID (conditional-independence maximum-entropy coupling `Q` preserving `P(X1,Y)`/`P(X2,Y)`, `R=CoI(Q)`, `U` from `UI(Q)`, `S=I_P(X1X2;Y)-I_Q(X1X2;Y)`); (iii) exact predictive risks in nats (`R_uni`, optimal additive-logit `R_add`, saturated `R_int`, `U=R_uni-R_add`, `I=R_add-R_int`, `M=U+I`).

## 2. Exact Oracle Results

From public-safe `acmmm/paper_a/receipts/A1Q_ORACLE_RECEIPT.json` (SHA-256 `c37f69f9...15cd`), independently replayed by `A1Q_ORACLE_REPLAY_RECEIPT.json` (SHA-256 `40c8d615...6257`).

### 2.1 Shannon and exact discrete PID oracle (bits)

| Fixture | `I(X1;Y)` | `I(X2;Y)` | `I(X1,X2;Y)` | `I(X1;X2)` | PID `R` | PID `U_cond0` | PID `U_cond1` | PID `S` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OR | 0.311278124459 | 0.311278124459 | 0.811278124459 | 0 | 0.081704165946 | 0.229573958514 | 0.229573958514 | 0.270426041486 |
| AND | 0.311278124459 | 0.311278124459 | 0.811278124459 | 0 | 0.081704165946 | 0.229573958514 | 0.229573958514 | 0.270426041486 |
| XOR | 0.000000000000 | 0.000000000000 | 1.000000000000 | 0 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 1.000000000000 |
| NOISY_XOR_0P1 | 0.000000000000 | 0.000000000000 | 0.531004406411 | 0 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.531004406411 |
| ADDITIVE_LOGIT_SYNERGY_BETA4 | 0.174776850110 | 0.174776850110 | 0.435010362667 | 0 | 0.039296898928 | 0.135479951182 | 0.135479951182 | 0.124753561374 |

All PID decomposition identities `R+U_cond0+U_cond1+S == I(X1,X2;Y)` hold to `<=1e-12`.

### 2.2 Exact predictive-risk oracle (nats)

| Fixture | `R_uni` | `R_add` | `R_int` | `U` | `I = R_add - R_int` | `M` |
|---|---:|---:|---:|---:|---:|---:|
| OR | 0.346573590280 | ~`2.2e-12` | 0 | 0.346573590280 | ~`2.2e-12` | 0.346573590280 |
| AND | 0.346573590280 | ~`2.4e-12` | 0 | 0.346573590280 | ~`2.4e-12` | 0.346573590280 |
| XOR | 0.693147180560 | 0.693147180560 | 0 | 0 | 0.693147180560 | 0.693147180560 |
| NOISY_XOR_0P1 | 0.693147180560 | 0.693147180560 | 0.325082973391 | 0 | 0.368064207168 | 0.368064207168 |
| ADDITIVE_LOGIT_SYNERGY_BETA4 | 0.572001099679 | 0.391620974163 | 0.391620974163 | 0.180380125516 | -1.11e-16 | 0.180380125516 |

OR and AND are linearly separable with an intercept in additive logits; their additive-logit cross-entropy infimum is 0, attained numerically to `~2e-12`. The frozen pre-run correction changed Q1-1/Q1-3 from the originally naive expected positive OR/AND oracle advantage to the mathematically correct `|I| <= 1e-6` (documented in contract freeze amendment commit `2805189`, before formal execution).

### 2.3 Frozen Q1 criteria outcome

| Criterion | Result | Key evidence |
|---|---|---|
| Q1-1 OR/AND exact oracle | **PASS** | Exact Shannon/PID values; PID synergy `0.270426 >= 0.25`; oracle additive gain `|I| <= 1e-6` |
| Q1-2 XOR/noisy-XOR exact oracle | **PASS** | XOR PID `S=1.0`, oracle `I=0.693147 >= 0.65`; noisy XOR PID `S=0.531004`, oracle `I=0.368064 >= 0.35` |
| Q1-3 positive PID synergy need not imply positive oracle non-additive advantage | **PASS** | `ADDITIVE_LOGIT_SYNERGY_BETA4`: PID synergy `0.124754 >= 0.10`, oracle `I=-1.11e-16` (`|I|<=1e-7`); OR/AND likewise PID synergy `0.270426`, oracle `|I|~2e-12 <=1e-6` |
| Q1-4 oracle identity/independent verification | **PASS** | Independent replay `104` value checks max abs diff `2.696869e-07 <= 1e-6`; max identity error `2.220446e-16 <= 1e-12`; finite outputs; no clipping |
| Q1-5 reference qualification outcome | **PASS** | PID `BLOCKED_DEPENDENCY` (`cvxpy`,`scs`) with preserved log; LSMI bounded official execution `EXECUTED_PASS` with all gates true |
| Q1-6 scope/architecture boundary | **PASS** | No new architecture, no benchmark/checkpoint downloads, no package installs, versioned logs, public receipt aggregate-only |

**Scientific conclusion:** Positive PID synergy is demonstrably not equivalent to positive oracle non-additive predictive advantage. In OR, AND, and the additive-logit fixture, PID reports positive synergy while an additive-logit predictor attains the same zero or saturated Bayes risk as the unconstrained interaction predictor (`I≈0`). Conversely XOR and noisy XOR have both positive PID synergy and positive oracle predictive interaction advantage. Therefore Paper A must report PID synergy, EMAP gap, A1-P U/I/M predictive-risk utility, and unimodal-error subset metrics as separate estimands—never equated or substituted for one another.

## 3. Official Reference Qualification Summary

### 3.1 PID (`pliang279/PID`, commit `a4d9eef...`)

- Source hashes verified; official `synthetic/rus.py` and `bounds/bounds.py` import CVXPY/SCS at module import.
- Formal subprocess execution failed solely on missing `cvxpy`/`scs`; status `BLOCKED_DEPENDENCY`; missing list `["cvxpy","scs"]`; failure log preserved under external `logs_v1/q1_pid_official_blocked__v0001.log` and `__v0002.log` (SHA-256 `c137c5bf...`). No package install attempted.
- Independent closed-form/numerical exact discrete oracle computed and replayed as above; clearly labeled not official CVXPY execution.

### 3.2 LSMI (`GeWu-Lab/LSMI_Estimator`, commit `13e4db2...`)

- Source hashes verified; `hydra-core` absent. Disclosed import-only `hydra.main` no-op decorator stub permitted importing official `main_lsmi.py` without modifying estimator code; all official functions executed unchanged on CPU.
- Bounded synthetic config: `seed=0, n_train=64, n_test=16, rho=0.5, noise_degree=0.5, n_class=2, feature dims=2, embed_size=8, batch_size=16, discriminator/entropy epochs=1`, single thread.
- Results (`run_a == run_b`, max abs determinism diff `0.0`):

| Split | `R` | `U1` | `U2` | `S` |
|---|---:|---:|---:|---:|
| train | 0.015110529028 | 0.001351653598 | 0.000000000000 | 0.005254293792 |
| val | 0.000000000000 | -0.043992545456 | -0.026677895337 | 0.033419895917 |

- Gates: source hashes verified; expected shapes and finite data; labels valid; estimates finite; deterministic repeat within `1e-6` (`0.0`); MargKernel forward finite; hydra shim disclosed. Negative validation U components are exactly as returned by official `RUS_adjustment` and retained without clipping.
- Independent Q1 replay independently recomputed pointwise decomposition/RUS adjustment from official component arrays and re-implemented MargKernel forward from saved state: max MargKernel abs diff `2.696869e-07 <= 1e-6`; no production `acmmm` imports in replay (AST test).

## 4. Independent Replay and Verification Evidence

- Replay module: `acmmm/paper_a/q1_independent_replay.py` (no production `acmmm` imports; AST test in `test_a1q_oracle.py`).
- Public replay receipt `acmmm/paper_a/receipts/A1Q_ORACLE_REPLAY_RECEIPT.json`: status `VERIFIED`, `n_fixtures=5`, `n_value_checks_core=104`, `max_abs_diff_core=2.696869e-07` (`tol 1e-6`), `max_identity_error=2.220446e-16` (`tol 1e-12`), all oracle criteria true, LSMI replay true, determinism `0.0`.
- Unit tests: `test_a1q_oracle.py` passed (4 tests) as part of complete Paper A suite (`29/29` tests pass, `11.445s`).
- Formal failure history preserved: (i) initial Q1 formal log bug after successful numerical execution (`'bool' object has no attribute 'get'`) failed while formatting versioned log; fixed logging/filtering; failed log `q1_oracle_formal_run_failed__v0001.log` preserved, failed private artifacts copied to `oracle_v1/failed_run_v0001/`; (ii) first replay run failed on MargKernel broadcasting bug in independent replay (`var[None,:,:]` extra axis); fixed; failed log `q1_oracle_replay_formal_run__v0001.log` preserved; final replay `__v0002.log` VERIFIED.

## 5. Resource and Scope Accounting

- Formal Q1 script self CPU `2.70s`; replay/test CPU small; GPU `0`; no downloads/checkpoint/packages; no real-data fitting/scoring.
- Private artifacts under external `acmmm-data/paper_a-a1q/oracle_v1/` (results, LSMI NPZ/JSON, replay receipt, failed-run copy; ~`50 KB` total) and versioned logs under `logs_v1/`; public receipt only aggregate/hashes.
- Claim boundary repeated: this is synthetic mathematical qualification, not a real-benchmark positive-control result and not a reproduction of paper-scale PID/LSMI scores.
