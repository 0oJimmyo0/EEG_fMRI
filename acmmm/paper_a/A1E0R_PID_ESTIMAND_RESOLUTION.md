# A1-E0R R0 PID Estimand Resolution

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Status:** **PASS.** Official mutual-information-minimization PID definition adopted as the primary information-theoretic reference. It is explicitly distinguished from the preserved A1-Q conditional-independent maximum-joint-entropy coupling; all historical A1-Q/A1-E0 values and receipts remain unchanged. Positive official PID synergy with zero oracle non-additive predictive advantage remains supported.

## 1. Objective Derivation from the Pinned Official Source

Pinned source: `pliang279/PID` commit `a4d9eef88a389da8ac75bd6376c76404988332d0`, `synthetic/rus.py` SHA-256 `03dc67829c8bca496370143d59459dc5cca9df1f5c7ee0e5b1e5d173e2d622d9`. Official `solve_Q_new(P)` was called unchanged in isolated `paper_a-a1e0/envs/pid_cvxpy` (Python 3.11.4, NumPy 1.26.4, SciPy 1.11.4, CVXPY 1.4.1, ECOS default; SCS crash history preserved from E0).

The official code defines per-`y` 2×2 nonnegative variables `Q[y][x1,x2]` with constraints `sum Q = 1`, `sum_{x2} Q[y,x1,x2] = P(x1,y)`, `sum_{x1} Q[y,x1,x2] = P(x2,y)`. It defines `Q_x1x2[i] = cp.sum(Q) / |Y|`; in Python `cp.sum(Q)` sums the list of per-`y` 2×2 variables elementwise, so each `Q_x1x2[i]` equals the `y`-average elementwise matrix `bar Q(x1,x2) = (1/|Y|) sum_y Q(y,x1,x2)`. The implemented objective is

`J_official(Q) = sum_{y,x1,x2} Q(y,x1,x2) log [ Q(y,x1,x2) / ((1/|Y|) sum_{y'} Q(y',x1,x2)) ]`.

Algebraically this is exactly
- `J_official(Q) = log|Y| - H_Q(Y | X1, X2)`, and
- `J_official(Q) = I_Q(X1,X2; Y) + log|Y| - H_P(Y)` (because `H_Q(Y)=H_P(Y)` is fixed by the marginal constraints).

Since `H_P(Y)` is fixed, minimizing `J_official(Q)` is equivalent to **minimizing `I_Q(X1,X2; Y)`** subject to preserving `P(X1,Y)` and `P(X2,Y)` — the mutual-information-minimization PID definition. The constant offset `log|Y| - H_P(Y)` is nonzero for nonuniform `Y` (for OR/AND, `H_P(Y)=0.562335` nats vs `log2=0.693147`, offset `0.130812` nats). Numerical verification on all fixtures matched the two algebraic identities to `<=5.92e-10` nats, `H_Q(Y)=H_P(Y)` to `<=2.23e-10`, and component identity `R+U1+U2+S=I_P(X1,X2;Y)` to `<=3.2e-16` in bits.

**Distinction from A1-Q:** A1-Q used a different coupling `Q_a1q(x1,x2|y) = P(x1|y) P(x2|y)` (conditional-independent maximum-joint-entropy `H(X1,X2,Y)` interpretation), which also preserves `P(X1,Y)` and `P(X2,Y)` but does **not** minimize `J_official`. Evaluated under the official objective, `Q_a1q` has higher objective than the official optimum on OR/AND by `0.1591285` nats and on ADDITIVE by `0.0939075` nats; on XOR/noisy-XOR the two couplings coincide (`J≈0`). The two definitions are therefore distinct, not interchangeable, and both are retained.

## 2. Verified Official Fixture Results

All official values below are returned by pinned `rus.solve_Q_new`/`rus.get_measure` and independently recomputed in the replay; official `get_measure` returns **nats** (see §3). Bits are reporting-only `nats / ln 2`.

| Fixture | Official objective (nats) | Official `R` (bits) | Official `U_cond0` (bits) | Official `U_cond1` (bits) | Official `S` (bits) | `max abs(official − A1-Q)` bits | A1-Q allocated `S` bits |
|---|---:|---:|---:|---:|---:|---:|---:|
| OR | 0.3465735889 | 0.3112781197 | 1.1963e-09 | 1.1963e-09 | 0.5000000023 | 0.2295739608 | 0.2704260415 |
| AND | 0.3465735885 | 0.3112781173 | 2.1170e-09 | 2.1170e-09 | 0.5000000029 | 0.2295739615 | 0.2704260415 |
| XOR | 1.1102e-16 | 1.0466e-09 | -1.19e-25 | -1.19e-25 | 0.9999999990 | 1.0466e-09 | 1.0000000000 |
| NOISY_XOR_0P1 | 1.1102e-16 | 1.0466e-09 | -1.19e-25 | -1.19e-25 | 0.5310044054 | 1.0466e-09 | 0.5310044064 |
| ADDITIVE_LOGIT_SYNERGY_BETA4 | 0.1211460887 | 0.1747768394 | 1.1456e-08 | 1.1456e-08 | 0.2602335004 | 0.1354799405 | 0.1247535614 |

Official values in nats (`R / U_cond0 / U_cond1 / S`): OR and AND `0.21576155 / ≈8e-10 / ≈8e-10 / 0.34657359` (AND `0.21576155 / 1.47e-9 / 1.47e-9 / 0.34657359`); XOR and noisy-XOR `R≈7.25e-10`, `U1/U2≈-8e-26`, `S=0.69314718 / 0.36806421`; ADDITIVE `R=0.12114607`, `U1/U2≈7.94e-9`, `S=0.18038012`. Independent direct SciPy optimization of the official implemented objective matched official objective with diff `<=7.9e-9` (E0 cross-check) and this R0 recomputation reproduced stored Q constraints/objectives/components within `<=1e-7`. The A1-Q receipt values were recomputed from `Q_a1q` and match the preserved A1-Q receipt to `<=1e-12`.

**Positive official PID synergy with zero oracle non-additive predictive advantage remains supported:** OR official `S=0.500000` bits with oracle non-additive risk `I=2.24e-12` nats; AND `S=0.500000` bits with oracle `I=2.37e-12` nats; ADDITIVE `S=0.260234` bits with oracle `I=-1.11e-16` nats. XOR/noisy-XOR have positive official synergy and positive oracle advantage (`0.693147`/`0.368064` nats). This preserves the scientific conclusion that PID synergy and predictive-risk interaction utility are distinct estimands.

## 3. Logarithm Base Verification (Before Any Cross-Estimator Comparison)

- **Official PID:** `synthetic/rus.py::MI` calls `scipy.special.rel_entr(P, outer)` (natural logarithm); `get_measure` returns `redundancy/unique1/unique2/synergy` in **nats without log2 conversion**. Numeric probe using deterministic binary uniform `Y=X1` gave `MI=0.6931471805599453 = ln 2` (not `1.0` bit).
- **Official LSMI:** `main_lsmi.get_mutual_info` computes `np.log(n_classes) + softmax(logits).log()` (natural log); `MargKernel` uses `np.log(2*pi)` and exp/log-softmax; executed official probe in isolated `lsmi_hydra` env gave `I=0.6931471825 ≈ ln 2` nats (not `1.0` bit; diff vs ln2 `1.90e-09`).
- **Rule:** both official estimators use natural-log **nats**. Any comparison/conversion to bits must divide by `ln 2` explicitly; no estimator values were cross-equated. Historical E0 reported official PID both as nats (in private/measure outputs) and bits (reporting conversion); this does not alter those artifacts.

## 4. Receipts, Logs and Scope

- Public receipt: `acmmm/paper_a/receipts/A1E0R_PID_RESOLUTION_RECEIPT.json` SHA-256 `cf1a21485757465d803387ba2af2f7dc108797756fede5d949abd5dd31d1a681`; private result: external `paper_a-a1e0r/reference_v1/pid_resolution_private_v1.json`.
- Script: `acmmm/paper_a/a1e0r_pid_estimand_resolution.py`.
- Logs: `e0r_r0_pid_resolution_formal_run__v0002.log` PASS; `__v0001.log` preserved failed gate-logic run (expectation wrongly required strict separation also on XOR/noisy-XOR where coupling coincides; fixed, values unchanged).
- No new large synthetic sweep; only the five frozen A1-Q fixtures, no real-data PID/LSMI fitting, no packages installed into shared environments, zero GPU-hours.
