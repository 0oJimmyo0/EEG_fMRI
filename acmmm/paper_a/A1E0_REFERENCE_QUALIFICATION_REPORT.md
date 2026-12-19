# A1-E0 Reference Qualification Report — Official PID Solver and LSMI Estimator

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Base HEAD:** `8981754cdfe719736b86c6d1b825b838fc69da88` (verified A1-Q closeout)  
**E0 Protocol Freeze Commit:** `7d40dd40c051d6340877fceed8a8f54533bffa8d` (`A1E0_REFERENCE_PROTOCOL_FREEZE.md` SHA-256 `393fd4d797b18826f86e1112337c8a763ac85bac0a2c15118d30ad24f4160c5a`)  
**Status:** **E0a PASS with preserved PID definition discrepancy.** Official PID CVXPY solver executed on all five fixtures using the official ECOS default and explicit CLARABEL cross-check; SCS crashed on this host and is preserved as a host-specific failure, not used in qualification. Official LSMI bounded 30-run protocol **PASS** with real installed `hydra-core==1.3.2` (no import stub), determinism exact, identities exact, convergence gates passed, and all 17 negative components preserved without clipping. All A1-Q artifacts remain unchanged.

## 1. Official PID Solver Qualification (isolated `envs/pid_cvxpy`)

**Pinned source:** `pliang279/PID` commit `a4d9eef88a389da8ac75bd6376c76404988332d0`; official `synthetic/rus.py` SHA-256 `03dc67829c8bca496370143d59459dc5cca9df1f5c7ee0e5b1e5d173e2d622d9`. Source hashes of `LICENSE`, `README.md`, `synthetic/rus.py`, `bounds/bounds.py`, `estimators/ce_alignment_information.py` were verified in the formal run.

**Environment (external, isolated; no shared environment modified):** Python `3.11.4`, NumPy `1.26.4`, SciPy `1.11.4`, CVXPY `1.4.1`, SCS `3.2.2` (plus `3.2.7.post2` attempted during compatibility probing); installed solvers include CLARABEL, ECOS, ECOS_BB, OSQP, SCIPY, SCS. `solve_Q_new(P)` and `get_measure(P)` were invoked unchanged on all five frozen A1-Q fixtures: `OR`, `AND`, `XOR`, `NOISY_XOR_0P1`, `ADDITIVE_LOGIT_SYNERGY_BETA4`.

**Qualification gates (all core gates true):**

| Gate | Result |
|---|---|
| Source hashes verified | PASS |
| Official solver executed all 5 fixtures | PASS |
| Constraints nonnegative / sum-to-one / X1Y and X2Y marginals within `<=1e-6` | PASS (max residual `7.2545e-10`) |
| Component identity `R+U1+U2+S = I_P(X1X2;Y)` within `<=1e-5` bits | PASS (max identity error `9.6103e-16` bits) |
| Explicit ECOS/CLARABEL cross-check optimal and objective matches official Q | PASS (objective diffs `<=1.2195e-8`) |
| Independent SciPy objective from official Q matches within `1e-4` | PASS (max diff `7.8661e-9`) |
| A1-Q oracle agreement within `1e-5` bits | **FAIL (expected; definition discrepancy preserved)** |
| Discrepancy reported, not repaired | PASS |

**Fixture results (official implemented definition):**

| Fixture | Official objective | `R` bits | `U_cond0` bits | `U_cond1` bits | `S` bits | Max `|official - A1-Q oracle|` bits |
|---|---:|---:|---:|---:|---:|---:|
| OR | 0.3465735889 | 0.3112781197 | 1.1963e-09 | 1.1963e-09 | 0.5000000023 | 0.2295739608 |
| AND | 0.3465735885 | 0.3112781173 | 2.1170e-09 | 2.1170e-09 | 0.5000000029 | 0.2295739615 |
| XOR | 1.1102e-16 | 1.0466e-09 | -1.19e-25 | -1.19e-25 | 0.9999999990 | 1.0466e-09 (agrees) |
| NOISY_XOR_0P1 | 1.1102e-16 | 1.0466e-09 | -1.19e-25 | -1.19e-25 | 0.5310044054 | 1.0466e-09 (agrees) |
| ADDITIVE_LOGIT_SYNERGY_BETA4 | 0.1211460887 | 0.1747768394 | 1.1456e-08 | 1.1456e-08 | 0.2602335004 | 0.1354799405 |

For comparison, the preserved A1-Q product-conditional oracle values were: OR/AND `R=0.08170417`, `U=0.22957396`, `S=0.27042604`; XOR `S=1.0`; noisy XOR `S=0.53100441`; ADDITIVE `R=0.03929690`, `U=0.13547995`, `S=0.12475356`. **Definition discrepancy (documented, not silently repaired):** official `synthetic/rus.py` builds `Q_x1x2[i] = cp.sum(Q) / |Y|` where `cp.sum(Q)` sums the list of per-`y` 2×2 `Q` variables elementwise, so its objective is `sum_y rel_entr(Q_y, mean_y Q_y)` under the marginal constraints `Q(X1,Y)=P(X1,Y)` and `Q(X2,Y)=P(X2,Y)`. The A1-Q independent oracle used a product-conditional maximum-entropy coupling interpretation. The two definitions agree on XOR/noisy-XOR but differ by ~0.2296 bits on OR/AND and ~0.1355 bits on ADDITIVE. The official output is authoritative only for the implemented official code; both are preserved and no artifact was overwritten. This discrepancy is an unresolved scientific choice for E1.

**SCS failure evidence:** SCS `3.2.7.post2` and `3.2.2` crash with `SIGILL` (`rc = -4`) on the official exponential-cone PID problem on this host; a trivial SCS quadratic test succeeds (`rc = 0`, optimal). Failure logs are preserved as `e0a_scs_official_problem_crash__v0001.log` and `e0a_scs_solver_crash_test__v0001.log`. Qualification uses the official default solver (ECOS) plus CLARABEL cross-check only.

**Public/private artifacts:** Public `receipts/A1E0_PID_QUALIFICATION_RECEIPT.json` SHA-256 `cf0a14ed48bf712ce9f894f77c3fc13f1f5554ac1a2ca1803618dafdccabaf73`; private `reference_v1/pid_qualification_private_v1.json` SHA-256 `d01a415adc44350fd1217af78a6977db4724807cc25fbd138d4000b74c37425b`. Formal logs `e0a_pid_qualification_formal_run__v0001.log` (failed pre-fix constraint-checking script, preserved) and `e0a_pid_qualification_formal_run__v0002.log` (pass); package-download/probe logs preserved under external `logs_v1/`.

## 2. Official LSMI Bounded Qualification (isolated `envs/lsmi_hydra`)

**Pinned source:** `GeWu-Lab/LSMI_Estimator` commit `13e4db2e033a3721d5ea7c0e31c540b3445a5532`; verified file hashes: `README.md` `abe6acd7...f9b`, `requirements.txt` `9d0a4137...093c`, `main_lsmi.py` `74218e5d...49431`, `entropy_estimation.py` `c82de686...576b`, `utils.py` `6dd7065c...ad4`, `gaussian_data.py` `3431a088...d3f5e`.

**Environment:** Python `3.11.4`, PyTorch `2.12.1`, NumPy `2.4.2`, `hydra-core==1.3.2` (real installed module path recorded), `no_import_stub=true`. The A1-Q import-only decorator stub is not used in formal E0 runs.

**Frozen protocol executed:** 5 regimes × `N_train in {64, 256}` × seeds `{0,1,2}` = 30 runs, fixed validation `N_val=256`; CPU single-thread, batch 32, deterministic loader (`shuffle=False`, `num_workers=0`), `embed_size=64`, 30 discriminator epochs, 30 entropy-estimator epochs. Official functions used unchanged; no clipping/post-hoc adjustment.

**Qualification gates (all 9 true):**

- source hashes verified; real Hydra dependency used; all 30 runs completed; all estimates/arrays finite.
- deterministic repeat (`OR`, `n64`, seed 0): max abs diff `0.0`.
- component identities/independent recomputation from saved pointwise official arrays: max identity diff `0.0`, max sum-identity error `0.0`.
- training convergence gate passed all 30 runs (final joint CE `<= initial joint CE - 0.01`; final unimodal mean CE `<= initial unimodal mean CE + 0.05`).
- entropy-estimator loss decreased on all runs (first-to-last recorded official loss).
- **negative components preserved:** 17 negative entries retained and counted (all on validation splits; e.g., XOR/noisy-XOR validation `R/U1/U2` near zero with sign variation); no clipping.

**Estimator-observation summary (seed mean ± SD, 3 seeds; descriptive only):**

| Regime | N | Train `R/U1/U2/S` | Val `R/U1/U2/S` | Joint CE (init→final) |
|---|---:|---|---|---:|
| OR | 64 | `0.2289±.0078 / .0185±.0320 / .0261±.0282 / .1112±.0393` | `0.2629±.0138 / .0163±.0184 / .0171±.0135 / .1078±.0495` | 0.687→0.308 |
| OR | 256 | `0.3205±.0094 / .0000±0 / .0578±.0351 / .3074±.0345` | `0.3392±.0106 / .0000±0 / .0178±.0247 / .3287±.0134` | 0.686→0.007 |
| AND | 64 | `0.2637±.0310 / .0248±.0232 / .0320±.0392 / .0330±.0381` | `0.1908±.0433 / .0326±.0205 / .0284±.0491 / .0462±.0560` | 0.714→0.340 |
| AND | 256 | `0.2724±.0925 / .1037±.0887 / .0426±.0738 / .2670±.0673` | `0.2701±.0943 / .0750±.0892 / .0581±.1005 / .2825±.0942` | 0.714→0.007 |
| XOR | 64 | `0.0043±.0075 / .0029±.0045 / .0101±.0172 / .1785±.0117` | `-.0047±.0081 / -.0038±.0041 / -.0115±.0223 / .1956±.0138` | 0.698→0.497 |
| XOR | 256 | `0.0021±.0037 / .0079±.0031 / .0038±.0038 / .6577±.0006` | `.0003±.0005 / -.0025±.0032 / -.0025±.0027 / .6756±.0054` | 0.697→0.022 |
| NOISY_XOR_0P1 | 64 | `0.0086±.0047 / .0046±.0080 / .0055±.0094 / .1401±.0060` | `-.0045±.0078 / -.0091±.0209 / -.0142±.0225 / .1472±.0375` | 0.704→0.534 |
| NOISY_XOR_0P1 | 256 | `0.0027±.0047 / .0038±.0033 / .0025±.0022 / .3691±.0614` | `-.0016±.0027 / .0024±.0091 / -.0031±.0027 / .3629±.0613` | 0.696→0.315 |
| ADDITIVE_BETA4 | 64 | `0.0990±.0251 / .0351±.0542 / .0165±.0285 / .0579±.0181` | `.0884±.0173 / .0007±.0012 / .0361±.0489 / .0613±.0287` | 0.696→0.485 |
| ADDITIVE_BETA4 | 256 | `0.1131±.0174 / .0000±0 / .0240±.0136 / .1781±.0276` | `.0948±.0152 / .0015±.0026 / .0446±.0577 / .1616±.0188` | 0.692→0.378 |

**Interpretation limit:** LSMI is a continuous discriminator-based sample decomposition; it is not an accuracy gate and is not equated with discrete PID synergy or A1-Q oracle values. Larger `N` strengthens XOR/noisy-XOR synergy and reduces unimodal/unique near-zero components; small-sample validation produces negative components that are retained. No threshold tuning occurred after freeze.

**Public/private artifacts:** Public `receipts/A1E0_LSMI_QUALIFICATION_RECEIPT.json` SHA-256 `2d88ec1ddef0377b9196c80eda5d0ee724bf6445a32ef43e38e0c09f8e1952da`; private `reference_v1/lsmi_qualification_private_v1.{json,npz}` hashes recorded in receipt (`private_results_sha256=5b857563...09b3`, `private_npz_sha256=70268664...4d67`). Formal log `e0a_lsmi_qualification_formal_run__v0001.log`; console output preserved as `e0a_lsmi_qualification_console__v0001.log`; env install/wheel logs preserved.

## 3. Conclusion

E0a reference qualification is **PASS** for the official implemented PID solver (ECOS/CLARABEL), official LSMI estimator, and component-identity/determinism evidence. Two non-negated findings must be carried into E1 review: (1) the official implemented PID objective differs from the A1-Q product-conditional oracle on OR/AND/ADDITIVE despite agreeing on XOR/noisy-XOR; (2) SCS cannot execute the official PID cone problem on this host and was not used. No package installed into shared environments; all installs were isolated external environments under `paper_a-a1e0/envs/`.
