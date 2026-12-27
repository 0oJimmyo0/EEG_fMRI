# PB-P1B Implementation Audit and Technical Recovery Record

**Scope:** existing PB-P1B only; all 1000 frozen systems preserved unchanged; CPU only; no PB-P1C/P2, datasets, GPU, installs, or JEPA training.

- Frozen protocol SHA-256: `dc8dd664bb9066242fb10dcdbe235fb88f5858a2540894214297bfc615f47bdf`; expected base remote HEAD at audit start: `d4e626d00dee95c37965a06e872206300bddc512`.
- Implementation audit independent receipt: **VERIFIED** (7/7 checks, failures=0).
- Frozen-output independent verifier receipt: **VERIFIED** (24/24 checks, failures=0).

## 1. Counts and nested consumer audit

- Private systems: `1000` JSON files (expected 1000), missing `0`, extra `0`; no missing/duplicate records (`0`).
- Totals: `2600` system-m cells; `31200` A–L fits; `2400` dynamic-control fits; `14400` restarts; `6000` lambda-grid entries — all exactly match expected `2600 / 31200 / 2400 / 14400 / 6000`.
- Nested public audit: `24` DSA tag-m groups (expected 24) and `60` lambda entries (expected 60); nested errors `0`. Aggregation retries: `15539022` failed (`KeyError '2'` on m=2 DSA lookup, preserved), `15539034` failed (`KeyError 'metrics'` missing powered/direct/delay_block tag extraction, preserved), `15539284` completed successfully after guarded tag extraction fix. Reporting/checker nested consumers audited: report row builder selects DSA tag and lambda arm/lambda keys with guards; independent verifier reconstructs nested tag means and lambda means (`nested_dsa_mean_ok=True`).

## 2. Condition-10 population defect (erratum v1)

See `PB_P1B_ERRATUM_V1.md` and `pbp1b/CMJ_PBP1B_ERRATUM_V1.json`. `Gamma_perm` is strictly positive (`b_perm` min/max `0.015550/0.126674`); formula direct check max error `2.665e-15`. Correct population operator fixes observation-noise attenuation and per-feature standardization: `A_h^{pop,corr}=(1/(1+sigma^2)) D O Gamma_perm O^T D^{-1}`. Frozen outputs preserve the wrong zero-population convention; exact affected inventory and `0.09` CPU-h minimal correction estimate are documented. H interpretation: independent shuffle under condition-10 is still uniform composition -> estimates same `Gamma_perm` as G in expectation, not zero-temporal-covariance control.

## 3. SOBI whitening audit (erratum v1)

Correct convention `W=P_y^{-1} V_y Pi^T S V_x^T P_x` verified: synthetic nonidentity whitening frozen W error `15.74` vs corrected `4.009e-09`; corrected eval relative error `1.49e-10`; diagonal identity error `4.818e-14`; tautology check passed. Frozen method L implementation omits `P_x`, `P_y^{-1}` and uses unwhitened signs. Affected arm L only (all 2600 cells); minimal measured correction estimate `1.1381` CPU-h; no rescoring performed. Resolved nonconvergence note: Jacobi hit 100 sweeps on `153` entries (`75` unique systems); orthogonality max `5.274e-14`.

## 4. DSA determinant branches, restart selection, convergence, delay block

- 2400 DSA-style control fits / 14400 restart records checked; bad count `0`; determinant +/- branch coverage exact `True`; each restart determinant ±1 within `1e-8`, orthogonality error ≤`1e-10`; selected objective equals minimum restart; tie rule verified (tie cases `0`).
- Selected reasons `{'max_iters': 2389, 'rel_loss_window10': 11}`; restart reasons `{'max_iters': 13888, 'rel_loss_window10': 512}`; selected gradient inf min/median/max `[0.00010184973610163905, 0.004418226520708933, 0.08911803039336408]`; count gradient<=1e-8 `0` (convergence limited by max_iters/loss-plateau; not gradient tolerance).
- Analytic Cayley gradient finite-difference relative error `0.000` (<=1e-5). Delay-block row ordering `[x_t;x_{t-1}]→[x_{t+1};x_t]` verified: set `True`, exact matrix delay errors `{'1': 7.972189575156108e-11, '2': 1.2892353851157168e-10, '4': 1.6615159248445366e-10, '8': 1.36878064438406e-10}`, production VAR test errors `{'1': 0.009408527078218291, '2': 0.00998082503487445, '4': 0.013058049285374185, '8': 0.013117052816070923}`.

## 5. Zero-norm, retrieval ties, NaNs, rank/degeneracy

- Full tie/zero audit over `1000` systems: `1000` expected; zero-norm rows `0`; near-zero ≤1e-8 `0`; ≤1e-6 `0`; NaN/Inf prediction `0`, similarity `0`; exact diag tie rows/pairs `0/0`; near ties (1e-12/1e-8) rows `0`/`0`; negative/zero top margins `36240939`/`0`; min prediction norm `0.001739`; min top margin `-1.708156`; max recall recompute difference vs frozen `0.0`.
- Frozen 31200 arm rows: NaN/Inf `0`; singular rows `4700` (`0.1506`); rank/nullity variants `{'rank=256,nullity=0': 24700, 'rank=64,nullity=192': 2900, 'rank=576,nullity=0': 1800, 'rank=32,nullity=224': 600, 'rank=128,nullity=128': 600, 'rank=96,nullity=480': 300, 'rank=384,nullity=192': 300}`; finite condition numbers `26500` (min/med/max `[5.15646270413896, 1720.6229549500163, 992603479.4107041]`); smallest singular min/med/max `[4.2207501039584405e-23, 0.0011975244648368486, 0.692132694998857]`; spectral min gap min/med/max `[8.63649098822028e-05, 0.001796427800487832, 0.009641551526047787]`; spectral tie true count `0`. No metric values changed.

## 6. Bootstrap RNG and independent reconstruction

- Frozen verifier status `VERIFIED` with `24/24` checks; aggregate/CSV/paired-difference/bootstrap reconstruction: `{'comparisons': ['G-E', 'G-D', 'G-F', 'G-B', 'G-K', 'G-L'], 'bootstrap_draws': 10000, 'bad_count': 0, 'bad': []}`.
- Bootstrap convention: 10000 paired resamples, deterministic SeedSequence `[20261227, cid, m, metric_index, comparison_index]`; independent reconstruction in frozen verifier passed as above.

## 7. Material defect disposition (stop before corrected rescoring)

- **Confirmed material scoring defects:** L all conditions/m; J and population diagnostics on condition 10. Exact affected artifact inventory in `PB_P1B_ERRATUM_V1.md` / `CMJ_PBP1B_ERRATUM_V1.json`. Combined minimal correction cost estimate: `1.2281` CPU core-hours.
- No frozen outputs, protocol, public results or CSV were overwritten; no corrected full-grid rescoring was started. Await explicit researcher authorization to rescore affected cells only under versioned erratum.

## 7b. Other implementation/reporting/verification findings

- Aggregation consumers: fixed earlier nested tag extraction (`KeyError '2'`/`KeyError 'metrics'`) and later DSA convergence-summary key mapping (`selected_*` vs selected record keys). Re-aggregation from frozen private files populated 144 previously-None convergence summary fields; CSV byte-identical; score summaries unchanged; frozen v1 public artifacts preserved privately with SHA-256.
- JSON boolean serializer `clean_json_obj` checked `int` before `bool`, writing frozen booleans as 0/1; fixed ordering after audit without rewriting frozen files (numeric semantics unaffected).
- Independent verifier attempt 1 (job 15539591) failed DSA iterative replay tolerance on one restart and crashed on selected-key mapping; attempt 2 (15539676) passed DSA replay but crashed on None convergence-summary fields; both logs/sacct preserved; checker bugs fixed without tolerance relaxation; final attempt 15539699 result in `CMJ_PBP1B_INDEPENDENT_VERIFICATION_RECEIPT.json`.
- DSA convergence limitation: selected gradient inf min `0.0001018` > 1e-8 (zero selected grads <=1e-8); stopping by max_iters/loss plateau; records consistent. SOBI Jacobi 100-sweep nonconvergence on 153 system-m entries (75 unique systems) recorded. Negative top margins are normal rank>1 outcomes (not ties); zero top margins zero.

## 8. Job/resource ledger (all attempts)

| Job | Kind | Tasks | State | Elapsed s | CPU core-h |
|---|---|---:|---|---:|---:|
| 15538646 | profile_failed_attempt | 1 | FAILED | 67 | 0.01861 |
| 15538720 | profile | 1 | COMPLETED | 154 | 0.04278 |
| 15538744 | main_grid | 50 | COMPLETED | 9585 | 2.66250 |
| 15539022 | aggregate_failed_attempt1 | 1 | FAILED | 12 | 0.00333 |
| 15539034 | aggregate_failed_attempt2 | 1 | FAILED | 13 | 0.00361 |
| 15539284 | aggregate | 1 | COMPLETED | 37 | 0.01028 |
| 15539520 | audit_tiezero | 50 | COMPLETED | 7992 | 2.22000 |
| 15539591 | independent_verify_failed_attempt1 | 1 | FAILED | 455 | 0.12639 |
| 15539676 | independent_verify_failed_attempt2 | 1 | FAILED | 106 | 0.02944 |
| 15539699 | independent_verify | 1 | COMPLETED | 122 | 0.03389 |
| local-cpu | local_audit_and_dev_conservative | None | COMPLETED_LOCAL_CONSERVATIVE | None | 0.33333 |

- Resource totals: CPU `5.48417` / 40 core-h; GPU `0.0`; new private bytes `71446173` / 4e9; public additions bytes `5490717` / 2e7; reference source bytes `18658939` / 1e8. Failed jobs preserved and counted.

