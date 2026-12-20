# A1-E1C C4 Gate D Agreement/Disagreement Matrix and Mechanism Qualification Report

**Date:** 2026-12-20  
**Base HEAD:** `acaf116df11f904b7211ff14ed2ae184316fc9c6`  
**Final Valid Pre-Score Freeze Receipt SHA-256:** `be73ff22deb09ade11197739426a08aa031ddf6c1d9823820aee1a49307bbd47`  
**C4 Public Receipt:** `acmmm/paper_a/receipts/A1E1C_GATE_D_RECEIPT.json` SHA-256 `1901d9c2fdce622e1e8c9fe79a465a66732de4f3b157fcd6e6663bc061de2210`  
**Gate D Technical Outcome:** **`GATE_D_DIAGNOSTIC_DISAGREEMENT_MATRIX_COMPLETE_PENDING_RESEARCHER_REVIEW`**  
**Gate D Scientifically Established by This Stage:** **`false`** — diagnostic disagreement/agreement values alone do not establish Gate D; researcher review and any prospective confirmation remain required. Historical Gate I outcome `GATE_I_DESCRIPTIVE_SCREENING_NOT_MET` is preserved; confirmation remains sealed/unacquired.

## 1. Matrix Scope, Units, and Estimand Definitions

C4 is a deterministic aggregation of frozen C1/C2/C3 public receipts plus preserved E1B public facts; it performs no new fitting, discretization, PID, LSMI, or assessment scoring. Both outcome roles (`source_assess` primary, `development_assess` secondary), all five frozen seeds, and the frozen resolution grid are reported; full numerical details are in `A1E1C_GATE_D_RECEIPT.json` and private mirror.

All information/risk interaction quantities are in **natural-log nats** with explicit `bits = nats/ln2` conversions in the receipt; no scale is forced or estimand equated. The 13 seed-varying matrix families are:

1. E1B full-role raw predictive `I` and micro-calibrated `I` (`R(selected_add)-R(int_erm)`).
2. C1 matched-support raw `E`, `I`, `D` and micro/group-macro calibrated `E`, `I`, `D` (identical `<=300`-row E1B EMAP subsets; `D=E-I=R(projected)-R(selected_add)`).
3. C3 representation-level official PID synergy `S` (mean over frozen `(2,2),(3,3),(4,4)` discretization grid per seed; per-resolution details in role views).
4. C3 held-out official LSMI synergy `S` (`source_assess`/`development_assess`; held-out semantics verified).

Deterministic construction values are reported per role separately and are not inflated by repeating across seeds: C2 empirical plug-in oracle `U/I/M`, C2 source-fitted predictive raw `I`, and C3 construction-level official PID `R/U/I_P/S`. No independent-speaker significance claims or p-values are made; one donor-connected speaker component per role; seed dispersion is readout-seed variability, not group uncertainty.

## 2. Role-Level Seed Summary and Agreement/Disagreement Results

Means across seeds 0–4 (nats; range/sign counts/Spearman rank details in receipt):

| Family | `source_assess` mean (range) | `source_assess` pos/neg seeds | `development_assess` mean (range) | `development_assess` pos/neg seeds |
|---|---:|---|---:|---|
| E1B full `I` raw | +0.00995 (-0.02096–0.04925) | 3/2 | +0.02526 (see receipt) | 3/2 |
| E1B full `I` micro-cal | +0.00094 (-0.03585–0.03852) | 3/2 | +0.01292 | 3/2 |
| C1 matched `E` raw | +0.05176 (0.02210–0.07588) | 5/0 | +0.03364 (0.01261–0.04850) | 5/0 |
| C1 matched `I` raw | -0.00067 (-0.03723–0.07950) | 2/3 | +0.04897 (-0.01734–0.10765) | 4/1 |
| C1 matched `D` raw | +0.05243 (-0.00361–0.07565) | 4/1 | -0.01533 (-0.06767–0.02994) | 3/2 |
| C1 matched `E` micro-cal | +0.05852 (0.02627–0.07583) | 5/0 | +0.04165 (0.02724–0.05843) | 5/0 |
| C1 matched `I` micro-cal | -0.00899 (-0.05085–0.06783) | 2/3 | +0.03643 (-0.00831–0.07783) | 4/1 |
| C1 matched `D` micro-cal | +0.06751 (0.00800–0.11332) | 5/0 | +0.00521 (-0.03187–0.03556) | 4/1 |
| C1 matched `E` gm-cal | +0.05951 (0.02719–0.07657) | 5/0 | +0.04273 (0.02851–0.05964) | 5/0 |
| C1 matched `I` gm-cal | -0.01105 (-0.05334–0.06452) | 2/3 | +0.03400 (-0.01021–0.07455) | 4/1 |
| C1 matched `D` gm-cal | +0.07056 (0.01205–0.11690) | 5/0 | +0.00874 (-0.02746–0.03872) | 4/1 |
| C3 representation PID `S` (seed-mean over grid) | +0.08850 (0.08237–0.09596) | 5/0 | +0.07124 (see receipt) | 5/0 |
| C3 held-out LSMI `S` | ~0.0 (-5.24e-16–5.59e-16) | 4/1 | ~-0.0 | 2/3 |

**Pairwise sign/rank facts (descriptive only):** On `source_assess`, C1 raw `I` vs raw `E` disagrees in seeds `{0,1,4}` (`++/--/+-/-+ = 2/0/0/3`; concordance `0.4`; Spearman `+0.9`), C1 raw `I` vs representation PID `S` disagrees in seeds `{0,1,4}` (`2/0/0/3`; concordance `0.4`; Spearman `-0.7`), while C1 raw `E` vs representation PID `S` is sign-agreeing in all 5 seeds (positive-positive 5/5). On `development_assess`, C1 raw `I` vs raw `E` is positive-positive 4/5, negative-positive 1/5 (concordance `0.8`; Spearman `+0.6`); matched `I` vs representation PID `S` concordance `0.8` (Spearman `-0.8`). E1B full-role `I` and C1 matched `I` both have seed sign flips; calibrated C1 `I` becomes negative-mean on `source_assess` (`-0.00899`/`-0.01105`) but positive-mean on `development_assess` (`+0.03643`/`+0.03400`), illustrating calibration/role sensitivity rather than a single stable interaction sign.

**Cross-role sign patterns:** E1B full `I`, C1 matched `E`, both calibrated `E` families, and representation PID `S` are positive-mean in both roles. C1 matched `I` raw/micro/group-macro, C1 matched `D` raw, and held-out LSMI `S` flip role-mean sign between `source_assess` and `development_assess`. Deterministic construction values are `C2 empirical oracle I ≈ 3.0e-08–6.4e-08` nats, `C2 source-fitted raw I = 0.019461`/`0.020943` nats, and construction PID `S = 0.266245`/`0.280359` nats on the two assessment roles.

## 3. Estimand Differences, Instability, and Representation Limitations

- **Construction vs representation:** Construction-level empirical PID `S ≈ 0.266–0.280` nats exceeds representation-level PID mean (`0.0885` assessment, `0.0712` development) and held-out LSMI `S ≈ 0`; empirical construction predictive `I` is effectively zero (`<0.005` threshold) despite deterministic 19-cell map, while regularized source-fitted C2 raw `I ≈ 0.0195–0.0209` becomes ~0 after boundary-limited temperature calibration. Representation PID increases with resolution (`2×2` 0.0386/0.0299, `3×3` 0.0893/0.0708, `4×4` 0.1375/0.1130 on source/development), is sign-stable across seeds/resolutions, but occupied triples range only `26–92` of `252` (finite-sample support limitation); construction occupied cells `19/36` exclude 17 cells/role.
- **Estimator instability:** C1 matched-support subsets vary across seeds (Jaccard `0.263–0.296` source; `0.179–0.237` development); C1 raw/calibrated `I` sign flips across seeds in both roles; E1B full `I` also flips. Official LSMI held-out `U1/U2` are negative in all 5 seeds (means `-1.48/-2.98` nats source, `-1.57/-1.37` development), `R` positive but drops from in-sample `1.378` to `0.308–1.006`; `S` is numerically zero under RUS adjustment with mixed signed-zero (4/1 and 2/3 positive/negative), while source_train in-sample `S=0.337` is positive. These are preserved negative/instability results, not clipped or tuned.
- **Matched-support/temperature limitations:** C1 matched-support values use `<=300`-row subsets, not full-role support. C2 source_select calibration for additive/saturated categorical predictors hits the lower temperature bound (`logT ≈ -3.0` for additive) and collapses calibrated predictive `I` to `~1e-13`. C3 PID representation uses source_train-only KMeans on frozen 512-D features and explicit small resolution grid; C3 LSMI uses official held-out scoring on overfit source_train discriminators (`source_select` joint CE `4.79–5.11` vs source_train `0.003–0.004`), with official uniform-prior log-score semantics and `MargKernel` density approximating entropy. None of these limitations is resolved by choosing a favoured diagnostic.

## 4. Predeclared Mechanism Rubric Outcomes

| Mechanism | Status | Evidence summary |
|---|---|---|
| **M1** privileged construction identity requirement | **UNRESOLVED** | All roles have zero deterministic map violations, complete class coverage, empirical saturated conditional entropy `0.0`; empirical additive oracle `I_emp` is positive but tiny (`3.0e-08–6.4e-08` nats), below frozen `0.005` nats rubric threshold, so rubric neither supports (`>0.005`) nor contradicts (`<=0`). |
| **M2** PID synergy distinct from predictive interaction utility | **UNRESOLVED** | Synthetic ADDITIVE control supports separation (`official PID S=0.260234` bits vs exact oracle predictive `I≈-1.1e-16` nats), but no real role-level pair among `{C1 raw matched I, C2 empirical oracle I, C3 representation PID S seed-mean, C3 LSMI S seed-mean}` has opposite signs with both magnitudes `>=0.005` nats (real-data disagreement falls below threshold or sign-same; e.g. assessment C1 raw `I=-0.00067` and rep PID `+0.0885` differ in sign but C1 magnitude <0.005). Distinctness remains established by synthetic control and estimand definitions, not by an automatic real-data support label here. |
| **M3** estimand disagreement on frozen roles | **SUPPORTED** | Seed-paired sign discordances occur on `source_assess` for C1 raw `I` vs raw `E` and vs representation PID `S` (seeds 0,1,4) and C1 raw `I` vs LSMI `S` (seeds 0,1,3,4), with role-level mean magnitude `>=0.005`; development also shows discordance/role flips. |
| **M4** estimator instability or representation limitation | **SUPPORTED** | C1 raw matched `I`, C3 representation PID seed-mean `S`? — specifically C1 raw `I` and LSMI `S` seed sign flips occur in both roles, construction/representation mean differences and LSMI held-out negative components/overfit persist; no sign stability across all named estimands. |
| **M5** model-selection consequence | **SUPPORTED** | Preserved E1B Gate I outcome is `GATE_I_DESCRIPTIVE_SCREENING_NOT_MET`; comparator selections vary across seeds (`selected_uni`: `unimodal_b/unimodal_a`; `selected_add`: `add_indep/add_joint/add_cap`); C1/C3 diagnostics show disagreement/instability. No post-hoc reselection or positive-control claim is made. |

*Note:* M4 wording in the above table is explanatory: the rubric’s actual satisfied trigger is seed sign flips for C1 raw matched `I` and LSMI `S` in both outcome roles (representation PID resolution/seed means are sign-stable positive); construction/representation differences are reported as representation-limitation evidence in §3.

## 5. Model-Selection Consequences (Descriptive; No New Selection)

- Preserved E1B Gate I criteria pass/fail map: C1 fail, C2 fail, C3 fail, C4 provenance/capacity pass, C5 fail; overall `GATE_I_DESCRIPTIVE_SCREENING_NOT_MET`.
- Frozen selected comparators vary by seed: `selected_uni = [unimodal_b, unimodal_a, unimodal_b, unimodal_a, unimodal_a]`; `selected_add = [add_indep, add_joint, add_cap, add_joint, add_joint]`.
- Best E1B nuisance shortcut remains `metadata_only_nuisance_9` (mean source_assess raw group-macro NLL `1.746536`); residualized sensitivity source_assess raw `I` by seed `[0.021842, 0.011134, 0.025673, 0.034566, -0.016965]`, mean `0.015250`, `4/5` positive; fixed unimodal-error primary supports `148` rows/`10` groups (`source_assess`) and `196`/`14` (`development_assess`), no suppression triggered.
- **Consequence:** different interaction diagnostics can disagree in sign/magnitude or be unstable across seeds/roles/calibration, so selecting a scientific claim or model post hoc from one diagnostic would not be justified; primary model selection remains frozen `source_select` rule and Gate I outcome is not changed. `gate_d_scientifically_established=false`; no independent-speaker significance claims; confirmation remains sealed.
