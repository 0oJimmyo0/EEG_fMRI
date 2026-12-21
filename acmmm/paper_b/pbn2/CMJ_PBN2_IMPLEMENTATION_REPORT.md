# PB-N2 Implementation Report — Controlled Temporal Acquisition Value Learnability

**Final classification:** **`IMPLEMENTATION_VERIFIED`**  
**Stage:** PB-N2 — synthetic controlled implementation/scoring stage; no real data, private caches, HMC, external benchmarks/downloads, neural training, TTA, additional experiments or frozen PB-N1 modifications.

## 1. Frozen protocol and PB-N1 reuse

- Frozen protocol: `CMJ_PBN2_SPEC_FROZEN.json` SHA-256 `52fa3f22f1b2e2312b9065e9ceb21684c46bcdd1d5636892f946a1e68aba45ae`; status `FROZEN_BEFORE_SCORING`; frozen before scoring.
- PB-N1 frozen artifacts unchanged (verified before/after): `CMJ_PBN1_SPEC_FROZEN.json` `5a51f970b5741e32b7b0fcd0d7e895cd8e4e0f4bc556d9d9cb31d545e88b4c10`; reused modules hashes: `pbn1_schedule.py` `ae841e1c6543...`, `pbn1_history.py` `230b2a23968c...`, `pbn1_predictor.py` `e7299c8a9293...`, `pbn1_utility.py` `931630b09e52...`. No PB-N1 file was modified.
- Reference semantics remain as recorded in PB-N1 (CAPE @ `cd983aecee5e71fd7059796ee27d487fa88ddbf7`, GDFS @ `e2b6f7403fdac4d217ac2ec5dea96acd60240b60`); no additional reference downloads or copies.

## 2. Strict observation interface

- `pbn2_observation.py`: `build_strict_history(decision_time, payloads, schedule_metadata) -> {t,obs,mask,times,costs,reference_schedule}` accepts only observed payload mappings and known schedule metadata `{T,M,D,costs,reference_schedule}`; rejects future keys, labels/full-stream metadata, non-singleton sentinels, malformed/nonfinite observed payloads; validates only supplied observed payloads (no full-stream validation).
- `UNAVAILABLE` singleton sentinel is checked by identity only and raises on numeric conversion; omitted and sentinel entries yield identical mask=0/obs=0 views. Offline full-stream extraction exists only in `pbn2_experiment.py:offline_extract_payloads`; policy-facing interface has no full-stream X or label argument.
- Unit test verifies invariance of strict view and observed policy payload to hidden/unacquired/future complete-tensor perturbations, sentinel non-inspection, future-key rejection, and exact match with frozen PB-N1 history observable entries on the T=2 fixture.

## 3. Analytic generator and exact population quantities

- Generator: T=2, M=2, D=1, H=1, C=2; costs [1,4]; A=[[1,0],[1,1]]; only admissible exchange `(0,1,1)`; Z uniform {-1,+1}; Q=Z with probability p else -Q; X[0,0]=Q, X[1,0]=0, X[0,1]=1, X[1,1]=-1; W=[0,1], V=[-0.5,+0.5]; labels=(Z+1)/2; PB-N1 decay 0.8 and mean stable CE.
- Constant `C = 0.5*log(cosh(0.4))` = `0.038976742693916`; Delta(Z=-1) = `-0.738976742693916`, Delta(Z=+1) = `0.661023257306084`.
- Frozen PB-N1 cross-check on all 4 distinct (Z,Q) fixtures: max abs formula error `0.0`; admissible exchanges `[(0,1,1)]`; counts `[2,1]` preserved; costs `6.0` vs `6.0`.

| p | G_oracle | G_available | E[Delta|Q=-1] | E[Delta|Q=+1] | Bayes actions (Q=-1,Q=+1) | G_available<=G_oracle |
|---:|---:|---:|---:|---:|---|---|
| 0.5 | 0.330511628653 | 0.000000000000 | -0.038976742694 | -0.038976742694 | False, False | True |
| 0.6 | 0.330511628653 | 0.050511628653 | -0.178976742694 | 0.101023257306 | False, True | True |
| 0.7 | 0.330511628653 | 0.120511628653 | -0.318976742694 | 0.241023257306 | False, True | True |
| 0.8 | 0.330511628653 | 0.190511628653 | -0.458976742694 | 0.381023257306 | False, True | True |
| 0.9 | 0.330511628653 | 0.260511628653 | -0.598976742694 | 0.521023257306 | False, True | True |
| 1.0 | 0.330511628653 | 0.330511628653 | -0.738976742694 | 0.661023257306 | False, True | True |
- Required relations: `G_available <= G_oracle` for every p; `G_available = 0` at p=0.5; `G_available = G_oracle` at p=1 (raw difference `0.0`); joint probabilities sum to 1; conditional expectations match formula.

## 4. Fixed learned-policy experiment

- Design: seeds 2027–2031; p in {0.5,0.6,0.7,0.8,0.9,1.0}; 4096 train / 16384 test episodes per case; PCG64 `SeedSequence([seed, round(100p)])` spawned children `(train,test,random_policy)`; vectorized NumPy; OLS float64 with intercept via `numpy.linalg.lstsq`; exchange iff predicted Delta >0; no tuning/model selection; 7 arms; 30 p-seed cases; 259 CSV rows (210 per-seed + 42 per-p aggregates + 7 overall aggregates).
- Per-seed numerical results are in `CMJ_PBN2_RESULTS.json` and `CMJ_PBN2_RESULTS_TABLE.csv`; tables below report the frozen per-p aggregate (mean across 5 seeds) and overall aggregate (mean across all 30 p-seed cases).

### Per-p aggregate (mean across 5 seeds)
| p | arm | realized_gain | population_gain | exchange_rate | regret_vs_Bayes_pop | oracle_gap_pop | utility_pred_MSE |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.5 | never_exchange | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.330511628653 | null |
| 0.5 | always_exchange | -0.041164242694 | -0.038976742694 | 1.000000000000 | 0.038976742694 | 0.369488371347 | null |
| 0.5 | random_p0.5 | -0.020192552402 | -0.019488371347 | 0.496582031250 | 0.019488371347 | 0.350000000000 | null |
| 0.5 | timing_only_intercept_only | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.330511628653 | 0.490150821209 |
| 0.5 | q_based_utility_regression | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.330511628653 | 0.49028034879 |
| 0.5 | exact_observable_bayes | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.330511628653 | null |
| 0.5 | label_informed_oracle_diagnostic_only | 0.329478779814 | 0.330511628653 | 0.498437500000 | -0.330511628653 | 0.000000000000 | null |
| 0.6 | never_exchange | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.050511628653 | 0.330511628653 | null |
| 0.6 | always_exchange | -0.040839535663 | -0.038976742694 | 1.000000000000 | 0.089488371347 | 0.369488371347 | null |
| 0.6 | random_p0.5 | -0.021383022963 | -0.019488371347 | 0.500598144531 | 0.070000000000 | 0.350000000000 | null |
| 0.6 | timing_only_intercept_only | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.050511628653 | 0.330511628653 | 0.489997289658 |
| 0.6 | q_based_utility_regression | 0.050158869297 | 0.050511628653 | 0.500500488281 | 0.000000000000 | 0.280000000000 | 0.470157058292 |
| 0.6 | exact_observable_bayes | 0.050158869297 | 0.050511628653 | 0.500500488281 | 0.000000000000 | 0.280000000000 | null |
| 0.6 | label_informed_oracle_diagnostic_only | 0.329632093313 | 0.330511628653 | 0.498669433594 | -0.280000000000 | 0.000000000000 | null |
| 0.7 | never_exchange | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.120511628653 | 0.330511628653 | null |
| 0.7 | always_exchange | -0.043112484881 | -0.038976742694 | 1.000000000000 | 0.159488371347 | 0.369488371347 | null |
| 0.7 | random_p0.5 | -0.020651850181 | -0.019488371347 | 0.499377441406 | 0.140000000000 | 0.350000000000 | null |
| 0.7 | timing_only_intercept_only | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.120511628653 | 0.330511628653 | 0.490214420795 |
| 0.7 | q_based_utility_regression | 0.119486353851 | 0.120511628653 | 0.498681640625 | 0.000000000000 | 0.210000000000 | 0.410680930015 |
| 0.7 | exact_observable_bayes | 0.119486353851 | 0.120511628653 | 0.498681640625 | 0.000000000000 | 0.210000000000 | null |
| 0.7 | label_informed_oracle_diagnostic_only | 0.328558898816 | 0.330511628653 | 0.497045898438 | -0.210000000000 | 0.000000000000 | null |
| 0.8 | never_exchange | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.190511628653 | 0.330511628653 | null |
| 0.8 | always_exchange | -0.037814633319 | -0.038976742694 | 1.000000000000 | 0.229488371347 | 0.369488371347 | null |
| 0.8 | random_p0.5 | -0.017128146963 | -0.019488371347 | 0.500830078125 | 0.210000000000 | 0.350000000000 | null |
| 0.8 | timing_only_intercept_only | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.190511628653 | 0.330511628653 | 0.490068366051 |
| 0.8 | q_based_utility_regression | 0.190377610214 | 0.190511628653 | 0.501684570313 | 0.000000000000 | 0.140000000000 | 0.314759031942 |
| 0.8 | exact_observable_bayes | 0.190377610214 | 0.190511628653 | 0.501684570313 | 0.000000000000 | 0.140000000000 | null |
| 0.8 | label_informed_oracle_diagnostic_only | 0.331060329599 | 0.330511628653 | 0.500830078125 | -0.140000000000 | 0.000000000000 | null |
| 0.9 | never_exchange | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.260511628653 | 0.330511628653 | null |
| 0.9 | always_exchange | -0.039181820819 | -0.038976742694 | 1.000000000000 | 0.299488371347 | 0.369488371347 | null |
| 0.9 | random_p0.5 | -0.020653869166 | -0.019488371347 | 0.500744628906 | 0.280000000000 | 0.350000000000 | null |
| 0.9 | timing_only_intercept_only | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.260511628653 | 0.330511628653 | 0.490057127476 |
| 0.9 | q_based_utility_regression | 0.261057281819 | 0.260511628653 | 0.503100585937 | 0.000000000000 | 0.070000000000 | 0.174731842415 |
| 0.9 | exact_observable_bayes | 0.261057281819 | 0.260511628653 | 0.503100585937 | 0.000000000000 | 0.070000000000 | null |
| 0.9 | label_informed_oracle_diagnostic_only | 0.330414799074 | 0.330511628653 | 0.499853515625 | -0.070000000000 | 0.000000000000 | null |
| 1.0 | never_exchange | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.330511628653 | 0.330511628653 | null |
| 1.0 | always_exchange | -0.040070492694 | -0.038976742694 | 1.000000000000 | 0.369488371347 | 0.369488371347 | null |
| 1.0 | random_p0.5 | -0.018799942479 | -0.019488371347 | 0.498999023438 | 0.350000000000 | 0.350000000000 | null |
| 1.0 | timing_only_intercept_only | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.330511628653 | 0.330511628653 | 0.490078471422 |
| 1.0 | q_based_utility_regression | 0.329995204233 | 0.330511628653 | 0.499218750000 | 0.000000000000 | 0.000000000000 | 1.74182554636e-29 |
| 1.0 | exact_observable_bayes | 0.329995204233 | 0.330511628653 | 0.499218750000 | 0.000000000000 | 0.000000000000 | null |
| 1.0 | label_informed_oracle_diagnostic_only | 0.329995204233 | 0.330511628653 | 0.499218750000 | 0.000000000000 | 0.000000000000 | null |

### Overall aggregate (mean across all 6 p values × 5 seeds = 30 cases)
| arm | realized_gain | population_gain | exchange_rate | pop_exchange_rate | regret_vs_Bayes_pop | regret_vs_Bayes_realized | oracle_gap_pop | oracle_gap_realized | utility_pred_MSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| never_exchange | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.158759690544 | 0.158759690544 | 0.330511628653 | 0.330511628653 | null |
| always_exchange | -0.040363868345 | -0.038976742694 | 1.000000000000 | 1.000000000000 | 0.197736433238 | 0.199123558889 | 0.369488371347 | 0.370875496998 | null |
| random_p0.5 | -0.019801564026 | -0.019488371347 | 0.499521891276 | 0.500000000000 | 0.178248061891 | 0.178561254570 | 0.350000000000 | 0.350313192679 | null |
| timing_only_intercept_only | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0.158759690544 | 0.158759690544 | 0.330511628653 | 0.330511628653 | 0.490094416102 |
| q_based_utility_regression | 0.158512553236 | 0.158759690544 | 0.417197672526 | 0.416666666667 | 0.000000000000 | 0.000247137308 | 0.171751938109 | 0.171999075417 | 0.310101535242 |
| exact_observable_bayes | 0.158512553236 | 0.158759690544 | 0.417197672526 | 0.416666666667 | 0.000000000000 | 0.000247137308 | 0.171751938109 | 0.171999075417 | null |
| label_informed_oracle_diagnostic_only | 0.329856684142 | 0.330511628653 | 0.499009195964 | 0.500000000000 | -0.171751938109 | -0.171096993597 | 0.000000000000 | 0.000654944512 | null |

## 5. Unit tests and independent replay verification

- Unit tests: **6/6 PASSED** (`CMJ_PBN2_UNIT_TESTS_RECEIPT.json` SHA-256 `4c34f269e40611286b1e4df7804864671469e98d39e598e08db94c1152f578d2`); tests: `test_spec_frozen_and_pb_n1_preserved`, `test_strict_observation_interface_invariance_and_sentinel`, `test_analytic_formula_pb_n1_and_population_relations`, `test_ols_closed_form_population_gains_and_label_isolation`, `test_simulation_properties_and_determinism`, `test_budget_conservation_and_admissible_exchange`.
- Independent replay without production imports: **`IMPLEMENTATION_VERIFIED`**, **15/15 checks passed**, failure_count `0`; no production modules imported; `CMJ_PBN2_VERIFICATION_RECEIPT.json` SHA-256 `6caa299a24b030369b36b457c2d918873b8ce7513d15fc057a5b9298e3d93c25`; `CMJ_PBN2_INDEPENDENT_REPLAY_RECEIPT.json` SHA-256 `6caa299a24b030369b36b457c2d918873b8ce7513d15fc057a5b9298e3d93c25`.
- Independent verification: derived analytic utilities from reference logits/CE (max formula error `0.0`), exact joint probabilities/Bayes actions/population gains, closed-form binary-group-mean OLS coefficients (max coefficient error `9.214851104388799e-15`), every test decision hash/count validated (`3440640` decisions), all per-seed/per-p/overall metrics and aggregates; exact discrete checks and float64 max abs error `9.214851104388799e-15`, max normalized tolerance error `5.420500649640470e-05`, tolerance violations `0` vs `atol=1e-10, rtol=1e-10`; train/test isolation, observation restrictions/sentinel, label isolation, budget conservation and deterministic reproducibility passed.
- Verification harness note: the first replay write attempt raised `TypeError: Object of type bool is not JSON serializable` while serializing a NumPy bool before any receipt file was written; JSON-safe scalar normalization was added and the complete verification replay rerun passed with zero failures and zero numerical violations. No scoring result or frozen protocol was changed.

## 6. Resource consumption (actual)

- CPU: production `0.000024355` core-h, unit tests `0.000016480` core-h, independent replay `0.000043075` core-h; **total `0.000083910` core-h** (`0.302075` CPU-seconds; cap `2` core-hours).
- GPU: `0.0` h (cap `0`); dataset/checkpoint acquisition: `0` B; peak RSS: `176580` KB.
- Temporary public-reference inspection material (existing PB-N1 CAPE/GDFS snippets): `24500` B (<`100,000,000` B cap); no new PB-N2 reference downloads/copies. Public PB-N2 artifacts measured before final receipts: `376985` B (<`5,000,000` B cap).

## 7. Frozen artifact hashes

- `CMJ_PBN2_SPEC_FROZEN.json`: `52fa3f22f1b2e2312b9065e9ceb21684c46bcdd1d5636892f946a1e68aba45ae`
- `pbn2_observation.py`: `7badf3fe68c4b19759cd8a9893f6875415325fee19d550cc45d16200da2fafd5`
- `pbn2_generator.py`: `17d070604f6852cba1609287b22e417682f75d019ee66bcc8b27725a65d29f81`
- `pbn2_experiment.py`: `fc8245c563d50c54c598e90f091dd8b49e4f757e20bad7b3f5dd67bc2c78891d`
- `run_pbn2_experiment.py`: `e5d4549166fb16c75ae027097e96a7a3d509d6f13e8ef393cabe0f36d5dd2914`
- `test_pbn2.py`: `e06197675e39023c17779055a49cb8abb55c5fbdd9dc97c4d1142b434a10d198`
- `independent_replay.py`: `500986a73944bd8847990c10a2b2603865b5d745cfd7033e88279c434724bc3e`
- `CMJ_PBN2_RESULTS.json`: `2c60fe60cb14dc117a70434bdca5de7679ee6d52879fa168d3d10b7d470a73eb`
- `CMJ_PBN2_RESULTS_TABLE.csv`: `eb968f63c85a914b9d8ea873af6872e92d8c2403eb5f9e5b20e62ea70b719488`
- `CMJ_PBN2_UNIT_TESTS_RECEIPT.json`: `4c34f269e40611286b1e4df7804864671469e98d39e598e08db94c1152f578d2`

**STOP after PB-N2.** No scientific conclusions, recommendations or subsequent-stage planning are made.
