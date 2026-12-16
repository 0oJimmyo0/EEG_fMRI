# ICML M0 — research feasibility report

**Decision: do not advance GCPRA as a distinct method claim.** The latest research-questions document added a closer result, *When to Align, When to Predict*, which already analyzes CCA-like alignment and RRR-like prediction under partial signal recovery and correlated nuisance. In our corrected synthetic study, GCPRA improves over pooled OOF shrinkage in the stable and partial/private regimes, but it gives no consistent benefit under group rotation and nuisance reversal. At equal total pair budgets, more training groups help direct regression in the group-rotation setting, but the effect is regime-dependent and is not specific to GCPRA. The work supports a focused research question about group diversity and transfer risk; it does not support the proposed mechanism's general advantage or novelty.

## Scope and safeguards

- Synced to and reviewed latest `origin/main`, `1687315fa0915e1af2b63407634fe545f874b111`; read `pilot/ICML_RESEARCH_POSITIONING.md` and the new `pilot/ICML_RESEARCH_QUESTIONS.md`.
- CPU only, synthetic arrays only. No real data, NeuroBOLT features, development targets, GPU, or locked/test participants were accessed.
- Existing ICME files and verified artifacts were not changed. M0 output is isolated under `pilot/icml_m0/`.
- Python 3.11.4, NumPy 2.4.2, SciPy 1.17.0. Code and config SHA-256 values, row counts, scope flags, and runtime are in `pilot/icml_m0/results_v3_verified/run_metadata.json`.

## Literature and theoretical result

The novelty audit now includes the latest-main additions and their author code where available. The strongest overlap is *When to Align, When to Predict*: a spiked model with modality-specific and correlated nuisance, CCA-like alignment versus truncated-RRR-like cross-prediction, full/partial recovery conditions, direction asymmetry, and a small labeled-sample diagnostic. Its unit is pooled sample-level signal-subspace recovery; M0's possible distinction is unseen-environment prediction risk and how a fixed total pair budget should be spread across independent groups. The source audit finds substantial additional overlap with GCPA directional correction, cross-fitted stacking/shrinkage, Group DRO/maximin, and existing partial-view identifiability work. UniEFS, NeuroSync-Bench, EEG-FM-Bench, and UBM also make broad EEG-fMRI/EEG-FM application claims crowded. See [novelty audit](ICML_NOVELTY_AUDIT.md).

The exact diagonal-gate squared-error identity is derived in [the theory analysis](ICML_THEORETICAL_ANALYSIS.md). It is elementary expansion under common training-mean centering, a fixed orthonormal target basis, and complete-sample MSE. I corrected one objective point there: mean-plus-worst **absolute group MSE** is not in general equivalent to mean gain minus a worst-group penalty on negative gains, because the baseline mean risk differs by group. No new theorem or finite-sample guarantee is claimed. An exact orthogonal counterexample confirms that within-group linear CKA can be 1 while a directed map fails in another group.

## Prespecified synthetic design

See [config v3](icml_m0/config_v3.json), the [runner](icml_m0/run_synthetic.py), and the [artifact index](icml_m0/README.md). Four regimes use ten fixed seeds, four independent held-out environments with 128 observations each, and a factorial calibration budget:

| Total training pairs | Training groups | Pairs/group |
|---:|---:|---:|
| 256 | 4 | 64 |
| 256 | 8 | 32 |
| 1,024 | 4 | 256 |
| 1,024 | 8 | 128 |

All arms at a given scenario and seed reuse identical held-out observations, independent random streams, and the same per-group transformation seeds. The first four training groups have consistent transform seeds in the 4- and 8-group arms. The regression suite tests identical held-out arrays across group-count arms. This corrected v3 design replaces the invalid paired group-count output from v2.

Source and target dimensions are eight. Shared dimensions are four in `stable_shared`, two in `partial_private`, four in `group_rotation`, and four in `nuisance_sign_reversal`. Each scenario also has fixed target-private noise scales (0.5, 1.0, 0.5, 0.4 respectively), measurement noise SD 0.35, and independently generated group-level latent samples. In `group_rotation`, each environment has independent orthogonal source and target transforms. In `nuisance_sign_reversal`, the shared signal has coefficient 0.45 and a source-visible nuisance has target coefficient +2 in every training environment and −2 in held-out environments.

The nine arms are ridge; source-PCA (rank 4) then ridge; rank-4 truncated-coefficient ridge (a reduced-rank comparator, not a reproduction of every RRR estimator); linear CCA; orthogonal Procrustes; pooled scalar shrinkage of ridge predictions fit to leave-one-training-group-out predictions; group-robust ridge minimizing mean plus 0.5 times worst training-group MSE; the fixed-target-coordinate diagonal GCPRA gate fit to the same OOF predictions; and an oracle conditional-mean predictor using hidden simulator state. The oracle is an information ceiling, not a learned baseline. Regularization/ranks are fixed, not extensively tuned; direct GCPA is not included because the reviewed official GCPA implementation is designed for shared-space retrieval and lacks a directly matched fixed-target regression protocol here.

Primary metrics are mean and worst held-out-group MSE/RMSE. R² and flattened within-group Pearson r are secondary. Each group is scored over its complete 128-row array, then results are averaged across the four held-out groups. Pearson is explicitly undefined for constant predictions. Paired 95% t intervals are descriptive intervals across ten simulator seeds, not population inference; no multiplicity correction is applied.

## Results

Each MSE cell below is mean held-out-group MSE / worst held-out-group MSE, averaged over ten seeds. Full results for all methods and secondary metrics are in `aggregate_results.csv`; raw per-seed rows and both paired comparison tables are included in the verified output directory.

| Scenario | Total pairs | Groups / pairs per group | Ridge | Pooled OOF shrinkage | Group-robust ridge | GCPRA | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stable shared | 256 | 4 / 64 | .443 / .467 | .443 / .466 | .446 / .469 | **.438 / .460** | .372 |
| Stable shared | 256 | 8 / 32 | .445 / .465 | .445 / .464 | .451 / .471 | **.441 / .462** | .372 |
| Stable shared | 1,024 | 4 / 256 | .434 / .458 | .434 / .457 | .435 / .459 | **.433 / .455** | .372 |
| Stable shared | 1,024 | 8 / 128 | .434 / .456 | .434 / .456 | .435 / .458 | **.432 / .454** | .372 |
| Partial/private | 256 | 4 / 64 | 1.190 / 1.254 | 1.184 / 1.249 | 1.195 / 1.260 | **1.161 / 1.223** | 1.118 |
| Partial/private | 256 | 8 / 32 | 1.195 / 1.255 | 1.187 / 1.248 | 1.206 / 1.266 | **1.167 / 1.225** | 1.118 |
| Partial/private | 1,024 | 4 / 256 | 1.158 / 1.216 | 1.157 / 1.215 | 1.160 / 1.217 | **1.151 / 1.211** | 1.118 |
| Partial/private | 1,024 | 8 / 128 | 1.158 / 1.217 | 1.158 / 1.217 | 1.163 / 1.221 | **1.153 / 1.212** | 1.118 |
| Group rotation | 256 | 4 / 64 | 1.015 / 1.156 | **.883 / .927** | 1.004 / 1.135 | .891 / .951 | .371 |
| Group rotation | 256 | 8 / 32 |  .950 / 1.050 | **.880 / .928** | .943 / 1.048 | .884 / .951 | .371 |
| Group rotation | 1,024 | 4 / 256 | .996 / 1.121 | **.884 / .927** | .984 / 1.106 | .887 / .943 | .371 |
| Group rotation | 1,024 | 8 / 128 | .934 / 1.043 | **.880 / .931** | .925 / 1.025 | .886 / .945 | .371 |
| Nuisance reversal | 256 | 4 / 64 | 2.192 / 2.464 | **2.152 / 2.419** | 2.156 / 2.422 | 2.160 / 2.427 | .283 |
| Nuisance reversal | 256 | 8 / 32 | 2.188 / 2.449 | 2.148 / 2.405 | 2.159 / 2.416 | **2.146 / 2.402** | .283 |
| Nuisance reversal | 1,024 | 4 / 256 | 2.164 / 2.432 | **2.155 / 2.422** | 2.164 / 2.432 | 2.161 / 2.428 | .283 |
| Nuisance reversal | 1,024 | 8 / 128 | 2.182 / 2.449 | 2.173 / 2.439 | 2.178 / 2.447 | **2.172 / 2.437** | .283 |

### Does GCPRA add value beyond ordinary shrinkage?

The paired difference is GCPRA MSE minus pooled OOF shrinkage MSE; negative favors the gate.

| Regime | 256 pairs, G=4 / G=8 | 1,024 pairs, G=4 / G=8 |
|---|---:|---:|
| Stable shared | −.0052 [−.0068, −.0035] / −.0040 [−.0056, −.0024] | −.0014 [−.0018, −.0009] / −.0015 [−.0021, −.0010] |
| Partial/private | −.0225 [−.0253, −.0196] / −.0197 [−.0266, −.0128] | −.0057 [−.0070, −.0045] / −.0048 [−.0061, −.0035] |
| Group rotation | +.0080 [−.0029, +.0188] / +.0033 [−.0039, +.0105] | +.0031 [−.0038, +.0099] / +.0059 [−.0012, +.0129] |
| Nuisance reversal | +.0075 [−.0110, +.0260] / −.0021 [−.0284, +.0243] | +.0060 [+.0027, +.0093] / −.0016 [−.0134, +.0101] |

The gate improves in the specified stable/partial regimes, with the partial/private gain shrinking at the larger pair budget. It does not improve the rotation regime relative to pooled shrinkage; paired intervals include zero and only 3–4 of 10 seeds favor GCPRA. Under nuisance reversal, it is worse in the 4-group arms (at 1,024 pairs the paired interval excludes zero) and inconclusive in the 8-group arms. That failure matters because within-training-group OOF reliability cannot warn about a nuisance relationship that reverses only after deployment.

### Does group diversity beat more pairs per group at equal budget?

The group-count contrast is MSE for 8 groups minus MSE for 4 groups at the same total training pairs, paired on identical held-out observations. For GCPRA, the mean contrasts (95% seed intervals) at 256 and 1,024 pairs respectively are:

| Regime | 256 pairs | 1,024 pairs |
|---|---:|---:|
| Stable shared | +.0032 [+.0004, +.0060] | −.0007 [−.0017, +.0003] |
| Partial/private | +.0055 [−.0028, +.0138] | +.0014 [−.0016, +.0043] |
| Group rotation | −.0075 [−.0200, +.0051] | −.0004 [−.0088, +.0080] |
| Nuisance reversal | −.0134 [−.0939, +.0671] | +.0103 [−.0061, +.0266] |

No GCPRA group-count interval is consistently separated from zero. Across direct ridge, rank-truncated ridge, CCA, and group-robust ridge, 8 groups do reduce risk substantially in the group-rotation regime at both budgets: e.g., ridge changes by −.0654 [−.1138, −.0171] at 256 pairs and −.0622 [−.1004, −.0240] at 1,024. In nuisance reversal at 1,024 pairs, more groups sharing the same training nuisance relationship slightly worsen several standard methods. These are simulator-specific effects, not general guarantees; the 10-seed intervals are unadjusted and serve as feasibility diagnostics.

This provides a useful falsification: independent groups help a direct predictor when they expose variation in the mapping, but adding groups that all share the same spurious relationship does not ensure transfer. The GCPRA gate is not the source of the rotation benefit; pooled ridge/CCA/RRR also improve. That distinction narrows the potentially useful question toward group allocation and environmental coverage, not a novel reliability gate.

## Verification and repair ledger

`python -m unittest pilot.icml_m0.test_synthetic -v` passes 11 tests. They cover the diagonal-gate risk identity, hand-computed metrics, an exact geometry/map counterexample, deterministic shapes, fixed held-out environments across group-count arms, finite predictions, an independent augmented least-squares ridge reference, explicit undefined Pearson, robust-ridge penalty-scale matching, and paired comparison calculations.

The final run produced 1,440 raw method rows, 144 aggregates, 64 GCPRA paired comparisons, and 72 equal-budget group-count comparisons in 84.1 seconds. Output metadata confirms the code/config hashes, CPU-only execution, and no real or locked data access.

| Finding | Root cause | Correction / disposition |
|---|---|---|
| Early runs emitted NaN Pearson | Correlation is undefined for constant predictions | Preserve undefined as blank/`None`; regression test passes. Initial run retained and marked invalid. |
| Early group-robust ridge was over-regularized | Penalty was not rescaled when switching from sum loss to average group risk | Apply α/N; failing objective test now passes. Initial comparison retained and marked invalid. |
| First equal-budget group-count run used different held-out environments | One RNG stream generated training groups before test groups, so changing training-group count changed test arrays | Added failing held-out identity test, keyed separate group/split streams, fixed 128 test rows per group, and reran all 1,440 rows. The earlier v2 paired comparison is retained but invalid; only v3 is accepted. |

## Decision

**M0 does not support GCPRA as a meaningful general-purpose advantage over standard methods.** The partial/private gain is measurable in this particular simulation, but it is a coordinatewise cross-fitted shrinkage effect, has close prior-work overlap, and does not transfer to the mapping-shift stress case. The group-diversity effect under rotations is stronger, yet it is obtained by ordinary ridge/CCA/RRR and is not specific to the proposed mechanism. The nuisance experiment also shows that more paired groups cannot identify a shift absent from calibration environments.

The next research question worth considering is: *At a fixed paired-observation budget, how does independent environment coverage alter the estimation and generalization of cross-modal predictors, and when can calibration data identify that an observed correlation is non-transferable?* Before any next stage, require (i) a formal estimand that distinguishes number of groups from within-group sample count, (ii) a precise difference from *When to Align, When to Predict* and established group generalization/allocation work, (iii) stronger tuned standard baselines, and (iv) a simulator with independent variation of group count, within-group autocorrelation, nuisance correlation, and shift severity. This M0 report does not authorize real-data analysis or later experiments.
