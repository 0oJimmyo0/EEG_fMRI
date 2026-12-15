# S2D-FIT — Frozen ISRUC classifier matrix

**Status:** all 20 prescribed classifier candidates ran and were independently scored. The primary cache-derived comparison is **limited by nonconvergence**: every pretrained-CBraMod candidate and three of four random-CBraMod candidates emitted `ConvergenceWarning` at the fixed 250-iteration limit. No optimizer setting was changed and no candidate was dropped.

## Scope and protocol

This completes the ISRUC classifier matrix only. It does not change the negative S1 result, restart ERP CORE, or execute S3. ISRUC remains exploratory evidence from historical cached arrays: raw-source provenance, physical units, channel semantics, and raw-to-label alignment are unresolved. The validation cohort is not an independent test cohort.

The run used the sealed `S2D_ISRUC_CLASSIFICATION_CONFIG_V2.json` contract: 70 training participants / 60,340 epochs and 15 validation participants / 14,760 epochs, with 15 historical test participants locked. The feature families were pretrained CBraMod (1,200 dimensions), random CBraMod (1,200), log band power (30), log covariance (21), and concatenated band power plus covariance (51). All existing corrected-v3 CBraMod and audited-v2 conventional features, labels, groups, split, and extraction receipts were reused. No features were regenerated and no raw EEG was loaded.

Each arm was standardized using training participants only. The classifier was scikit-learn `LogisticRegression` 1.8.0 with SAGA, L2, balanced training class weights, seed 20261214, `max_iter=250`, `tol=0.001`, and C in `{0.01, 0.1, 1.0, 10.0}`. The validation selection rule was participant-macro balanced accuracy, with ties resolved toward smaller C. This matches the sealed configuration and the [scikit-learn 1.8.0 API](https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegression.html).

## Candidate results

Metrics are participant-macro validation balanced accuracy (BA), macro-F1 over true classes present for each participant, and participant-macro Cohen's kappa. Each confusion matrix in the machine-readable summary aggregates all 15 validation participants; participant-keyed metrics and predictions remain local.

| Feature family | C | BA | Macro-F1 | Kappa | Convergence warning | Iterations |
|---|---:|---:|---:|---:|---:|---:|
| Pretrained CBraMod | 0.01 | 0.650291 | 0.623172 | 0.559858 | yes | 250 |
| Pretrained CBraMod | 0.1 | 0.650358 | 0.623239 | 0.559961 | yes | 250 |
| Pretrained CBraMod | 1.0 | 0.650535 | 0.623414 | 0.560181 | yes | 250 |
| Pretrained CBraMod | 10.0 | 0.650460 | 0.623320 | 0.560050 | yes | 250 |
| Random CBraMod | 0.01 | 0.578806 | 0.542924 | 0.466055 | no | 111 |
| Random CBraMod | 0.1 | 0.580782 | 0.546533 | 0.468884 | yes | 250 |
| Random CBraMod | 1.0 | 0.578954 | 0.545198 | 0.465900 | yes | 250 |
| Random CBraMod | 10.0 | 0.578915 | 0.545133 | 0.465817 | yes | 250 |
| Band power | 0.01 | 0.624455 | 0.588300 | 0.536668 | no | 13 |
| Band power | 0.1 | 0.638093 | 0.600170 | 0.545484 | no | 52 |
| Band power | 1.0 | 0.636577 | 0.598281 | 0.543561 | no | 162 |
| Band power | 10.0 | 0.636458 | 0.598269 | 0.543570 | no | 95 |
| Covariance | 0.01 | 0.407979 | 0.347204 | 0.262735 | no | 10 |
| Covariance | 0.1 | 0.407054 | 0.347865 | 0.261944 | no | 11 |
| Covariance | 1.0 | 0.406834 | 0.348212 | 0.261293 | no | 11 |
| Covariance | 10.0 | 0.407019 | 0.348333 | 0.261440 | no | 11 |
| Band power + covariance | 0.01 | 0.651265 | 0.619475 | 0.572904 | no | 16 |
| Band power + covariance | 0.1 | 0.666537 | 0.632829 | 0.583694 | no | 58 |
| Band power + covariance | 1.0 | 0.666272 | 0.633178 | 0.581985 | no | 120 |
| Band power + covariance | 10.0 | 0.666573 | 0.633511 | 0.582398 | no | 110 |

The mechanical validation selections are: pretrained CBraMod `C=1.0`, random CBraMod `C=0.1`, band power `C=0.1`, covariance `C=0.01`, and band power plus covariance `C=10.0`. The selected pretrained and random candidates did not converge; therefore those selections are **not reliable hyperparameter choices**. Their validation scores are preserved as outputs of the prescribed run, but they do not support a defensible foundation-model versus conventional-model ranking. The conventional candidates all converged; their observed validation scores remain exploratory and cache-derived.

Seven of 20 candidates emitted convergence warnings: pretrained CBraMod 4/4, random CBraMod 3/4, and all conventional candidates 0/12. These warnings occurred at the sealed iteration cap. The experiment did not discard candidates, increase `max_iter`, change the solver/grid, or retry based on scores. This is a material methodological limitation, not evidence that the feature cache or implementation is defective.

## Verification and provenance

- The fresh production receipt reached `EXECUTION_COMPLETE`; its launch-time regression suite passed **58 tests**. The same full suite, `bash -n`, `py_compile`, and `git diff --check` also passed in the worktree before launch.
- Final public-artifact verification added three regression tests after a stale receipt checksum was discovered. All three now pass, verifying the exact aggregate hash, equality of all 20 candidates against the detailed summary, and locked-test/path privacy. The complete 58-test S2D suite and these three tests passed again after the correction.
- The production path bound the run to corrected-v3 CBraMod features and their exact extraction receipt, audited-v2 conventional features, the frozen split, and V2 classifier configuration. A post-run independent check confirmed every recorded input hash still matches the executed files.
- Independent metric replay recomputed all 20 candidates from saved predictions and authorized validation labels/groups. It verified 15 validation participants, 14,760 samples per confusion matrix, all confusion matrices, all metrics, and all five C selections. Maximum absolute metric discrepancy was `1.11e-16`, below the predeclared `1e-12` tolerance.
- The receipt and independent verification both state that locked-test data were not opened. No development cohort, ERP participants, or S3 data were accessed.
- Candidate-specific fit durations were not retained by the frozen runner. Only the aggregate Slurm runtime is available; per-candidate runtimes are not estimated after the fact.
- Official CBraMod source revision: `b9e961003214326972c567eff390e75b0287e32a`; checkpoint SHA-256: `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`. The extraction receipt records strict loading and checkpoint-value equality.
- Runtime: Python 3.11.5, scikit-learn 1.8.0, NumPy 2.4.2, SciPy 1.17.0, threadpoolctl 3.6.0. Package origins remain mixed in the existing project environment; no dependency or environment changes were made.
- The executed repository head was `86f183397e57ca34b9abed711dcf8bde29a68d7d`, with the launcher and regression-test changes identified by hashes in `S2D_FIT_RESULTS_SUMMARY.json`. Launch job: `15371977`.

The run used the original feature extraction and fit scripts. The launch wrapper first runs static checks, the complete synthetic regression suite, provenance/allowlist checks, and then the fit and independent scorer. The working Slurm script requested one CPU, but ACCRE allocated two; the time limit was therefore bounded to 4h50m so the worst-case allocation stayed below the remaining CPU budget. This behavior was observed and tested; see the repair ledger. Slurm's `--cpus-per-task` requests processors per task and its `--time` limits allocation duration ([official `sbatch` documentation](https://slurm.schedmd.com/sbatch.html)).

## Resource accounting

The completed job used two allocated CPUs for 5,850 seconds: **11,700 allocated CPU-seconds (3.25 CPU-hours)** and 5,850 elapsed job-seconds. GPU use was zero; new raw-data downloads were zero. Including the two failed or canceled classifier attempts after the user-provided refreshed baseline, the continuation used 11,814 allocated CPU-seconds and 5,907 elapsed seconds. The baseline was 6,036 allocated CPU-seconds and 4,508 elapsed job-seconds, so cumulative S2C/S2D accounting is **17,850 allocated CPU-seconds** and **10,415 elapsed seconds**, below the authorized ceilings of **42,036 CPU-seconds** and **40,508 elapsed seconds**. The measured S2C/S2D run trees total 2,707,840,285 bytes, below the 10-GiB limit.

The job was already running when this interrupted session resumed. Its technical preflight had passed before fitting, but the separate budget-monitor receipt was created after submission. This receipt-sequencing deviation is preserved in the public-safe audit summary and final private audit receipt; it is not represented as a pre-launch budget receipt.

## Decision

**Technical verification:** the 20-candidate run, input binding, participant coverage, locked-test guard, metric replay, and aggregate confusion matrices passed. **Convergence:** limited; seven candidates reached the iteration cap, including every pretrained-CBraMod candidate and the selected random-CBraMod candidate. **Scientific interpretation:** ISRUC evidence remains exploratory; the foundation-model comparison is unresolved because its selected fits did not converge. **Direct privileged-fMRI pilot decision:** this evidence is insufficient by itself to justify a new pilot. The S1 primary screen remains negative, ISRUC lineage and label alignment remain unresolved, ERP CORE failed its frozen retention gate, and the comparison's pretrained and random fits did not converge. A future request would need a separate scientific rationale and scoped review; S3 is not approved. S1 remains unchanged; S3 was not run.

## Artifacts

- Detailed aggregate results and candidate confusion matrices: [`S2D_FIT_RESULTS_SUMMARY.json`](icml_privileged/s2/S2D_FIT_RESULTS_SUMMARY.json)
- Expanded public aggregate (participant-macro spread, per-candidate convergence, class counts, and confusion matrices): [`S2D_FIT_AGGREGATE_RESULTS.json`](icml_privileged/s2/S2D_FIT_AGGREGATE_RESULTS.json)
- Public-safe audit summary: [`S2D_FIT_AUDIT_RECEIPT.json`](icml_privileged/s2/S2D_FIT_AUDIT_RECEIPT.json)
- Launch-time test summary: [`S2D_FIT_TEST_SUMMARY.txt`](icml_privileged/s2/S2D_FIT_TEST_SUMMARY.txt)
- Updated repair ledger: [`S2D_REPAIR_LEDGER.md`](icml_privileged/s2/S2D_REPAIR_LEDGER.md)

The public receipt omits absolute local paths; the exact environment path, participant-level metrics, saved predictions, arrays, Slurm logs, and full private receipt remain under `.work`.
