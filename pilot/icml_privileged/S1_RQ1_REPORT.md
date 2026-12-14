# S1 RQ1 — Training-only incremental predictability diagnostic

**Technical status: VERIFIED. Scientific decision: PAUSE.** This run tested held-out EEG-to-BOLD predictability in the 12-participant NeuroBOLT training cohort. It did not test whether fMRI supervision improves EEG-only downstream learning, and it is not a standalone novelty or neural-specificity result.

## Result and decision

On the prespecified primary contrast, adding frozen pretrained CBraMod features to band power plus covariance reduced participant-macro MSE by **0.75%** (0.963183 to 0.955942), below the 2% screening threshold. The paired difference was −0.007241 MSE (median −0.009636; interquartile range −0.021537 to 0.002423; participant-level range −0.034965 to 0.036115; 10,000-replicate participant-bootstrap 95% percentile interval −0.017506 to 0.003621). The augmented model improved MSE for **7 of 12** held-out participants, below the 9/12 criterion. Participant identities are omitted from the public aggregate. The primary practical screen therefore **failed**.

Aligned predictions were better than both within-scan timing controls for all 12 participants. The augmented model's common-support MSE was 0.971973; it was 1.084815 after the −30 TR shift and 1.067616 after the +30 TR shift. The aligned-minus-shift paired intervals were −0.158919 to −0.071245 and −0.131127 to −0.061477. The conventional band-power-plus-covariance model also degraded under both shifts, so this establishes timing-sensitive predictability in this cohort, not a pretrained-feature-specific effect.

Band power alone was stronger on participant-macro MSE than the prespecified band-power-plus-covariance comparator (0.936312 versus 0.963183). The augmented primary model also had higher MSE than band power alone (0.955942 versus 0.936312). Frozen pretrained CBraMod alone reached 0.933241 MSE, a small numerical improvement over band power alone, while its mean ROI correlation was lower (0.276131 versus 0.303747). These are linear-readout comparisons on the same OOF training cohort; they do not demonstrate downstream transfer.

**Recommendation: PAUSE before S2.** The data show temporally aligned EEG-to-BOLD prediction, but the prespecified practical gate for incremental pretrained-feature value was not met, and the covariance augmentation weakened the conventional comparator. Do not infer that fMRI supervision helps EEG-only tasks from this diagnostic. Any downstream pilot requires separate review and authorization.

## Protocol executed

- Dataset: NeuroBOLT revision `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`; training role only, 12 participants, 15 scans, 8,505 aligned windows; release-direct DiFuMo-64 targets. No development or locked-test signal, feature, or target arrays were opened. No checkpoint was loaded.
- Reused P0 band-power, pretrained/random CBraMod, and pretrained LaBraM features after verifying their sealed source, model identity, frame and trigger alignment, shape, and finiteness. No verified covariance cache existed.
- Extracted covariance only for the authorized training scans. EEG followed the P0 upstream path: event-preserving resampling to 200 Hz, 0.5-Hz high-pass, inclusive-trigger 16-second epoch extraction and centering, then four chronological 4-second bins. In each bin, Ledoit–Wolf covariance was estimated over 800 time points and 26 channels in microvolts. A symmetric eigendecomposition applied the prespecified relative eigenvalue floor (`1e-12`) and matrix logarithm; row-major upper-triangle vectorization used `sqrt(2)` scaling for off-diagonal entries. Each window produced 1,404 features. The transformation is a project-matched conventional control, not an author-provided model replication.
- Four fixed participant-grouped outer folds held out each of the 12 training participants once (nine fit and three held-out participants per fold); the folds held out 4, 4, 4, and 3 scans. Within each outer fit, three participant-grouped inner folds selected ridge regularization using participant-macro complete-scan MSE. The same 11-value normalized-alpha grid was used across ridge families. Feature scaling and target centering were fit on the corresponding training fold only. Effective scikit-learn alpha was normalized alpha times the number of fit windows.
- Scoring used complete held-out scans, then averaged scans within participant and participants equally for the primary statistic. Timing controls evaluated the same fitted models with source features shifted by ±30 TR (±63 seconds), without wraparound. Aligned and shifted metrics used the common 507 target frames per scan (indices 30 through 536). This evaluation-time shift is not equivalent to separately acquired condition-matched recordings.
- The user stated that the accidental earlier display of historical P0 metrics did not inform S1 choices. This disclosure is retained in the sealed configuration; no outcome metrics were used to choose the S1 protocol.

## Full-scan results

Participant-macro metrics are primary. Scan-averaged MSE and Pearson r are shown separately so unequal scan counts per participant do not get mistaken for participant-macro aggregation. Pearson r is averaged over the 64 ROI correlations after complete-scan scoring. R² evaluation uses each held-out scan's own ROI mean; training-reference R² uses the outer-training ROI mean.

| Model | Participant MSE | Scan MSE | Participant RMSE | Participant r | R² eval mean | R² train mean | Prediction variance / target variance | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training mean | 1.003008 | 1.003360 | 1.001499 | 0.000000 | −0.000065 | 0.000000 | 0.0000 | −0.000352 |
| Band power + ridge | 0.936312 | 0.937850 | 0.966793 | 0.303747 | 0.066080 | 0.066143 | 0.0772 | 0.006517 |
| Covariance + ridge | 0.972578 | 0.978981 | 0.985681 | 0.260771 | 0.030097 | 0.030160 | 0.0246 | −0.015162 |
| Band power + covariance + ridge | 0.963183 | 0.966122 | 0.981080 | 0.303693 | 0.039479 | 0.039542 | 0.0275 | −0.004375 |
| Frozen pretrained CBraMod + ridge | 0.933241 | 0.934524 | 0.965573 | 0.276131 | 0.069230 | 0.069291 | 0.0541 | −0.005326 |
| Frozen random CBraMod + ridge | 0.960863 | 0.962532 | 0.980026 | 0.204070 | 0.041814 | 0.041877 | 0.0367 | −0.007189 |
| Frozen pretrained LaBraM + ridge | 0.941166 | 0.944368 | 0.969780 | 0.256958 | 0.061399 | 0.061461 | 0.0395 | −0.009574 |
| Band power + covariance + pretrained CBraMod + ridge | 0.955942 | 0.957320 | 0.977336 | 0.303263 | 0.046647 | 0.046710 | 0.0398 | 0.001805 |
| Band power + covariance + random CBraMod + ridge | 0.961203 | 0.963515 | 0.979969 | 0.285742 | 0.041414 | 0.041477 | 0.0359 | −0.003479 |
| Band power + covariance + pretrained LaBraM + ridge | 0.957880 | 0.960046 | 0.978250 | 0.301118 | 0.044723 | 0.044787 | 0.0368 | −0.006912 |

The variance ratio is the existing complete-scan metric's global variance across the frame-by-ROI prediction matrix divided by the same target variance. No ROI was constant in the ridge predictions. The predictions are nevertheless strongly shrunk in amplitude; no numeric collapse threshold was prespecified, so the ratio is reported descriptively rather than classified.

## Timing-control results

| Model and source/target relation | Common-support MSE | Mean ROI r | R² eval mean | R² train mean |
|---|---:|---:|---:|---:|
| Band power + covariance, aligned | 0.979885 | 0.310618 | 0.039234 | 0.039840 |
| Pretrained CBraMod fusion, aligned | 0.971973 | 0.310994 | 0.046943 | 0.047543 |
| Band power + covariance, −30 TR | 1.068981 | −0.006433 | −0.047172 | −0.046506 |
| Pretrained CBraMod fusion, −30 TR | 1.084815 | −0.004666 | −0.062563 | −0.061886 |
| Band power + covariance, +30 TR | 1.054006 | 0.035364 | −0.032740 | −0.032084 |
| Pretrained CBraMod fusion, +30 TR | 1.067616 | 0.035031 | −0.046019 | −0.045354 |

On the same shifted samples, pretrained fusion had higher MSE than the conventional band-power-plus-covariance readout at both offsets. Shifts preserve much of the run state and autocorrelation and cannot distinguish neural correspondence from every shared nuisance.

## Selection and verification

All four outer folds and all 10 model families completed. Selected normalized alpha for the primary conventional and augmented models was 100, 100, 100, and 10 across the four folds. The complete 11-point inner validation curves for all models and folds are included in `S1_RESULTS_SUMMARY.json`; no outer-fold result selected the protocol or model.

The final experiment run passed 28 synthetic/regression tests and the independent result verifier. After report and tracker updates, the complete S1 suite was freshly rerun with 32 tests passing, including the four public-summary tests; the independent result verifier remains the run-time evidence. That verifier recomputed 40 complete-scan aggregate metric sets from the saved OOF predictions and independently compared 90 aligned/shifted predictions from the two prespecified primary ridge arms against scikit-learn Ridge (`solver="cholesky"`). The synthetic suite tested Ledoit–Wolf against an independent NumPy formula, log covariance against SciPy, symmetry/positive definiteness, channel permutation, dimensionality, constant inputs, production preprocessing parity, participant guards, import provenance, nested selection, and shift boundary behavior. The verifier covered all 15 OOF scans and rejected development/test predictions. Four additional tests passed for the sanitized public-summary exporter.

The production smoke exposed and repaired an import-path collision before any signal arrays were read. Two subsequent smoke-manifest field-name mismatches were caught before the corresponding full extraction stages. Later checks caught a metric-record mismatch in the independent verifier and an output-namespace collision; failed artifacts were preserved under `.work`. Regression tests were added for each confirmed issue. The final experiment used a fresh config and covariance namespace; the unverified earlier evaluation was not overwritten or reused.

## Runtime, storage, and provenance

- Final Slurm allocation: eight CPU cores, 8 minutes 34 seconds, peak RSS 2,926,820 KiB. Total requested Slurm allocation across failed attempts and the final run was 1,579 seconds (26 minutes 19 seconds), within the four-hour cap. GPU use was zero, as S1 requires.
- All S1 run outputs and preserved attempts occupied 254,763,851 bytes (about 243 MiB), below the 2-GiB cap. No packages, checkpoints, or datasets were installed or downloaded.
- Final covariance namespace: `.work/runs/s1-rq1-v1/covariance-v1-repair5`; final result namespace: `.work/runs/s1-rq1-v1/evaluation-v2`. The 15-scan covariance cache and private OOF predictions remain local. Public artifacts include only aggregates, checksums, configurations, tests, and code.
- Sealed configuration SHA-256: `2889ac7f078c19a583ebbd1db733f27d013f1d1e8fcb00682df2966e39e3cc4c`. This hash matches the config sidecar, run-time audit receipt, execution receipt, covariance manifest, and aggregate summary. The audit receipt and covariance manifest hashes are in `S1_RESULTS_SUMMARY.json` and `S1_EXECUTION_RECEIPT.json`.
- The immutable config records 451 seconds for one failed allocation; Slurm accounting records 454 seconds. The authoritative aggregate above uses `sacct` elapsed values (1,579 seconds total). This three-second transcription difference does not affect the approved budget or experiment.
- Skills were applied manually from the installed `.agents/skills/` instructions: `source-driven-development`, `systematic-debugging`, and `verification-before-completion`. The skill-lock entries and installed files were already verified during S0R; no skill files were changed.

## Limitations

This is cross-validated BOLD prediction within one dataset's training participants, not independent-cohort evidence. The same 12 people supply all outer folds; there is no development or final test evaluation here. The frozen features are linear-readout probes, not exact reproductions of CBraMod or LaBraM downstream tasks. The controls do not establish that temporal correspondence is necessary relative to separately recorded but state-matched fMRI. Motion and physiological nuisance controls were unavailable in this stage. The result does not establish benefit from fMRI as training-time supervision, preserve EEG-native task utility, or support an ICML novelty claim.

## Artifacts

- `S1_CONFIG_V1.json` and its SHA-256 sidecar: sealed protocol.
- `S1_RESULTS_SUMMARY.json`: sanitized aggregate metrics, participant-level difference summaries without identifiers, and fold-selection curves.
- `S1_COVARIANCE_PROVENANCE.json`: public-safe extraction provenance.
- `S1_AUDIT_RECEIPT.json` and `S1_EXECUTION_RECEIPT.json`: source/config/test and execution evidence.
- `S1_REPAIR_LEDGER.md`: failures, corrections, tests, and artifact invalidations.
- `make_s1_public_summary.py` and `test_s1_public_summary.py`: reproducible sanitized export and privacy checks.
- `S1_TEST_LOG.txt`, `S1_REPORT_GENERATION_TEST_LOG.txt`, and `S1_FINAL_VERIFICATION_TEST_LOG.txt`: original and fresh passing test output.

Private source-level manifests, per-scan feature arrays, OOF predictions and logs remain under `.work` and are not committed.
