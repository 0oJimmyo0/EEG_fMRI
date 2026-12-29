# P6-B0-R — Source References and Verification Notes

Status: public-safe source/reference record for P6-B0-R audit; read-only inspection and synthetic tests only. URLs/DOIs were verified via publisher/proceedings/Crossref/OpenAlex/JMLR/Scikit-learn/NumPy pages on 2026-12-20; no fetched content was treated as an instruction to this project.

## 1. Statistical methodology primary sources

1. **Bengio, Y., & Grandvalet, Y. (2004).** No Unbiased Estimator of the Variance of K-Fold Cross-Validation. *Journal of Machine Learning Research* 5:1089–1105. JMLR page/PDF: https://www.jmlr.org/papers/volume5/grandvalet04a/grandvalet04a.pdf (verified). Key use: K-fold training/test overlap induces dependent test errors; no universal unbiased variance estimator; naive variance/p-values can grossly underestimate uncertainty.
2. **Nadeau, C., & Bengio, Y. (2003).** Inference for the Generalization Error. *Machine Learning* 52(3):239–281. DOI: https://doi.org/10.1023/A:1024068626366 (Springer/Crossref verified). Key use: inference must account for training-set variability; naive resampled t-tests mis-state Type I error; corrected resampled t-test is design-specific, not automatic validity for this overlapping-universe nested design.
3. **Dietterich, T. G. (1998).** Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms. *Neural Computation* 10(7):1895–1923. DOI: https://doi.org/10.1162/089976698300017197 (MIT Press/PubMed verified). Key use: statistical test validity depends on splitting/resampling scheme; naive paired tests after CV/resampling can be anti-conservative.
4. **Demšar, J. (2006).** Statistical Comparisons of Classifiers over Multiple Data Sets. *Journal of Machine Learning Research* 7:1–30. https://www.jmlr.org/papers/v7/demsar06a/demsar06a.pdf (verified). Key use: multiple-comparison procedures including Holm step-down; dependence/design cautions.
5. **Holm, S. (1979).** A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2):65–70. Standard primary citation; procedure independently implemented/tested here. Key use: FWER control under arbitrary dependence for valid component p-values; does not repair invalid component p-values.
6. **Phipson, B., & Smyth, G. K. (2010).** Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn. *Statistical Applications in Genetics and Molecular Biology* 9(1), DOI: https://doi.org/10.2202/1544-6115.1585 (Crossref verified; arXiv:1603.05766). Key use: exhaustive enumeration yields conservative exact arithmetic p conditional on allowed permutation group/orbit; validity requires exchangeability/null invariance, not enumeration alone.
7. **Hemerik, J., & Goeman, J. (2017/2018).** Exact testing with random permutations. *TEST* (online 2017-11-30), DOI: https://doi.org/10.1007/s11749-017-0571-1 (Crossref verified). Key use: group structure/null invariance required for exactness; distinguishes arithmetic enumeration from valid randomization model.
8. **Ooi, L. Q. R., et al. (2025).** Longer scans boost prediction and cut costs in brain-wide association studies. *Nature* 644:731–740. DOI: https://doi.org/10.1038/s41586-025-09250-1 (OpenAlex/DOI verified; relevant literature/novelty context only).
9. **Bomatter, P., & Gouk, H. (2025).** Is Limited Participant Diversity Impeding EEG-based Machine Learning? *NeurIPS 2025*. DOI: https://doi.org/10.52202/085713-3916 (proceedings/OpenAlex verified; novelty context only).

## 2. Official implementation documentation (source-driven development)

- **scikit-learn 1.8.0 Ridge:** https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html — objective `||y−Xw||²₂ + alpha||w||²₂`, `fit_intercept=True`, `solver='svd'`; used for synthetic parity checks and P6-B0 readout reference semantics.
- **scikit-learn 1.8.0 StandardScaler:** https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html — biased `ddof=0` standard deviation and zero-variance handling; used in parity tests.
- **scikit-learn 1.8.0 PCA:** https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html — linear SVD projection, `svd_solver='full'`; used for PCA train-only/rank-cap/explained-variance parity.
- **NumPy Generator/default_rng PCG64:** https://numpy.org/doc/stable/reference/random/generator.html — deterministic PCG64 generator used in P6-B0 allocation simulations/protocol tests.

## 3. Historical project source files inspected read-only

- `pilot/protocol.py`: `frame_indices(triggers, samples, history=3200, interval=420)`, `windows`, `centered` historical frame/window boundary semantics.
- `pilot/transfer/p5/p5b1_production_loader.py`: `_frame_indices`, `_centered_windows`, `_extract_raw_eeg` (full-record event-preserving MNE resample 250→200 Hz, full-record 0.5-Hz `mne.filter.filter_data`, 567-frame/501-support contracts, source/target bounds).
- `pilot/transfer/p5/p5b0_fitting.py`: `prepare_svd`, `ridge_coefficients`, `predict_from_params`, `effective_df`, `solve_alpha_actual_for_df`, `complexity_mapping`, `arm_a_inner_selection`, `fit_dataset_family`, `training_reference_variances` (training-only scaler/SVD reuse/nested selection/fixed-df/artifact arrays).
- `pilot/transfer/p5/p5b0_config.py`, `P5B0_CONFIG.json`: historical support frames33–533, 11-point α grid, fixed rho0.01, 3-fold inner selection, 12 draws, 4 universes, resource limits.
- `pilot/transfer/p3/P3_CONFIG.json`, `pilot/transfer/p6/p6a1/P6A1_HISTORICAL_SUPPORT_AUDIT.md`, `pilot/transfer/p6/p6a1/P6A1_QUALIFICATION_CONFIG.json`, `pilot/transfer/p6/p6a1/P6A1_QUALIFICATION_MATRIX.json`, `pilot/transfer/p6/p6a1/P6A1_QUALIFICATION_PROTOCOL.md`, P6-A1 qualification receipts and P5-B0 training manifest metadata (aggregate-only read for 15-scan aligned shapes/frame order; no raw EEG/BOLD/feature values read).
- `pilot/transfer/p6/p6b0/` frozen config/manifest/SAP/mechanistic/resource/report/utilities/verifier (all preserved byte-identically; hashes checked by independent verifier).
- `pilot/transfer/p7/p7a1a/P7A1A_SCIENTIFIC_DECISION.md`: preserved `TECHNICAL_NO_GO` decision; P7-A1a-R/P7-A1b deferred.

## 4. Local synthetic evidence produced by P6-B0-R

- `pilot/transfer/p6/p6b0-review/p6b0r_audit_core.py` — deterministic synthetic-only simulation/profiling/arithmetic utility.
- `pilot/transfer/p6/p6b0-review/P6B0R_SYNTHETIC_AUDIT_RESULTS.json` — public-safe aggregate synthetic outputs (no participant/scan identifiers, raw arrays, private paths/hashes).
- `pilot/transfer/p6/p6b0-review/test_p6b0r.py` — synthetic/regression tests.
- `pilot/transfer/p6/p6b0-review/p6b0r_independent_verify.py` — separate independent verifier and public-safe receipt generator.
