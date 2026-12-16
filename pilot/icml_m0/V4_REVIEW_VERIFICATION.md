# M0 v4 correction — verified in review sandbox

Exact Git blobs reconstructed from connector source and verified before execution: runner 12f26edc832f76e89f9193ba7bb7006b86b466d7, config a073cd3066d1f32cc3f65a7741bd4409a98ca178, tests 55fa70bf1a7164eb469a5e5626d3bd3938fa4ea0. Runtime Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0 (differs from original v3 runtime). CPU only, no real data or locked participants. All 14 tests passed (0.239 s); full v4 run completed in 20.1424 s, 1600 unique raw rows, 160 aggregates, 80 paired comparisons, 80 group-count comparisons. Independent pandas aggregation max error 8.88e-16, paired mean max 1.94e-16, win counts match; finite primary metrics and correct runner/config SHA verified. All 96 unaffected aggregate rows' six mean metrics matched v3 at 8 decimals (canonical sorted fingerprint FNV1a32 e7098cca). Original 11-test claims are historical v3. Targeted red-green penalty regression failed old q=3 coefficients (max discrepancy .41084814), passed corrected q=1/3/8; centering and independent per-coordinate calibration tests passed.

See [rounded key mean-MSE cells](v4_review_mean_mse.csv). Pooled diagonal is lower than GCPRA in all eight stable/private cells; it explains scalar-to-diagonal gain. Rotation and nuisance results remain mixed; no general advantage. Nuisance reversal GCPRA sometimes improves over diagonal but not consistently over scalar; no rescue claim. GCPRA remains discontinued. CCA full-rank whitening/recoloring is equivalent to OLS up to floors, rank-truncated coefficient is not exact RRR, oracle uses latent hidden state, fixed hyperparameters and simulation-only results. No new scientific proposal or real data evaluation.

Full result bundle generated in reviewer sandbox, not copied in full to GitHub through text-only connector. User has downloadable ZIP, SHA256 8a868605703737cb05c381ddfddf734afef304ca63be558e927eb73a0f7861ac. This repository stores compact key summary and exact provenance, not all 1600 raw rows of v4; reproduce/sync full results on cluster if desired (different numerical stack may yield tiny differences). File SHA256 values for sandbox v4:
- runner: b69e84eea73d486aa1189631fd90edc7e8d0446842e6807b8b799bc71b89bafb
- config / config.json: c21376e220dff9c85738a42724b05d566cd977ec622ac87144cd924c2871825f
- aggregate_results.csv: fb3ae52231ce3dcf0b538075ffb4b1d1408886ca4a4518ce01e1ccd49788a38e
- group_count_comparisons.csv: 98c67b71d72c56396495f075305286375ee095247ab82aa099eab2d7a65f6c72
- paired_comparisons.csv: e709598975987c636cd527d78ee8b5e6a76ea21eabc4a9c59d201e8d351779dd
- raw_results.csv: a48e26ee57919c002683f5089b5f8da220092f1d7e2a003c687b792669e138b1
- run_metadata.json: af6d5ddfadad6a597652eed5b43a3b623669ed379bfd04a69e5780d9cc917300

Review evidence closes the identified numerical defects and matched-control check for this exact runner/config, not a claim about all repository scripts, ACCRE runtime, or scientific novelty. Preserve historical artifacts; PR remains draft. No further synthetic exploration required.
