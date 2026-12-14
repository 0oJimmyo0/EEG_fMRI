# Claim-to-evidence matrix

All metrics/protocols are proposals; do not treat as frozen until a separate protocol review.

| Claim candidate | Estimand / primary comparison | Required controls and datasets | Falsifier / current status |
|---|---|---|---|
| Independent pretrained neural encoders share functional geometry (RQ1) | Held-out bidirectional same-run retrieval and directed representation prediction; calibrated local/global geometry secondary | CineBrain development; qualified native EEG+fMRI pair; random and conventional features, shared Brain-OF/UBM if compatible, time/block/nuisance controls | Geometry vanishes after calibrated/temporal nulls or does not transfer to retrieval. Candidate, unverified. |
| Lag/context contribute differently (RQ2) | Paired contrast across zero/fixed/calibration-only lag, native support, layer/local-pool, and aggregation | Same eligible pairs, candidate sets, support, participants and budgets; uniform mean, HRF-inspired, generic low-pass and smoothness matched | A fixed conventional mapping fully explains the effect. Candidate, no result. |
| Predictive temporal view learning improves pair efficiency (RQ3) | Retrieval/functional metric at fixed paired exposure vs generic PVS/JEPA and strongest fixed/paired baseline | Same frozen encoders, trainable capacity, steps, unpaired hours, paired selection+calibration exposure, compute; CineBrain then confirmation | Effect explained by smoothing/context/selection/extra data; or no functional gain. Unapproved method hypothesis. |
| Benefit generalizes (RQ4) | Difference in held-out participant/run or independent cohort and alternate backbone; separate zero-pair vs target recalibration | NATVIEW subject/run-disjoint confirmation; fixed method; account for cohort confounds; one supported functional task | Only one cohort/checkpoint improves or confirmation used for tuning. Future only. |

No causal claim about neural physiology is supported by cross-dataset variation alone. No population-level claim should rely on CineBrain's six participants or treat many windows as independent people.
