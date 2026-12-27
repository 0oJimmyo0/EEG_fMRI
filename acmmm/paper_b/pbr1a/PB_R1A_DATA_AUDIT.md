# PB-R1A Task 1 — WEAR Cache, Temporal Support, Annotation and Manifest Audit

**Status:** `AUDIT_PASSED_AWAITING_PROTOCOL_FREEZE`; outcome-blind; no model score computed.

- Feature cache: **34/34** files verified (SHA-256/size/shape/dtype/finite) against PB-N3B; total 2191086656 B; 0 NaN/Inf, 0 zero feature rows; annotation SHA-256 `83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793`.
- Temporal grid: original 0.5 s windows `[0.5t,0.5t+1)` sampled at original row `2j` -> nonoverlapping 1 s windows `[j,j+1]` centered `j+0.5`; total sampled rows 51,717/modality; continuous labels use midpoint half-open rule with 19 classes (0 = background/null, 1..18 = official label_id+1); no window exclusions.
- Roles: 17 cyclic rotations partition 17 participants into 5 labeled video-only, 5 unlabeled IMU-only, 3 paired anchors, 4 evaluation; disjoint every rotation.
- Selection manifests: 85 rotation×seed files; master SHA-256 `f31ddfca2557c0502fcbcd5b96c0ad762fa7c5dfad1aa52d87ef7b616712ae99`; nested budgets 1/3/10/30 min with equal 10 s blocks per anchor (2/6/20/60 blocks per anchor) plus all available anchor rows; label-blind and feature-blind construction; no unselected video access.
- Provenance/flags: official WEAR pin `65cb6c4f...`; Platonic `214d2d8e...`; I3D internal receptive-field, optical-flow support and upstream normalization fit remain `UNVERIFIED`; processed features used as given; no official reproduction claim.
- Resources: audit wall 68.94 s, CPU 23.26 s, peak RSS 769507328 B; conservative scoring projection 8.08 / 50 CPU core-h.
- Checks: annotation_sha_and_size=PASS, continuous_midpoint_labels_valid=PASS, temporal_grid_support_valid=PASS, feature_cache_hashes_schema_finite=PASS, feature_shapes_match_expected=PASS, sbj0_not_queried=PASS, rotation_role_partition_disjoint=PASS, manifests_valid_nested_equal=PASS, projected_cpu_within_cap=PASS, peak_rss_within_cap=PASS
