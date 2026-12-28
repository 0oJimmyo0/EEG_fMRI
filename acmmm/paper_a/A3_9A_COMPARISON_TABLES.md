# A3-9A Consolidated Comparison Tables and Reconstruction Summary

**Audit status:** `A3_9A_AUDIT_VERIFIED`; starting HEAD `ec27f4a833bd2c3107ceccedc21250e806aae366`; CPU-only read-only audit; no training/new scoring/downloads/installs/sealed access.

## 1. Stage contracts and verification status

| Stage | Protocol file | SHA-256 (prefix) | Frozen seeds | Verification receipt status | Checks | Tampers | Audit reconstruction |
|---|---|---|---|---|---:|---:|---|
| A | `acmmm/paper_a/A3_8A_FROZEN_PROTOCOL.json` | `b6a2871c984a` | exact `True` | A3_8A_GATE4_VERIFIED | 13 | 5 | `True` |
| B | `acmmm/paper_a/A3_8B_FROZEN_PROTOCOL.json` | `e59e9917c8e1` | exact `True` | A3_8B_GATE4_VERIFIED | 15 | 7 | `True` |
| C | `acmmm/paper_a/A3_8C_FROZEN_PROTOCOL.json` | `95ff042a1da1` | exact `True` | A3_8C_GATE4_VERIFIED | 8 | 9 | `True` |
| D | `acmmm/paper_a/A3_8D_FROZEN_PROTOCOL.json` | `0d848fc5bf50` | exact `True` | A3_8D_GATE4_VERIFIED | 10 | 11 | `True` |
| E | `acmmm/paper_a/A3_8E_MATHEMATICAL_AUDIT.md` | `74774a93c6c9` | exact `True` | A3_8E_VERIFY_VERIFIED | 8 | 9 | `True` |
| F | `acmmm/paper_a/A3_8F_FROZEN_PROTOCOL.json` | `0e3f818a5743` | exact `True` | A3_8F_VERIFY_VERIFIED | 19 | 12 | `True` |
| G | `acmmm/paper_a/A3_8G_FROZEN_PROTOCOL.json` | `96dcd951fd09` | exact `True` | A3_8G_VERIFY_VERIFIED | 18 | 13 | `True` |

## 2. Reconstructed headline results by stage

| Stage | Key reconstructed results |
|---|---|
| A3-8A | Support 19 cells (A3P14 14); omitted [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5]]; LP seven/direct decisions matched 9/9 supports×tasks; uniform binary additive NLL {"A3P14__uniform_binary": 0.4844373269884072, "CACHED19__development_assess_empirical_binary": 0.29095193741176123, "CACHED19__source_assess_empirical_binary": 0.2575813401658806, "CACHED19__source_select_empirical_binary": 0.24575009564207273, "CACHED19__source_train_empirical_binary": 0.2631414692067839, "CACHED19__uniform_binary": 0.3569538198861987, "CARTESIAN36__uniform_binary": 0.4505612088663047}; strata maps 90 / feasible pairs 2808 / equal 0 / best min 18 |
| A3-8B | ADD2−ADD7 mean 0.097349 CI [0.001177, 0.19352] p_bonf 0.02344 decision SUPPORTED_MEANINGFUL; ADD2−ADD7_BIN 0.047298 INCONCLUSIVE; ADD7_BIN−ADD7 0.050051 INCONCLUSIVE; shortcut acc 0.9932 vs best model 0.8330 |
| A3-8C | Primary quartets 79; witness {"argmax_ok": true, "linear_constant": true, "linear_value": 8.166666666666668, "logsumexp_ok": true, "min_lse_margin": 1.0000835050173102}; frozen A3-8B raw NLL ADD2 1.541; ADD7 0.952; ADD7_BIN 1.191; FUSE2 1.066; FUSE7 0.988 |
| A3-8D | Primary raw U: ADD2 -0.0002; ADD7 0.0490 (NOT_SUPPORTED); ADD7_BIN 0.0535 (NOT_SUPPORTED); FUSE2 0.0735 (SUPPORTED_MEANINGFUL_U); FUSE7 0.0649 (NOT_SUPPORTED); ADD2 bound cells 385 violations 0 max U -1.94e-05 |
| A3-8E | Random2000 max identity err 4.44e-16; max D-pattern err 4.44e-16; additive max |C| 8.88e-16, max U -0.00083133, min NLL 0.693979; fixtures {"S_0_.1_.4_.2": {"C": 0.3, "U": 0.030972689956180077, "identity_err": 0.0, "strict": false, "strict_D": true}, "S_0_200_200_100": {"C": 300.0, "U": -24.480139614580043, "strict": true}, "exp_S": {"C": -0.8536171116956579, "U": -0.34980527887383295, "strict": false}} |
| A3-8F | Raw U color 0.318939 p_bonf 0.0005655581013496572 decision SUPPORTED_MEANINGFUL_U; texture 0.299153 p_bonf 0.000984789888550654 decision SUPPORTED_MEANINGFUL_U; ADD2 max |C| 3.58e-07, max group U -1.94e-11; all 484 eval rects / 7,744 rows |
| A3-8G | P1 color U 0.692025 p_bonf 7e-25 SUPPORTED_MEANINGFUL_U; P2 texture U 0.651943 p_bonf 3.06e-10 SUPPORTED_MEANINGFUL_U; P3 mean 0.671984 p_bonf 2.99e-10 SUPPORTED_ABOVE_SHARED_CEILING; reciprocal FUSE2 raw color_diff U -12.0548 AUROC 0.5128; texture_diff U -7.7594 AUROC 0.5058 |

## 3. A3-8B primary/fusion contrasts reconstructed

| Contrast | Mean | Bonferroni CI | p_two_bonf | Decision |
|---|---:|---|---:|---|
| ADD2_minus_ADD7 | 0.097349 | [0.0011770905174869617, 0.19351996795654497] | 0.04689 | SUPPORTED_MEANINGFUL |
| ADD2_minus_ADD7_BIN | 0.047298 | [-0.0411461140039724, 0.13574203832550846] | 0.4973 | INCONCLUSIVE |
| ADD7_BIN_minus_ADD7 | 0.050051 | [0.014480096312673468, 0.08562103783982239] | 0.005868 | INCONCLUSIVE |
| FUSE2_minus_ADD2_cal | -0.031678 | None | 0.02708 | INCONCLUSIVE |
| FUSE2_minus_ADD2_raw | -0.100098 | None | 0.007981 | INCONCLUSIVE |
| FUSE7_minus_ADD7_cal | -0.036982 | None | 0.2259 | INCONCLUSIVE |
| FUSE7_minus_ADD7_raw | -0.045873 | None | 0.1798 | INCONCLUSIVE |
| cal_ADD2_minus_ADD7 | 0.021560 | [-0.019781099133421506, 0.06290059661271916] | nan | INCONCLUSIVE |
| cal_ADD2_minus_ADD7_BIN | 0.015609 | [-0.01916308685708195, 0.050380156381776474] | nan | INCONCLUSIVE |
| cal_ADD7_BIN_minus_ADD7 | 0.005951 | [-0.012433299794645003, 0.02433572774924813] | nan | INCONCLUSIVE |

## 4. Claim-to-evidence ledger

See `A3_9A_CLAIM_EVIDENCE_LEDGER.md` (37 entries, exact evidence paths/populations/estimands/uncertainty/controls/qualifications).

## 5. Boolean functions and 8F/G differences

See `A3_9A_BOOLEAN_FUNCTIONS_AND_DIFFERENCES.md` (all 16 Boolean functions, compatibility sets, AND/XNOR ambiguity, shared bounds, factual differences and reusable-artifact inventory).

## 6. Discrepancies / unsupported-claim scopes

See `A3_9A_DISCREPANCIES_AND_UNSUPPORTED_CLAIMS.md` (11 entries).
