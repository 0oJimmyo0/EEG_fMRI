# A3-8B Results Tables

**Protocol:** `A3_8B_FROZEN_PROTOCOL.json` (`e59e9917…`)  
**Evaluation:** `development_assess` (878 rows, 14 unseen video speakers); **calibration:** `source_assess` (661 rows); seeds `[42,1027,3407,67,666]`.

## Primary raw binary NLL contrasts (seed-paired, speaker-equal n=14)

Signed hypotheses: `ADD2−ADD7 > 0`, `ADD2−ADD7_BIN > 0`, `ADD7_BIN−ADD7 < 0`; margin ±0.01 nats; Bonferroni m=3.

| Contrast | Mean (nats) | Speaker 95% Bonf. CI | One-sided p_bonf | Two-sided p_bonf | TOST p_bonf | Two-way speaker+donor 95% Bonf. CI | Frozen decision |
|---|---:|---:|---:|---:|---:|---:|---|
| ADD2 − ADD7 | +0.0973 | [0.0012, 0.1935] | 0.0234 | 0.0469 | 1.000 | [0.0024, 0.1923] | **SUPPORTED_MEANINGFUL** |
| ADD2 − ADD7_BIN | +0.0473 | [-0.0411, 0.1357] | 0.2486 | 0.4973 | 1.000 | [-0.0412, 0.1358] | INCONCLUSIVE |
| ADD7_BIN − ADD7 | +0.0501 | [0.0145, 0.0856] | 1.000 | 0.0059 | 1.000 | [0.0147, 0.0854] | INCONCLUSIVE (opposite-significant) |

Per-seed speaker-equal means for the three contrasts: see `A3_8B_ANALYSIS_RECEIPT.json` (`per_seed_speaker_equal_means`). Calibrated-NLL contrasts were all INCONCLUSIVE: `+0.0216`, `+0.0156`, `+0.0060` nats.

## Arm summaries (mean across 5 seeds)

| Arm | Raw NLL | Cal. NLL | Accuracy | Balanced acc. | Macro-F1 | AUROC | Brier | ECE | Cal. Brier | Cal. ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ADD2 | 0.5689 | 0.4886 | 0.8071 | 0.5778 | 0.5874 | 0.5808 | 0.1508 | 0.1085 | 0.1506 | 0.1264 |
| ADD7 | 0.4781 | 0.4681 | 0.7916 | 0.6085 | 0.6117 | 0.6723 | 0.1523 | 0.0998 | 0.1505 | 0.0976 |
| ADD7_BIN | 0.5252 | 0.4732 | 0.7872 | 0.5922 | 0.5961 | 0.6440 | 0.1576 | 0.1208 | 0.1504 | 0.0889 |
| FUSE2 | 0.4726 | 0.4563 | 0.8041 | 0.5683 | 0.5744 | 0.6364 | 0.1465 | 0.0868 | 0.1439 | 0.0677 |
| FUSE7 | 0.4289 | 0.4280 | 0.8330 | 0.4996 | 0.4545 | 0.6579 | 0.1324 | 0.0288 | 0.1323 | 0.0244 |

## Collapse operators for seven-logit arms (secondary; mean across 5 seeds)

| Arm | Hard-argmax acc. | Hard-argmax bal. acc. | Hard-argmax macro-F1 | Linear-collapse raw NLL | Linear-collapse cal. NLL | Linear-collapse raw AUROC |
|---|---:|---:|---:|---:|---:|---:|
| ADD7 | 0.7661 | 0.6195 | 0.6093 | 1.7036 | 0.7221 | 0.5919 |
| FUSE7 | 0.8023 | 0.5804 | 0.5893 | 0.8258 | 0.7042 | 0.6061 |

Hard-argmax metrics are decision metrics only; no hard-argmax NLL/AUROC is reported or used.

## Fusion contrasts (secondary/exploratory; two-sided Bonferroni m=2)

| Contrast | Raw mean | Raw 95% Bonf. CI / p | Calibrated mean | Calibrated 95% Bonf. CI / p |
|---|---:|---:|---:|---:|
| FUSE2 − ADD2 | −0.1001 | [-0.1727, -0.0275], p=0.0080 | −0.0317 | [-0.0598, -0.0036], p=0.0271 |
| FUSE7 − ADD7 | −0.0459 | [-0.1093, 0.0175], p=0.1798 | −0.0370 | [-0.0921, 0.0181], p=0.2259 |

## Support / weighting sensitivities for primary raw NLL contrasts

| Contrast | Example-weighted mean | 19-cell-equal mean | A3P14 support mean | A3P14 95% CI | A3P14 frozen decision |
|---|---:|---:|---:|---:|---|
| ADD2 − ADD7 | +0.0907 | +0.7686 | +0.0820 | [-0.0047, 0.1688] | SPEAKER_ONLY_DONOR_SENSITIVE |
| ADD2 − ADD7_BIN | +0.0437 | +0.4192 | +0.0401 | [-0.0409, 0.1211] | INCONCLUSIVE |
| ADD7_BIN − ADD7 | +0.0471 | +0.3494 | +0.0419 | [0.0076, 0.0763] | INCONCLUSIVE (opposite direction) |

Cell-equal two-way 95% Bonferroni CIs: `[0.3953,1.1419]`, `[0.0676,0.7708]`, `[0.1982,0.5005]`. A3P14 has 855 evaluation rows and retains all 14 speakers.

## Shortcut baselines (development assessment)

| Baseline | Raw NLL | Accuracy | Balanced acc. | Macro-F1 | AUROC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Same-speaker rule | **0.0421** | **0.9932** | **0.9795** | **0.9875** | **0.9795** | **0.0068** | **0.0043** |
| Majority prior | 0.4500 | 0.8337 | 0.5000 | 0.4547 | 0.5000 | 0.1386 | 0.0004 |
| Video-only probe | 0.5245 | 0.8075 | 0.5117 | 0.4990 | 0.4659 | 0.1598 | 0.1191 |
| Audio-only probe | 0.5218 | 0.8200 | 0.4945 | 0.4568 | 0.5844 | 0.1497 | 0.0832 |

Evaluation composition: `738` same-speaker rows (`732` non-ironic, `6` ironic) and `140` different-speaker rows (`140` ironic, `0` non-ironic). Same-speaker rule was estimated on `source_train` only (`p_same=0.0030`, `p_diff=1.0000`). Cross-speaker subset accuracy by arm: ADD2 0.236, ADD7 0.336, ADD7_BIN 0.299, FUSE2 0.217, FUSE7 0.000.
