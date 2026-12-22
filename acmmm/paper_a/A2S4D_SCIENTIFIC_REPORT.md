# A2-S4D Scientific Report — Interaction Utility and Mechanism Diagnostics

**Stage:** A2-S4D retrospective/exploratory extension of official synthetic CoMM Trifeatures A2-S4 artifacts. **Starting HEAD:** `3e3f9970fe017c6893fcb17b175f780e3b831994` (branch `codex/acmmm-audit`). **Official data only:** synthetic Trifeatures; no external/real data, backbone training, package installs, new feature extraction, LSMI, A2-S5, or historical protocol change.

**Frozen diagnostic config SHA-256:** `d568ca78aab56e929a249f41cf2c0921e02592d6709c14730b081ee222a874e8`; **freeze receipt:** `35ef41bf11ad0c6087d4aa2e90f77fd05a705f624cbef31b568f6db2d541e760` (status `A2S4D_PROTOCOL_FROZEN_BEFORE_DIAGNOSTIC_METRICS`, 80 seed-condition records, no diagnostic metrics computed before freeze).

## 1. Executive summary and separate evidence-based conclusions

1. **Synergy discrimination — established versus retrained additive A, not versus shared bilinear or conventional CV.** Probabilities from C improve held-out synergy AUROC and average precision over retrained additive A in 3/4 cells (d8/n1024, d32/n256, d32/n1024; multiplicity-adjusted 95% CIs exclude 0), while d8/n256 is inconclusive. C is not distinguishable from B, D, or CV-selected F in any synergy cell (all adjusted AUROC/AP contrasts inconclusive). Discrimination remains modest: AUROC 0.51–0.71 and AP 0.10–0.25 against 9.83% positive prevalence.

2. **Interaction-dependent predictive improvement — established only in one high-capacity synergy cell.** Fixed-model interaction removal practically worsens NLL for C in only synergy d32/n1024 (ΔNLL = +0.03018 nats, adjusted CI [+0.01787, +0.04249]), where C also beats retrained A by +0.02827 nats (adjusted CI [+0.01522, +0.04133]). Everywhere else C's interaction-removal penalty is small and inconclusive (<0.005-nat practical margin, point estimates ≤0.00502 in the remaining synergy cells and ≤0.0020 in all share cells). Broad interaction-dependent improvement is unsupported.

3. **Separate shrinkage is primarily protective, not interaction-enhancing.** On the four multiclass share cells, C beats B by +0.3148 to +0.5321 nats (all adjusted CIs above 0; matched-budget B_matched confirms 4/4). B's fitted interaction is huge and fragile: interaction RMS fraction ≈1.0 and interaction removal worsens B NLL by +1.17 to +2.29 nats. C suppresses interaction (RMS fraction 0.0012–0.045 on share; interaction-removal ΔNLL <0.002), reproduces additive A exactly in 24/80 cells and shared bilinear B exactly in 18/80 cells, and is materially distinct in 38/80 cells. The protective benefit is strongest in multiclass share; genuine interaction utility appears only in synergy d32/n1024.

4. **C versus conventional CV (F): not superior; practically equivalent in 7/8 cells, one inconclusive cell.** Primary C-vs-F NLL contrasts are inconclusive in all 8 cells under the 0.005-nat margin. Multiplicity-adjusted TOST declares equivalence in 7/8 cells; share d32/n256 is inconclusive (point estimate +0.01522 nats favoring C, adjusted CI [-0.00298, +0.03343]). C is practically equivalent to D in all 8/8 cells (exact prediction identity in several cells). No evidence supports C superiority over conventional CV or D.

5. **Defensible ACM MM claims.** Claim a bounded mechanism result: separate additive/interaction shrinkage suppresses harmful overfit interactions in multiclass fusion and matches conventional CV within ±0.005 nats in most tested cells; a narrow interaction-driven synergy gain over additive A is supported only at d=32/n=1024 and does not establish broad superiority over shared bilinear fusion or CV. Avoid claims of calibrated probability superiority (MCE is high, slope >1 and positive intercept) or external multimedia generality.

## 2. Methods and frozen definitions

- **Task 1 recovery.** Existing cached official synthetic Trifeatures images/features, split/pair manifests, and frozen A2-S4 selections were reused without regeneration, feature extraction, or reselection. Selected final models for U1, U2, A, B, C, D, F plus matched-budget A_matched, B_matched, F_matched were refit on the exact outer-training prefix with training-only modality-wise full-SVD PCA and predicted on all allowed evaluation pairs. Identical selected configurations shared one fit (497 unique fits for 800 seed-condition-model rows). Recovery parity: 21/21 checks passed; max absolute per-seed metric difference 0.0e+00 (NLL/Brier/accuracy/balanced accuracy); public aggregate max difference 0.0e+00.

- **Task 2 synergy diagnostics.** Positive class is synergy label y=1. Reported definitions are frozen in the diagnostic config: AUROC (Mann–Whitney with average ties), stepwise average precision (AP) with prevalence-relative gain/lift, threshold-0.5 recall/specificity/precision/F1, positive/negative probability distributions, class-conditional NLL/Brier and weighted contributions, unpenalized logistic recalibration intercept/slope via deterministic Newton, 10-bin ECE/MCE/reliability, and macro within-anchor AUROC conditioning separately on first-image and second-image anchors. No evaluation-label threshold or recalibration tuning.

- **Task 3 interaction mechanism.** Fitted logits for B/C/D were decomposed in zero-sum class gauge into intercept, additive, and interaction components. Full logits were compared with interaction-removed logits without refitting; interaction benefit is NLL(removed) − NLL(full) (positive = reliance) and corresponding Brier/AUROC/AP/ECE/accuracy claims. Effective df is the frozen A2-S4 binary effective df for synergy; no multiclass effective df was invented. Selected penalties and fallback frequencies come from frozen selections/recovery. C-vs-A/B/F probability-distance reproduction uses max absolute class-probability difference thresholds 1e-10 (exact) and 1e-4 (materially distinct).

- **Task 4 inference.** Paired seed-level t inference over 10 independent generation seeds (df=9), preserving source-image dependence; no pair-level independence. Predeclared primary families: model NLL contrasts M=56, mechanism reliance M=24, synergy discrimination contrasts M=32; two-sided Bonferroni 95% family-wise intervals. Practical NLL margin 0.005 nats. C-vs-F and C-vs-D equivalence uses two one-sided paired t-tests (TOST), margin ±0.005 nats, family M=16 (Bonferroni α=0.05/16 per one-sided test). All results are retrospective/exploratory because A2-S4 outcomes were previously observed.

## 3. Task 1 recovered prediction parity

| Quantity | Result |
|---|---|
| Recovered seed-condition cells | 80 (10 seeds × 2 tasks × 2 dims × 2 budgets) |
| Recovered model rows | 800 (10 models per seed-condition) |
| Unique selected final fits executed | 497 |
| Parity checks | 21/21 passed |
| Max per-seed metric difference | 0.0 for NLL, Brier, accuracy, balanced accuracy |
| Max public aggregate difference | 0.0e+00 |
| Independent production imports | 0 |
| No new splits/regeneration/feature extraction | verified by pinned hashes and selections |

## 4. Task 2 — Synergy discrimination, calibration, and class imbalance

### Table 4.1 Prevalence, training-prevalence baseline, and baseline metrics

| Condition | Eval prev. | Train prev. | Base NLL | Base Brier | Base acc. | Base bACC | Eval n |
|---|---|---|---|---|---|---|---|
| synergy_d8_n256 | 0.0983 | 0.1039 | 0.3228 | 0.0889 | 0.9017 | 0.5000 | 4118 |
| synergy_d8_n1024 | 0.0983 | 0.1034 | 0.3219 | 0.0887 | 0.9017 | 0.5000 | 4118 |
| synergy_d32_n256 | 0.0983 | 0.1039 | 0.3228 | 0.0889 | 0.9017 | 0.5000 | 4118 |
| synergy_d32_n1024 | 0.0983 | 0.1034 | 0.3219 | 0.0887 | 0.9017 | 0.5000 | 4118 |

Positive prevalence is ~9.83% in every synergy cell while training prevalence is ~10.34–10.39%; the constant training-prevalence baseline already attains ~0.90 accuracy but 0.50 balanced accuracy and near-chance AUROC/AP. Thus accuracy is dominated by the negative class.

### Table 4.2 Synergy discrimination and threshold metrics (all recovered models, mean over 10 seeds)

| Condition | Model | NLL | AUROC | AP | AP−prev | Recall@.5 | Spec@.5 | Prec@.5 | F1@.5 |
|---|---|---|---|---|---|---|---|---|---|
| synergy_d8_n256 | U1 | 0.3230 | 0.5076 | 0.1019 | 0.0036 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d8_n256 | U2 | 0.3229 | 0.5064 | 0.1013 | 0.0030 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d8_n256 | A | 0.3228 | 0.5049 | 0.1037 | 0.0054 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d8_n256 | B | 0.3219 | 0.5557 | 0.1211 | 0.0228 | 0.0003 | 0.9996 | 0.0125 | 0.0005 |
| synergy_d8_n256 | C | 0.3224 | 0.5301 | 0.1105 | 0.0123 | 0.0003 | 0.9996 | 0.0125 | 0.0005 |
| synergy_d8_n256 | D | 0.3219 | 0.5557 | 0.1212 | 0.0229 | 0.0003 | 0.9996 | 0.0125 | 0.0005 |
| synergy_d8_n256 | F | 0.3224 | 0.5300 | 0.1103 | 0.0120 | 0.0003 | 0.9996 | 0.0125 | 0.0005 |
| synergy_d8_n256 | A_matched | 0.3228 | 0.5052 | 0.1041 | 0.0058 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d8_n256 | B_matched | 0.3216 | 0.5557 | 0.1208 | 0.0225 | 0.0000 | 0.9999 | 0.0000 | 0.0000 |
| synergy_d8_n256 | F_matched | 0.3221 | 0.5305 | 0.1102 | 0.0120 | 0.0000 | 0.9999 | 0.0000 | 0.0000 |
| synergy_d8_n1024 | U1 | 0.3223 | 0.5051 | 0.1007 | 0.0025 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d8_n1024 | U2 | 0.3219 | 0.5070 | 0.1015 | 0.0032 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d8_n1024 | A | 0.3224 | 0.5059 | 0.1046 | 0.0063 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d8_n1024 | B | 0.3169 | 0.5890 | 0.1444 | 0.0461 | 0.0015 | 0.9996 | 0.0681 | 0.0030 |
| synergy_d8_n1024 | C | 0.3171 | 0.5874 | 0.1435 | 0.0452 | 0.0015 | 0.9996 | 0.0681 | 0.0030 |
| synergy_d8_n1024 | D | 0.3171 | 0.5874 | 0.1435 | 0.0452 | 0.0015 | 0.9996 | 0.0681 | 0.0030 |
| synergy_d8_n1024 | F | 0.3169 | 0.5890 | 0.1444 | 0.0461 | 0.0015 | 0.9996 | 0.0681 | 0.0030 |
| synergy_d8_n1024 | A_matched | 0.3223 | 0.5061 | 0.1045 | 0.0063 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d8_n1024 | B_matched | 0.3166 | 0.5913 | 0.1462 | 0.0480 | 0.0015 | 0.9995 | 0.0476 | 0.0030 |
| synergy_d8_n1024 | F_matched | 0.3166 | 0.5913 | 0.1462 | 0.0480 | 0.0015 | 0.9995 | 0.0476 | 0.0030 |
| synergy_d32_n256 | U1 | 0.3231 | 0.5090 | 0.1019 | 0.0037 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d32_n256 | U2 | 0.3228 | 0.5108 | 0.1031 | 0.0049 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d32_n256 | A | 0.3228 | 0.5099 | 0.1055 | 0.0072 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d32_n256 | B | 0.3183 | 0.5991 | 0.1439 | 0.0457 | 0.0003 | 0.9997 | 0.0111 | 0.0005 |
| synergy_d32_n256 | C | 0.3183 | 0.5992 | 0.1436 | 0.0453 | 0.0003 | 0.9997 | 0.0125 | 0.0005 |
| synergy_d32_n256 | D | 0.3183 | 0.5992 | 0.1436 | 0.0453 | 0.0003 | 0.9997 | 0.0125 | 0.0005 |
| synergy_d32_n256 | F | 0.3183 | 0.5991 | 0.1439 | 0.0457 | 0.0003 | 0.9997 | 0.0111 | 0.0005 |
| synergy_d32_n256 | A_matched | 0.3228 | 0.5103 | 0.1061 | 0.0079 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d32_n256 | B_matched | 0.3178 | 0.6002 | 0.1450 | 0.0468 | 0.0003 | 0.9998 | 0.0167 | 0.0005 |
| synergy_d32_n256 | F_matched | 0.3178 | 0.6002 | 0.1450 | 0.0468 | 0.0003 | 0.9998 | 0.0167 | 0.0005 |
| synergy_d32_n1024 | U1 | 0.3225 | 0.5067 | 0.1002 | 0.0020 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d32_n1024 | U2 | 0.3219 | 0.5046 | 0.1012 | 0.0029 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d32_n1024 | A | 0.3220 | 0.5052 | 0.1045 | 0.0062 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d32_n1024 | B | 0.2938 | 0.7139 | 0.2547 | 0.1564 | 0.0176 | 0.9987 | 0.5187 | 0.0338 |
| synergy_d32_n1024 | C | 0.2938 | 0.7140 | 0.2546 | 0.1564 | 0.0179 | 0.9987 | 0.5407 | 0.0343 |
| synergy_d32_n1024 | D | 0.2938 | 0.7140 | 0.2546 | 0.1564 | 0.0179 | 0.9987 | 0.5407 | 0.0343 |
| synergy_d32_n1024 | F | 0.2938 | 0.7139 | 0.2547 | 0.1564 | 0.0176 | 0.9987 | 0.5187 | 0.0338 |
| synergy_d32_n1024 | A_matched | 0.3222 | 0.5050 | 0.1047 | 0.0064 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| synergy_d32_n1024 | B_matched | 0.2916 | 0.7207 | 0.2622 | 0.1639 | 0.0357 | 0.9971 | 0.5180 | 0.0655 |
| synergy_d32_n1024 | F_matched | 0.2916 | 0.7207 | 0.2622 | 0.1639 | 0.0357 | 0.9971 | 0.5180 | 0.0655 |

### Table 4.3 Calibration and within-anchor ranking (all recovered models, mean over 10 seeds)

| Condition | Model | ECE | MCE | Cal. slope | Cal. int. | mean p(y=1) | mean p(y=0) | WA-AUROC m1 | WA-AUROC m2 |
|---|---|---|---|---|---|---|---|---|---|
| synergy_d8_n256 | U1 | 0.0134 | 0.0235 | 5.026 | 8.136 | 0.1037 | 0.1038 | 0.5000 | 0.4997 |
| synergy_d8_n256 | U2 | 0.0139 | 0.0141 | 7.111 | 13.713 | 0.1037 | 0.1035 | 0.4913 | 0.5000 |
| synergy_d8_n256 | A | 0.0133 | 0.0139 | 2.860 | 3.592 | 0.1037 | 0.1036 | 0.4919 | 0.4963 |
| synergy_d8_n256 | B | 0.0164 | 0.1501 | 1.441 | 0.939 | 0.1051 | 0.1018 | 0.5709 | 0.5639 |
| synergy_d8_n256 | C | 0.0147 | 0.1404 | 1.681 | 1.467 | 0.1044 | 0.1017 | 0.5302 | 0.5256 |
| synergy_d8_n256 | D | 0.0159 | 0.1474 | 1.379 | 0.803 | 0.1051 | 0.1017 | 0.5702 | 0.5632 |
| synergy_d8_n256 | F | 0.0152 | 0.1416 | 1.726 | 1.564 | 0.1044 | 0.1017 | 0.5303 | 0.5261 |
| synergy_d8_n256 | A_matched | 0.0129 | 0.0130 | 2.217 | 2.206 | 0.1038 | 0.1036 | 0.4910 | 0.4976 |
| synergy_d8_n256 | B_matched | 0.0161 | 0.1454 | 1.250 | 0.545 | 0.1050 | 0.1020 | 0.5718 | 0.5639 |
| synergy_d8_n256 | F_matched | 0.0147 | 0.1367 | 1.007 | 0.074 | 0.1044 | 0.1020 | 0.5307 | 0.5270 |
| synergy_d8_n1024 | U1 | 0.0099 | 0.0121 | 8.059 | 15.649 | 0.1035 | 0.1037 | 0.5000 | 0.4981 |
| synergy_d8_n1024 | U2 | 0.0096 | 0.0133 | -6.224 | -15.884 | 0.1036 | 0.1035 | 0.4922 | 0.5000 |
| synergy_d8_n1024 | A | 0.0102 | 0.0411 | -0.058 | -2.082 | 0.1037 | 0.1038 | 0.4930 | 0.4974 |
| synergy_d8_n1024 | B | 0.0132 | 0.1947 | 1.379 | 0.808 | 0.1115 | 0.1006 | 0.5971 | 0.5942 |
| synergy_d8_n1024 | C | 0.0132 | 0.1937 | 1.360 | 0.768 | 0.1116 | 0.1008 | 0.5970 | 0.5914 |
| synergy_d8_n1024 | D | 0.0132 | 0.1937 | 1.360 | 0.768 | 0.1116 | 0.1008 | 0.5970 | 0.5914 |
| synergy_d8_n1024 | F | 0.0132 | 0.1947 | 1.379 | 0.808 | 0.1115 | 0.1006 | 0.5971 | 0.5942 |
| synergy_d8_n1024 | A_matched | 0.0103 | 0.0136 | 0.621 | -0.637 | 0.1036 | 0.1038 | 0.4927 | 0.4975 |
| synergy_d8_n1024 | B_matched | 0.0129 | 0.2257 | 1.090 | 0.165 | 0.1128 | 0.1005 | 0.5989 | 0.5970 |
| synergy_d8_n1024 | F_matched | 0.0129 | 0.2257 | 1.090 | 0.165 | 0.1128 | 0.1005 | 0.5989 | 0.5970 |
| synergy_d32_n256 | U1 | 0.0135 | 0.0229 | 11.178 | 21.226 | 0.1036 | 0.1037 | 0.5000 | 0.5078 |
| synergy_d32_n256 | U2 | 0.0140 | 0.0145 | 5.232 | 10.025 | 0.1038 | 0.1035 | 0.4981 | 0.5000 |
| synergy_d32_n256 | A | 0.0134 | 0.0139 | 7.285 | 12.903 | 0.1037 | 0.1036 | 0.4981 | 0.5065 |
| synergy_d32_n256 | B | 0.0130 | 0.2009 | 1.678 | 1.544 | 0.1057 | 0.0952 | 0.6229 | 0.6127 |
| synergy_d32_n256 | C | 0.0130 | 0.2101 | 1.655 | 1.492 | 0.1057 | 0.0953 | 0.6230 | 0.6121 |
| synergy_d32_n256 | D | 0.0130 | 0.2101 | 1.655 | 1.492 | 0.1057 | 0.0953 | 0.6230 | 0.6121 |
| synergy_d32_n256 | F | 0.0130 | 0.2009 | 1.678 | 1.544 | 0.1057 | 0.0952 | 0.6229 | 0.6127 |
| synergy_d32_n256 | A_matched | 0.0129 | 0.0290 | 7.186 | 12.634 | 0.1038 | 0.1036 | 0.4984 | 0.5072 |
| synergy_d32_n256 | B_matched | 0.0130 | 0.2210 | 1.481 | 1.102 | 0.1063 | 0.0956 | 0.6218 | 0.6127 |
| synergy_d32_n256 | F_matched | 0.0130 | 0.2210 | 1.481 | 1.102 | 0.1063 | 0.0956 | 0.6218 | 0.6127 |
| synergy_d32_n1024 | U1 | 0.0105 | 0.0122 | 9.172 | 17.883 | 0.1032 | 0.1034 | 0.5000 | 0.5050 |
| synergy_d32_n1024 | U2 | 0.0095 | 0.0106 | -5.117 | -13.269 | 0.1036 | 0.1035 | 0.4917 | 0.5000 |
| synergy_d32_n1024 | A | 0.0094 | 0.0118 | 3.911 | 6.290 | 0.1035 | 0.1035 | 0.4922 | 0.5044 |
| synergy_d32_n1024 | B | 0.0154 | 0.5338 | 1.154 | 0.361 | 0.1496 | 0.0889 | 0.7255 | 0.7313 |
| synergy_d32_n1024 | C | 0.0153 | 0.5432 | 1.155 | 0.362 | 0.1497 | 0.0889 | 0.7257 | 0.7309 |
| synergy_d32_n1024 | D | 0.0153 | 0.5432 | 1.155 | 0.362 | 0.1497 | 0.0889 | 0.7257 | 0.7309 |
| synergy_d32_n1024 | F | 0.0154 | 0.5338 | 1.154 | 0.361 | 0.1496 | 0.0889 | 0.7255 | 0.7313 |
| synergy_d32_n1024 | A_matched | 0.0101 | 0.0136 | 0.349 | -1.252 | 0.1036 | 0.1036 | 0.4921 | 0.5044 |
| synergy_d32_n1024 | B_matched | 0.0135 | 0.4691 | 0.981 | 0.033 | 0.1622 | 0.0851 | 0.7301 | 0.7359 |
| synergy_d32_n1024 | F_matched | 0.0135 | 0.4691 | 0.981 | 0.033 | 0.1622 | 0.0851 | 0.7301 | 0.7359 |

### Table 4.4 Class-conditional NLL and Brier contributions (core models)

| Condition | Model | NLL y=1 | NLL y=0 | NLL y=1 contrib. | NLL y=0 contrib. | Brier y=1 contrib. | Brier y=0 contrib. |
|---|---|---|---|---|---|---|---|
| synergy_d8_n256 | A | 2.2782 | 0.1096 | 0.2240 | 0.0988 | 0.0790 | 0.0099 |
| synergy_d8_n256 | B | 2.2846 | 0.1079 | 0.2246 | 0.0973 | 0.0788 | 0.0101 |
| synergy_d8_n256 | C | 2.2903 | 0.1078 | 0.2251 | 0.0972 | 0.0789 | 0.0100 |
| synergy_d8_n256 | D | 2.2848 | 0.1079 | 0.2246 | 0.0973 | 0.0788 | 0.0101 |
| synergy_d8_n256 | F | 2.2903 | 0.1079 | 0.2251 | 0.0973 | 0.0789 | 0.0101 |
| synergy_d8_n1024 | A | 2.2727 | 0.1097 | 0.2234 | 0.0990 | 0.0790 | 0.0099 |
| synergy_d8_n1024 | B | 2.2444 | 0.1067 | 0.2207 | 0.0963 | 0.0778 | 0.0100 |
| synergy_d8_n1024 | C | 2.2447 | 0.1069 | 0.2207 | 0.0964 | 0.0778 | 0.0101 |
| synergy_d8_n1024 | D | 2.2447 | 0.1069 | 0.2207 | 0.0964 | 0.0778 | 0.0101 |
| synergy_d8_n1024 | F | 2.2444 | 0.1067 | 0.2207 | 0.0963 | 0.0778 | 0.0100 |
| synergy_d32_n256 | A | 2.2783 | 0.1096 | 0.2240 | 0.0988 | 0.0790 | 0.0099 |
| synergy_d32_n256 | B | 2.3139 | 0.1009 | 0.2274 | 0.0910 | 0.0788 | 0.0093 |
| synergy_d32_n256 | C | 2.3132 | 0.1009 | 0.2273 | 0.0910 | 0.0788 | 0.0093 |
| synergy_d32_n256 | D | 2.3132 | 0.1009 | 0.2273 | 0.0910 | 0.0788 | 0.0093 |
| synergy_d32_n256 | F | 2.3139 | 0.1009 | 0.2274 | 0.0910 | 0.0788 | 0.0093 |
| synergy_d32_n1024 | A | 2.2730 | 0.1093 | 0.2234 | 0.0986 | 0.0790 | 0.0098 |
| synergy_d32_n1024 | B | 2.1115 | 0.0955 | 0.2076 | 0.0862 | 0.0722 | 0.0103 |
| synergy_d32_n1024 | C | 2.1104 | 0.0956 | 0.2075 | 0.0862 | 0.0722 | 0.0103 |
| synergy_d32_n1024 | D | 2.1104 | 0.0956 | 0.2075 | 0.0862 | 0.0722 | 0.0103 |
| synergy_d32_n1024 | F | 2.1115 | 0.0955 | 0.2076 | 0.0862 | 0.0722 | 0.0103 |

Weighted class-conditional contributions sum to overall NLL/Brier for every row (identity residual <1e-12). Positive-class contributions dominate NLL/Brier; B/C/D/F improve discrimination and positive-class loss modestly over A/U probes in some synergy cells, while threshold-0.5 recall/F1 remain near zero because predicted probabilities stay well below 0.5 under the ~10% prevalence and regularization. Calibration slopes are mostly 1.1–1.7 with positive intercepts (under-confident odds/moderate probabilities) and high MCE despite low ECE; all calibration Newton fits converged.

## 5. Task 3 — Interaction mechanism and reproduction

### Table 5.1 Full versus interaction-removed predictions (B/C/D, mean over 10 seeds)

| Condition | Model | Full NLL | No-int NLL | ΔNLL benefit | ΔBrier | ΔAUROC | ΔAP | Int RMS | Full RMS | Int frac | No-int − A | Full − A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| synergy_d8_n256 | B | 0.3219 | 0.3225 | 0.0006 | -0.0001 | 0.0491 | 0.0177 | 0.0854 | 1.1079 | 0.0763 | -0.0003 | -0.0009 |
| synergy_d8_n256 | C | 0.3224 | 0.3225 | 0.0001 | -0.0002 | 0.0239 | 0.0071 | 0.0618 | 1.1079 | 0.0549 | -0.0003 | -0.0004 |
| synergy_d8_n256 | D | 0.3219 | 0.3224 | 0.0006 | -0.0001 | 0.0493 | 0.0178 | 0.0854 | 1.1083 | 0.0762 | -0.0004 | -0.0009 |
| synergy_d8_n1024 | B | 0.3169 | 0.3219 | 0.0049 | 0.0009 | 0.0832 | 0.0424 | 0.1340 | 1.1204 | 0.1185 | -0.0005 | -0.0055 |
| synergy_d8_n1024 | C | 0.3171 | 0.3221 | 0.0050 | 0.0009 | 0.0825 | 0.0414 | 0.1342 | 1.1207 | 0.1187 | -0.0003 | -0.0053 |
| synergy_d8_n1024 | D | 0.3171 | 0.3221 | 0.0050 | 0.0009 | 0.0825 | 0.0414 | 0.1342 | 1.1207 | 0.1187 | -0.0003 | -0.0053 |
| synergy_d32_n256 | B | 0.3183 | 0.3222 | 0.0039 | 0.0007 | 0.0882 | 0.0384 | 0.1494 | 1.1620 | 0.1266 | -0.0006 | -0.0045 |
| synergy_d32_n256 | C | 0.3183 | 0.3222 | 0.0039 | 0.0007 | 0.0885 | 0.0382 | 0.1496 | 1.1617 | 0.1268 | -0.0006 | -0.0045 |
| synergy_d32_n256 | D | 0.3183 | 0.3222 | 0.0039 | 0.0007 | 0.0885 | 0.0382 | 0.1496 | 1.1617 | 0.1268 | -0.0006 | -0.0045 |
| synergy_d32_n1024 | B | 0.2938 | 0.3240 | 0.0302 | 0.0065 | 0.2098 | 0.1502 | 0.3551 | 1.2774 | 0.2785 | 0.0019 | -0.0282 |
| synergy_d32_n1024 | C | 0.2938 | 0.3240 | 0.0302 | 0.0065 | 0.2096 | 0.1501 | 0.3555 | 1.2767 | 0.2789 | 0.0019 | -0.0283 |
| synergy_d32_n1024 | D | 0.2938 | 0.3240 | 0.0302 | 0.0065 | 0.2096 | 0.1501 | 0.3555 | 1.2767 | 0.2789 | 0.0019 | -0.0283 |
| share_d8_n256 | B | 1.4383 | 2.6130 | 1.1747 | 0.3032 | — | — | 2.6471 | 2.5554 | 1.0321 | 1.6822 | 0.5074 |
| share_d8_n256 | C | 0.9309 | 0.9312 | 0.0003 | 0.0002 | — | — | 0.0059 | 5.1081 | 0.0012 | 0.0004 | 0.0001 |
| share_d8_n256 | D | 0.9312 | 0.9327 | 0.0014 | 0.0008 | — | — | 0.0323 | 5.8386 | 0.0062 | 0.0018 | 0.0004 |
| share_d8_n1024 | B | 0.9604 | 3.2506 | 2.2901 | 0.4972 | — | — | 10.2032 | 9.6224 | 1.0549 | 2.6437 | 0.3535 |
| share_d8_n1024 | C | 0.6076 | 0.6078 | 0.0002 | 0.0002 | — | — | 0.0249 | 17.1410 | 0.0015 | 0.0009 | 0.0007 |
| share_d8_n1024 | D | 0.6076 | 0.6080 | 0.0004 | 0.0004 | — | — | 0.0405 | 17.1172 | 0.0024 | 0.0011 | 0.0007 |
| share_d32_n256 | B | 1.0692 | 2.6560 | 1.5868 | 0.4864 | — | — | 2.2307 | 2.2080 | 1.0076 | 2.1037 | 0.5169 |
| share_d32_n256 | C | 0.5371 | 0.5390 | 0.0020 | 0.0013 | — | — | 0.1776 | 3.8491 | 0.0445 | -0.0133 | -0.0152 |
| share_d32_n256 | D | 0.5371 | 0.5391 | 0.0020 | 0.0013 | — | — | 0.1790 | 3.8473 | 0.0450 | -0.0132 | -0.0152 |
| share_d32_n1024 | B | 0.5715 | 2.6236 | 2.0522 | 0.6641 | — | — | 3.7031 | 3.5572 | 1.0387 | 2.3659 | 0.3137 |
| share_d32_n1024 | C | 0.2567 | 0.2569 | 0.0003 | 0.0002 | — | — | 0.0516 | 5.3500 | 0.0080 | -0.0008 | -0.0010 |
| share_d32_n1024 | D | 0.2572 | 0.2580 | 0.0008 | 0.0003 | — | — | 0.0697 | 5.3148 | 0.0119 | 0.0002 | -0.0005 |

Positive ΔNLL/ΔBrier/ΔAUROC/ΔAP means the frozen full model benefits from its interaction component; gaps are NLL(model) − NLL(A), so negative full − A means C/B/D beats retrained additive A. B carries massive interaction in multiclass share (RMS fraction ≈1; removal deeply hurts B), while C's share interactions are almost suppressed and C still strongly beats B. In synergy d32/n1024 all three methods rely on interaction (+0.0302 nats, AUROC +≈0.21, AP +≈0.15) and beat A by ~0.028 nats; in other synergy cells interaction removal penalties are small/uncertain. This distinguishes model reliance (fixed-fit removal) from retrained additive utility (A on identical evaluation pairs): in synergy d32/n1024 C's no-interaction fit is only +0.0019 nats worse than retrained A (below practical margin) while full C is −0.0283 nats better than A, localizing the gain to the fitted interaction component.

### Table 5.2 C prediction reproduction and selected configurations

| Slice | Exact A | Exact B | Exact F | Near | Materially distinct | Exact both |
|---|---|---|---|---|---|---|
| All cells (80) | 24 | 18 | 42 | 0 | 38 | 0 |
| synergy (40) | 5 | 18 | 23 | 0 | 17 | 0 |
| share (40) | 19 | 0 | 19 | 0 | 21 | 0 |

C selected additive infinity fallback in 24/80 cells (5 synergy, 19 share), equal-penalty diagonal in 18/80 (all synergy), and finite separate penalties in 38/80 (17 synergy, 21 share). Exact A reproduction = 24, exact B = 18, exact F = 42; near = 0; materially distinct = 38. Probability-distance summaries: synergy mean max-abs diff C−A 0.3021, C−B 0.0112, C−F 0.0060; share C−A 0.1313, C−B 0.9805, C−F 0.1313. Thus C frequently collapses to a protected additive/shared-bilinear solution and is genuinely distinct when finite separate penalties select asymmetric regularization.

### Table 5.3 Selected penalties, effective df, and fallback frequencies

| Model | Synergy effective df (mean ± SD, n=40) | Recovered solver counts (80 cells) | Single-class fallbacks |
|---|---|---|---|
| A | 1.948 ± 1.710 | {'sklearn_lbfgs_binary': 38, 'scipy_lbfgsb_multiclass_preconditioned_svd_whitened': 30, 'scipy_lbfgsb_multiclass_preconditioned_plus_newton_cg_polish_svd_whitened': 10, 'scipy_lbfgsb_fallback': 2} | 0 |
| B | 42.732 ± 47.246 | {'sklearn_lbfgs_binary': 24, 'scipy_lbfgsb_multiclass_preconditioned_svd_whitened': 30, 'scipy_lbfgsb_fallback': 16, 'scipy_lbfgsb_multiclass_preconditioned_plus_newton_cg_polish_svd_whitened': 10} | 0 |
| C | 42.456 ± 47.150 | {'sklearn_lbfgs_binary': 16, 'scipy_lbfgsb_multiclass_preconditioned_svd_whitened': 30, 'scipy_lbfgsb_fallback': 7, 'scipy_lbfgsb_multiclass_preconditioned_plus_newton_cg_polish_svd_whitened': 10, 'scipy_lbfgsb_c': 16, 'sklearn_transformed_design_fallback_newton-cholesky': 1} | 0 |
| D | 42.748 ± 46.895 | {'sklearn_lbfgs_binary': 15, 'scipy_lbfgsb_multiclass_preconditioned_svd_whitened': 30, 'scipy_lbfgsb_fallback': 7, 'scipy_lbfgsb_multiclass_preconditioned_plus_newton_cg_polish_svd_whitened': 10, 'scipy_lbfgsb_c': 17, 'sklearn_transformed_design_fallback_newton-cholesky': 1} | 0 |
| F | 42.449 ± 47.492 | {'sklearn_lbfgs_binary': 24, 'scipy_lbfgsb_multiclass_preconditioned_svd_whitened': 30, 'scipy_lbfgsb_fallback': 16, 'scipy_lbfgsb_multiclass_preconditioned_plus_newton_cg_polish_svd_whitened': 10} | 0 |
| A_matched | 2.274 ± 1.886 | {'sklearn_lbfgs_binary': 38, 'scipy_lbfgsb_multiclass_preconditioned_svd_whitened': 30, 'scipy_lbfgsb_multiclass_preconditioned_plus_newton_cg_polish_svd_whitened': 10, 'scipy_lbfgsb_fallback': 2} | 0 |
| B_matched | 50.158 ± 58.385 | {'sklearn_lbfgs_binary': 19, 'scipy_lbfgsb_multiclass_preconditioned_svd_whitened': 30, 'scipy_lbfgsb_fallback': 21, 'scipy_lbfgsb_multiclass_preconditioned_plus_newton_cg_polish_svd_whitened': 10} | 0 |
| F_matched | 49.843 ± 58.646 | {'sklearn_lbfgs_binary': 19, 'scipy_lbfgsb_multiclass_preconditioned_svd_whitened': 30, 'scipy_lbfgsb_fallback': 21, 'scipy_lbfgsb_multiclass_preconditioned_plus_newton_cg_polish_svd_whitened': 10} | 0 |

- C selected penalty configurations: `{'infinity_additive_fallback': 24, 'equal_penalty_diagonal': 18, 'separate_finite_nondiagonal': 38}`; D: `{'equal_penalty_diagonal': 22, 'separate_finite_nondiagonal': 58}`; F family: `{'A': 45, 'B': 35}`; F_matched family: `{'A': 45, 'B': 35}`.

- Share effective df is null by design because frozen A2-S4 defined effective df only for binary K=2; no multiclass df was invented. All recovered single-class fallbacks = 0. Source A2-S4 optimization diagnostics (full inner CV) recorded 39,081 fits, 3 solver fallbacks, 0 single-class fallbacks, 2,356 SVD-chosen and 1,644 random-chosen rank initializations, and 463/4,000 rank relaxed-gradient acceptances.

- Computational cost is taken from existing A2-S4 receipts to avoid double counting: source experiment CPU 47,489.392s (13.1915h), wall 12,405.164s; A2-S4D recovery added 423.209s CPU for 497 unique final fits serving 800 model rows (303 reused fits). Source condition CPU sum 47421.085s; no claim of new wall-clock superiority is made.

## 6. Task 4 — Paired seed-level inference and equivalence

### Table 6.1 Primary NLL contrast decisions (C vs comparator; Δ = NLL(comparator) − NLL(C), positive favors C)

| Comparator | C practical advantage (of 8) | C practical disadvantage | Inconclusive |
|---|---|---|---|
| A | 1 | 0 | 7 |
| B | 4 | 0 | 4 |
| D | 0 | 0 | 8 |
| F | 0 | 0 | 8 |
| A_matched | 1 | 0 | 7 |
| B_matched | 4 | 0 | 4 |
| F_matched | 0 | 0 | 8 |

Non-inconclusive primary NLL contrasts:

| Condition | Comparator | Mean ΔNLL | Adjusted 95% CI | Decision |
|---|---|---|---|---|
| synergy_d32_n1024 | A | 0.02827 | [+0.01522, +0.04133] | C_PRACTICAL_ADVANTAGE |
| synergy_d32_n1024 | A_matched | 0.02844 | [+0.01533, +0.04156] | C_PRACTICAL_ADVANTAGE |
| share_d8_n256 | B | 0.50736 | [+0.39970, +0.61502] | C_PRACTICAL_ADVANTAGE |
| share_d8_n256 | B_matched | 0.50667 | [+0.40136, +0.61198] | C_PRACTICAL_ADVANTAGE |
| share_d8_n1024 | B | 0.35287 | [+0.21195, +0.49379] | C_PRACTICAL_ADVANTAGE |
| share_d8_n1024 | B_matched | 0.31763 | [+0.20489, +0.43038] | C_PRACTICAL_ADVANTAGE |
| share_d32_n256 | B | 0.53214 | [+0.45226, +0.61203] | C_PRACTICAL_ADVANTAGE |
| share_d32_n256 | B_matched | 0.53362 | [+0.45189, +0.61535] | C_PRACTICAL_ADVANTAGE |
| share_d32_n1024 | B | 0.31478 | [+0.21389, +0.41567] | C_PRACTICAL_ADVANTAGE |
| share_d32_n1024 | B_matched | 0.31366 | [+0.21623, +0.41109] | C_PRACTICAL_ADVANTAGE |

### Table 6.2 Primary interaction-reliance decisions (Δ = NLL(interaction-removed) − NLL(full), positive = reliance)

| Model | Practical reliance (of 8) | Removal practically improves | Inconclusive |
|---|---|---|---|
| B | 5 | 0 | 3 |
| C | 1 | 0 | 7 |
| D | 1 | 0 | 7 |

| Condition | Model | Mean ΔNLL | Adjusted 95% CI | Decision |
|---|---|---|---|---|
| synergy_d32_n1024 | B | 0.03017 | [+0.01787, +0.04247] | INTERACTION_RELIANCE_PRACTICAL |
| synergy_d32_n1024 | C | 0.03018 | [+0.01787, +0.04249] | INTERACTION_RELIANCE_PRACTICAL |
| synergy_d32_n1024 | D | 0.03018 | [+0.01787, +0.04249] | INTERACTION_RELIANCE_PRACTICAL |
| share_d8_n256 | B | 1.17473 | [+0.85344, +1.49602] | INTERACTION_RELIANCE_PRACTICAL |
| share_d8_n1024 | B | 2.29013 | [+1.48994, +3.09033] | INTERACTION_RELIANCE_PRACTICAL |
| share_d32_n256 | B | 1.58678 | [+1.30740, +1.86617] | INTERACTION_RELIANCE_PRACTICAL |
| share_d32_n1024 | B | 2.05217 | [+1.72303, +2.38131] | INTERACTION_RELIANCE_PRACTICAL |

### Table 6.3 Primary synergy discrimination contrasts (C minus comparator; adjusted M=32)

| Comparator | Metric | C adjusted advantage (of 4) | Comparator advantage | Inconclusive |
|---|---|---|---|---|
| A | auroc | 3 | 0 | 1 |
| A | average_precision | 3 | 0 | 1 |
| B | auroc | 0 | 0 | 4 |
| B | average_precision | 0 | 0 | 4 |
| D | auroc | 0 | 0 | 4 |
| D | average_precision | 0 | 0 | 4 |
| F | auroc | 0 | 0 | 4 |
| F | average_precision | 0 | 0 | 4 |

| Condition | Comparator | Metric | Mean diff | Adjusted 95% CI | Decision |
|---|---|---|---|---|---|
| synergy_d8_n1024 | A | auroc | 0.0814 | [+0.0119, +0.1510] | C_ADJUSTED_ADVANTAGE |
| synergy_d8_n1024 | A | average_precision | 0.0389 | [+0.0012, +0.0766] | C_ADJUSTED_ADVANTAGE |
| synergy_d32_n256 | A | auroc | 0.0893 | [+0.0562, +0.1224] | C_ADJUSTED_ADVANTAGE |
| synergy_d32_n256 | A | average_precision | 0.0381 | [+0.0224, +0.0537] | C_ADJUSTED_ADVANTAGE |
| synergy_d32_n1024 | A | auroc | 0.2088 | [+0.1679, +0.2497] | C_ADJUSTED_ADVANTAGE |
| synergy_d32_n1024 | A | average_precision | 0.1501 | [+0.0882, +0.2120] | C_ADJUSTED_ADVANTAGE |

### Table 6.4 Practical equivalence via TOST (margin ±0.005 nats, Bonferroni M=16)

| Comparison | Condition | Mean ΔNLL | Adjusted equivalence CI | Equivalent | Decision |
|---|---|---|---|---|---|
| C_vs_F | synergy_d8_n256 | 0.00004 | [-0.00006, +0.00014] | yes | EQUIVALENT |
| C_vs_F | synergy_d8_n1024 | -0.00020 | [-0.00100, +0.00059] | yes | EQUIVALENT |
| C_vs_F | synergy_d32_n256 | 0.00003 | [-0.00003, +0.00008] | yes | EQUIVALENT |
| C_vs_F | synergy_d32_n1024 | 0.00003 | [-0.00007, +0.00013] | yes | EQUIVALENT |
| C_vs_F | share_d8_n256 | -0.00008 | [-0.00040, +0.00024] | yes | EQUIVALENT |
| C_vs_F | share_d8_n1024 | -0.00066 | [-0.00276, +0.00143] | yes | EQUIVALENT |
| C_vs_F | share_d32_n256 | 0.01522 | [-0.00298, +0.03343] | no | INCONCLUSIVE |
| C_vs_F | share_d32_n1024 | 0.00103 | [-0.00229, +0.00436] | yes | EQUIVALENT |
| C_vs_D | synergy_d8_n256 | -0.00050 | [-0.00130, +0.00030] | yes | EQUIVALENT |
| C_vs_D | synergy_d8_n1024 | 0.00000 | [+0.00000, +0.00000] | yes | EQUIVALENT |
| C_vs_D | synergy_d32_n256 | 0.00000 | [+0.00000, +0.00000] | yes | EQUIVALENT |
| C_vs_D | synergy_d32_n1024 | 0.00000 | [+0.00000, +0.00000] | yes | EQUIVALENT |
| C_vs_D | share_d8_n256 | 0.00029 | [-0.00357, +0.00415] | yes | EQUIVALENT |
| C_vs_D | share_d8_n1024 | 0.00004 | [-0.00054, +0.00061] | yes | EQUIVALENT |
| C_vs_D | share_d32_n256 | 0.00001 | [-0.00001, +0.00003] | yes | EQUIVALENT |
| C_vs_D | share_d32_n1024 | 0.00049 | [-0.00071, +0.00169] | yes | EQUIVALENT |

C vs F: 7/8 equivalence, 0 superior, 1 inconclusive (share d32/n256). C vs D: 8/8 equivalence, 0 superiority. Unadjusted TOST gives the same counts. Degenerate zero-difference paired contrasts (exact identical predictions) are correctly treated as equivalent within the margin. Failure to reject superiority is never reported as equivalence.

## 7. Evidence-based conclusions (retrospective/exploratory)

1. **Synergy discrimination: partially established.** C's AUROC/AP exceed retrained additive A in 3/4 synergy cells with adjusted 95% CIs above 0, but not d8/n256 and never significantly above B, D, or CV F. This supports genuine ranking discrimination from interaction-aware fusion over additive training in those cells, not a unique discrimination advantage of separate shrinkage.

2. **Interaction-dependent predictive improvement: narrow support only.** C relies on interaction for practical NLL in only synergy d32/n1024; five share cells are practically equivalent to A after tiny penalties and all other synergy cells inconclusive. In that one cell C beats A by +0.02827 nats and interaction removal costs +0.03018 nats, while C's no-interaction fixed additive fit is only ~0.0019 nats worse than retrained A; the gain is specifically interaction-dependent there. General interaction-utility claim is unsupported.

3. **Shrinkage protection vs interaction enhancement.** The dominant effect is protective: B's large shared interaction is harmful in multiclass share (huge B interaction RMS, huge no-interaction NLL penalty, and C beats B by 0.315–0.532 nats across all share cells) while C's selected interaction is nearly zero or additive fallback in most cells. Separate shrinkage is not globally anti-interaction: in synergy d32/n1024 it retains and relies on a real interaction component.

4. **C versus conventional CV.** No superiority evidence (0/8 practical advantages, 0 disadvantages); adjusted TOST equivalence holds in 7/8 cells and is inconclusive only in share d32/n256. C versus D is equivalent in 8/8 cells. Defensible claim: comparable to conventional CV within the prespecified margin in 7/8 cells, not superior; one cell unresolved.

5. **ACM MM defensibility.** Present as a mechanistic diagnostic of when separate interaction shrinkage helps (protecting against harmful multiclass interactions and matching CV) and when genuine interaction utility appears (high-capacity synergy), with explicit negative/equivocal results. Do not claim broad interaction superiority, probability-calibration superiority, or real-data generality. A prospective external-real-data study would require separate authorization and is outside A2-S4D.

## 8. Independent verification, controls, tests, and resources

- **Independent verification receipt (`A2S4D_INDEPENDENT_VERIFICATION_RECEIPT.json`, SHA `e74f5fa6c5d239a43cdd80ea89736bfd872071723b73f1727484f40f764800e9`):** `A2S4D_INDEPENDENT_VERIFICATION_VERIFIED`, 47/47 checks passed, zero production imports. Replayed 400 Task 2 rows, 4000 reliability-bin rows, 448 secondary contrasts, 240 mechanism rows, 56 model NLL contrasts, 24 reliance rows, 32 synergy discrimination rows, and 16 TOST rows (metric tolerance 1e-7).

- **Representative independent refits:** 2 conditions × 10 models (42:synergy_d32_n1024, 42:share_d8_n256): all optimizers successful; PCA hashes match frozen manifest; max absolute probability difference `2.077e-05` and max metric difference `2.471e-07` (tolerances 1e-4). Positive/negative controls and fail-closed tamper-detection controls all passed (2 fail-closed controls).

- **Regression tests:** additive A2-S4D tests 7/7 passed; complete Paper A suite 132/132 passed (including all historical A0–A2-S4 tests), no package installs. Failed/interrupted development and verifier attempts are preserved in external stage logs; superseded public receipts are preserved externally.

- **Resources (status `A2S4D_ALL_AUTHORIZED_CAPS_WITHIN`):** 0.1977 CPU-core-hours total estimate against 4.0h cap (measured completed/failed attempts 681.58s + conservative pre-attempt overhead 30.0s + accounting self 0.024s); 21 attempts counted including 6 failed attempts with preserved logs. GPU 0/0h; source/weight transfer 0B (cap 0B); new storage 0.2784 GiB against 1GiB cap (external stage 297,643,652 bytes; public A2-S4D additions 1,314,555 bytes). Private predictions/features/manifests remain external and never committed.

## 9. Limitations and stop boundary

- Retrospective/exploratory diagnostic of already observed A2-S4 synthetic outcomes; not a prospective confirmation and not evidence on real multimedia data, CoMM pretraining, backbone training, LSMI, or selector optimization.
- Reduced A2-S4 design only (synergy and share tasks, d={8,32}, n={256,1024}, 10 seeds); no unique1/unique2; E1/E4 rank models not recovered; rank cost/fallback numbers are reused from receipts.
- Synergy positive prevalence ~9.83% makes accuracy and threshold-0.5 F1/recall misleading as sole utility measures; probabilities are under-confident by calibration slope>1 and high MCE, and no recalibration/threshold optimization was performed on evaluation labels.
- C/D/F share many exact selected fits (wrapper reuse; C exact B 18, exact A 24, near 0). Equivalence can reflect identical predictions as well as statistical similarity and does not imply equality outside the ±0.005-nat margin. share d32/n256 remains inconclusive.
- Strict multiplicity-adjusted intervals leave most synergy discrimination contrasts vs B/D/F and most model contrasts inconclusive; descriptive point estimates (e.g., share d32/n256 C−F +0.0152) are exploratory only. No new selector was introduced.
- **Stop boundary:** STOP after A2-S4D. No A2-S5, external/real data, new downloads, backbone or CoMM training, LSMI, selector revival, historical protocol modification, unrelated branches, or TIL-2 without separate explicit approval.

## 10. Reproducibility and artifact pointers

- Public code: `a2s4d_{common,run_logged,preflight,protocol_freeze,recover_predictions,task1_parity,metrics,diagnostics,independent_verification,resource_accounting,write_report}.py`; tests `acmmm/paper_a/tests/test_a2s4d_diagnostics.py`.

- Public config/receipts: `acmmm/paper_a/A2S4D_DIAGNOSTIC_CONFIG.json` and `acmmm/paper_a/receipts/A2S4D_*.json` (preflight, protocol freeze, task1 recovery parity, task2 synergy diagnostics, task3 mechanism, task4 statistical interpretation, independent verification, resource accounting, final verification).

- External private stage `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4d/`: recovered prediction arrays, private detailed diagnostics, attempt ledger/manifest, feature/checkpoint source references, and all logs/superseded receipts. Never committed; public receipt contains aggregate results and hashes only.
