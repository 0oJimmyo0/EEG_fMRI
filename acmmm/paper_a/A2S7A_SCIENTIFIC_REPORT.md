# ACM MM 2027 Paper A — A2-S7A Mathematical Mechanism and Retrospective Projection Audit: Scientific Report

**Starting commit:** `c729d1bccb979b62d05e856f87cb82afaafefc95` (`codex/acmmm-audit`). **Frozen retrospective config SHA-256:** `01be9d6ecaecdd0e112808da070ac81b58bb369f3c8827b030a09b55c58715ba`. **Protocol freeze receipt SHA-256:** `b45acc26315ece9c9cc47411bcd606d6f82a64fdea621b8039201eeac825be81`. **Math / mechanism / independent receipt SHA-256:** `110a50b1ce762f2f98d71e7143278b4d9174b1c8c0e131ff04a629bbfbf04cc1` / `a20dad1b26db04350e84d919313f965e9d6d2604cfc74e329838746d3489d2b9` / `e8c909635b911954b482e11107f3b471a24199a107b549e49f3a8f92b323bf8c`. **Final verification status:** see `receipts/A2S7A_FINAL_VERIFICATION_RECEIPT.json` after final verification. **Scope:** mathematical qualification and retrospective mechanism audit of frozen A2-S6A/A2-S6B development artifacts only; no sealed evaluation, reserve access, new datasets, new supervised training, backbone training/retraining, package installation, historical modification, or A2-S7B.

## 1. Executive summary and final classification

- **Mathematical gate:** `A2S7A_MATH_VERIFIED` (20/20 checks). It independently verifies bilinear/EMAP algebra, the joint-versus-product projection identity, the shared-support and full-support counterexample regimes, and nested-logistic forward-KL/supervised score conditions with ridge corrections. Failed conjectures are documented in Section 4 and the mathematical appendix.
- **Primary d=32 A2-S6B classification (all interaction architectures):** `SURVIVES_IN_ONE_NEURAL_ARCHITECTURE`, `SUPPORTED_IN_ONE_DATASET_TASK`, and `MULTIPLE_PROJECTIONS`. Simultaneous reliance–utility support (adjusted L>0 and U<0) occurs in **3/64** cells, all in Enrico LRTF: D1, D2, and new D2-I. Practical-both flags occur in **12/64** cells.
- **d=8 exploratory sensitivity:** `SURVIVES_IN_TWO_OF_THREE_NEURAL_ARCHITECTURES`, `SUPPORTED_IN_MULTIPLE_DATASET_TASKS`, `MULTIPLE_PROJECTIONS`; **13/64** simultaneous-support cells (Enrico MIF D1/D2/D2-I; HAR LRTF D1/D2/D2-I/D2-S/D3; HAR MIF D1/D2/D2-I/D2-S/D3) and **21/64** practical-both cells. This remains exploratory sensitivity, not a primary claim.
- **Historical A2-S6A bilinear B:** the frozen mechanism family gives `SUPPORTED_IN_MULTIPLE_DATASET_TASKS` at d=32 (6 supported cells: Enrico and UCI HAR D0, D1, D2-I) and `SUPPORTED_IN_ONE_DATASET_TASK` at d=8 (Enrico D0, D1, D2-I, D2-S). D2-I retains simultaneous support where D3/D2-S largely remove positive reliance.
- **Mechanism headline:** the A2-S5/A2-S6 reliance–utility disagreement is **projection-geometry sensitive**. For bilinear functions, product-marginal D2 differs from joint additive D3 by an intercept term \(E[h]\) plus a covariance-weighted mixed-moment slope correction \(\Sigma^\dagger E[Xh]\). The slope correction dominates empirically. Pairwise D3-minus-D2 loss differences are practically negative in 8/16 d=32 cells (all LRTF/MIF task cells), and the only supported D2-to-D3 sign reversal is **Enrico LRTF at d=32** (L_D2=+0.2079; L_D3=-0.1569; paired D3-D2=-0.3648, adjusted CI [-0.4289, -0.3007]).
- **Projection-retraining gap G=NLL(Pf)-NLL(ADD):** d=32 practical positive in **38/64** cells, practical negative in **0**, inconclusive in **26**. At d=8: **29/64** positive, **0** negative. G is concentrated in factorized bilinear architectures: at d=32, CONCAT 0/16 positive, LRTF 14/24, MIF 24/24; excluding MIF leaves 14/40 positive, and excluding both MIF and LRTF leaves CONCAT 0/16.
- **Architecture conclusion:** ADD/linear-unimodal models remain strongest or near-strongest; interaction-capable architectures do not broadly beat supervised additive retraining. LRTF and MIF are exactly affine-plus-bilinear (factorized/bottlenecked) functions, not general nonlinear interaction models; CONCAT is the only nonlinear interaction neural architecture and shows no simultaneous reliance–utility support and no practical positive projection-retraining gap. MIF is poor and initialization-unstable, especially at d=32.
- **Competing explanations:** teacher predictive quality, calibration, and initialization sensitivity are materially associated with gaps. Across full-model cells, G_D3 correlates positively with teacher NLL (Pearson 0.543, Spearman 0.332) and with seed NLL SD (Spearman 0.625); where binary calibration slope exists, worse calibration is strongly associated with larger gaps (interaction Spearman -0.839). These are descriptive associations, not causal attributions, and empirical n is small.
- **Retained D4 results:** historical A2-S6B D4 nonlinear additive logit distillation remains distinct from forward-KL projection and from D3 linear projection. At d=32 D4 reduces the gap versus D1 in 7/12 cells but versus D3 in only 1/12 (1 increase, 10 inconclusive); at d=8, 5/12 vs D3 3/12 reductions, 0 increases. D4 is partial, not uniformly gap-closing.
- **Verification:** independent standalone verifier `A2S7A_INDEPENDENT_VERIFICATION_VERIFIED` (21/21 checks, zero production imports), full metric/statistical replay max absolute difference 4.44e-16, effective logit parity all 240 models <=1.77e-5, fail-closed coefficient/sign/leakage/centering tams all passed.

## 2. Task 0 — Preflight, frozen inputs, and prior exposure

Preflight status `A2S7A_PREFLIGHT_VERIFIED` (12/12 checks) at starting commit `c729d1bccb979b62d05e856f87cb82afaafefc95` on branch `codex/acmmm-audit`, with clean tracked worktree plus authorized new A2-S7A files. Historical A2-S5/A2-S6A/A2-S6B public hashes were checked and preserved; private frozen model/projection artifact manifests were verified in place. Official reference pins: EMAP commit `b14bed3dbb4b2bba417fa4974f113506e596483c` (`emap.py` SHA-256 `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e`) and MultiBench commit `49f9be224f342de005b7f001281f33df4301eb22` (`common_fusions.py` SHA-256 `f2ac6316a519cb8d2de98db5d3af0180e3899a6480fb948272f08b126ffcd1fb`). Existing local pinned reference copies were reused with zero new network transfer.
All A2-S6A and A2-S6B reports/receipts were visible before this audit; every A2-S7A analysis is explicitly retrospective. Task 1 mathematical qualification and synthetic controls were completed before Task 2 protocol freeze; no new empirical mechanism outcomes were computed before freeze. The frozen config SHA-256 is `01be9d6ecaecdd0e112808da070ac81b58bb369f3c8827b030a09b55c58715ba`. Local private filesystem path fields were removed from public preflight/math receipts by public-safe redaction without changing statuses, checks, hashes, or numerical content (redaction receipt `cd5ac1c579a865d1605ce6dd0d29cca5c97aa577db358c495b17bc2cb4a6920d`).

## 3. Task 1 — Mathematical qualification in brief

The full derivations, assumptions, and failed conjectures are in `A2S7A_MATHEMATICAL_APPENDIX.md`. Key qualified results:
1. **Function classes.** Historical A2-S6A B and A2-S6B LRTF/MIF are affine-plus-bilinear in the supplied PCA features: \(f_k(z_1,z_2)=b_k+a_{1,k}^\top z_1+a_{2,k}^\top z_2+z_1^\top W_{:,:,k}z_2\). LRTF's product of factors gives \(W_{i,j,k}=\sum_{r,h}W^h_{k,h}w^f_rF_1[r,i+1,h]F_2[r,j+1,h]\); MIF gives \(W_{i,j,k}=\sum_h W^h_{k,h}W_{i,j,h}\). Neither contains a hidden nonlinear activation. ADD is nonlinear additive ReLU MLPs; CONCAT is a nonlinear ReLU MLP on concatenated features.
2. **Joint minus product projection.** For centered \(X=[X_1;X_2]\), covariance \(\Sigma\), and \(h_k=X_1^\top W_{:,:,k}X_2\), the exact identity is \(P_{\mathrm{joint}}(f_k)-P_{\mathrm{product}}(f_k)=E[h_k]+X^\top\Sigma^\dagger E[Xh_k]\). The intercept shift is \(E[h]\); the slope correction is \(\Sigma^\dagger E[Xh]\). Rank deficiency is handled by the Moore-Penrose inverse because \(E[Xh]\perp\ker\Sigma\). Under independent centered modalities both terms vanish and D3=D2.
3. **Interaction counterexample.** With balanced \(X_1=X_2\in\{-1,+1\}\), independent balanced labels, and \(f=t+c(X_1X_2-1)\), \(f\equiv t\) on support; product-marginal EMAP gives \(t-c\), so \(L(c,t)=\ell(t-c)-\ell(t)\to+\infty\) linearly while observed predictions and \(U=\log2-\ell(t)<0\) stay fixed for any fixed \(t\neq0\). In the full-support mismatch extension \(P(X_2\neq X_1)=p\), exact \(L_p\to+\infty\) only for \(p<1/2\), to \(-\infty\) for \(p>1/2\), and to a finite limit at \(p=1/2\); fixed utility additionally requires \(p(c)c\) finite as \(p\to0\). The naive conjecture that the pathology persists for all rare-mismatch mixtures is false.
4. **Forward-KL versus supervised retraining.** For same-sample logistic teacher and nested additive logistic student, teacher FOC on nested features gives \(S^T_{j,k}=\sum_i(p^f_{ik}-y_{ik})\psi_j=-\lambda^T_jw^T_{j,k}\). Coincidence of forward-KL and supervised student optima requires \(\lambda^T_jw^T_{j,k}+(\lambda^S_j-\lambda^K_j)v_{j,k}=0\). With an unpenalized teacher on nested features and equal student ridge penalties, the optima coincide exactly (finite sample). Teacher ridge induces a nonzero score correction \(-\sum_{j,k}\lambda^T_jw^T_{j,k}v_{j,k}\); adding it to the KL objective restores coincidence. Nonlinear students, nonstationary teachers, and logit-MSE objectives (D3/D4) break the equivalence.
Math receipt: A2S7A_MATH_VERIFIED (20/20 checks; failed conjectures preserved in receipt). Key numeric errors: exhaustive EMAP identity <=1e-15, rank-deficient joint-product formula <=1e-15, nested unpenalized KL/supervised parameter difference <=1e-9, ridge-corrected difference <=1e-8, uncorrected ridge difference ~1e-2.

## 4. Task 2 — Frozen retrospective mechanism protocol

The frozen protocol retains every existing A2-S6A/A2-S6B full-budget development condition (`mosi_lv`, `mosi_la`, `enrico_sw`, `har_ag`; d=32 primary and d=8 sensitivity; budget 100%; five grouped outer folds; three initialization seeds per fold averaged within groups for A2-S6B). New projections are defined only for eligible bilinear models (A2-S6B LRTF/MIF and historical A2-S6A B) in outer-training-centered coordinates:
- `D2`: training-reference product-marginal EMAP; equality to the bilinear affine form verified.
- `D2-I`: D2 with the joint OLS intercept \(c_3\) but original D2 slopes.
- `D2-S`: D2 with joint OLS slopes \(A_1,A_2\) but original D2 intercept.
- `D3`: full joint linear additive least-squares projection; exact identity \(D3=D2-I+D2-S-D2\).
- Historical D1/D4 are retained; D4 is explicitly not forward-KL and not supervised retraining.
All projections fit on outer-training features and frozen teacher logits only; evaluation labels are never used. Paired inference is at the independent group level with two-sided t intervals and Bonferroni-adjusted CIs within each declared family; seeds/folds are not independent subjects. Frozen families: A2-S6B main L/U M=128 per dim (64 cells×2); G M=64; direct D3-D2 M=16; sequential contrasts M=48; symmetric attribution M=16; A2-S6A B L/U M=40, G M=20, direct M=4, sequential M=24, attribution M=8. Practical margin is ±0.005 nats. Full family definitions are in `A2S7A_FROZEN_ANALYSIS_CONFIG.json` and aggregate Table A1.

## 5. Task 3 — Architecture/function-class findings

Effective coefficient recovery used frozen parameters only. Across all 240 eligible A2-S6B LRTF/MIF models (4 tasks×2 dims×5 folds×3 seeds×2 architectures), the maximum absolute logit parity versus original frozen logits is **1.77e-5** (max per-case RMS 7.99e-7), D2 parity **3.41e-6**, D3 parity **2.24e-6**, and D3 coefficient parity **2.10e-7**. Independent extraction reproduced the effective coefficients and private projections to <=1e-12. A2-S6A historical B parameter/logit parity is **1.02e-5** with D2/D3 parity <=2e-13; moment identity errors are <=8.7e-13 across all cases. Effective ranks and norms are reported in aggregate Table A4.
Functional interpretation:
- **ADD:** two nonlinear ReLU modality MLPs width 30 with summed logits; no cross interaction. It is the supervised retrained additive comparator and often the best or near-best predictor on every task.
- **CONCAT:** capacity-matched nonlinear ReLU MLP on concatenated features; broader non-additive nonlinear function class, not a factorized bilinear model. It shows no simultaneous survival and no practical positive G at either dim.
- **LRTF/MIF:** exactly bilinear in supplied PCA features; factorized/bottlenecked interaction representation with no hidden nonlinearity. They should not be described as general nonlinear interaction architectures. Across recovered models, LRTF has lower interaction norm than MIF at d=32 (mean Frobenius norm ~2.28 vs 4.64); parameter counts and rank summaries are in aggregate Tables A2 and A4.
- **U1/U2 unimodal MLPs** remain strong on MOSI and HAR in the historical A2-S6B metrics; interaction-capable models do not broadly outperform additive retraining. MIF is particularly poor and high-variance (e.g., median/mean teacher group NLL for MIF at d=32 is ~1.55 MOSI L+V, ~1.40 MOSI L+A, ~3.21 Enrico, ~1.19 HAR; seed SDs up to 0.77).

## 6. Task 3 — Reliance, utility, reversal, and attribution

### 6.1 Primary simultaneous reliance–utility matrix (d=32, selected cells)

| task | arch | P | L | L adj CI | U | U adj CI | G | G adj CI | sim L>0&U<0 | LU decision |
|---|---|---|---|---|---|---|---|---|---|---|
| Enrico | LRTF | D1 | +0.2129 | [+0.1261, +0.2997] | -0.4884 | [-0.5828, -0.3941] | +0.7014 | [+0.5969, +0.8059] | True | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| Enrico | LRTF | D2 | +0.2079 | [+0.1211, +0.2947] | -0.4884 | [-0.5828, -0.3941] | +0.6964 | [+0.5927, +0.8000] | True | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| Enrico | LRTF | D2-I | +0.1268 | [+0.0408, +0.2129] | -0.4884 | [-0.5828, -0.3941] | +0.6153 | [+0.5149, +0.7157] | True | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| Enrico | LRTF | D2-S | -0.0989 | [-0.1737, -0.0242] | -0.4884 | [-0.5828, -0.3941] | +0.3895 | [+0.3081, +0.4709] | False | NOT_SUPPORTED_SIMULTANEOUS |
| Enrico | LRTF | D3 | -0.1569 | [-0.2330, -0.0808] | -0.4884 | [-0.5828, -0.3941] | +0.3315 | [+0.2524, +0.4107] | False | NOT_SUPPORTED_SIMULTANEOUS |
| Enrico | LRTF | D4 | -0.0473 | [-0.1249, +0.0303] | -0.4884 | [-0.5828, -0.3941] | +0.4411 | [+0.3541, +0.5282] | False | NOT_SUPPORTED_SIMULTANEOUS |
| Enrico | MIF | D1 | -0.2201 | [-0.3731, -0.0672] | -1.3583 | [-1.5140, -1.2026] | +1.1382 | [+1.0176, +1.2587] | False | NOT_SUPPORTED_SIMULTANEOUS |
| Enrico | MIF | D2 | -0.2319 | [-0.3851, -0.0787] | -1.3583 | [-1.5140, -1.2026] | +1.1264 | [+1.0062, +1.2467] | False | NOT_SUPPORTED_SIMULTANEOUS |
| Enrico | MIF | D2-I | -0.2518 | [-0.4057, -0.0979] | -1.3583 | [-1.5140, -1.2026] | +1.1065 | [+0.9872, +1.2258] | False | NOT_SUPPORTED_SIMULTANEOUS |
| Enrico | MIF | D3 | -0.5358 | [-0.6828, -0.3887] | -1.3583 | [-1.5140, -1.2026] | +0.8226 | [+0.7214, +0.9237] | False | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR | LRTF | D1 | +0.4156 | [+0.1574, +0.6738] | -0.1638 | [-0.3344, +0.0069] | +0.5793 | [+0.4205, +0.7382] | False | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR | LRTF | D2 | +0.3905 | [+0.1726, +0.6083] | -0.1638 | [-0.3344, +0.0069] | +0.5542 | [+0.4321, +0.6763] | False | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR | LRTF | D2-I | +0.3338 | [+0.1220, +0.5456] | -0.1638 | [-0.3344, +0.0069] | +0.4975 | [+0.3839, +0.6112] | False | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR | LRTF | D2-S | -0.0507 | [-0.2327, +0.1313] | -0.1638 | [-0.3344, +0.0069] | +0.1130 | [-0.0027, +0.2288] | False | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR | LRTF | D3 | -0.0619 | [-0.2376, +0.1138] | -0.1638 | [-0.3344, +0.0069] | +0.1018 | [-0.0155, +0.2192] | False | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR | MIF | D1 | +0.2425 | [-0.1643, +0.6493] | -0.9481 | [-1.2968, -0.5995] | +1.1906 | [+0.9935, +1.3878] | False | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR | MIF | D2 | +0.2014 | [-0.1974, +0.6001] | -0.9481 | [-1.2968, -0.5995] | +1.1495 | [+0.9884, +1.3106] | False | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR | MIF | D2-I | +0.1763 | [-0.2181, +0.5708] | -0.9481 | [-1.2968, -0.5995] | +1.1245 | [+0.9634, +1.2855] | False | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR | MIF | D3 | -0.3038 | [-0.5669, -0.0407] | -0.9481 | [-1.2968, -0.5995] | +0.6443 | [+0.4722, +0.8163] | False | NOT_SUPPORTED_SIMULTANEOUS |

The full d=32 and d=8 matrices are in aggregate Tables A6.32 and A6.8. Only Enrico LRTF D1, D2, and D2-I meet simultaneous adjusted statistical support at d=32; D2-I has L=+0.1268 [+0.0408,+0.2129] and the same U=-0.4884. D2-S and D3 flip the L sign (D2-S -0.0989, D3 -0.1569), and no D3/D4 cell is simultaneously supported. At d=8, 13/64 cells support the conjunction, concentrated in HAR LRTF/MIF and Enrico MIF (aggregate Table A6.8).

### 6.2 Historical A2-S6A B

| task | d | P | L | L adj CI | U | U adj CI | sim L>0&U<0 | practical both | LU decision | G | G adj CI | G decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Enrico | 32 | D0 | +0.2722 | [+0.1757, +0.3687] | -0.1722 | [-0.2698, -0.0747] | True | True | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT | +0.4445 | [+0.3375, +0.5514] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| Enrico | 32 | D1 | +0.2756 | [+0.1793, +0.3718] | -0.1722 | [-0.2698, -0.0747] | True | True | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT | +0.4478 | [+0.3407, +0.5550] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| Enrico | 32 | D2-I | +0.2546 | [+0.1590, +0.3502] | -0.1722 | [-0.2698, -0.0747] | True | True | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT | +0.4268 | [+0.3215, +0.5322] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| Enrico | 32 | D2-S | -0.0586 | [-0.1409, +0.0237] | -0.1722 | [-0.2698, -0.0747] | False | False | NOT_SUPPORTED_SIMULTANEOUS | +0.1136 | [+0.0402, +0.1870] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| Enrico | 32 | D3 | -0.0670 | [-0.1502, +0.0162] | -0.1722 | [-0.2698, -0.0747] | False | False | NOT_SUPPORTED_SIMULTANEOUS | +0.1052 | [+0.0320, +0.1785] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| UCI HAR | 32 | D0 | +0.3195 | [+0.2209, +0.4182] | -0.1177 | [-0.2183, -0.0171] | True | True | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT | +0.4372 | [+0.3245, +0.5500] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| UCI HAR | 32 | D1 | +0.3110 | [+0.2041, +0.4178] | -0.1177 | [-0.2183, -0.0171] | True | True | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT | +0.4287 | [+0.3066, +0.5507] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| UCI HAR | 32 | D2-I | +0.2895 | [+0.1962, +0.3828] | -0.1177 | [-0.2183, -0.0171] | True | True | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT | +0.4072 | [+0.2968, +0.5177] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| UCI HAR | 32 | D2-S | -0.0280 | [-0.1230, +0.0669] | -0.1177 | [-0.2183, -0.0171] | False | False | NOT_SUPPORTED_SIMULTANEOUS | +0.0897 | [+0.0521, +0.1273] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| UCI HAR | 32 | D3 | -0.0332 | [-0.1221, +0.0558] | -0.1177 | [-0.2183, -0.0171] | False | False | NOT_SUPPORTED_SIMULTANEOUS | +0.0845 | [+0.0501, +0.1189] | PRACTICAL_PROJECTION_GAP_POSITIVE |

Historical B shows positive simultaneous support at d=32 in Enrico and UCI HAR for D0/D1/D2-I (6 cells total), but not D2-S/D3; at d=8 only Enrico D0/D1/D2-I/D2-S survive (4 cells), and D3 is no longer supported under the new M=40 family. G is practical positive in 18/20 A2-S6A cells at d=32 and 10/20 at d=8, with no practical negative cells (aggregate Tables A7).

### 6.3 Direct D2-versus-D3 differences and supported sign reversals

At d=32, 8/16 direct D3-minus-D2 paired contrasts are practically negative (all LRTF and MIF task cells), 0 positive, 8 inconclusive; ADD and CONCAT are inconclusive. Mean D3-minus-D2 is -0.2149 for LRTF and -0.2618 for MIF (vs +0.0045 ADD, -0.0010 CONCAT). At d=8 the counts are 3 practical negative, 4 practical positive, 9 inconclusive.
| task | d | arch | mean NLL(D3)-NLL(D2) | adj CI | decision |
|---|---|---|---|---|---|
| CMU-MOSI L+V | ADD | +0.0050 | [-0.0182, +0.0282] | INCONCLUSIVE |
| CMU-MOSI L+V | CONCAT | -0.0046 | [-0.0171, +0.0080] | INCONCLUSIVE |
| CMU-MOSI L+V | LRTF | -0.0153 | [-0.0250, -0.0057] | PRACTICAL_NEGATIVE_SECOND_WORSE |
| CMU-MOSI L+V | MIF | -0.1029 | [-0.1786, -0.0272] | PRACTICAL_NEGATIVE_SECOND_WORSE |
| CMU-MOSI L+A | ADD | -0.0074 | [-0.0193, +0.0044] | INCONCLUSIVE |
| CMU-MOSI L+A | CONCAT | -0.0048 | [-0.0155, +0.0058] | INCONCLUSIVE |
| CMU-MOSI L+A | LRTF | -0.0270 | [-0.0393, -0.0148] | PRACTICAL_NEGATIVE_SECOND_WORSE |
| CMU-MOSI L+A | MIF | -0.1352 | [-0.2067, -0.0637] | PRACTICAL_NEGATIVE_SECOND_WORSE |
| Enrico | ADD | +0.0095 | [-0.0125, +0.0314] | INCONCLUSIVE |
| Enrico | CONCAT | +0.0085 | [-0.0095, +0.0264] | INCONCLUSIVE |
| Enrico | LRTF | -0.3648 | [-0.4289, -0.3007] | PRACTICAL_NEGATIVE_SECOND_WORSE |
| Enrico | MIF | -0.3039 | [-0.3827, -0.2250] | PRACTICAL_NEGATIVE_SECOND_WORSE |
| UCI HAR | ADD | +0.0110 | [-0.0076, +0.0296] | INCONCLUSIVE |
| UCI HAR | CONCAT | -0.0030 | [-0.0246, +0.0187] | INCONCLUSIVE |
| UCI HAR | LRTF | -0.4524 | [-0.6106, -0.2942] | PRACTICAL_NEGATIVE_SECOND_WORSE |
| UCI HAR | MIF | -0.5052 | [-0.7488, -0.2617] | PRACTICAL_NEGATIVE_SECOND_WORSE |

**Supported sign reversal:** 1 cell satisfies the frozen definition (both L adjusted CIs exclude zero with opposite signs and the paired D3-D2 difference adjusted CI excludes zero in the implied direction). It is Enrico LRTF d=32: L_D2=+0.2079 [+0.1211,+0.2947], L_D3=-0.1569 [-0.2330,-0.0808], paired D3-D2=-0.3648 [-0.4289,-0.3007]. No d=8 cell meets the full reversal criterion, and no A2-S6A B cell meets it under the frozen new family definition. The direct d=8 and A2-S6A rows are in aggregate Tables A8 and A10.

### 6.4 Intercept versus slope contributions

At d=32 across the 8 eligible LRTF/MIF task cells: D2-S minus D2 is practically negative in 8/8 cells (mean -0.2202 nats), and D3 minus D2-I is practically negative in 8/8 (mean -0.2145); D2-I minus D2 is practically negative in 2/8 (mean -0.0239), and D3 minus D2-S in 2/8 (mean -0.0181). Symmetric attribution gives practical negative C_slope in 8/8 cells (mean -0.2174, range -0.4816 to -0.0155) versus practical negative C_intercept in 4/8 (mean -0.0210, range -0.0695 to +0.0002). For A2-S6A B d=32, C_slope is practically negative in 4/4 tasks (mean -0.1747) and C_intercept in 2/4 (mean -0.0077). The symmetric attribution sum equals D3-D2 in every group (max error 4.44e-16).
| contrast | mean across 8 LRTF/MIF cells | practical cells | inconclusive | summary mean |
|---|---|---|---|---|
| D2-I_minus_D2 | -0.0239 | 2 | 6 | -0.0239 |
| D2-S_minus_D2 | -0.2202 | 8 | 0 | -0.2202 |
| D3_minus_D2-I | -0.2145 | 8 | 0 | -0.2145 |
| D3_minus_D2-S | -0.0181 | 2 | 6 | -0.0181 |
| D3_minus_D2 | -0.2383 | 8 | 0 | -0.2383 |
| D2-S_minus_D2-I | -0.1964 | 8 | 0 | -0.1964 |

Thus the D2-versus-D3 divergence is predominantly a **slope (mixed-moment/covariance) correction**, not a constant intercept shift. This is confirmed by the moment decomposition: mean slope-correction norm is much larger than mean ||E[h]|| at d=32 (e.g., Enrico LRTF 2.78 vs 1.28; Enrico MIF 5.67 vs 1.71; HAR LRTF 5.35 vs 1.05; HAR MIF 9.18 vs 0.85; MOSI LRTF ~0.13 vs ~0.02). Across all 240 A2-S6B bilinear cases, D3-D2 logit RMS correlates strongly with slope-correction norm (Pearson 0.951, Spearman 0.974) and less with ||E[h]|| (0.523, 0.798).

### 6.5 Relationship to dependence and support diagnostics

Training-only CCA top canonical correlations are high on Enrico and HAR (d=32: Enrico 0.855, HAR 0.988; MOSI L+V 0.458, L+A 0.478; d=8 correspondingly 0.790, 0.917, 0.217, 0.240). These dependence diagnostics align descriptively with projection disagreement: across the 16 bilinear task×arch cells, D3-D2 loss correlates with CCA top (Pearson -0.701, Spearman -0.817), G_D2 with CCA top (0.709/0.852), and G_D3 with CCA top (0.616/0.763). At the 240-case fold×seed level, fold D3-D2 loss vs slope norm is -0.629/-0.706, fold L_D2 vs CCA top is 0.397/0.612, fold L_D2 vs crossed-minus-observed NLL for D2 is 0.507/0.684, and fold G_D3 vs D3 cross-support gap is 0.440/0.534. All are descriptive associations; folds/seeds are not independent subjects and no causal claim is made.
Existing observed-versus-crossed-pair support diagnostics and CCA rows are retained in aggregate Table A15 and the public mechanism receipt. The pattern is consistent with dependence/mixed-moment geometry contributing to the D2-to-D3 shift, but it does not isolate causality: dependence, teacher quality, calibration, and optimization all co-vary across tasks/architectures.

### 6.6 Teacher quality, calibration, initialization sensitivity, and projection gaps

Competing explanations were examined descriptively across the 32 full-model cells (and 24 interaction-architecture cells; n=32 full, n=24 interaction). The strongest associations with G_D3 are teacher NLL/quality (full-model Pearson 0.543, Spearman 0.332; interaction Pearson 0.583, Spearman 0.370; d=32 interaction Pearson 0.703/Spearman 0.517) and seed instability (vs teacher NLL seed SD: Spearman 0.648 interaction; vs G_D3 seed SD: Pearson 0.687/Spearman 0.612). Binary calibration slope is negatively associated with G_D3 where available (interaction Spearman -0.839, n=12; d=32 -0.943, n=6), meaning worse calibration tends to accompany larger gaps; ECE10 and Brier associations are weaker (Brier Spearman 0.304, ECE 0.227). This is consistent with multiple competing explanations—badly calibrated/weak teachers and optimization instability—rather than a single interaction mechanism.
Initialization sensitivity is architecturally uneven: at d=32 mean G_D3 seed SD is 0.1485 for MIF vs 0.0132 for LRTF and 0.0163 for CONCAT (max MIF 0.1827); at d=8 MIF is 0.0400 vs LRTF 0.0161 and CONCAT 0.0064. Seed sign flips for G_D3 are rare in LRTF/MIF but occur in CONCAT (2/4 d=32 cells, 1/4 d=8). Because seeds are initialization indices, not independent replicates, these summarize optimization-only variation rather than sampling uncertainty.
Projection-retraining gaps G are practical positive in 38/64 d=32 cells (26 inconclusive, 0 negative). By architecture: CONCAT 0/16, LRTF 14/24, MIF 24/24; by projection count (out of 12 interaction cells per projection): D1 7, D2 8, D2-I 8, D2-S 5, D3 5, D4 5. At d=8: 29/64 positive (35 inconclusive, 0 negative), with CONCAT 0/16, LRTF 11/24, MIF 18/24 positive. Retrospective architecture sensitivity: excluding MIF leaves 14/40 positive at d=32 and 11/40 at d=8; excluding both bilinear neural parameterizations leaves CONCAT 0/16 at both dims. Thus the practical projection-retraining gap is concentrated in the factorized bilinear architectures, not in nonlinear CONCAT; it is not a broad neural-architecture phenomenon. The full G matrices and architecture subset counts are in aggregate Tables A6 and the mechanism receipt.

## 7. Statistical uncertainty and limitations

- **Retrospective, development-only:** prior outcome exposure is acknowledged; all A2-S7A findings are retrospective exploratory mechanism analyses. No sealed test/reserve scoring, new datasets, new supervised training, backbone training, or historical result changes.
- **Group-level uncertainty:** paired t intervals use independent development groups (61 MOSI videos, 950 Enrico components, 21 HAR participants), average three initialization seeds within groups, and apply Bonferroni adjustment within declared families. Wide intervals and inconclusive cells are retained; nonsignificance is not equivalence. Overlapping training groups across outer folds induce dependence not modeled by independent-group t intervals, a general development OOF limitation.
- **Small descriptive n and no causal claims:** teacher/quality/calibration/CCA correlations have n=8–32 at cell level (folds/seeds not independent subjects) and are descriptive only; they compete explanations but do not identify a causal mechanism. MIF has extreme calibration-slope outliers and poor optimization stability.
- **Restricted projections/classes:** D1–D4 are restricted product-marginal or additive projections in supplied PCA feature space, not unrestricted functional ANOVA or general projection-predictive inference. D4 is logit distillation, not forward-KL. LRTF/MIF are factorized bilinear classes, not general nonlinear interaction models; CONCAT and ADD are one-hidden-layer models with frozen capacity/hyperparameter budget. The interaction counterexample is a population diagnostic, not an empirical claim about these tasks.
- **Dimension sensitivity:** d=32 is primary; d=8 is exploratory and shows more simultaneous support, underscoring rank/dimension sensitivity. Architecture exclusions are retrospective sensitivities without new multiplicity, not new confirmatory families.

## 8. Verification, failures, and resources

- **Math gate:** `A2S7A_MATH_VERIFIED` (20/20 checks).
- **Mechanism computation:** `A2S7A_MECHANISM_RESULTS_COMPUTED` (24/24 checks). Historical replay max abs diffs: A2-S6B group vector 0.0, A2-S6B condition metrics 0.0, A2-S6A group losses 3.6e-15, A2-S6A metrics 0.0, CCA 5.6e-16. Identity checks: G=L-U max error 8.88e-16; attribution sum max error 4.44e-16.
- **Independent verification:** `A2S7A_INDEPENDENT_VERIFICATION_VERIFIED` (21/21 checks, zero production imports). Full independent replay maximum absolute difference on all main inference rows is 4.44e-16; effective model parity max 1.77e-5; new projection/moment identities independent max <=7.96e-13; independent synthetic math controls passed; fail-closed coefficient tamper, sign tamper, centering-transform, and evaluation-label leakage controls all passed.
- **Regression tests:** A2-S7A qualification 5/5 and complete Paper A suite 152/152 passed (final rerun after report generation recorded in final verification receipt).
- **Resources:** status `A2S7A_ALL_AUTHORIZED_CAPS_WITHIN`. CPU 0.0698/12 core-hours; GPU 0.00/0 GPU-hours (0 GPUs); official-reference new network transfer 0/100,000,000 bytes (existing local pinned references reused); new storage 0.0618/2 GiB; attempt ledger: 25 attempts, 10 failed with logs preserved; no package installations.
- **Failures preserved:** failed attempts included initial preflight status checks, several mathematical verification shape/index checks, one failed math-check version with six failed assertions, one mechanism missing-config path error, one independent-verification broadcast error, and missing pytest module in the environment; all failed attempts/logs/superseded receipts are preserved externally and no outcome was altered by these fixes. No experimental methodology or cap changed after freeze.
- **Final verification:** `receipts/A2S7A_FINAL_VERIFICATION_RECEIPT.json` binds config, receipts, report, tables, figures, tests, and resource accounting.

## 9. Artifacts and stop boundary

Public-safe artifacts: `A2S7A_FROZEN_ANALYSIS_CONFIG.json`; this report; `A2S7A_MATHEMATICAL_APPENDIX.md`; `A2S7A_AGGREGATE_TABLES.md`; receipts `A2S7A_*.json`; vector figures `figures/A2S7A_fig1_math_dependence_mechanism.pdf`, `figures/A2S7A_fig2_projection_moment_reversal.pdf`, `figures/A2S7A_fig3_gap_teacher_sensitivity.pdf`; scripts `a2s7a_*.py`; tests `tests/test_a2s7a_qualification.py`. Private intermediate arrays, group losses, logs, failed attempts, and quarantined originals remain outside Git in the external private stage and are never committed.

**STOP after A2-S7A.** No A2-S7B, additional neural experiments, sealed evaluation, reserve access, or manuscript preparation is performed or authorized by this stage.

## 10. References and official source anchors

- Hessel & Lee, EMAP_EMNLP2020, commit `b14bed3dbb4b2bba417fa4974f113506e596483c` (`https://github.com/jmhessel/EMAP_EMNLP2020`; `emap.py` SHA-256 `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e`).
- MultiBench, commit `49f9be224f342de005b7f001281f33df4301eb22` (`https://github.com/pliang279/MultiBench`; `fusions/common_fusions.py` SHA-256 `f2ac6316a519cb8d2de98db5d3af0180e3899a6480fb948272f08b126ffcd1fb`).
- Lengerich et al., AISTATS 2020, PMLR 108:2402–2412 (`https://proceedings.mlr.press/v108/lengerich20a.html`).
- Catalina et al., AISTATS 2022, PMLR 151:4446–4461 (`https://proceedings.mlr.press/v151/catalina22a.html`).
