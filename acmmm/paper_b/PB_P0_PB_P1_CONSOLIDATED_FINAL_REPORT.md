# ACM MM 2027 Paper B — PB-P0–PB-P1 Aligning What Happens Next: Predictive Cross-Modal Alignment

**Status:** PB-P0 mathematical qualification `PASSED`; PB-P1 controlled synthetic feasibility and independent verification `VERIFIED`; executor-only descriptive synthetic feasibility; **no novelty claim, no research decision, no PB-P2, no real-data access and no JEPA training**.

**Repository / branch / base HEAD:** `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/acmmm-robust-fusion`, base synchronized HEAD `f61d8203062960ef35239c5efe484d8760f19c46` (PB-ASY1R closeout), protocol freeze commit `b4e5e42`. Prior PB-ASY1R and all historical evidence preserved unchanged.

**Frozen protocol:** `acmmm/paper_b/pbp0p1/CMJ_PBP0P1_PROTOCOL_FROZEN.json` SHA-256 `2659684b5d568ce8502bcb1e3a974bdc1e3eb499f20a73406c96fcaa4ce069d3` (`FROZEN_BEFORE_SCORING`). Official reference pins resolved and inspected with source correspondence matrix `acmmm/paper_b/pbp0p1/CMJ_PBP0P1_SOURCE_CORRESPONDENCE_MATRIX.md`: platonic-reasoning `214d2d8e9025b4cea17d89783381f972a8bfdb9d`, DSA `9cb5d770f42d8a8d6b0905c5f8feb59a6d7bd451`, lfmap `9371aa3e92859c690869d48a1a5a75ae96c17f9e`, unpaired-rosetta `fdfad84ea488f29702a61a455be71622c4ff5d49`, lejepa `c293d291ca87cd4fddee9d3fffe4e914c7272052`.

**Scope/limits:** CPU-only, synthetic shared stable linear latent dynamics, no GPU, no real datasets, no pretrained checkpoints, no new model training. Synthetic feasibility and population/finite-sample distinction are descriptive; no downstream JEPA claim, no confirmatory significance claim, no literature review or methodology redesign.

## PB-P0 — Mathematical qualification

- Derived objective, gradient, normal equations and column-major vectorized solver $K\operatorname{vec}_F(W)=b$; uniqueness for $\gamma>0$ and exact nullspace condition for $\gamma=0$; documented in `PB_P0_MATHEMATICAL_REPORT.md`.
- Solver vs independent numerical optimization: max $W$ abs diff `9.794e-09` with `0` tolerance violations; finite-difference gradient max relative error `5.766e-10 <= 1e-5`.
- $\lambda=0$ ridge reduction closed form verified across `25` cases (max abs `2.731e-14`); official Platonic relative-trace convention equivalence verified (max mapping abs `9.415e-14`), relation $\gamma_{\rm eff}=g\,\mathrm{tr}(G)/(d m)$.
- Uniqueness/counterexamples passed: identity dynamics rank-deficient anchors nullity `8`, isotropic repeated-eigenvalue nullity `8`, rank-deficient anchors anchor-only nullity `12` resolved to joint nullity `0`, private equal-eigenvalue nullity `1`, mismatched-operator residual `3.112e-03+4.238e-02`.
- Krylov anchor-span recovery under exact conjugacy: one Krylov anchor + operators recovered $Q$ error `3.636e-15` (mapping error `6.217e-15`), anchor-only one-anchor error `0.790`, full Krylov $m=L$ anchor-only error `8.710e-11`, isotropic one-anchor error `0.790`.
- Exact equivalences/differences versus ridge, DSA, functional-map operator matching (lfmap), and unpaired-rosetta documented without novelty claim.

## PB-P1 — Controlled synthetic feasibility

Generator: shared stable linear latent dynamics (stationary Gaussian, identity covariance, innovation covariance $I-AA^T$; block rotation–contraction with distinct radii 0.8–0.95 and angles uniformly spaced 0.15–1.35; primary shared dimension 16, no private dimensions; 128 independent trajectories ×128 steps per modality; observation noise SD 0.1; independent orthogonal observation maps; paired anchors m={2,4,8,16,32,64}; 2,048 independent paired held-out evaluation examples; 5 seeds ×20 system draws =100 systems/condition; 13 conditions: primary + 12 one-factor sensitivities). Standardization uses unpaired training rows only; unpaired trajectories are never paired across modalities/anchors/evaluation; paired anchors and held-out evaluation share latent states; operators are fit independently per modality by ridge with normalized-loss penalty $10^{-3}$.

**Methods:** A paired ridge (official Platonic relative-trace convention and centering/intercept; primary $g=10^{-3}$); B orthogonal Procrustes; C single-horizon operator alignment $H=\{1\}$; D proposed multi-horizon alignment $H=\{1,2,4,8\}$, $\lambda=1,\gamma=10^{-3}$; E temporally shuffled operator alignment; F spectrum-matched random-basis operator control; G oracle true-operator alignment (diagnostic only); H anchor-constrained orthogonal DSA-style alignment (Cayley+Adam, 200 iterations, lr 0.01). Fixed sensitivity grids: A $g\in\{10^{-5},10^{-3},0.1,1,10\}$; D $\lambda\in\{0.01,0.1,1,10,100\}$ at $\gamma=10^{-3}$ and $\gamma\in\{10^{-5},10^{-3},0.1,1,10\}$ at $\lambda=1$ (primary condition m∈{4,16}); no test-based selection.

### Primary metric: paired test Recall@1 by cosine retrieval (condition/m; mean ± SEM over 100 systems)

| Condition | m | A | B | C | D | E | F | G | H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| primary | 2 | 0.0050 | 0.0034 | 0.9985 | 0.9992 | 0.0055 | 0.0030 | 0.9995 | 0.3428 |
| primary | 4 | 0.0379 | 0.0165 | 1.0000 | 1.0000 | 0.0432 | 0.0184 | 1.0000 | 0.7471 |
| primary | 8 | 0.3320 | 0.1643 | 1.0000 | 1.0000 | 0.3550 | 0.1383 | 1.0000 | 0.8835 |
| primary | 16 | 0.8520 | 0.9630 | 1.0000 | 1.0000 | 0.8923 | 0.5746 | 1.0000 | 0.9158 |
| primary | 32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9311 | 1.0000 | 0.9171 |
| primary | 64 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9950 | 1.0000 | 0.9178 |
| shared_dim8 | 4 | 0.0646 | 0.0659 | 0.9852 | 0.9895 | 0.0788 | 0.0320 | 0.9896 | 0.4526 |
| shared_dim8 | 16 | 0.9783 | 0.9922 | 0.9928 | 0.9931 | 0.9785 | 0.3696 | 0.9932 | 0.6217 |
| shared_dim32 | 4 | 0.0293 | 0.0056 | 1.0000 | 1.0000 | 0.0307 | 0.0083 | 1.0000 | 0.7864 |
| shared_dim32 | 16 | 0.8667 | 0.3557 | 1.0000 | 1.0000 | 0.8137 | 0.4251 | 1.0000 | 0.9958 |
| private_dim4 | 4 | 0.0163 | 0.0056 | 0.7665 | 0.8458 | 0.0181 | 0.0065 | 0.8476 | 0.3875 |
| private_dim4 | 16 | 0.2640 | 0.2999 | 0.8630 | 0.9034 | 0.2657 | 0.2164 | 0.9038 | 0.6915 |
| private_dim16 | 4 | 0.0054 | 0.0017 | 0.3430 | 0.4511 | 0.0053 | 0.0019 | 0.4597 | 0.0638 |
| private_dim16 | 16 | 0.0429 | 0.0220 | 0.3383 | 0.4926 | 0.0391 | 0.0267 | 0.4966 | 0.2012 |
| noise0 | 4 | 0.0421 | 0.0185 | 1.0000 | 1.0000 | 0.0479 | 0.0193 | 1.0000 | 0.7653 |
| noise0 | 16 | 0.9992 | 1.0000 | 1.0000 | 1.0000 | 0.9991 | 0.6056 | 1.0000 | 0.9209 |
| noise0.3 | 4 | 0.0191 | 0.0085 | 0.8364 | 0.8989 | 0.0209 | 0.0090 | 0.9030 | 0.3782 |
| noise0.3 | 16 | 0.1310 | 0.6120 | 0.9400 | 0.9507 | 0.1496 | 0.3099 | 0.9512 | 0.8134 |
| unpaired16 | 4 | 0.0378 | 0.0165 | 1.0000 | 1.0000 | 0.0303 | 0.0182 | 1.0000 | 0.7157 |
| unpaired16 | 16 | 0.8390 | 0.9613 | 1.0000 | 1.0000 | 0.9274 | 0.5726 | 1.0000 | 0.9150 |
| unpaired512 | 4 | 0.0380 | 0.0165 | 1.0000 | 1.0000 | 0.0465 | 0.0179 | 1.0000 | 0.7458 |
| unpaired512 | 16 | 0.8541 | 0.9613 | 1.0000 | 1.0000 | 0.8770 | 0.5751 | 1.0000 | 0.9157 |
| isotropic | 4 | 0.0377 | 0.0163 | 0.0369 | 0.0322 | 0.0349 | 0.0325 | 0.0380 | 0.0169 |
| isotropic | 16 | 0.8246 | 0.9577 | 0.8803 | 0.9230 | 0.9063 | 0.9212 | 0.8531 | 0.7136 |
| mismatched_dynamics | 4 | 0.0380 | 0.0165 | 1.0000 | 0.9998 | 0.0435 | 0.0209 | 0.9999 | 0.7263 |
| mismatched_dynamics | 16 | 0.8525 | 0.9630 | 1.0000 | 1.0000 | 0.8940 | 0.5827 | 1.0000 | 0.9122 |
| temporal_permutation | 4 | 0.0379 | 0.0165 | 0.0455 | 0.0438 | 0.0437 | 0.0362 | 1.0000 | 0.0172 |
| temporal_permutation | 16 | 0.8520 | 0.9630 | 0.9276 | 0.8923 | 0.8922 | 0.8903 | 1.0000 | 0.7120 |
| single_modality_time_reversal | 4 | 0.0379 | 0.0165 | 0.0082 | 0.0116 | 0.0432 | 0.0174 | 0.0115 | 0.0165 |
| single_modality_time_reversal | 16 | 0.8520 | 0.9630 | 0.1574 | 0.3024 | 0.8925 | 0.5629 | 0.3021 | 0.1428 |

### Secondary metrics at primary condition m=4 (mean over 100 systems)

| Arm | Recall@1 | Recall@5 | MRR | Norm shared err | Test MSE | Anchor res MSE | Common op res MSE | Ridge norm² | ID rank | ID nullity | Smallest singular | Condition no. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.0379 | 0.1202 | 0.0910 | 0.8699 | 0.7606 | 1.461e-06 | 2.2807 | 4.0112 | 64 | 192 | 1.446e-18 | NA |
| B | 0.0165 | 0.0486 | 0.0389 | 1.2291 | 1.5158 | 0.0509 | 11.1199 | 16.0000 | 64 | 192 | 1.388e-18 | NA |
| C | 1.0000 | 1.0000 | 1.0000 | 0.1597 | 0.0451 | 0.0029 | 0.0534 | 15.4078 | 256 | 0 | 0.018178 | 527.40 |
| D | 1.0000 | 1.0000 | 1.0000 | 0.1288 | 0.0362 | 0.0080 | 0.0334 | 15.4830 | 256 | 0 | 0.043998 | 205.36 |
| E | 0.0432 | 0.1346 | 0.1008 | 0.8671 | 0.7559 | 3.392e-06 | 2.3899 | 4.2680 | 256 | 0 | 2.695e-06 | 5.122e+06 |
| F | 0.0184 | 0.0561 | 0.0446 | 1.0556 | 1.1203 | 0.2321 | 5.8550 | 8.7157 | 256 | 0 | 0.043615 | 206.15 |
| G | 1.0000 | 1.0000 | 1.0000 | 0.1193 | 0.0339 | 0.0078 | 0.0432 | 15.5500 | 256 | 0 | 0.044298 | 203.57 |
| H | 0.7471 | 0.8569 | 0.7980 | 0.5845 | 0.3789 | 0.1801 | 1.2716 | 16.0000 | 256 | 0 | 0.043998 | 205.36 |

### Paired differences vs D at primary condition (system-draw paired; positive count/negative/zero; 95% bootstrap CI over 100 systems)

| Arm | Metric | Mean diff | SEM | pos/neg/zero | 95% CI |
|---|---|---:|---:|---|---|
| A | recall_at_1 | -0.9621 | 0.0003 | 0/100/0 | [-0.9626, -0.9615] |
| A | recall_at_5 | -0.8798 | 0.0005 | 0/100/0 | [-0.8808, -0.8787] |
| A | mrr | -0.9090 | 0.0003 | 0/100/0 | [-0.9096, -0.9085] |
| A | normalized_mapping_error_shared | 0.7411 | 0.0018 | 100/0/0 | [0.7375, 0.7446] |
| A | test_prediction_mse | 0.7244 | 0.0011 | 100/0/0 | [0.7223, 0.7265] |
| B | recall_at_1 | -0.9835 | 0.0011 | 0/100/0 | [-0.9854, -0.9812] |
| B | recall_at_5 | -0.9514 | 0.0025 | 0/100/0 | [-0.9560, -0.9460] |
| B | mrr | -0.9611 | 0.0018 | 0/100/0 | [-0.9644, -0.9572] |
| B | normalized_mapping_error_shared | 1.1003 | 0.0053 | 100/0/0 | [1.0895, 1.1106] |
| B | test_prediction_mse | 1.4795 | 0.0118 | 100/0/0 | [1.4554, 1.5021] |
| C | recall_at_1 | 0.0000 | 0.0000 | 0/0/100 | [0.0000, 0.0000] |
| C | recall_at_5 | 0.0000 | 0.0000 | 0/0/100 | [0.0000, 0.0000] |
| C | mrr | 0.0000 | 0.0000 | 0/0/100 | [0.0000, 0.0000] |
| C | normalized_mapping_error_shared | 0.0309 | 0.0010 | 100/0/0 | [0.0291, 0.0328] |
| C | test_prediction_mse | 0.0089 | 0.0003 | 100/0/0 | [0.0083, 0.0096] |
| E | recall_at_1 | -0.9568 | 0.0006 | 0/100/0 | [-0.9581, -0.9556] |
| E | recall_at_5 | -0.8654 | 0.0016 | 0/100/0 | [-0.8685, -0.8625] |
| E | mrr | -0.8992 | 0.0011 | 0/100/0 | [-0.9013, -0.8971] |
| E | normalized_mapping_error_shared | 0.7383 | 0.0021 | 100/0/0 | [0.7343, 0.7423] |
| E | test_prediction_mse | 0.7197 | 0.0017 | 100/0/0 | [0.7164, 0.7232] |
| F | recall_at_1 | -0.9816 | 0.0009 | 0/100/0 | [-0.9833, -0.9798] |
| F | recall_at_5 | -0.9439 | 0.0023 | 0/100/0 | [-0.9483, -0.9393] |
| F | mrr | -0.9554 | 0.0016 | 0/100/0 | [-0.9585, -0.9521] |
| F | normalized_mapping_error_shared | 0.9268 | 0.0058 | 100/0/0 | [0.9154, 0.9384] |
| F | test_prediction_mse | 1.0841 | 0.0119 | 100/0/0 | [1.0611, 1.1077] |
| G | recall_at_1 | 0.0000 | 0.0000 | 0/0/100 | [0.0000, 0.0000] |
| G | recall_at_5 | 0.0000 | 0.0000 | 0/0/100 | [0.0000, 0.0000] |
| G | mrr | 0.0000 | 0.0000 | 0/0/100 | [0.0000, 0.0000] |
| G | normalized_mapping_error_shared | -0.0095 | 0.0006 | 4/96/0 | [-0.0106, -0.0083] |
| G | test_prediction_mse | -0.0023 | 0.0002 | 4/96/0 | [-0.0026, -0.0020] |
| H | recall_at_1 | -0.2529 | 0.0180 | 0/97/3 | [-0.2879, -0.2182] |
| H | recall_at_5 | -0.1431 | 0.0124 | 0/84/16 | [-0.1677, -0.1198] |
| H | mrr | -0.2020 | 0.0153 | 0/97/3 | [-0.2319, -0.1729] |
| H | normalized_mapping_error_shared | 0.4557 | 0.0151 | 100/0/0 | [0.4260, 0.4852] |
| H | test_prediction_mse | 0.3427 | 0.0163 | 100/0/0 | [0.3112, 0.3744] |

### One-factor sensitivity conditions at m=4 and m=16 (Recall@1 mean over 100 systems)

| Condition | m | A | B | C | D | E | F | G | H | D−A | D−C | D−G |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shared_dim8 | 4 | 0.0646 | 0.0659 | 0.9852 | 0.9895 | 0.0788 | 0.0320 | 0.9896 | 0.4526 | 0.9249 | 0.0043 | -0.0001 |
| shared_dim8 | 16 | 0.9783 | 0.9922 | 0.9928 | 0.9931 | 0.9785 | 0.3696 | 0.9932 | 0.6217 | 0.0149 | 0.0004 | -8.301e-05 |
| shared_dim32 | 4 | 0.0293 | 0.0056 | 1.0000 | 1.0000 | 0.0307 | 0.0083 | 1.0000 | 0.7864 | 0.9707 | 0.0000 | 0.0000 |
| shared_dim32 | 16 | 0.8667 | 0.3557 | 1.0000 | 1.0000 | 0.8137 | 0.4251 | 1.0000 | 0.9958 | 0.1333 | 0.0000 | 0.0000 |
| private_dim4 | 4 | 0.0163 | 0.0056 | 0.7665 | 0.8458 | 0.0181 | 0.0065 | 0.8476 | 0.3875 | 0.8294 | 0.0793 | -0.0019 |
| private_dim4 | 16 | 0.2640 | 0.2999 | 0.8630 | 0.9034 | 0.2657 | 0.2164 | 0.9038 | 0.6915 | 0.6394 | 0.0403 | -0.0005 |
| private_dim16 | 4 | 0.0054 | 0.0017 | 0.3430 | 0.4511 | 0.0053 | 0.0019 | 0.4597 | 0.0638 | 0.4457 | 0.1081 | -0.0087 |
| private_dim16 | 16 | 0.0429 | 0.0220 | 0.3383 | 0.4926 | 0.0391 | 0.0267 | 0.4966 | 0.2012 | 0.4498 | 0.1543 | -0.0040 |
| noise0 | 4 | 0.0421 | 0.0185 | 1.0000 | 1.0000 | 0.0479 | 0.0193 | 1.0000 | 0.7653 | 0.9579 | 0.0000 | 0.0000 |
| noise0 | 16 | 0.9992 | 1.0000 | 1.0000 | 1.0000 | 0.9991 | 0.6056 | 1.0000 | 0.9209 | 0.0008 | 0.0000 | 0.0000 |
| noise0.3 | 4 | 0.0191 | 0.0085 | 0.8364 | 0.8989 | 0.0209 | 0.0090 | 0.9030 | 0.3782 | 0.8798 | 0.0625 | -0.0041 |
| noise0.3 | 16 | 0.1310 | 0.6120 | 0.9400 | 0.9507 | 0.1496 | 0.3099 | 0.9512 | 0.8134 | 0.8197 | 0.0107 | -0.0005 |
| unpaired16 | 4 | 0.0378 | 0.0165 | 1.0000 | 1.0000 | 0.0303 | 0.0182 | 1.0000 | 0.7157 | 0.9622 | 4.883e-06 | 0.0000 |
| unpaired16 | 16 | 0.8390 | 0.9613 | 1.0000 | 1.0000 | 0.9274 | 0.5726 | 1.0000 | 0.9150 | 0.1610 | 0.0000 | 0.0000 |
| unpaired512 | 4 | 0.0380 | 0.0165 | 1.0000 | 1.0000 | 0.0465 | 0.0179 | 1.0000 | 0.7458 | 0.9620 | 0.0000 | 0.0000 |
| unpaired512 | 16 | 0.8541 | 0.9613 | 1.0000 | 1.0000 | 0.8770 | 0.5751 | 1.0000 | 0.9157 | 0.1459 | 0.0000 | 0.0000 |
| isotropic | 4 | 0.0377 | 0.0163 | 0.0369 | 0.0322 | 0.0349 | 0.0325 | 0.0380 | 0.0169 | -0.0055 | -0.0046 | -0.0058 |
| isotropic | 16 | 0.8246 | 0.9577 | 0.8803 | 0.9230 | 0.9063 | 0.9212 | 0.8531 | 0.7136 | 0.0983 | 0.0427 | 0.0699 |
| mismatched_dynamics | 4 | 0.0380 | 0.0165 | 1.0000 | 0.9998 | 0.0435 | 0.0209 | 0.9999 | 0.7263 | 0.9618 | -0.0002 | -7.324e-05 |
| mismatched_dynamics | 16 | 0.8525 | 0.9630 | 1.0000 | 1.0000 | 0.8940 | 0.5827 | 1.0000 | 0.9122 | 0.1475 | 0.0000 | 0.0000 |
| temporal_permutation | 4 | 0.0379 | 0.0165 | 0.0455 | 0.0438 | 0.0437 | 0.0362 | 1.0000 | 0.0172 | 0.0059 | -0.0017 | -0.9562 |
| temporal_permutation | 16 | 0.8520 | 0.9630 | 0.9276 | 0.8923 | 0.8922 | 0.8903 | 1.0000 | 0.7120 | 0.0403 | -0.0353 | -0.1077 |
| single_modality_time_reversal | 4 | 0.0379 | 0.0165 | 0.0082 | 0.0116 | 0.0432 | 0.0174 | 0.0115 | 0.0165 | -0.0263 | 0.0034 | 6.836e-05 |
| single_modality_time_reversal | 16 | 0.8520 | 0.9630 | 0.1574 | 0.3024 | 0.8925 | 0.5629 | 0.3021 | 0.1428 | -0.5496 | 0.1450 | 0.0004 |

### Hyperparameter sensitivity grids (primary condition m=4/16; Recall@1 mean over 100 systems; no test-based selection)

| Condition | m | A g=1e-5 | A g=1e-3 | A g=0.1 | A g=1 | A g=10 | D λ=0.01 | D λ=0.1 | D λ=1 | D λ=10 | D λ=100 | D γ=1e-5 | D γ=1e-3 | D γ=0.1 | D γ=1 | D γ=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| primary | 4 | 0.0379 | 0.0379 | 0.0380 | 0.0353 | 0.0216 | 0.9986 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9983 | 0.2247 | 0.0268 |
| primary | 16 | 0.5537 | 0.8520 | 0.9624 | 0.7828 | 0.4464 | 0.9975 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9926 | 0.5466 |

### H (DSA-style orthogonal) optimization convergence and negative outcomes

- Primary m=4 H convergence: `h_initial_loss` mean `44.051388` min `31.749406` max `60.490818`; `h_final_loss` mean `1.451769` min `0.234566` max `3.245490`; `h_min_loss` mean `1.451769` min `0.234566` max `3.245490`; `h_relative_decrease` mean `0.966610` min `0.920018` max `0.993692`; `h_final_grad_inf_norm` mean `0.141301` min `0.044260` max `0.337741`; `h_orthogonality_error` mean `4.956e-16` min `2.338e-16` max `1.110e-15`; `h_iters` mean `200.000000` min `200.000000` max `200.000000`; `h_lr` mean `0.010000` min `0.010000` max `0.010000`.
- All numerical outcomes, including arms/conditions where D does not improve over A/B/C/E/F/G, are reported in `PB_P1_SYNTHETIC_RESULTS.json` and `CMJ_PBP1_COMPARISON_TABLE.csv`; no outcome-dependent selection, tuning, or post-hoc omission was applied. In particular, exact noiseless population recovery and finite-sample proxy results are explicitly separated: {"note": "Population noiseless with true operators and gamma=0 recovers the exact orthogonal conjugacy Q; finite-sample results use estimated operators/noisy anchors and are not exact; gamma>0 introduces ridge bias even in the noiseless population.", "population_K0_nullity": 0, "population_K0_rank": 256, "population_exact_noiseless_gamma0_error_vs_true_Q": 1.7208456881689926e-15, "population_noiseless_gamma1e-3_ridge_bias_error_vs_true_Q": 0.008105096193244288}.

## Independent verification and resource accounting

- Checker `VERIFIED` 7/7 checks, failure_count `0`, imports production `False`; coverage `{"P0_math_checks": "independent solver/numeric/gradient/ridge/counterexamples/Krylov", "conditions": 13, "noiseless_population_vs_finite_sample": true, "private_system_files_total_expected": 1300, "representative_metric_comparisons": 4704, "representative_system_conditions": 14}`; max errors `{"p0_independent_gradient_rel": 5.542292176079529e-10, "p0_independent_solver_vs_numeric": 2.6262404473342826e-09, "p0_krylov_recovery": 3.4416913763379853e-15, "population_exact_noiseless_recovery_error": 4.496403249731884e-15, "public_aggregate_reconstruction_max_abs": 0.0, "representative_H_convergence_max_abs": 0.0, "representative_metrics_max_abs": 0.057020366191864014}`.
- Checks: `protocol_sha256`=PASS; `p0_independent_math_qualification`=PASS; `generator_covariance_orthogonality_split_isolation_noiseless`=PASS; `representative_results_every_condition_and_noiseless_distinction`=PASS; `public_aggregates_paired_CI_per_seed_reconstruction`=PASS; `comparison_csv_consistency_and_privacy`=PASS; `required_artifacts_and_profile_receipt`=PASS
- Profile: one separate-seed system per condition, projected CPU core-hours `1.9856/30`, within limit `True`, profile elapsed `47.663761285017245` s.
- Resources: CPU core-hours `2.652222222222222` / `30.0`; new private storage `32298407` B / `3000000000` B; public additions `4009821` B / `20000000` B; reference source `15177411` B / `100000000` B; downloads `0` B; GPU `0`.
- All jobs/attempts are recorded in `acmmm/paper_b/pbp0p1/CMJ_PBP0P1_JOB_MANIFEST.json`, `CMJ_PBP0P1_RESOURCE_LEDGER.json`, `CMJ_PBP0P1_CHECKLIST.json`, `CMJ_PBP0P1_EXECUTION_STATE.json` and `CMJ_PBP0P1_PROGRESS_RECORD.md`.

## Deliverables and stop rule

- `PB_P0_MATHEMATICAL_REPORT.md`; `pbp0p1/CMJ_PBP0_RESULTS.json`; `pbp0p1/CMJ_PBP0P1_SOURCE_CORRESPONDENCE_MATRIX.md`; `PB_P1_SYNTHETIC_RESULTS.json`; `CMJ_PBP1_COMPARISON_TABLE.csv`; `pbp0p1/CMJ_PBP0P1_INDEPENDENT_VERIFICATION_RECEIPT.json`; `CMJ_PBP0P1_RESOURCE_ACCOUNTING.json`; `CMJ_PBP0P1_FINAL_VERIFICATION_RECEIPT.json`; governance/decision/progress/checklist/job manifest/ledger under `pbp0p1/`.
- **STOP after PB-P1.** No PB-P2, real-data access, JEPA training, literature review, methodology redesign, architecture search, tuning or subsequent experiments. Never commit private synthetic arrays/per-system metrics/checkpoints/logs.

