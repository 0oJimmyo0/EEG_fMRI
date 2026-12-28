# PB-R2B Task 4 — Independent Teacher Marginal Readiness Audit

> **Status:** Documentation-only audit. No new teacher fitting, no video-label pooling changes, and no real teacher-marginal substitution were performed in PB-R2B.

## 1. Purpose and Moment Context

In the PB-R2B semi-supervised moment decomposition, the `SS` and `MIX` objectives require three population moments:

1. **Unpaired student feature distribution** $\mathbb{E}_{U}[\operatorname{LSE}(U W^\top + b)]$ and mean $\mu_u = \mathbb{E}[U]$, estimated from the `imu_only` participants ($n_u \approx 12{,}164\text{--}17{,}109$ rows per rotation).
2. **Centered cross-modal association** $S = \mathbb{E}[(Q - \mu_q)(X - \mu_x)^\top]$, estimated from the paired anchor pool ($n \in \{180, 600, 1800, \bar{n}_{\text{all}}\}$ rows across 3 `paired_anchor` participants).
3. **Teacher output marginal** $\mu_q = \mathbb{E}[Q] \in \Delta^{18}$, which appears both in the intercept constraint $-b^\top \mu_q$ and in the uncentered second-order term $-\langle W, S + \mu_q \mu_u^\top \rangle$.

Currently, $\mu_q$ is estimated on the same small paired anchor pool used to estimate $S$. Because the anchor pool contains only 3 participants and (under budgeted conditions) only 6–60 temporal blocks, $\hat{\mu}_q$ suffers high variance and participant-composition drift relative to the evaluation and video-labeled cohorts.

## 2. Why In-Sample Video-Labeled Teacher Predictions Are Biased

In every WEAR rotation, the 5 `video_labeled` participants are the **exact** pool used to train the visual teacher $f_T$ (`pbr1c` multinomial logistic regression) and fit visual preprocessing (`pre_vid`). Evaluating $f_T$ on those same 5 participants to form $\hat{\mu}_q^{\text{video}}$ introduces two distinct biases:

1. **In-sample overconfidence / entropy bias:** A logistic teacher evaluated on its training rows tends to produce sharper softmax probabilities than out-of-sample, shifting class-level means away from the calibration of out-of-sample anchor predictions (and increasing peakiness of majority classes such as background class 0).
2. **Training-label coupling:** Because the teacher in PB-R1C was trained with balanced class weights (or label-derived objectives depending on variant), its in-sample predicted marginal mirrors the training loss equilibrium rather than the out-of-sample marginal $\mathbb{E}_{V \sim P_{\text{target}}}[f_T(V)]$ observed on unseen participants.

Therefore, **raw in-sample predictions on `video_labeled` are NOT an unbiased substitute** for the independent teacher marginal $\mu_q$.

## 3. Participant-Level Cross-Fitting Specification (Readiness Design)

To obtain an independent, out-of-sample teacher output marginal estimate $\hat{\mu}_q^{\text{CF}}$ strictly from the existing `video_labeled` role (5 participants, disjoint from `imu_only`, `paired_anchor`, and `eval`) without leaking labels or features across roles:

- **Fold structure:** 5-fold leave-one-participant-out (LOPO) cross-fitting inside the 5 `video_labeled` participants $\{v_1, \dots, v_5\}$.
- **Per fold $j \in \{1,\dots,5\}$:**
  1. Fit visual preprocessing (`mean`, `std`, active mask, PCA/scaling if teacher uses `pca16_standardized`) strictly on the 4 training participants $\{v_k : k \neq j\}$.
  2. Fit an identical visual teacher architecture/hyperparameters/regularization $f_T^{(-j)}$ strictly on those 4 participants.
  3. Generate softmax predictions $Q^{(j)} = f_T^{(-j)}(V^{(j)})$ on the held-out participant $v_j$ (strictly out-of-sample).
- **Aggregation:** Compute participant-level mean $\hat{\mu}_{q,j} = \frac{1}{|v_j|} \sum_{t \in v_j} Q_t^{(j)}$, and report both:
  - Equal-participant average: $\hat{\mu}_q^{\text{CF,eq}} = \frac{1}{5}\sum_{j=1}^5 \hat{\mu}_{q,j}$ (matches equal-participant evaluation weighting), and
  - Row-weighted pooled average: $\hat{\mu}_q^{\text{CF,row}} = \frac{\sum_j |v_j| \hat{\mu}_{q,j}}{\sum_j |v_j|}$.
- **No label leakage into student/moment:** Only softmax outputs $Q^{(j)}$ are summarized into $\hat{\mu}_q^{\text{CF}}$; raw ground-truth activity labels of `video_labeled` never enter the student objective directly.

## 4. Teacher Compatibility Requirements

Using $\hat{\mu}_q^{\text{CF}}$ inside the `SS`/`MIX` objective alongside $S$ estimated from the full 5-participant teacher $f_T$ requires explicit compatibility auditing:

1. **Representation and preprocessing mismatch:** $f_T^{(-j)}$ uses 4/5 of the visual training pool; its PCA basis/scaling differs slightly from $f_T$ (5/5). In probability space the basis rotation is irrelevant if the teacher is invariant, but regularization strength effective per sample shifts by $4/5$ unless matched.
2. **Class-prior calibration drift:** Because $f_T^{(-j)}$ excludes participant $v_j$, class frequencies in the 4-participant training fold shift relative to the 5-participant fold. Rare foreground classes may be absent from one or more training folds, producing undefined or near-zero logits for that class and driving $\hat{\mu}_{q,j,k} \to 0$.
3. **Compatibility check before any future substitution:** Measure total variation distance and $L_2$ distance between $\hat{\mu}_q^{\text{CF}}$, the in-sample $\hat{\mu}_q^{\text{in-sample}}$, and the anchor-based $\hat{\mu}_q^{\text{anchor}}$ across all 17 rotations, plus per-class minimum mass $\min_k \hat{\mu}_{q,k}^{\text{CF}}$.

## 5. Distribution Mismatch and Fundamental Limitations

Even with unbiased participant-level cross-fitting on `video_labeled`, three structural limitations remain:

1. **Covariate/prior shift between `video_labeled` and `paired_anchor` / `eval` / `imu_only`:** With only 5 participants in `video_labeled`, sampling variance across participants in background prevalence and activity mix is substantial (as already demonstrated by PB-R2A's anchor-vs-corrected $\mu_q$ TV differences up to $0.4833$). Plugging $\hat{\mu}_q^{\text{CF}}$ into $-\langle W, S + \hat{\mu}_q^{\text{CF}} \mu_u^\top \rangle - b^\top \hat{\mu}_q^{\text{CF}}$ mixes moments from **three different participant subsets** (`video_labeled`, `paired_anchor`, `imu_only`), which can break moment realizability under $U$ and amplify bias if participant marginals diverge.
2. **Missing-class / near-zero-mass instability:** As validated in PB-R2B Task 1 synthetic stress tests, if any class has exact zero mass ($\hat{\mu}_{q,k} = 0$), the unregularized intercept $b_k$ diverges to $-\infty$ (and near-zero masses $10^{-6}\text{--}10^{-10}$ drive $b_k \in [-49, -39]$). Without explicit regularization or prior smoothing (which would alter the estimator and require a separate prespecified protocol), cross-fitted estimates cannot safely handle absent classes.
3. **Non-causal feature extraction provenance (inherited PB-N3A/R2A caveat):** Precomputed I3D visual features lack extraction scripts/checkpoints; internal normalization and flow-padding scope remain unverified. Cross-fitting on participants isolates model-fitting bias but cannot remove any dataset-wide normalization leakage already baked into the precomputed visual features.
4. **No substitution authorized here:** This document defines readiness criteria only. Any future experiment substituting $\hat{\mu}_q^{\text{CF}}$ into `SS`/`MIX` requires a separate frozen protocol, explicit compatibility tolerances, and independent verification.

## 6. Readiness Checklist for Any Future Stage

| Requirement | Status in PB-R2B | Gate for Future Substitution |
|---|---|---|
| Disjoint participant-level 5-fold LOPO design specified | Complete (this doc) | Must be frozen before fitting |
| Out-of-sample visual preprocessing per fold | Specified | Must match teacher feature pipeline |
| Rare/absent class mass audit ($\min_k \hat{\mu}_{q,k}^{\text{CF}}$) | Specified | Must report before optimization |
| Realizability / TV check vs anchor $\hat{\mu}_q$ and `imu_only` $U$ | Specified | Must preserve negative results |
| New teacher fitting or real substitution | **Not performed** | Requires explicit authorization |
