# CMJ-0C3-P Literature Review — Multimodal Fault Isolation, Pairwise Consistency, Structured Residual Attribution, Desynchronization and Robust Fusion

**Stage:** CMJ-0C3-P (preparation only)
**Literature search/verification date:** 2026-12-20
**Status:** `PREPARATION_ONLY_AWAITING_RESEARCHER_APPROVAL`

## 0. Scope and source-verification method

This review covers primary literature and official documentation/implementations relevant to the proposed structured cross-modal reliability qualification: multimodal fault isolation, pairwise consistency, structured residual attribution, block-sparse inverse problems, sensor desynchronization, and robust multimodal fusion. Bibliographic metadata were checked against Crossref/OpenAlex/DOI landing pages, arXiv pages, publisher/ECRTS metadata and official documentation/repository pages. Claims below are limited to what was verified from those sources; no unverified paper details are asserted.

**Bottom line:** none of the candidate mechanisms in CMJ-0C3-E is algorithmically new in isolation. Structured residuals, pairwise consistency, block-sparse inversion and robust multimodal learning are established; cross-modal reconstruction fault detection is already an active research direction. The defensible contribution is a **rigorous, domain-specific qualification with controlled marginal-statistic-preserving corruptions, source-only matched-FPR calibration, explicit identifiability/counterexample analysis, and honest reporting of where structured reliability adds or fails to add value**.

## 1. Primary references verified for this preparation

| ID | Reference | Verified identifier / source | Relevance |
|---|---|---|---|
| R1 | Gertler, J.J.; Cao, J. (2004). Design of optimal structured residuals from partial principal component models for fault diagnosis in linear systems. *Journal of Process Control*. | DOI `10.1016/j.jprocont.2004.10.005` | Structured residual design and isolation/fault-signature limitations |
| R2 | Chow, E.; Willsky, A.S. (1984). Analytical redundancy and the design of robust failure detection systems. *IEEE Transactions on Automatic Control*. | DOI `10.1109/TAC.1984.1103593` | Foundational analytical redundancy and robust residual design |
| R3 | Lou, X.-C.; Willsky, A.S.; Verghese, G.C. (1986). Optimally robust redundancy relations for failure detection in uncertain systems. *Automatica*. | DOI `10.1016/0005-1098(86)90031-2` | Robust redundancy relations under uncertainty |
| R4 | Kang, Y.; Wang, R.; Jiang, Y.; Song, H. (2018). Sensor attack detection using history based pairwise inconsistency. *Future Generation Computer Systems*. | DOI `10.1016/j.future.2018.03.050` | Pairwise inconsistency tests for sensor attack detection; stealth/cover-up limits |
| R5 | Yuan, M.; Lin, Y. (2006). Model selection and estimation in regression with grouped variables. *Journal of the Royal Statistical Society: Series B*. | DOI `10.1111/j.1467-9868.2005.00532.x` (online 2005; issue 2006) | Group lasso / block-sparse regularization foundation |
| R6 | Eldar, Y.C.; Mishali, M. (2009). Robust recovery of signals from a structured union of subspaces. *IEEE Transactions on Information Theory*. | DOI `10.1109/TIT.2009.2030471` | Structured/block-sparse recovery conditions and robustness |
| R7 | Zhang, Z.; Rao, B.D. (2013). Extension of SBL algorithms for the recovery of block sparse signals with intra-block correlation. *IEEE Transactions on Signal Processing*. | DOI `10.1109/TSP.2013.2241055` | Block-sparse Bayesian recovery with intra-block correlation |
| R8 | Baltrušaitis, T.; Ahuja, C.; Morency, L.-P. (2019; early access 2018). Multimodal machine learning: A survey and taxonomy. *IEEE TPAMI*. | DOI `10.1109/TPAMI.2018.2798607` | Multimodal representation/fusion taxonomy and heterogeneity challenges |
| R9 | Reza, M.K.; Prater-Bennette, A.; Asif, M.S. (2024). Robust multimodal learning with missing modalities via parameter-efficient adaptation. *IEEE TPAMI*. | DOI `10.1109/TPAMI.2024.3476487`; arXiv:2310.03986; project page `https://csiplab.github.io/Missing-Modality-Adaptation/` | Missing-modality robust multimodal fusion; official project page verified |
| R10 | Wu, R.; Wang, H.; Chen, H.-T.; Carneiro, G. (2024). Deep multimodal learning with missing modality: A survey. | arXiv:2409.07825 (`https://arxiv.org/abs/2409.07825`) | Survey of missing-modality methods and evaluation practice |
| R11 | Finkenzeller, A.; Roberts, A.; Bellone, M.; Maennel, O. (2025). Sensor fusion desynchronization attacks. *ECRTS 2025*. | DOI `10.4230/LIPIcs.ECRTS.2025.6` | Temporal desynchronization attacks on multimodal fusion |
| R12 | Kuhse, D.; Günzel, M.; Teper, H.; Willemsen, L.; von der Brüggen, G.; Chen, J.-J. (2026). Alignment sets for sensor fusion against temporal misalignment. *ECRTS 2026*. | DOI `10.4230/LIPIcs.ECRTS.2026.8` | Clock drift/jitter/delay misalignment and fusion robustness |
| R13 | Jensen, M.M.; Hammershøi, D.; Wiśniewski, R.; Fink, O. (2026). Robust fault detection in mechanical multimodal time series via self-supervised cross-modal reconstruction. | arXiv:2609.16314 (`https://arxiv.org/abs/2609.16314`) | Direct prior on cross-modal reconstruction for multimodal fault detection and distribution shift |
| R14 | Liang, P.P. et al. (2021). MultiBench: Multiscale benchmarks for multimodal representation learning. *NeurIPS 2021*. | arXiv:2107.07502; official repo `https://github.com/pliang279/MultiBench` (verified) | Multimodal benchmark practices, robustness evaluation |

### Official documentation and implementation checks

- **scikit-learn Ridge documentation** (`https://scikit-learn.org/stable/modules/linear_model.html#ridge-regression-and-classification`, accessed 2026-12-20): defines ridge as L2-regularized linear regression, with objective semantics matching the CMJ-0C2 frozen `||Y_c-X_cW||^2 + λ||W||^2` implementation; also notes eigenvalue/conditioning behavior relevant to the λ-boundary audit.
- **scikit-learn MultiTaskLasso documentation** (`https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.MultiTaskLasso.html`, accessed 2026-12-20): official `L1/L2` mixed-norm row-wise group penalty `||W||_{21} = Σ_i sqrt(Σ_j w_{ij}^2)`. Important mismatch: standard multi-task group lasso groups **rows across outputs/tasks**, whereas CMJ-0C3-C3 attributes **blocks of latent coordinates per candidate fault modality**. A custom block-sparse implementation with explicit dictionary/rank tests and independent fixtures would be required; standard `MultiTaskLasso` is not a drop-in primary solver.
- **MultiBench official repository** (`https://github.com/pliang279/MultiBench`, verified): reference benchmark/code for multimodal representation learning and robustness protocols.
- **Missing-modality adaptation official project page** (`https://csiplab.github.io/Missing-Modality-Adaptation/`, verified; links TPAMI/arXiv and code URL `https://github.com/CSIPlab/Robust-multimodal-learning`). At audit time the linked GitHub URL returned HTTP 404; no implementation detail was taken from it. The review relies only on the verified project-page/abstract/paper metadata.
- **Block-sparse/group-sparse implementations:** scikit-learn provides row-sparse `MultiTaskLasso` (see above), while the CMJ-0C3-C3 proposed block-per-modality solver is custom and must be independently verified against closed-form/fixture cases rather than assumed equivalent to a library routine.

## 2. Structured residual attribution and analytical redundancy (R1–R3)

Analytical redundancy methods generate residuals from relationships among measured variables and analyze their directional/structured responses to faults. Chow and Willsky (R2) established robust failure-detection design via redundancy relations; Lou, Willsky and Verghese (R3) studied optimally robust redundancy relations under uncertainty; Gertler and Cao (R1) designed optimal structured residuals from partial PCA models for linear systems.

**Established findings relevant to CMJ-0C3-E:**
- A residual vector is useful for isolation only if the fault-to-residual signature matrix is structured enough that different faults produce distinguishable directions/supports. Residual design must account for nuisance/uncertainty and measurement relations.
- Even in linear systems, isolation depends on rank/identifiability of the signature or parity-space matrix; raw residual magnitude alone is not an isolation proof.
- The structured-residual framework is mature and **preempts any claim that “structured residual attribution” itself is novel**. CMJ-0C3-C3 is an application of this framework to frozen sleep-staging modality embeddings with a learned, nonlinear/affine cross-modal predictor dictionary.

## 3. Pairwise consistency and inconsistency tests (R4)

Kang et al. (R4) use history-based pairwise inconsistency between sensors (including virtual sensors) for sensor-attack detection, explicitly discussing transient faults and stealth/cover-up attacks. Pairwise cross-checks are a standard distributed fault-detection idea: compare a modality against predictions from other modalities pairwise rather than only ranking errors from a joint predictor.

**Limits established or implied by this line (formalized in `CMJ_0C3_MATHEMATICAL_ANALYSIS.md`):**
- Pairwise consistency tests can detect inconsistency but do not by themselves guarantee correct isolation. A faulty sensor that is consistent with another faulty sensor, a common-mode shift, or a naturally discordant clean modality can produce ambiguous star signatures.
- Threshold calibration and attack/fault dynamics matter: marginal clean tails, temporal persistence and cross-edge dependence determine false alarms and localization.
- CMJ-0C3-C2’s innovation, if any, is not “pairwise consistency” but the specific frozen-encoder latent graph, ridge pairwise predictors, source-only clean calibration, matched-FPR node scoring and comparison against quality-guided ridge and joint attribution.

## 4. Block-sparse inverse problems and group/block-sparse recovery (R5–R7)

Group lasso (R5) penalizes groups of coefficients with an L2 norm inside a group and L1 across groups, producing group-level sparsity; structured union-of-subspaces recovery (R6) and block-sparse Bayesian learning (R7) extend sparse recovery to signals whose nonzeros occur in blocks, with intra-block correlation and explicit recovery conditions.

**Relevance to C3:**
- Given a noisy residual vector `r`, fault attribution can be posed as a block-sparse inverse problem `r = Σ_k D_k a_k + ε`, with `a_k` a latent perturbation block for candidate modality `k` and `D_k` a modality-specific dictionary block. Group lasso/block-sparse estimators are established; the scientific question is whether the residual dictionary is identifiable and well-conditioned for this sleep-embedding system.
- Standard recovery guarantees require conditions such as block restricted isometry/spark/incoherence or Bayesian posterior concentration; these are **not automatically satisfied** by a pairwise predictor graph. In particular, if the dictionary has a common-mode/null-space direction or highly correlated event blocks, even a single fault can be non-identifiable or split across modalities.
- Using an analytic dictionary from affine pairwise ridge predictors is attractive because it avoids synthetic corruption supervision, but it makes the identifiability analysis mandatory: the dictionary rank/conditioning, residual covariance and noise whitening must be reported. C3 is an applied diagnostic, not a new sparse-recovery algorithm.

## 5. Sensor desynchronization and temporal misalignment (R11–R12)

Finkenzeller et al. (R11, ECRTS 2025) study sensor fusion desynchronization attacks, showing that misaligned inputs can degrade fusion and that robustness depends on architecture/fusion choices. Kuhse et al. (R12, ECRTS 2026) address temporal misalignment from clock drift, jitter or network delay and propose alignment sets for sensor fusion. Both establish that temporal misalignment is a real, actively studied multimodal reliability threat.

**Implications for CMJ-0C3-E:**
- A temporal desynchronization corruption in raw modality signals (circular shift/lag) is a legitimate, literature-grounded stressor, but it is **not a novel corruption concept**. Its value here is controlled evaluation on frozen sleep-staging encoder embeddings with exact marginal preservation.
- Circular rolling within an epoch preserves the per-channel sample multiset/PSD magnitude and avoids boundary padding artifacts; however, quality indicators that pool over time are nearly invariant (only boundary `line_length` changes slightly), so detection must come from cross-modal/temporal structure rather than scalar amplitude-quality shifts. Linear interpolation/fractional lags and clock drift ramps remain distinct alternatives to be decided (`CORR-DESYNC-01`).
- Desynchronization can break cross-modal prediction in ways that differ by modality and lag sign; localizers must report signed-lag behavior and not assume symmetric transfer.

## 6. Robust multimodal fusion, missing modalities and cross-modal reconstruction fault detection (R8–R14)

- Baltrušaitis et al. (R8) taxonomize multimodal representation, translation, alignment, fusion and co-learning, emphasizing modality heterogeneity and alignment as core difficulties.
- Reza et al. (R9) adapt a pretrained multimodal model via parameter-efficient parameters for missing-modality scenarios, and Wu et al. (R10) survey deep missing-modality methods. These are architecture/adaptation methods, not a substitute for the CMJ-0C3-E reliability qualification; they show the field already treats modality absence/corruption as a central robust-fusion problem.
- Jensen et al. (R13) propose self-supervised cross-modal reconstruction for fault detection in mechanical multimodal time series under distribution shift. This is **direct prior art** for the broad idea that normal cross-modal reconstruction residuals signal faults. CMJ-0C2 already demonstrated strong sleep-staging cross-modal prediction and detection; CMJ-0C3 cannot claim “cross-modal reconstruction detects multimodal faults” as new.
- MultiBench (R14) is an established large-scale benchmark for multimodal robustness; it reinforces the need for controlled perturbations, ablations and reproducible evaluation rather than a single detection result.

## 7. Preemption and novelty assessment

| Proposed CMJ-0C3-E element | Established prior art | Preemption risk | Defensible contribution if validated |
|---|---|---:|---|
| C0 quality detection | Simple signal-statistic anomaly detection is standard; CMJ-0C2 provides the concrete baseline | High (not novel) | Strong internal baseline; exposes quality blind spots (e.g., EMG_noise) |
| C1 existing 3-to-1 residual ranking | CMJ-0C2 result; cross-modal residual detection broadly (R13) | Very high | Historical comparator; documents failure decomposition |
| C2 pairwise residual graph | Pairwise consistency/inconsistency (R4), structured residuals (R1–R3) | High for algorithm; moderate for sleep-latent instantiation | Domain-specific graph/calibration and identifiability analysis; may reveal pairwise ambiguity |
| C3 structured joint residual attribution | Structured residual design (R1–R3) + block-sparse/group-sparse inversion (R5–R7) | High for method; moderate for empirical identifiability findings | Analytic dictionary from frozen ridge predictors, rank/conditioning diagnostics, controlled tests; likely valuable as negative/positive evidence |
| C4/C5 quality + consistency/joint fusion | Obvious combination; robust multimodal fusion literature (R8–R10) | High | Quantifies incremental value of consistency over quality; matched-FPR comparisons |
| Marginal-statistic-preserving corruption suite (permutation/desync/substitution; gain drift; band interference) | Channel faults, desync (R11–R12), gain/interference are standard signal corruptions; not new operators | High for concepts; moderate for a rigorously matched open benchmark in sleep-staging embeddings | Controlled stress test separating trivial quality shortcuts from cross-modal structure |
| Source-only ridge grid expansion | Standard regularization path analysis | Low innovation | Deconfounds CMJ-0C2 λ-boundary issue from reliability comparisons; separate report |

**Novelty verdict:** High preemption risk if framed as a new reliability algorithm. A publishable contribution would require either (i) rigorous domain-specific evidence that structured attribution solves localization/recovery where independent residual ranking fails, with matched-FPR and physiological-like corruptions, or (ii) a clear negative result showing that pairwise consistency is structurally unidentifiable for these embeddings despite strong detection, plus a reproducible benchmark and identifiability diagnostics. No novelty claim is made in this preparation.

## 8. Methodological risks and unresolved assumptions

1. **Identifiability:** common-mode/cycle null spaces, near-collinear event blocks, high predictor-weight conditioning (audit condition numbers up to 25,738) and unestimated residual covariance can make attribution ambiguous even when detection is strong.
2. **Physiological disagreement:** natural subject/stage variability can produce large clean residuals and star patterns resembling corruption; distribution shift from source-calibrate to validation may inflate clean false positives (CMJ-0C2 observed 9.44%).
3. **Matched false positives:** population-percentile thresholds and pooled metrics can obscure policy differences; source-only participant-equalized calibration at fixed FPR, with realized validation clean FPR reported, is required.
4. **Predictor/solver degrees of freedom:** pairwise score aggregation, node localization rule, dictionary construction, covariance shrinkage, λ/penalty selection and quality fusion are all analysis choices that can create apparent gains; all must be frozen or listed as unresolved decisions.
5. **Severity confounding:** gain drift and band interference may be easily detected by quality statistics, whereas permutation/desync/substitution are approximately quality-invariant; gates must separate quality-detectable and quality-insensitive conditions.
6. **No validation tuning:** any threshold/weight/λ selected on validation invalidates the qualification; source-role selection must be frozen before scoring.
7. **Engineering gaps:** linked official code for R9 returned HTTP 404 at access time; any implementation in CMJ-0C3-E should be custom, fixture-tested and independently replayed, not copied from memory or assumed library behavior.

## 9. Full reference list

1. Chow, E., Willsky, A.S. (1984). Analytical redundancy and the design of robust failure detection systems. *IEEE Transactions on Automatic Control*. https://doi.org/10.1109/TAC.1984.1103593
2. Lou, X.-C., Willsky, A.S., Verghese, G.C. (1986). Optimally robust redundancy relations for failure detection in uncertain systems. *Automatica*. https://doi.org/10.1016/0005-1098(86)90031-2
3. Gertler, J.J., Cao, J. (2004). Design of optimal structured residuals from partial principal component models for fault diagnosis in linear systems. *Journal of Process Control*. https://doi.org/10.1016/j.jprocont.2004.10.005
4. Kang, Y., Wang, R., Jiang, Y., Song, H. (2018). Sensor attack detection using history based pairwise inconsistency. *Future Generation Computer Systems*. https://doi.org/10.1016/j.future.2018.03.050
5. Yuan, M., Lin, Y. (2006). Model selection and estimation in regression with grouped variables. *Journal of the Royal Statistical Society Series B*. https://doi.org/10.1111/j.1467-9868.2005.00532.x
6. Eldar, Y.C., Mishali, M. (2009). Robust recovery of signals from a structured union of subspaces. *IEEE Transactions on Information Theory*. https://doi.org/10.1109/TIT.2009.2030471
7. Zhang, Z., Rao, B.D. (2013). Extension of SBL algorithms for the recovery of block sparse signals with intra-block correlation. *IEEE Transactions on Signal Processing*. https://doi.org/10.1109/TSP.2013.2241055
8. Baltrušaitis, T., Ahuja, C., Morency, L.-P. (2019; early access 2018). Multimodal machine learning: A survey and taxonomy. *IEEE TPAMI*. https://doi.org/10.1109/TPAMI.2018.2798607
9. Reza, M.K., Prater-Bennette, A., Asif, M.S. (2024). Robust multimodal learning with missing modalities via parameter-efficient adaptation. *IEEE TPAMI*. https://doi.org/10.1109/TPAMI.2024.3476487 ; arXiv:2310.03986 ; project page https://csiplab.github.io/Missing-Modality-Adaptation/
10. Wu, R., Wang, H., Chen, H.-T., Carneiro, G. (2024). Deep multimodal learning with missing modality: A survey. arXiv:2409.07825. https://arxiv.org/abs/2409.07825
11. Finkenzeller, A., Roberts, A., Bellone, M., Maennel, O. (2025). Sensor fusion desynchronization attacks. *ECRTS 2025*. https://doi.org/10.4230/LIPIcs.ECRTS.2025.6
12. Kuhse, D., Günzel, M., Teper, H., Willemsen, L., von der Brüggen, G., Chen, J.-J. (2026). Alignment sets for sensor fusion against temporal misalignment. *ECRTS 2026*. https://doi.org/10.4230/LIPIcs.ECRTS.2026.8
13. Jensen, M.M., Hammershøi, D., Wiśniewski, R., Fink, O. (2026). Robust fault detection in mechanical multimodal time series via self-supervised cross-modal reconstruction. arXiv:2609.16314. https://arxiv.org/abs/2609.16314
14. Liang, P.P. et al. (2021). MultiBench: Multiscale benchmarks for multimodal representation learning. *NeurIPS 2021*. arXiv:2107.07502. https://github.com/pliang279/MultiBench
15. scikit-learn developers. *Linear Models — Ridge regression and classification* and *MultiTaskLasso* documentation (v1.10.0 docs consulted 2026-12-20). https://scikit-learn.org/stable/modules/linear_model.html#ridge-regression-and-classification ; https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.MultiTaskLasso.html
