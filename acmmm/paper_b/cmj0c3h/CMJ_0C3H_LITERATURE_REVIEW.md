# CMJ-0C3-H-P Literature Review — Task-Aware Modality Selection, Uncertainty-Aware Fusion, Partial Latent Reconstruction, Decision-Theoretic Recovery and Multimodal TTA

**Stage:** CMJ-0C3-H-P — Intervention Headroom Qualification (preparation only)
**Literature verification date:** 2026-12-20
**Status:** `PREPARATION_ONLY_AWAITING_RESEARCHER_APPROVAL`
**Scope:** Primary literature and official implementations relevant to task-aware modality selection, uncertainty-aware fusion, partial latent reconstruction, decision-theoretic recovery and multimodal test-time adaptation (TTA), with direct preemption, genuine gaps and mathematical assumptions assessed for the proposed CPU-first intervention-headroom diagnostic.

## 0. Source-verification method and headline conclusion

Bibliographic metadata were checked against DOI/OpenAlex/Crossref/publisher records, arXiv abstracts and official GitHub repositories/project pages. Verified official repositories were fetched directly and returned HTTP 200 at access time; where no official author/paper repository was verified, that is stated explicitly rather than guessed.

**Headline conclusion:** task-aware gating/modality selection, uncertainty-aware fusion, missing-modality latent reconstruction, selective decision-making/abstention and multimodal TTA are all established research areas with direct prior art. CMJ-0C3-H-P therefore does **not** claim algorithmic novelty for partial replacement, uncertainty weighting, modality masking/reconstruction, oracle selection or TTA. Its defensible contribution is a **strictly diagnostic, CPU-first characterization of intervention headroom** under the frozen CMJ-0B/0C2 artifacts: how much task improvement is available from known-corruption actions, partial observed-information retention and label-informed action selection, how much of that headroom is lost to attribution/intervention disagreement, and whether any performance gap justifies further reliability or adaptation development.

## 1. Task-aware modality selection and dynamic fusion

| Reference | Verified identifier | Relevance / findings |
|---|---|---|
| Son, Lee & Choi (2026), *Task-Aware Modality Selection for Multimodal VLA in Robotic Manipulation*, IEEE RA-L | DOI `10.1109/LRA.2026.3763902` | Direct recent work on task-aware modality selection; establishes selection conditioned on task as an active topic |
| Xue & Mărculescu (2023), *Dynamic Multimodal Fusion*, CVPRW | DOI `10.1109/CVPRW59228.2023.00256` | Dynamic fusion adapts modality/mixture weights rather than relying only on static fusion |
| Arévalo, Solorio & Montes-y-Gómez (2017), *Gated Multimodal Units for Information Fusion*, arXiv:1702.01992; journal version (2020) | DOI `10.1007/s00521-019-04559-1` | Gating units that learn how much each modality contributes; foundational learned modality weighting |
| Fang, Zheng, Hu et al. (2026), *Dynamic Uncertainty-Aware Multimodal Fusion for Outdoor Health Monitoring*, IEEE TMC | DOI `10.1109/TMC.2026.3684749` | Combines dynamic fusion with uncertainty awareness in a health-monitoring setting; direct preemption for uncertainty-driven dynamic gating |

**Preemption and gaps:** learned gating, dynamic fusion and task-conditioned modality selection are well established; CMJ-0B's existing gates and CMJ-0C2's quality-guided ridge already instantiate a static/frozen form of modality weighting. Selecting actions per epoch using validation labels would not be a new method. A genuine gap is **quantifying whether task-aware selection has any headroom under a frozen model and restricted intervention space before building a selector**—especially separating action-family quality (mask vs full vs partial replacement) from target-modality attribution quality. This is a diagnostic/evaluation gap, not a new algorithm claim.

**Mathematical assumptions:** gating/fusion methods assume the router sees features sufficient to distinguish reliable from corrupted modalities, that learned gates generalize under corruption/distribution shift, and that softmax/weighted sums remain meaningful when a modality embedding moves off its clean manifold. In CMJ-0B, gates are trained on clean source data; corrupted embeddings can change gate logits unpredictably, so gate weights are part of the intervention behavior rather than an invariant. Task-aware selection learned from source/nominal data does not guarantee calibration under the eight corruptions or under new corruptions.

## 2. Uncertainty-aware fusion and calibrated risk control

| Reference | Verified identifier | Relevance / findings |
|---|---|---|
| Şensoy, Kaplan & Kandemir (2018), *Evidential Deep Learning to Quantify Classification Uncertainty*, NeurIPS | arXiv:1806.01768 | Dirichlet/evidential uncertainty quantification; established method family for per-sample uncertainty |
| Hazra, Mukherjee & Daniel et al. (2025), *Uncertainty-Aware Multimodal Fusion for Oral Lesion Classification* | arXiv:2511.12268 | Recent multimodal fusion using uncertainty awareness; direct evidence that uncertainty-aware multimodal fusion is preempted as a concept |
| Fang et al. (2026), *Dynamic Uncertainty-Aware Multimodal Fusion for Outdoor Health Monitoring* | DOI `10.1109/TMC.2026.3684749` | Dynamic uncertainty-driven fusion for health monitoring |
| Angelopoulos, Bates, Fisch et al. (2024), *Conformal Risk Control*, ICLR | arXiv:2208.02814; official code `https://github.com/aangelopoulos/conformal-risk` (verified HTTP 200) | Distribution-free risk control for monotone loss/action thresholds; relevant to calibration and selection safeguards |

**Preemption and gaps:** uncertainty-aware fusion and conformal risk control are established. CMJ-0C2 used RMS residual/quality calibration without full uncertainty modeling; CMJ-0C3-P proposed matched-FPR threshold calibration. A genuine gap for the present stage is not “add uncertainty weighting” but to determine whether uncertainty/abstention could have task value **after** measuring headroom and decomposition: if even label-informed action selection adds little beyond quality-guided ridge, uncertainty machinery has no clear target; if oracle headroom is large, uncertainty-aware action selection becomes a candidate for a later stage. No uncertainty method is implemented in CMJ-0C3-H-E.

**Mathematical assumptions:** evidential/uncertainty scores assume miscalibration/aleatoric noise is the limiting factor and that uncertainty ranks actions by task risk; conformal risk control requires exchangeability and a monotone risk function, and participant imbalance/temporal autocorrelation can violate i.i.d. epoch coverage. Frozen-model logits may be overconfident under corruption; a low-entropy wrong prediction can make entropy-based TTA or uncertainty gating harmful. Partial replacement interpolation can create off-manifold embeddings whose uncertainty is not calibrated by clean source data.

## 3. Partial latent reconstruction and missing-modality recovery

| Reference | Verified identifier | Relevance / findings |
|---|---|---|
| Zhao, Li & Jin (2021), *Missing Modality Imagination Network for Emotion Recognition with Uncertain Missing Modalities*, ACL | DOI `10.18653/v1/2021.acl-long.203`; official code `https://github.com/AIM3-RUC/MMIN` (verified HTTP 200) | Reconstructs imagined missing-modality representations; direct preemption for latent imputation/reconstruction |
| Ma, Ren, Zhao et al. (2021), *SMIL: Multimodal Learning with Severely Missing Modality*, AAAI | DOI `10.1609/aaai.v35i3.16330`; official code `https://github.com/deep-real/SMIL` (verified HTTP 200) | Learns to reconstruct/exploit missing modalities under severe missingness; established reconstruction-based robust multimodal learning |
| Bachmann, Mizrahi, Atanov et al. (2022), *MultiMAE: Multi-modal Multi-task Masked Autoencoders*, ECCV | DOI `10.1007/978-3-031-19836-6_20`; official code `https://github.com/EPFL-VILAB/MultiMAE` (verified HTTP 200) | Masked multi-modal reconstruction/pretraining; partial/masked modeling is mainstream |
| Geng, Liu, Lee et al. (2022), *Multimodal Masked Autoencoders Learn Transferable Representations*, arXiv | arXiv:2205.14204 | Masked multimodal representation learning with partial observations |

**Preemption and gaps:** reconstructing missing/masked modality representations and evaluating under missingness are established. CMJ-0C2's predicted-latent ridge and `clean_latent_replacement_oracle` already implement full replacement/diagnostic references. The simple convex partial interpolation

`z_m^(alpha) = (1 - alpha) z_m^observed + alpha f_m(z_-m)`, `alpha in {0, 0.25, 0.5, 0.75, 1}`,

is a **custom diagnostic schedule**, not a new published reconstruction algorithm. A genuine gap is measuring **useful observed-information retention**: for each corruption and modality, does keeping a fraction `(1-alpha)` of the observed (possibly corrupted) latent improve task performance over both no intervention (`alpha=0`) and full synthetic replacement (`alpha=1`)? Prior missing-modality methods typically replace/condition on missingness modes rather than quantify interior headroom in a frozen latent space. Novelty risk is high if partial blending is framed as a method; value is in the diagnostic evidence.

**Mathematical assumptions:** ridge prediction `f_m(z_-m)=E[z_m|z_-m]` under a linear/Gaussian conditional mean assumption is optimal for squared latent error, not necessarily for downstream classification/Macro-F1; convex interpolation in raw 128-d latent space assumes the line between observed and predicted embeddings stays semantically meaningful and gates respond gracefully; corruption can move `z_m^observed` off-manifold so intermediate alphas may be worse than both endpoints. Partial replacement is not equivalent to reconstructing clean latent; predicted latent may be biased toward the conditional mean and lose class-discriminative detail. The frozen gates and classifier were trained on clean embeddings, not interpolated embeddings.

## 4. Decision-theoretic recovery, selective prediction and oracle evaluation

| Reference | Verified identifier | Relevance / findings |
|---|---|---|
| Chow (1970), *On optimum recognition error and reject tradeoff*, IEEE Trans. Information Theory | DOI `10.1109/TIT.1970.1054406` | Classic decision-theoretic abstention/reject tradeoff; foundational for decision rules with action/abstention costs |
| Geifman & El-Yaniv (2017), *Selective Classification for Deep Neural Networks*, NeurIPS | arXiv:1705.08500 | Selective prediction with confidence/risk tradeoff; established abstention framework |
| Mozannar & Sontag (2020), *Consistent Estimators for Learning to Defer to an Expert*, ICML | arXiv:2006.01862 | Decision-theoretic learning-to-defer with expert/action choice; established selective decision framework |
| Angelopoulos et al. (2024), *Conformal Risk Control*, ICLR | arXiv:2208.02814; official repo `https://github.com/aangelopoulos/conformal-risk` | Calibrated action/risk thresholds under monotone risk; relevant to selection safeguards and uncertainty-aware intervention |

**Preemption and gaps:** decision-theoretic abstention, confidence-based rejection, learning-to-defer and risk-controlled decision rules are established. An **oracle** that chooses actions using ground-truth labels is a standard diagnostic device, but it is not deployable and is not a theoretical upper bound when the action space and frozen model are restricted. The useful distinction here is:

- **Label-informed cross-entropy (CE) oracle:** per-epoch argmin of `-log p_a(y_t)` over a fixed action set; pointwise proper-loss minimization in nats; favors calibrated probabilities and can be overly optimistic because it selects using labels per epoch.
- **Macro-F1 oracle:** Macro-F1 is a set-level nonlinear function over all epochs/participants/classes; it cannot be optimized meaningfully pointwise epoch-by-epoch. It must be defined at an explicit aggregation unit (proposed: one fixed action per stream/seed maximizing participant-equal subject-macro F1, with per-participant/global sensitivities). CE minimization and Macro-F1 maximization can select different actions; both must be reported separately and both strictly marked diagnostic/non-deployable.

A genuine gap is a transparent **headroom decomposition**: Source-Only vs deployable quality-guided ridge vs fixed corruption-oracle actions vs label-informed oracles, plus partial-retention and action-space sensitivity, showing where headroom lies (action benefits, target attribution, selection) rather than presenting a single best oracle number. Mathematical assumptions: labels are available and correct on the 20 validation participants; validation sampling variability is large; per-epoch label-informed selection overfits and is not an achievable policy; Macro-F1 oracle selection across actions/participants changes the multiple-comparison/selection bias; CE is not aligned with F1; action space is finite and frozen; corruption-oracle target modality is unknown in deployment.

## 5. Multimodal test-time adaptation (TTA)

| Reference | Verified identifier | Relevance / findings |
|---|---|---|
| Wang, Shelhamer, Liu et al. (2021), *Tent: Fully Test-time Adaptation by Entropy Minimization*, ICLR | arXiv:2006.10726; official code `https://github.com/DequanWang/tent` (verified HTTP 200) | Entropy-minimization TTA updates normalization/parameters at test time; direct preemption and method reference |
| Shin, Tsai, Zhuang et al. (2022), *MM-TTA: Multi-Modal Test-Time Adaptation for 3D Semantic Segmentation*, CVPR | DOI `10.1109/CVPR52688.2022.01642` | Multi-modal TTA with cross-modal pseudo-label/consistency mechanisms; direct preemption for multimodal TTA |
| Cao, Xu, Yang et al. (2023), *Multi-Modal Continual Test-Time Adaptation for 3D Semantic Segmentation*, ICCV | DOI `10.1109/ICCV51070.2023.01724` | Continual multimodal TTA under distribution shift |
| Dong, Chatzi & Fink (2025), *Towards Robust Multimodal Open-set Test-time Adaptation via Adaptive Entropy-aware Optimization*, ICLR | DOI `10.3929/ethz-c-000785113` | Robust multimodal open-set TTA with entropy-aware optimization; recent direct prior art |

**Preemption and gaps:** entropy-minimization TTA, multimodal consistency TTA and continual/open-set TTA are established and directly preempt online adaptation claims. CMJ-0C3-H-P **excludes** online adaptation, SIGReg, CMJ-JEPA-TTA, CMJ-0C3-E and CMJ-0M work. A genuine gap is **pre-adaptation headroom qualification**: before developing TTA, determine whether frozen-model interventions have task headroom and whether observed information/partial reconstruction helps; if oracle headroom is negligible or quality-guided ridge is near the action ceiling, TTA has little actionable structure to adapt and may only add instability.

**Mathematical assumptions:** TENT-style entropy minimization assumes high-confidence/low-entropy predictions improve under shift and that BN statistics/parameters can be safely updated; corrupted or class-imbalanced streams can make entropy minimization reinforce confident errors. Multimodal TTA assumes cross-modal consistency signals are reliable, which CMJ-0C2/0C3 showed can fail for localization/recovery; online updates can invalidate frozen provenance and require retraining/adaptation authorization. Headroom diagnostics are deliberately no-adaptation and evaluate only actions on frozen representations.

## 6. Overall preemption and novelty assessment for CMJ-0C3-H-P

**Preempted/established:** task-aware modality selection and dynamic gating; uncertainty-aware/evidential fusion; conformal risk control; missing-modality latent reconstruction/imagination; selective classification, reject/decision-theoretic deferral; entropy-minimization and multimodal TTA; standard oracle/ablation evaluation.

**Genuine gap targeted:** an explicit, reproducible, CPU-first **intervention-headroom qualification** on frozen sleep-staging multimodal embeddings that:
1. decomposes headroom across Source-Only, quality-guided ridge, masking, mean imputation, full replacement, partial `alpha` replacement and clean-latent diagnostic references;
2. separates corruption-oracle fixed actions, label-informed CE pointwise/stream-global oracles and Macro-F1 stream-level oracles (strictly diagnostic, never deployable);
3. quantifies useful observed-information retention (interior alpha gains), attribution/intervention disagreement using existing saved detection ratios, and action-space/aggregation sensitivity; and
4. establishes progression rules before investing in further reliability or TTA development.

**Novelty verdict:** **high preemption risk for any algorithm/method claim**; the defensible contribution is a rigorous diagnostic and decision-making qualification, likely as part of an evaluation/negative-results or benchmark paper rather than a new fusion/TTA algorithm. No claims of SOTA, deployable oracle performance, theoretical upper bounds or novel partial replacement are made.

## 7. Full reference list and verified official implementations

1. Son, Y.-C., Lee, J.-W., Choi, Y.-J. et al. (2026). Task-Aware Modality Selection for Multimodal VLA in Robotic Manipulation. *IEEE RA-L*. https://doi.org/10.1109/LRA.2026.3763902
2. Xue, Z., Mărculescu, R. (2023). Dynamic Multimodal Fusion. *CVPRW*. https://doi.org/10.1109/CVPRW59228.2023.00256
3. Arévalo, J., Solorio, T., Montes-y-Gómez, M. (2017/2020). Gated Multimodal Units for Information Fusion / Gated multimodal networks. arXiv:1702.01992; https://doi.org/10.1007/s00521-019-04559-1
4. Fang, Z., Zheng, L., Hu, S. et al. (2026). Dynamic Uncertainty-Aware Multimodal Fusion for Outdoor Health Monitoring. *IEEE TMC*. https://doi.org/10.1109/TMC.2026.3684749
5. Şensoy, M., Kaplan, L.M., Kandemir, M. (2018). Evidential Deep Learning to Quantify Classification Uncertainty. *NeurIPS*. arXiv:1806.01768. https://arxiv.org/abs/1806.01768
6. Hazra, S., Mukherjee, R., Daniel, R. et al. (2025). Uncertainty-Aware Multimodal Fusion for Oral Lesion Classification. arXiv:2511.12268. https://arxiv.org/abs/2511.12268
7. Angelopoulos, A.N., Bates, S., Fisch, A. et al. (2024). Conformal Risk Control. *ICLR*. arXiv:2208.02814. https://arxiv.org/abs/2208.02814 ; official code https://github.com/aangelopoulos/conformal-risk (verified)
8. Zhao, J., Li, R., Jin, Q. (2021). Missing Modality Imagination Network for Emotion Recognition with Uncertain Missing Modalities. *ACL*. https://doi.org/10.18653/v1/2021.acl-long.203 ; official code https://github.com/AIM3-RUC/MMIN (verified)
9. Ma, M., Ren, J., Zhao, L. et al. (2021). SMIL: Multimodal Learning with Severely Missing Modality. *AAAI*. https://doi.org/10.1609/aaai.v35i3.16330 ; official code https://github.com/deep-real/SMIL (verified)
10. Bachmann, R., Mizrahi, D., Atanov, A. et al. (2022). MultiMAE: Multi-modal Multi-task Masked Autoencoders. *ECCV*. https://doi.org/10.1007/978-3-031-19836-6_20 ; official code https://github.com/EPFL-VILAB/MultiMAE (verified)
11. Geng, X., Liu, H., Lee, L. et al. (2022). Multimodal Masked Autoencoders Learn Transferable Representations. arXiv:2205.14204. https://arxiv.org/abs/2205.14204
12. Chow, C.K. (1970). On optimum recognition error and reject tradeoff. *IEEE Transactions on Information Theory*. https://doi.org/10.1109/TIT.1970.1054406
13. Geifman, Y., El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. *NeurIPS*. arXiv:1705.08500. https://arxiv.org/abs/1705.08500
14. Mozannar, H., Sontag, D. (2020). Consistent Estimators for Learning to Defer to an Expert. *ICML*. arXiv:2006.01862. https://arxiv.org/abs/2006.01862
15. Wang, D., Shelhamer, E., Liu, S. et al. (2021). Tent: Fully Test-time Adaptation by Entropy Minimization. *ICLR*. arXiv:2006.10726. https://arxiv.org/abs/2006.10726 ; official code https://github.com/DequanWang/tent (verified)
16. Shin, I., Tsai, Y.-H., Zhuang, B. et al. (2022). MM-TTA: Multi-Modal Test-Time Adaptation for 3D Semantic Segmentation. *CVPR*. https://doi.org/10.1109/CVPR52688.2022.01642 (no author-official repository verified at access time)
17. Cao, H., Xu, Y., Yang, J. et al. (2023). Multi-Modal Continual Test-Time Adaptation for 3D Semantic Segmentation. *ICCV*. https://doi.org/10.1109/ICCV51070.2023.01724
18. Dong, H., Chatzi, E.N., Fink, O. (2025). Towards Robust Multimodal Open-set Test-time Adaptation via Adaptive Entropy-aware Optimization. *ICLR*. https://doi.org/10.3929/ethz-c-000785113
