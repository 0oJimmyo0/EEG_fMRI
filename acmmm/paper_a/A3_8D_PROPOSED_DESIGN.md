# Prospective A3-8D Training Design — Matched-Quartet Interaction Learning

**Status:** DESIGN ONLY — not executed in A3-8C. No training, checkpoint fitting, dataset expansion, manuscript, ICME or Paper B work authorized here.

## 1. Objective and data

Test whether supervised training on the frozen same-speaker 2×2 quartet construction teaches genuine cross-modal interaction rather than exploiting unimodal or metadata shortcuts, using only cached CREMA-D features and existing speaker-disjoint roles.

- **Inputs:** same frozen 512-D audio/video features and role-local common clip pool; official contradiction pairs preserved; no outside data.
- **Quartets:** reuse frozen manifests (`primary` Q=`256/56/59/79`, rows=`1,024/224/236/316` in role order `source_train/source_select/source_assess/development_assess`); stronger `sentence` (`42/10/10/13`) and `intensity` (`194/42/45/62`) variants as secondary. **No adaptive relaxation.**
- **Split roles:** `source_train=fit`; `source_select=model/checkpoint/temperature-free selection only`; `source_assess=calibration/selection support only`; `development_assess=untouched final evaluation`. Speaker-disjoint roles, zero clip reuse across quartets; never tune on evaluation.
- **Weights:** primary speaker-equal row weights frozen in manifests; report negative-emotion-equal sensitivity.

## 2. Arms and training controls

Matched encoders/initialization/optimizer/epoch/batch/seed budgets (`SEEDS=[42,1027,3407,67,666]`):

1. `ADD2`: additive binary logits, binary CE (theoretical ceiling 75% accuracy, minimum NLL `ln2`).
2. `ADD7` + probability-sum collapse: additive seven-class logits, 7-class CE; evaluate `sigmoid(z6-logsumexp(z0..5))`, hard argmax and linear collapse.
3. `ADD7_BIN`: identical seven additive logits, binary BCE on collapsed logit only.
4. `FUSE2`: nonlinear concat fusion, binary CE.
5. `FUSE7`: nonlinear concat fusion, seven-class CE, probability-sum collapse.

All arms see identical quartet rows/order/weights, matched encoders/initialization where applicable, identical batch order, learning-rate grid, early-stopping criterion on `source_select` raw binary NLL, and calibration on `source_assess` only. Parameterization differences documented; no architecture-specific tuning. Preserve A3-8B original checkpoints as zero-shot reference; do not reuse evaluation outcomes for selection.

**Controls:** exact chance (`p=0.5`), theoretical unimodal chance and empirical video-only/audio-only zero ablations, metadata-only source-train lookup baselines (speaker/record/sentence/intensity/donor-reuse/combined), target-leakage exclusion, original-vs-quartet distribution-shift reference, sentence- and intensity-token-matched variants, negative-emotion-equal weights, and label-permutation/within-quartet swap negative training controls.

## 3. Endpoints and statistics

- Primary on `development_assess` primary quartets: raw binary NLL, calibration NLL, AUROC, balanced accuracy, quartet mean-pair accuracy, exact all-four-pair quartet accuracy; signed `C_bin(q)` and class-wise `C_k(q)` mixed-logit contrasts.
- Speaker-equal seed-paired estimation over 14 development speakers (df=13), two-sided t CIs, predeclared Bonferroni families; no optional metric switches.
- Report original-to-quartet shift separately as distribution-shift sensitivity, not causal shortcut proof; finite-learner outcomes do not reinterpret exact algebraic/XOR certificates.

## 4. Predeclared falsification criteria

- **F1 (construction/leakage):** if manifest constraints, zero clip reuse, official contradiction pairing, or certificates fail, or any legitimate metadata/unimodal control exceeds chance on matched evaluation quartets, reject/invalidate the run.
- **F2 (theory ceiling):** if `ADD2` exceeds 75% quartet/row accuracy or achieves NLL < `ln2` on held-out quartets, treat as implementation/leakage failure, not a discovery.
- **F3 (interaction utility):** if nonlinear fusion or seven-class nonlinear collapse does not outperform matched additive baseline on primary raw/calibrated NLL and exact quartet accuracy with paired speaker CI excluding 0 after multiplicity correction, reject the claim that training learns interaction beyond additive ceiling.
- **F4 (supervision/collapse specificity):** if seven-class supervision + nonlinear collapse does not beat binary-only supervision and linear collapse on matched quartets, reject supervision/collapse utility.
- **F5 (shortcut explanation):** if gains vanish on sentence/intensity-matched variants or are matched by unimodal/metadata/label-permutation controls, reject interaction-specific attribution and report generic regularization/metadata sensitivity.
- **F6 (evaluation discipline):** any use of `development_assess` labels for fitting/selection/calibration, selection of epochs on evaluation, or post-outcome constraint relaxation invalidates the run.

## 5. Resources and stop boundary

Estimated small CPU-only fit budget on existing features/quartets (≤12 core-h, ≤2 GiB, 0 GPU, seeds above, 0 downloads/installs/new data). A3-8D is not authorized or executed here; A3-8C stops after delivering this design and verified A3-8C artifacts.
