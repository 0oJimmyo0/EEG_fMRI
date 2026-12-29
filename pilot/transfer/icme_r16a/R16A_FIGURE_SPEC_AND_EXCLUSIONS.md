# ICME-R16A Figure/Table Specification & Claim Exclusions

*(No manuscript prose or rendered figures; verified numerical inputs only.)*

## Planned Figures & Tables (IEEE ICME 2027, 6 pages)
- **Table 1 (`TABLE1_COHORT_DESIGN.csv`):** 4 real datasets (`68` active-design / `78` total project cohort, never pooled) + synthetic geometry-only entry (~0.35 page).
- **Table 2 (`TABLE2_CROSS_DATASET_FINDINGS.csv`):** Cross-dataset summary separating prospective, retrospective, exploratory, and synthetic roles (~0.35 page).
- **Figure 1 (`FIG1_F1_ALLOC_CURVES.csv`):** 3-panel F1 allocation curves (`orig`, `P_offset`, `P_c`) with zero & allocation-specific training-mean baselines, preferred labels, bootstrap/LOO-13 stability (~0.65 page).
- **Figure 2 (`FIG2_OFFSET_AND_SHRINKAGE.csv`, `FIG2B_F1_4TERM_DECOMP.csv`):** Penalty/upper-grid `1e5` saturation, effective `df`, temporal variance ratio, and signed 4-term decomposition (~0.65 page).
- **Figure 3 (`FIG3_SYNTHETIC_REVERSALS_REGRET.csv`):** 6 original stringent synthetic reversals (3 distinct settings), mechanism class (`feature_offset_dependent` vs `temporal_persistence`), intervention transitions, and regret (~0.65 page).

## Mandatory Claim Exclusions
1. **No real-world acquisition recommendation:** `0/90` `ds007216` cells pass frozen predictive usefulness.
2. **No pooling across the 68 participants** across heterogeneous cohorts/targets/splits.
3. **No zero-regret generalization to `ds007216`:** `R13D` zero regret applies strictly to `ds003768`/`ds002725`.
4. **No exhaustive 25,200-entry sklearn inner-CV claim:** R15B-V verified `12/12` sampled actual saved `alpha_records`; R16A exhaustively replays all `693` decision/metric/table rows and computes all `25,200` effective-df entries.
5. **No claim that `CV_1SE` is exactly intercept-only or equivalent to `alloc_trainmean`:** upper-grid saturation (`alpha_norm=1e5`, 100%) yields very small positive `df` and nonsignificant `G_excess`, which is not equivalence.
6. **No independent-replication count of 6 stringent synthetic reversals:** they arise from only 3 distinct `teacher x rep x SNR` settings.
7. **No pretrained-F1 specificity claim for `ds003768` curvature:** random `R1_mean` captures 79–82% of `F1 - C1`.
8. **No conflation of historical R10 aggregate `train_mean` vs R15B allocation-specific `trainmean_nmse`.**
9. **No population generalization beyond observed training-core universes.**
