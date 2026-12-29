# Reviewer 1 — Multimodal ML & IEEE ICME 2027 Reviewer

**Role:** Independent adversarial reviewer (Multimodal ML / Benchmarking).  
**Target:** *When Readouts Disagree: Auditing Supervision Allocation in EEG-to-fMRI Prediction* (`main_anonymous_icme2027.pdf`, 5 pages interim `IEEEtran.cls` harness; official SPS `ieeeconf.cls` archive now verified at `04d2932`).

## Concise Summary
The paper audits whether fixed-budget EEG-to-fMRI supervision-allocation rankings (breadth `N9` vs depth `N3` vs `N6`) remain stable across linear readout protocols, evaluation-participant bootstrap resampling, balanced training-design re-draws, and temporal circular shifts across four non-pooled real cohorts plus a synthetic benchmark.

## Strengths
1. **Refreshing scientific honesty:** Directly reports negative findings—failed original directional replication, weak real-data predictive usefulness (`0/90`, `0/360`), collapse of single-seed contrasts under faithful nested re-draws, and asymmetric $\delta D$ behavior driven descriptively by $C_1$.
2. **Sharp practical warning:** The contrast between `91.3%` evaluation-bootstrap retention and `0/3` `N9` preference across alternative faithful nested designs is memorable and broadly relevant to low-data multimodal benchmarks.
3. **Strong visual clarity:** Figure 1C's categorical preferred-allocation matrix avoids the misleading shared-scale comparison of bootstrap probabilities versus seed counts.

## Major Weaknesses
1. **Over-reliance on weak real-data regimes:** Because `0/90` historical and `0/360` seeded `ds007216` configurations achieve complete usefulness, a skeptical ICME reviewer will ask whether real-data readout disagreement merely reflects noise-dominated linear probes rather than a phenomenon that alters practically useful multimodal systems.
2. **Underspecified synthetic benchmark in main text:** The synthetic reversal benchmark carries the entire weight of RQ3 ("can reversals persist under useful prediction?"), yet Section IV devotes only one sentence to its generative model, teacher definitions, and SNR choices.
3. **Narrow model family:** Only frozen linear Ridge probes over two pretrained encoders (`CBraMod`, `LaBraM`) and band-power features are evaluated. No fine-tuning, nonlinear readout, or non-Ridge regularizer is tested, limiting generality to broader multimodal ML pipelines.

## Minor Weaknesses
1. Table 2 condenses `Alloc-only` and `Joint` preferences into `N3 / N3 / N3--N6 (2/3)`, obscuring which specific seed favored `N6` for Adaptive CV (`s42`) versus CV-1SE (`s3407`).
2. Citations omit exact year/venue polish and newer EEG-to-fMRI benchmark references (e.g., `UnEBOLT`, `NeuroSync-Bench`, `NEST`).
3. Page budget leaves room on the authentic 6-page SPS template to expand the synthetic benchmark explanation and practical decision checklist.

## Questions for Authors
1. Why should practitioners care about allocation reversals in `ds007216` when all displayed readouts underperform the zero baseline?
2. What exact generative process produced the six synthetic reversal pairs, and why are they grouped into only three distinct settings?
3. Would the same readout-dependent instability persist under elastic-net, ridge-on-fine-tuned-features, or end-to-end multimodal models?

## Recommendation & Confidence
- **Recommendation:** **Weak Reject / Borderline** (strong methodological insight, held back by missing synthetic specification, thin real-data usefulness, and interim template status).
- **Confidence:** 4/5.
- **What would raise my score:** Clear main-text specification of the synthetic benchmark (equations + SNR + selection denominator), explicit scoping of claims to frozen Ridge probing, and completed authentic SPS `ieeeconf.cls` migration.
