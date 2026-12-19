# B1A Candidate Research Directions

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Verified B1A Start HEAD:** `f71792d4c15945aea1bb48150238cf63c884e189`
**Scope:** Conceptual/research-direction assessment only. **No architecture implementation, no training, no downloads, no scoring/rescoring, no sealed-partition access, no B1B/B2 launch.** `TIL-2` remains blocked.

---

## 1. Decision Framework

Candidates are evaluated against: (i) B0 failure-mode evidence and its limitations; (ii) targeted 2023–2026 literature preemption; (iii) benchmark/protocol feasibility; (iv) potential for a clear ACM MM contribution; and (v) assumptions/hypotheses that can be falsified. A candidate is recommended **only if** it has a defensible conceptual novelty and a feasible, ethically/licensed, leakage-resistant qualification path. Otherwise the recommendation is additional qualification, benchmark revision, or retirement.

**B1A literature/evidence verdict:** no generic method direction survives as defensibly novel; the only narrow residual is a benchmark/diagnostic problem-qualification study around the B0 `U/I/M` decomposition and paired natural/controlled degradation, and even that requires researcher-led novelty/benchmark revision before B1B. Three distinct candidate directions are assessed below; **none is currently recommended for launch**.

---

## 2. Candidate Direction A — Prospective Multi-Family Diagnostic Qualification of Additive-vs-Total Multimodal Harm Under Source-Only Strong Baselines

### 2.1 Unresolved problem

Does the B0 pattern—source additive benefit (`U_src ≥ δ_U`) followed by target additive deterioration (`U_tgt ≤ -δ_U`)—reproduce materially across **independent natural-shift multimodal families** under frozen source-only strong-unimodal/strong-additive selection and full calibration/prior/representation/finite-sample diagnostics, and is it distinct from total multimodal deterioration (`M_tgt`) and controlled modality-degradation signatures?

This is an empirical/problem-qualification question, not a claim that “multimodal fusion can fail under shift” (already preempted).

### 2.2 Closest competitors / literature overlap

- **MMDG-Bench (NeurIPS 2026, peer-reviewed main):** standard MMDG benchmark; literature reports marginal method gains over ERM and vulnerability to corruption/missing modalities. Primary benchmark preemption threat.
- **ModalBed (ACM MM 2025, main):** modality-generalization benchmark/taxonomy.
- **DREAM (EMNLP Findings 2025), Modality Fault Lines/SCEVAL (EMNLP Findings 2026):** evaluation under missing/degraded modality/fault conditions (findings status to verify).
- **SimMMDG/CMRF/UR/MER-DG/ADMMDG/SSMDG/GMP/MJAT:** MMDG methods/protocols; define crowded representation-level space.
- **BalanceBenchmark (arXiv:2502.10816, preprint):** imbalance benchmark.
- **B0 HAC/HUST reports:** internal development evidence/protocol; not externally published and limited to two development families.

### 2.3 Conceptual novelty and novelty risk

**Low method novelty; potential evaluation/diagnostic novelty only.** The `U/I/M` risk algebra is simple and general; its potential value lies in rigorous prospective multi-family evidence with source-selected strong baselines, explicit separation of TAD/TMD/absolute degradation, paired natural-vs-controlled degradation, and an alternative-explanation matrix that prior benchmark papers may not combine in this exact way. However, B1A did not prove that prior benchmarks lack an equivalent diagnostic, and MMDG-Bench/ModalBed/SCEVAL/DREAM already cover much of the stress-test/benchmark space. The contribution must be **differentiated in full text** and cannot be “another robustness benchmark” or “more datasets.” Success is not guaranteed; a null/mixed multi-family result is still scientifically informative but may be harder to publish at ACM MM without a sharp positive finding or actionable protocol insight.

### 2.4 Key assumptions

1. All new family licenses/DUAs/institutional terms permit research use and derived-feature evaluation; no restricted media/IDs are committed.
2. CREMA-D, AVE, and/or FakeAVCeleb pass identity/actor/source/YouTube leakage audits and have defensible predeclared natural-shift definitions; if fewer than two independent families pass, no broad cross-family claim is made.
3. HAC/HUST remain development/sensitivity anchors with explicit limitations; HUST is not treated as exact official-recipe reproduction or independent confirmation.
4. Frozen source-only strong-unimodal/additive selection is fair enough for the question; comparator parameter/early-stopping asymmetries are reported and do not by themselves explain conclusions.
5. Controlled feature degradation curves are interpreted as paired signature evidence, not unique causal identification of modality reliability.
6. Predeclared thresholds/uncertainty/family-replication rules are frozen before scoring and not changed post hoc.

### 2.5 Falsifiable hypotheses (prospective, to be frozen before execution)

- **H1 (SAB):** In predeclared families, `U_src ≥ +δ_U` with ≥4/5 positive seeds and source-selected strong additive predictors. Falsified if additive does not materially beat selected unimodal on source.
- **H2 (TAD replication):** The candidate TAD pattern meets the predeclared materiality/seed/group-CI rule in at least two independent predeclared families (target three), beyond development anchors. Falsified if TAD is absent/mixed in independent families, below materiality, or driven by one configuration/family.
- **H3 (TMD distinctness):** TAD and TMD diverge in predeclared cells (e.g., TMD without TAD or TAD offset by positive `I_tgt`), and the qualification reports both endpoints separately. Falsified if they are perfectly equivalent under the frozen protocol or if sign changes lack robustness.
- **H4 (alternative explanations):** Any claimed natural-shift TAD/TMD persists in material form after source-only calibration, class-balanced/prior-reweighted risk checks, and appropriate representation/feature controls; however the weight of evidence is classified conservatively if alternatives explain it. Falsified if harm disappears under a predeclared alternative control or cannot be separated from prior/calibration/representation/finite-sample confounds.
- **H5 (controlled degradation signature):** A predeclared modality-specific degradation signature matches the natural-shift direction across families and is not contradicted by calibration/prior/representation controls. Falsified if controlled degradation does not produce the pattern or produces opposite/uncorrelated signatures.
- **H6 (benchmark value):** The diagnostic separates phenomenon types and identifies conditions missed by the closest benchmark protocols, with direct full-text comparison to MMDG-Bench/ModalBed/SCEVAL/DREAM. Falsified if it is a relabeling/duplicate of existing benchmark findings.

### 2.6 Failure conditions / retirement triggers

- No new family passes license/split/leakage/provenance gates; or only development anchors remain usable.
- Independent-family results are null/mixed without a clearly actionable benchmark insight; or effects are dominated by finite-sample/selection/representation/calibration artifacts.
- Full-text comparison shows MMDG-Bench/ModalBed/SCEVAL/DREAM already cover the proposed diagnostic and claims.
- Protocol requires target-label/target-normalization leakage or post hoc threshold changes to obtain the desired pattern.
- Cost exceeds approved resource caps or the benchmark/evaluation contribution is judged insufficient for ACM MM by researcher review.

### 2.7 Experiments and cost (only if revised and separately authorized)

- B1B-0: protocol/novelty freezes + license/leakage/source audit (CPU-only; no dataset training).
- B1B-1: conditional acquisition and frozen feature/test pipeline for CREMA-D/AVE/FakeAVCeleb (existing HAC/HUST read-only; no EPIC full-scale).
- B1B-2: approved comparator grid (unimodal/additive/interaction) × 5 seeds × predeclared source/target/controlled-degradation cells; frozen-feature MLP training is comparatively lightweight but raw-media feature extraction and storage are nontrivial; no GPU/work caps are authorized by B1A. See `B1A_RESOURCE_PROPOSAL.md`.
- No new architecture implementation; no method claims.

### 2.8 Potential ACM MM contribution

An empirical/diagnostic benchmark contribution **only if** it produces credible independent-family evidence, sharpens TAD vs TMD and source-only baseline methodology, and demonstrates advantage over the crowded existing benchmark literature. It is not a method contribution and may be rejected as incremental if findings are weak or already covered. It may also serve as a problem-qualification gate before any future method work.

### 2.9 Recommendation for Direction A

**Conditional only; not recommended for launch as-is.** It is the only narrow residual that could survive if the researcher explicitly chooses a **benchmark/diagnostic revision** track after comparing full texts against MMDG-Bench/ModalBed/SCEVAL/DREAM and accepting the high benchmark-novelty bar. **Final B1A decision remains `NOVELTY OR BENCHMARK REVISION REQUIRED`: do not launch B1B until the researcher revises the benchmark/novelty claim and authorizes a fresh scoped protocol.**

---

## 3. Candidate Direction B — Risk-Constrained / Certifiable Complementary Multimodal Learning Relative to a Strong Unimodal/Additive Reference

### 3.1 Unresolved problem (as previously conceived)

Can a multimodal learner be constrained/certified so that, under distribution shift and/or modality degradation, it does not degrade relative to a source-selected strong unimodal or additive reference, while preserving source performance and complementary interaction? The broad framing also includes risk-constrained objectives, safe directed refinement, and complementary/imbalance-aware learning.

### 3.2 Closest competitors

- **CRMT / Modality Preference (ICLR 2024, peer-reviewed main):** certifiable unimodal margins/modality preference in robust multimodal training.
- **CML (ICML 2023, main) and QMF (ICML 2023, main):** confidence/reliability and quality-aware multimodal fusion, including unimodal-relative confidence properties.
- **CoRiM (CVPR 2026, main):** direct risk-minimization formulation.
- **HAF (ICML 2026, main):** one-way safe directed refinement.
- **CPSC (CVPR 2026, main):** robust/safe multimodal predictive learning (full mechanism to verify).
- **SimMLM (ICCV 2025, main), ACR (CVPR 2026, main), AdaPCL (ICMR 2026, main), GMF (ICML 2026, main):** availability monotonicity, confidence-degradation penalties, evidential adaptive contrastive fusion, geometry-based trustworthy fusion.
- **Gradient Blending/OGM-GE/MMPareto/DGL/MNL/M-SAM/GMML/ARL/READ/EBMC:** complementary/imbalance/negative-transfer optimization.
- **DRMM (workshop), WDRO-MRO (under review), MEDRO (main), MRCF/TIER-MoE (preprints):** DRO/robust optimization alternatives.

### 3.3 Conceptual novelty and novelty risk

**Current verdict: strongly preempted; no defensible conceptual novelty under B1A targeted search.** “Risk-constrained,” “safe refinement relative to unimodal,” “certifiable multimodal training,” “confidence non-increase,” “availability monotonicity,” and “reliability/uncertainty-aware fusion” are already explicit 2023–2026 main-conference contributions. Combining complementary/imbalance learning with a safety/risk constraint is an obvious composition unless supported by a genuinely new formal object—new constraint, theorem, identifiability result, target-information regime, or assumption—that survives full-text comparison and is not met by CRMT/CML/QMF/CoRiM/HAF/CPSC/SimMLM/ACR/GMF/etc. B0 cannot supply such a formal contribution; it only provides a narrow empirical decomposition.

### 3.4 Key assumptions

1. A mathematically meaningful relative-risk guarantee/constraint can be defined under target shift without vacuity and without requiring target labels/target normalization at deployment.
2. Assumptions (transport bound, uncertainty/model-error bound, domain-shift structure, modality-availability distribution) are realistic and testable, and a certificate is not merely a source-risk regularization that can be violated off-source.
3. The claim is separated from posterior/uncertainty-calibration guarantees and from existing unimodal-relative confidence/margin/safety methods.
4. Target-information regime (source-only DG vs UDA vs TTA) is predeclared and matched against strong baselines.
5. Experiments compare against source-selected strong unimodal/additive pools and existing safe/robust/unimodal-relative methods on independent families, not only weak ERM or `add_cap`.

### 3.5 Falsifiable hypotheses (if ever reformulated)

- **HB1 (formal gap):** The proposed constraint/guarantee is formally distinct from CRMT/CML/QMF/CoRiM/HAF/CPSC/SimMLM/ACR/GMF and existing DRO bounds; a full-text theorem/comparison confirms non-equivalence and non-vacuity. Falsified if prior work already proves a dominating version or the new guarantee is vacuous/standard.
- **HB2 (source guarantee/tradeoff):** The method achieves a source-optimality/tradeoff bound relative to selected unimodal/additive while preserving source performance. Falsified if guarantee is trivial or empirical source risk degrades materially.
- **HB3 (target safety):** On independent families under predeclared natural/controlled shifts, the method avoids material target additive/total multimodal harm relative to strong source-selected references without target labels/target tuning, beating matched existing safe/robust methods. Falsified if harm persists, improvement is only calibration/temperature, or gains disappear against strong baselines.
- **HB4 (mechanism/ablation):** Gains arise from the proposed formal mechanism/safety constraint rather than extra capacity/seed/selection/calibration/uncertainty estimation or target information. Falsified if ablations/controls explain gains or if complexity/selection unfairness accounts for results.
- **HB5 (reproducibility):** Effect replicates across independent families, seeds, and group-clustered uncertainty with viable compute/resource cost. Falsified if single-family, seed-sensitive, or infeasible.

### 3.6 Failure conditions / retirement triggers

- No formal distinction from CRMT/CML/QMF/CoRiM/HAF/CPSC/SimMLM/ACR/GMF/DRO alternatives; or the proposed guarantee is vacuous/trivial/untestable.
- Method requires target labels or target information incompatible with the claimed regime; or target-information leakage/tuning occurs.
- Empirical gains disappear against the source-selected strong unimodal/additive pool and existing safe methods, or are explained by capacity/selection/calibration/uncertainty.
- B1B problem qualification fails to establish a material, replicated problem that the method uniquely addresses.
- Resource/complexity cost incompatible with approved caps.

### 3.7 Experiments and cost

Full method implementation, baselines, ablations, and multi-family evaluation would be a large **B2-level** undertaking (new architecture/objective + official reference baselines + hyperparameter search + seeds + degradation suite). It is not costed or authorized in B1A; no implementation has been done. Given strong preemption, **expected novelty return is low** without a genuinely new theorem/problem supplied by researcher revision.

### 3.8 Potential ACM MM contribution

A genuine algorithm/theory/empirical method contribution **if** a new formal guarantee/constraint beats existing safe/unimodal-relative/risk-constrained methods on independent families under matched budgets. As currently framed, the space is preempted and the contribution is likely incremental/redundant.

### 3.9 Recommendation for Direction B

**Not recommended; retire or substantially reformulate only after researcher-led novelty revision.** Do not implement or launch B2. If the researcher identifies a specific new theorem/problem distinct from the cited works, a fresh B1A/B1B review is required; B0 does not justify this direction.

---

## 4. Candidate Direction C — Reliability-/Uncertainty-/Calibration-/DRO-Conditioned Multimodal Fusion Under Modality Degradation and Target-Information Budgets

### 4.1 Unresolved problem (as previously conceived)

Can a fusion method use input-dependent reliability/uncertainty estimates, calibration, adaptive routing, or distributionally robust optimization to maintain or improve target risk under modality degradation while avoiding overconfident harm and respecting a declared target-information budget (source-only DG vs UDA vs TTA)? This direction covers adaptive/reliability/evidential fusion, calibration-aware fusion, and DRO variants.

### 4.2 Closest competitors

- **Reliability/uncertainty/adaptive fusion:** QMF (ICML 2023), CML (ICML 2023), EAU (CVPR 2024), SimMLM (ICCV 2025), ACR (CVPR 2026), AdaPCL (ICMR 2026), GMF (ICML 2026), Reliability-Aware Probabilistic Fusion (arXiv:2610.29621 preprint), MWAM (ICLR 2026), READ (ICLR 2024), AdaPGC (CVPR 2026), CaRot (NeurIPS 2024), UAI/conformal calibration records (metadata-only).
- **DRO/robust optimization:** DRMM (NeurIPS 2025 Workshop MLxOR, workshop), WDRO-MRO (ICLR 2026 under review), MEDRO (NeurIPS 2025, main), MRCF/TIER-MoE (2026 preprints).
- **Imbalance/negative-transfer/availability:** Gradient Blending, OGM-GE, MMPareto, DGL, MNL, M-SAM, GMML, ARL, EBMC, BalanceBenchmark, CRMT/CML/SimMLM.
- **Evaluation/degradation benchmarks:** MMDG-Bench, ModalBed, DREAM, SCEVAL/Modality Fault Lines.

### 4.3 Conceptual novelty and novelty risk

**Current verdict: strongly preempted and empirically under-supported.** B0 does not establish reliability as the cause of harm; reliability/uncertainty/calibration weighting is a densely occupied 2023–2026 main-conference space; DRO variants already exist across workshop/under-review/main/preprint status. A new method would need a genuinely distinct reliability formalism, identifiability result, target-information-budgeted guarantee, or robust optimization object, plus clear advantage over strong baselines and existing methods. Generic adaptive weighting/routing/uncertainty gating/DRO fusion is not novel. Benchmark-only variants are also crowded.

### 4.4 Key assumptions

1. Input-dependent reliability/uncertainty signal is meaningful, well-calibrated, and not circular (overconfident wrong inputs must be detectable); B0 has not validated this.
2. Reliability degradation reproduces the natural-shift harm signature under predeclared paired controlled degradation, and remains distinguishable from calibration/prior/representation/finite-sample confounds.
3. Target-information access matches the declared regime (source-only DG, UDA, or TTA) and respects predeclared budgets/no target labels/no target recalibration.
4. DRO ambiguity sets/transport assumptions are realistic, non-vacuous, and not already covered by DRMM/WDRO-MRO/MEDRO/preprints.
5. Strong source-selected unimodal/additive baselines and existing robust/calibration remedies are included; evaluation spans independent families with group/seed uncertainty.

### 4.5 Falsifiable hypotheses (if ever reformulated)

- **HC1 (identification):** Predeclared controlled degradation produces modality-specific risk/uncertainty signatures that match natural-shift harm and are not explained by calibration/prior/representation/finite-sample controls. Falsified if controlled degradation fails to reproduce the pattern or harm persists without matching signature.
- **HC2 (method benefit):** A specific new reliability/uncertainty/calibration/DRO fusion method improves target risk over source-selected strong unimodal/additive baselines and existing better/equal-complexity methods under matched target-information budgets across independent families. Falsified if no material gain, gains only on one family/cell, or gains are calibration/capacity/selection artifacts.
- **HC3 (remedy sensitivity):** Simple Tier 0/Tier 1 controls (source-only calibration, class-balanced/prior controls, modality augmentation/dropout, etc.) do not already remove the harm or already match the proposed method. Falsified if an existing simple/existing remedy suffices or dominates.
- **HC4 (safety/calibration):** Method does not introduce overconfidence/calibration harm or fail catastrophically under unseen degradation; raw/temp metrics, ECE/reliability diagrams, Brier/bAcc all reported. Falsified if calibration/reliability worsens or boundary instability makes behavior unreliable.
- **HC5 (formal/empirical distinction):** The proposed objective/constraint/ambiguity set/guarantee is formally distinct from preempting work and full-text comparisons confirm non-equivalence; ablations show the claimed mechanism matters. Falsified if it reduces to existing weighting/calibration/DRO/regularization.

### 4.6 Failure conditions / retirement triggers

- Prior work directly covers the proposed reliability/uncertainty/calibration/DRO mechanism (as targeted search strongly indicates).
- Reliability is not established as a cause/problem, or controlled degradation signature does not match natural-shift harm.
- Simple existing controls/Tier 1/2 remedies erase harm, or the method fails against strong additive/unimodal baselines on independent families.
- Gains require target labels, undisclosed target adaptation, or regime mismatch; or are explained by calibration, capacity, seed, or selection artifacts.
- No genuinely new formal object/identifiability result; excessive cost for marginal incremental gain.

### 4.7 Experiments and cost

Would require problem qualification (Direction A diagnostics) plus method implementation, existing remedy baselines/official-code reproduction, multi-family natural + controlled-degradation evaluation, ablations, and calibration/DRO comparisons: high engineering/compute cost, likely **B2-level** and not authorized. No implementation or budget request is made in B1A.

### 4.8 Potential ACM MM contribution

A method/algorithm contribution only if a genuinely new reliability/uncertainty/DRO formulation/theory yields robust gains across independent families and survives preempting comparisons. As currently framed, high redundancy and unsupported causal premise; likely desk/novelty rejection risk.

### 4.9 Recommendation for Direction C

**Not recommended; retire unless the researcher supplies a genuinely distinct problem/formalization not preempted and first completes benchmark/novelty revision.** Do not implement or launch B2.

---

## 5. Comparative Summary and B1A Recommendation

| Direction | Type | Conceptual novelty under B1A targeted search | Evidence readiness | Benchmark/access feasibility | B1A recommendation |
|---|---|---|---|---|---|
| **A — Multi-family diagnostic qualification of `U/I/M` / additive-vs-total harm** | Empirical/diagnostic benchmark study | **Low method; possible narrow diagnostic novelty only if sharply differentiated** | B0 limited to two dev families; no independent replication | Conditional: CREMA-D/AVE/FakeAVCeleb require license/leakage/size gates; EPIC secondary | **Conditional only; not launch.** Requires researcher benchmark/novelty revision and new scoped B1B. |
| **B — Risk-constrained/certifiable complementary learning** | New method/theory | **Strongly preempted (P0/P1)** by CRMT/CML/QMF/CoRiM/HAF/CPSC/SimMLM/ACR/GMF/DRO + imbalance works | B0 cannot justify formal claim or method | High cost; no authorization | **Not recommended; retire/reformulate only with genuinely new formal problem.** |
| **C — Reliability/uncertainty/calibration/DRO-conditioned fusion** | New method (+ diagnostic) | **Strongly preempted (P0/P1)** across 2023–2026 main/workshop/under-review/preprint work; reliability cause unestablished | B0 lacks controlled-degradation/alternative-explanation evidence; calibration unstable/missing ECE | High cost; crowded benchmark space | **Not recommended; retire unless radically distinct formalization after revision.** |

**Overall recommendation:** **No candidate direction is justified for immediate B1B/B2 launch.** Direction A is the only narrow conditional residual, but it is a benchmark/diagnostic qualification track that requires explicit researcher-led **novelty and benchmark revision**, full-text comparison against MMDG-Bench/ModalBed/SCEVAL/DREAM, resolution of panel license/leakage/size gates, and a fresh scoped protocol/resource authorization. Directions B and C are strongly preempted by recent main-conference work and lack a defensible formal novelty premise from B0; they should be retired or significantly reformulated before any implementation.

**Final B1A decision:** **NOVELTY OR BENCHMARK REVISION REQUIRED.** Stop for researcher review; do not launch B1B/B2; `TIL-2` remains blocked.
