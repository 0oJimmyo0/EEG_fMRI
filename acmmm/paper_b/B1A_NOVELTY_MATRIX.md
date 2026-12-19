# B1A Novelty Matrix: Robust Complementary Multimodal Prediction Under Shift

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Verified B1A Start HEAD:** `f71792d4c15945aea1bb48150238cf63c884e189`
**Scope:** Read-only literature/novelty assessment based on `B1A_LITERATURE_REVIEW.md` and B0 evidence. No method, architecture, training, scoring, dataset download, or B1B/B2 execution was performed. `TIL-2` remains blocked.

---

## 1. Purpose and Reading Rules

This matrix asks a narrower question than “is the broad topic crowded?” It tests whether any candidate **claim, formal problem, mechanism, or empirical contribution** that Paper B might plausibly advance survives targeted 2023–2026 prior work and the B0 evidence.

**Preemption levels used below**

| Level | Meaning |
|---|---|
| **P0 — Directly preempted** | Prior work already makes substantially the same conceptual claim/mechanism at comparable or stronger venue/evidence level. Cannot be claimed as new without a sharply different formal object and proof. |
| **P1 — Strongly preempted** | Prior work covers the same general idea/mechanism or a closely related guarantee; a residual contribution would need a specific new problem/assumption/result, not rebranding. |
| **P2 — Adjacent/partial** | Prior work overlaps substantially but does not obviously cover the exact combination; residual gap must be stated narrowly and verified in full text. |
| **P3 — Evaluation hygiene / non-novel** | Useful methodological practice or control, but standard/expected rather than a scientific contribution. |
| **Open — requires full-text / systematic audit** | Metadata suggests overlap but full-text comparison or additional literature coverage is still needed before a defensible claim. |

**Evidence classes:** `PM` = peer-reviewed main proceedings, `J` = journal, `W` = workshop, `UR` = under review, `PP` = preprint, `MO` = metadata-only/uncertain. Source integrity and code snapshots are detailed in `B1A_LITERATURE_REVIEW.md`; they are not repeated as verified execution claims here.

---

## 2. Claim-to-Prior-Work Matrix

| # | Candidate Paper B claim / component | Closest prior work (evidence class; source integrity / code status) | What prior work already covers | Preemption | Residual gap if any (narrow, provisional) | B1A verdict |
|---|---|---|---|---|---|---|
| 1 | Multimodal fusion can degrade under distribution shift / domain shift | MMDG-Bench (NeurIPS 2026, PM), SimMMDG (NeurIPS 2023, PM), CMRF (NeurIPS 2024, PM), UR (ICCV 2025, PM), ModalBed (ACM MM 2025, PM), MMDG survey (TPAMI 2026, J); official code snapshots recorded in literature review | Establishes MMDG as a benchmarked problem and reports corruption/missing-modality vulnerability and marginal method gains over ERM (literature-reported) | **P0** | Possibly a specific **relative-to-strong-unimodal** risk decomposition (`U/I/M`) and source-selected additive pool, if it yields novel diagnostic findings across independent families | Observation alone is not novel. Only a sharply defined diagnostic/protocol contribution could be considered, with high benchmark novelty bar. |
| 2 | Additive multimodal fusion improves source but deteriorates on target relative to a strong unimodal predictor (“negative transfer under shift”) | MMDG-Bench (PM), ModalBed (PM), DREAM (EMNLP Findings 2025, status verify), SCEVAL/Modality Fault Lines (EMNLP Findings 2026, status verify), B0 HAC/HUST reports (internal evidence) | Broader negative transfer, modality imbalance, missing/corrupted modality, and shift vulnerability are well studied; B0 supplies specific HAC/HUST decomposition but only two development families | **P1/P2** | Empirical question: is `U_src>0 & U_tgt<0` material and reproducible across ≥2 independent natural-shift multimodal families using source-only strong-unimodal/additive pools? B0 does not establish this | Candidate **problem qualification** remains possible; not yet established as a general phenomenon. Cannot claim “first negative transfer” or universal failure. |
| 3 | Reliability/quality weighting or adaptive modality fusion | QMF (ICML 2023, PM; official repo), CML (ICML 2023, PM; official repo), SimMLM (ICCV 2025, PM; official repo), ACR (CVPR 2026, PM; official repo), AdaPCL (ICMR 2026, PM; official repo), Reliability-Aware PoE (2026, PP; code snapshot), GMF (ICML 2026, PM), AdaPGC (CVPR 2026, PM; official repo), MWAM (ICLR 2026, PM; official repo) | Quality/reliability/uncertainty-aware confidence, adaptive weighting/routing, evidence modulation, and calibration are already central published mechanisms | **P0** | None identifiable under targeted search unless a genuinely new reliability formalism/identification result is introduced; B0 does not establish reliability as cause | **Do not claim novelty.** Treat any adaptive/reliability weighting as prior art / baseline family. |
| 4 | Unimodal-relative confidence/monotonicity/safety: removing or degrading a modality should not make fusion more confident/unsafe; fusion should be certified/safe relative to unimodal prediction | CML (ICML 2023, PM), CRMT / Modality Preference (ICLR 2024, PM; official repo), SimMLM (ICCV 2025, PM; official repo), ACR (CVPR 2026, PM; official repo), CoRiM (CVPR 2026, PM; no official repo located), HAF (ICML 2026, PM), CPSC (CVPR 2026, PM; official repo) | Directly covers certifiable unimodal margins/preference, confidence non-increase/availability monotonicity, confidence-degradation penalties, risk minimization, one-way safe refinement, and safe predictive constraints | **P0** | A specific theorem/constraint could still be new only if full-text audit shows a distinct mathematical object, assumption, and break from these; B1A sees no defensible generic claim | **Risk-constrained/safe complementary learning is strongly preempted.** Cannot be the novelty premise as currently framed. |
| 5 | Risk-constrained / robust multimodal learning minimizing worst-case or shift risk | CoRiM (CVPR 2026, PM), HAF (ICML 2026, PM), CRMT (ICLR 2024, PM), WDRO-MRO (ICLR 2026 submission, UR; OpenReview), DRMM (NeurIPS 2025 Workshop MLxOR, W; arXiv), MEDRO (NeurIPS 2025, PM), CPSC (CVPR 2026, PM), MRCF/TIER-MoE (2026, PP) | Risk minimization, one-way safe refinement, robust/certifiable training, DRO variants, and multi-expert OOD DRO are active across PM/W/UR/PP venues | **P0/P1** | Could be a specific ambiguity-set/transport/relative-risk constraint with formal guarantee and empirical separation, but none is currently articulated; statuses vary and full-text/DRO comparison needed | Not a defensible novelty claim now. Generic “risk-constrained” or “DRO for multimodal” fails. |
| 6 | Posterior/evidential uncertainty for multimodal fusion | EAU (CVPR 2024, PM), AdaPCL (ICMR 2026, PM), GMF (ICML 2026, PM), Reliability-Aware PoE (2026, PP), QMF/CML/CRMT (PM) | Evidential, predictive-contrastive, geometry-based, probabilistic, quality-aware uncertainty fusion are already studied | **P0** | No obvious gap from B1A metadata; a new uncertainty theory/task would need formal distinction | Not novel as stated. |
| 7 | Modality imbalance / dominant–weak modality / negative-transfer optimization | Gradient Blending (CVPR 2020, PM), OGM-GE (CVPR 2022, PM), MMPareto (ICML 2024, PM), DGL (ICCV 2025, PM), MNL (NeurIPS 2025, PM), M-SAM (NeurIPS 2025, PM), GMML (ACM MM 2025, PM), ARL (NeurIPS 2025, PM), READ (ICLR 2024, PM), EBMC (CVPR 2026, PM), BalanceBenchmark (2025, PP) | Source-side imbalance, conflict, gradient modulation, Pareto/negative/decoupled learning, reliability bias, and benchmarks are heavily covered | **P0** | Possibly a distinct **target-shift risk certificate** relative to a source-selected strong unimodal predictor, but that intersects row 4/5 and remains unproven | Not novel as a broad mechanism. Do not repackage imbalance methods as new “complementary learning.” |
| 8 | Test-time adaptation / reliability-bias adaptation under modality corruption | READ (ICLR 2024, PM; official repo), TTA-style robust fusion methods in screened corpus; verify full-text once claims sharpen | Reliability-bias TTA for multimodal models exists; generic TTA is a large field | **P1/P2** | A specifically new target-information-budgeted protocol/guarantee for source-selected strong baselines could be explored, but must distinguish TTA from source-only DG and avoid target-label leakage | Adjacent and risky; not a standalone novelty claim from B0. |
| 9 | Calibration under distribution shift / missing modality | CaRot (NeurIPS 2024, PM), AdaPGC (CVPR 2026, PM; official repo), Unified Confidence Adjustment (UAI 2026, PMLR 337, MO), Conformal calibration with missing modalities (PMLR 329, 2026, MO), CML/QMF/CRMT, GMF | Robust/adaptive/conformal/confidence calibration under shift and missingness are already active; B0 shows calibration is a confound and source-only temperature scaling is not a universal fix | **P0/P1** | Possibly a diagnostic separation of calibration vs relative ranking across families, but this is evaluation/analysis (see row 12), not new calibration method | Not a novel method claim. Must report as control/alternative explanation. |
| 10 | Protocol for natural-language/foundation-feature or multimodality generalization | MMDG-Bench (PM), ModalBed (PM), SimMMDG/CMRF/ADMMDG/SSMDG/GMP/MJAT (PM/J), OOD LMMs (CVPR 2025, PM; screening note only) | Standardized benchmarks, DG splits, modality stress, and foundation-model OOD evaluation are crowded | **P0/P1** | A sharper diagnostic question could be distinct, but must be compared directly with MMDG-Bench/ModalBed and cannot be mere “new panel” | Generic benchmark novelty likely insufficient. |
| 11 | Controlled modality degradation to distinguish reliability from other explanations | B0 `B0_PROBLEM_QUALIFICATION_SPEC.md` (internal, proposed), MMDG-Bench (PM; corruption/missing modality stress), ModalBed (PM), SCEVAL/Modality Fault Lines (EMNLP Findings 2026, status verify), DREAM (EMNLP Findings 2025, status verify), Missing-modality transformers (CVPR 2022, PM) | Corruption/missing-modality/modality-fault benchmarking exists; B0 adds paired `U/I/M` decomposition and clean-fit paired evaluation across source/target roles | **P2** | A specific paired reliability-signature protocol across independent families could be an **evaluation/diagnostic** contribution if not already covered in full text and if it yields actionable findings | Conditional evaluation-only residual; high burden to show distinctness/impact. Not a method contribution. |
| 12 | Source-only strong-unimodal and strong-additive selection, parameter-matched baselines, calibration controls, group/seed uncertainty | B0 protocol (internal), standard evaluation practice; prior MMDG benchmarks/ablation conventions | Strong baselines, source-only selection, calibration reporting, and uncertainty are expected good practice; B0 audit exposes capacity/selector pitfalls | **P3** | No novelty as a standalone contribution; these are **necessary controls** for any credible claim | Non-novel component. Include only as protocol rigor, never as core novelty. |
| 13 | Diagnostic decomposition `U_e = R_uni - R_add`, `I_e = R_add - R_int`, `M_e = R_uni - R_int`, with separate absolute degradation and calibration/representation diagnostics | B0 reports; standard risk decomposition/contrast principles in evaluation methodology; no identical located paper in B1A targeted search | The algebra is simple and general; prior robustness benchmarks often report relative model comparisons but B1A did not locate an identical named decomposition with the same source-selected pools | **P2** | Possible **methodological/diagnostic** contribution if paired with prospective multi-family evidence and validated decision utility; low conceptual barrier, easily replicated | Not sufficient alone for ACM MM method novelty; only potentially useful as part of a stronger benchmark/analysis revision. |
| 14 | Reliability change as the established cause of observed target harm | B0 explicitly says no causal claim; controlled degradation protocol not yet executed; no located prior causal-identification benchmark in B1A | No evidence in B0 separates reliability change from calibration, class-prior shift, representation incompatibility, or finite-sample/selector variability; literature offers alternative explanations/controls | **Unsupported (not established)** | Future prospective controlled degradation + diagnostics could test whether a reliability signature matches natural-shift harm, but cannot uniquely prove mechanism from feature perturbations alone | **Do not claim reliability is an established cause.** This is a hypothesis, not a finding. |
| 15 | Universal negative transfer / additive-only optimality | Counterexamples in B0: target additive benefit in HAC HC/HA and HUST 10/20/30; TMD without TAD in HAC HC R10; TAD offset by positive `I` in HAC AC/HUST 5HZ; time-matched HUST 5HZ removes TMD; B0 19-row matrix; literature counterexamples to naive fusion | B0 itself contradicts universal claims; literature has broad robustness methods and counterexamples | **Unsupported** | None; treat as empirical variation to qualify across families | **Do not assume or assert universality.** |
| 16 | “Multimodal” DRO novelty / gap | Operations-research Math Programming 2026 decision-dependent ambiguity set paper (MO screening note; “multimodal” = multimodal probability distributions) | Terminological overlap, not data-modality preemption or gap | **Not applicable (terminology collision)** | None from keyword absence | Explicitly exclude from novelty/gap claims. |

---

## 3. Novelty Threats by Candidate Positioning

### 3.1 Positioning as “reliability-/uncertainty-aware adaptive fusion”

**Verdict: P0 preempted.** QMF, CML, SimMLM, ACR, AdaPCL, GMF, Reliability-Aware PoE, AdaPGC, CRMT, etc. already cover quality/reliability/uncertainty-adaptive multimodal mechanisms, including recent 2026 main-conference work. B0 does not establish reliability as cause, so even an empirical reliability story is not yet supported. Do not present adaptive weighting, uncertainty gating, evidential fusion, or calibration-aware routing as novel.

### 3.2 Positioning as “risk-constrained / safe / certifiable complementary learning”

**Verdict: P0/P1 strongly preempted.** CRMT (certifiable robust multimodal training/modality preference), CML/QMF (unimodal-relative confidence/reliability), CoRiM (direct risk minimization), HAF (one-way safe directed refinement), CPSC, SimMLM/ACR (availability/confidence monotonicity/penalties), and DRO variants cover the conceptual core. A residual contribution would require a **new formal object** (for example a distinct constraint, guarantee, or distribution-shift assumption) and a full-text proof of separation from all of these, plus empirical wins over strong additive/unimodal baselines. B1A did not identify such a distinct object, and B0 cannot supply it.

### 3.3 Positioning as “negative transfer / modality imbalance under shift”

**Verdict: P0 preempted as a broad mechanism; P1/P2 for the narrow source-selected relative-risk question.** Gradient Blending, OGM-GE, MMPareto, DGL, MNL, M-SAM, GMML, ARL, READ, EBMC, BalanceBenchmark and others already define imbalance/negative-transfer learning. The B0 decomposition could sharpen an **evaluation question**, but the paper cannot claim to discover that fusion sometimes underperforms. It would need to show a distinct, replicated phenomenon and why prior benchmarks/controls miss it.

### 3.4 Positioning as “new multimodal robustness benchmark / multi-dataset study”

**Verdict: P0/P1 benchmark crowding.** MMDG-Bench, ModalBed, SCEVAL/Modality Fault Lines, DREAM, and BalanceBenchmark already provide standardized stress tests/benchmarks (with status caveats for Findings/preprints). A new panel of datasets is not novel by itself. A viable evaluation paper would need a **specific novel question and diagnostic protocol** (for example B0's source-selected `U/I/M` decomposition plus paired natural-vs-controlled modality-degradation signature and alternative-explanation matrix), demonstrated across independent families, with a clear claim about what prior benchmarks cannot answer. Even then, ACM MM acceptance would depend on strength/impact of empirical findings and full-text differentiation, which is not guaranteed by B1A.

### 3.5 Positioning as “DRO for multimodal fusion”

**Verdict: P1 preempted/adjacent with active 2025–2026 work.** DRMM (workshop), WDRO-MRO (under review), MEDRO (main conference), and preprints MRCF/TIER-MoE already occupy robust multimodal optimization. The operations-research “multimodal distribution” ambiguity-set paper is a terminology collision and must not be counted as data-modality work. Any DRO direction requires a genuinely distinct ambiguity set/objective/theorem and full-text comparison; generic robust min-max fusion is not novel.

### 3.6 Positioning as “calibration fixes source→target failure”

**Verdict: P0/P1 preempted and empirically insufficient.** CaRot, AdaPGC, conformal calibration, UAI confidence adjustment, and the calibration components of CML/QMF/CRMT/GMF already cover calibration under shift/missingness. B0 shows HUST source-only temperature scaling is boundary-unstable and can explode target NLL/sign-flip `U/I/M`; HAC TIL-1H ECE worsens on target; ECE is missing for TIL-1P/HUST. Calibration is a required control/alternative explanation, not an unlocked novelty fix.

### 3.7 Positioning as “mechanism identification: reliability vs calibration vs prior vs representation vs finite sample”

**Verdict: evidence gap, not yet a surviving contribution.** B0 explicitly lacks the controlled degradation and diagnostic evidence to identify a cause. The prospective protocol can test whether a controlled reliability signature matches natural-shift harm, but feature perturbations also induce covariate/representation shift and cannot uniquely prove causal mechanism. A claim of reliability causality is currently unsupported and would need a predeclared multi-family protocol with alternative explanations and careful language. This could be part of a benchmark/diagnostic revision, not a standalone method novelty.

---

## 4. Explicitly Non-Novel Components (Do Not Claim as Contributions)

1. **Adaptive modality weighting / gating / uncertainty weighting / evidential precision modulation** — preempted by QMF, CML, AdaPCL, EAU, GMF, Reliability-Aware PoE, ACR, SimMLM, etc.
2. **Unimodal-relative confidence monotonicity or safety constraints** — preempted by CML, CRMT/Modality Preference, SimMLM, ACR, CoRiM, HAF, CPSC, etc.
3. **Generic risk-constrained or robust multimodal optimization** — preempted by CoRiM, CRMT, HAF, CPSC, DRO variants.
4. **Generic DRO for multimodal learning** — preempted/adjacent (DRMM, WDRO-MRO, MEDRO, MRCF, TIER-MoE); do not use OR terminology collision as gap evidence.
5. **Generic negative-transfer/imbalance remedy** — preempted by Gradient Blending, OGM-GE, MMPareto, DGL, MNL, M-SAM, GMML, ARL, READ, EBMC, etc.
6. **Generic multimodal domain generalization representation method** — preempted by SimMMDG, CMRF, UR, MER-DG, ADMMDG, SSMDG, GMP, MJAT, MMDG-Bench, etc.
7. **Generic calibration-under-shift method** — preempted by CaRot, AdaPGC, conformal calibration, UAI confidence adjustment, and components of CML/QMF/CRMT/GMF; also an empirical confound in B0.
8. **“New robustness benchmark” by simply adding datasets** — preempted/crowded by MMDG-Bench, ModalBed, SCEVAL, DREAM, BalanceBenchmark; only a distinct, predeclared diagnostic question could survive.
9. **Source-only selection, strong unimodal/additive pools, calibration controls, group/seed uncertainty, parameter counts** — necessary **P3 hygiene**, not novelty. (Their absence in prior work would only be a criticism to fix, not a contribution.)
10. **Claim that reliability shift is the established cause of B0 harm** — unsupported by B0; B0 evidence is predictive decomposition with unresolved calibration/prior/representation/finite-sample confounds.
11. **Claim that negative transfer is universal or additive-only fusion is optimal** — contradicted by B0 counterexamples and not supported by literature.
12. **Claim of novelty from absence of search hits** — B1A is targeted, not exhaustive; absence of a citation hit is not proof of priority.

---

## 5. Residual Candidate Space (Provisional, Not a Recommendation)

After mapping prior work to B0 evidence, only two narrowly stated residuals survive as **possible topics for researcher consideration**, both with substantial risk:

| Residual candidate | Minimal defensible claim | Required novelty/evidence beyond B0 | Primary risk | B1A assessment |
|---|---|---|---|---|
| **R1 — Diagnostic/evaluation question** | Under frozen source-only strong-unimodal/additive selection, does source additive benefit followed by target additive deterioration (`U_src>0, U_tgt<0`) replicate materially across independent natural-shift multimodal families, and is it distinct from total multimodal deterioration (`M_tgt`) and controlled modality-degradation signatures? | Predeclared multi-family panel (not just HAC/HUST); exact leakage/split/provenance gates; paired natural vs controlled degradation; calibration/prior/representation/finite-sample diagnostics; direct full-text differentiation from MMDG-Bench/ModalBed/SCEVAL/DREAM; strong baseline/additive pool and parameter/selector parity; no post hoc thresholds; evidence that findings are new/actionable | Crowded benchmark space; two development families only; panel access/licensing/leakage; likely empirical/benchmark rather than method contribution; MMDG-Bench already reports corruption/missing-modality weaknesses | **Only conditional residual.** Not ready; requires benchmark revision and researcher approval before B1B. |
| **R2 — Mechanism/identification study (as part of R1)** | Can a predeclared paired controlled-degradation signature distinguish modality-reliability-associated harm from calibration/prior/representation/finite-sample explanations across families? | Execute the full alternative-explanation matrix; demonstrate natural-shift signature matches controlled degradation beyond controls; predeclare perturbation conversions; acknowledge non-unique causal identifiability | Reliability not established as cause; feature perturbations confound reliability with covariate/representation shift; heavy compute/data requirements; risk of another generic stress-test paper | **Subsumed under R1 as diagnostic component; not a separate method direction.** |

No residual method candidate (risk-constrained learner, reliability-aware router, DRO fusion, calibration method) survived as defensibly novel in the targeted search.

---

## 6. B1A Novelty Verdict

**Final novelty disposition:** **NOVELTY OR BENCHMARK REVISION REQUIRED.**

- The broad problem observation is preempted (**P0/P1**).
- Adaptive/reliability/uncertainty/risk-constrained/calibration/DRO method claims are strongly preempted (**P0/P1**) by peer-reviewed work through 2026, with additional workshop/under-review/preprint threats.
- The B0 data contribute a useful internal decomposition and protocol critique but **do not establish a general phenomenon, a causal reliability mechanism, or a method contribution** across independent families.
- A benchmark/diagnostic revision around the `U/I/M` decomposition plus paired natural/controlled degradation is the only narrow residual, and it is **not authorized or recommended for launch** without researcher-led novelty/benchmark revision and a fresh scoped B1B protocol.

This verdict is based on the targeted search/meta-analysis documented in `B1A_LITERATURE_REVIEW.md`; it does not claim that no novel idea could exist anywhere in the field.
