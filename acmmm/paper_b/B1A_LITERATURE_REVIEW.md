# B1A Literature Review: Robust Complementary Multimodal Prediction Under Shift

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Verified B1A Start HEAD:** `f71792d4c15945aea1bb48150238cf63c884e189` (B0 closeout)
**Scope:** Targeted source-driven literature, official-code, and benchmark-metadata review only. **0 GPU-hours; no dataset or checkpoint downloads; no training; no assessment scoring/rescoring; no sealed-partition access; no new architecture implementation.** `TIL-2` remains blocked. This document is not an authorization to launch B1B/B2.

---

## 1. Search Method, Source Integrity, and Evidence Limitations

### 1.1 Search method

The review used targeted keyword searches and citation/venue snowballing for:

- multimodal distribution shift / multimodal domain generalization (MMDG), missing-modality robustness, and multimodal benchmarks;
- modality imbalance, negative transfer, complementary learning, Pareto/gradient/contrastive/decoupled learning;
- uncertainty/reliability-aware, adaptive, safe, risk-constrained, unimodal-relative, and certifiable multimodal fusion;
- calibration under distribution shift, missing modalities, conformal calibration, and test-time/adaptation behavior;
- distributionally robust optimization (DRO) for multimodal learning;
- official benchmark repositories and dataset cards for HAC, HUST, EPIC-KITCHENS-100, CREMA-D, AVE, and FakeAVCeleb.

Sources were prioritized in this order: official publisher/proceedings pages (ACM Digital Library, PMLR, CVF, NeurIPS Proceedings, OpenReview, journal DOI pages), official arXiv metadata, and official paper-linked repositories. Repository revisions in this report are `git ls-remote` HEAD snapshots queried on **2026-12-19**; they are **not archived clones** and were not executed or audited for result reproduction. The local pinned official `MMDG_Benchmark` checkout used in B0 is commit `82180e88b18004c8a21de79c02d7044424b0cbb9`.

### 1.2 Source-integrity classification

Each source below is classified using one of these labels. Classification is per record at the access date; it is not a claim that all associated claims were independently verified.

| Class | Meaning in this review |
|---|---|
| **Peer-reviewed main** | Official archival proceedings or journal record located (ACM DL, PMLR, CVF, NeurIPS Proceedings, IEEE/Springer/other DOI). |
| **Journal** | Official journal record located; distinct from conference proceedings. |
| **Workshop** | Peer-reviewed or archival workshop record; not treated as a main-conference result. |
| **Under review** | Submission/open-review record without final archival acceptance at access date. |
| **Preprint** | arXiv or similar preprint without a located archival peer-reviewed record; treated as provisional evidence. |
| **Metadata-only / uncertain** | Screening item whose full citation/venue/status was not frozen during B1A; not relied upon for the decisive novelty verdict. |
| **Code: official repo, SHA snapshot** | Paper-linked or author-associated repository located and HEAD recorded on 2026-12-19; not cloned/run in B1A. |
| **Code: located, no revision frozen** | Official-looking repository URL located but no commit SHA recorded in this review; verify provenance before use. |
| **Code: none located** | No official repository located in targeted search; absence is not proof that no code exists. |

### 1.3 Explicit evidence limitations

1. **Not a systematic review.** No PRISMA protocol, exhaustive venue crawl, dual screening, or citation-database export was performed. Relevant work may have been missed; the absence of a located preempting paper is not proof of novelty.
2. **Metadata vs full-text.** Some method profiles rely on title/abstract/venue metadata and repository names. Target-data access, optimization details, and dataset protocols are marked as requiring full-text verification where B1A did not inspect the full paper. No experimental result from these papers was reproduced in B1A.
3. **Preprint/under-review instability.** Preprint, workshop, and under-review records may change status, claims, or code. They are useful as priority threats but are not equated with archival main-conference evidence.
4. **Repository snapshots are not audits.** A recorded HEAD SHA only fixes what was observed at access time. It does not verify code correctness, license compatibility, checkpoint availability, result reproducibility, or absence of leaked data.
5. **Benchmark metadata is provisional.** Dataset licenses, splits, sizes, and leakage properties in `B1A_BENCHMARK_FEASIBILITY.md` come from public metadata and prior notes. Provider manifests, terms, and split provenance must be rechecked before any future acquisition; no new dataset was downloaded in B1A.
6. **Terminology collisions.** The word “multimodal” also appears in operations-research DRO papers to mean multimodal probability distributions, not multimodal data modalities. Such records are excluded from method preemption claims and must not be used to manufacture a literature gap.
7. **Search cutoff.** Literature and repository observations are current through **2026-12-19**. Later work is outside this review.

---

## 2. Thematic Synthesis

### 2.1 Multimodal distribution shift, domain generalization, and benchmarks

| Work | Venue / source integrity | Official code / revision | Reported mechanism or contribution | Target-information / protocol notes | B1A relevance and limitation |
|---|---|---|---|---|---|
| **SimMMDG** | NeurIPS 2023; peer-reviewed main | `https://github.com/donghao51/SimMMDG`, HEAD `fbca1f060ce9aa32fef21b9556b18ef70c4a6579` (SHA snapshot) | MMDG method/reference protocol; domain-shift generalization over multimodal inputs | Source-only DG formulation; verify full protocol in paper | Establishes MMDG as an active subfield and a standard evaluation setting; not by itself a strong-unimodal/additive risk decomposition. |
| **CMRF** (Cross-modal Representation Flattening for MMDG) | NeurIPS 2024; peer-reviewed main | `https://github.com/fanyunfeng-bit/Cross-modal-Representation-Flattening-for-MMDG`, HEAD `39d97f227f1e4ca41f3ea40870c1fac2d205a443` | Representation flattening method for MMDG | Source-only DG; verify full protocol | Another architected MMDG objective; increases preemption of representation-level novelty. |
| **UR** (Unified Representations) | ICCV 2025; peer-reviewed main; arXiv:2507.03304 | No official repo located in B1A targeted search | Unified representation approach for multimodal generalization/shift | Source-only DG per metadata; full text needed | Shows continued method competition in representation learning under shift. |
| **MER-DG** | ICML 2026, PMLR 306:147851–147866; peer-reviewed main | No official repo verified in B1A | MMDG/domain-generalization method | Not fully verified from full text | Recent main-conference preemption of MMDG method space. |
| **ADMMDG** | IJCV 2026; journal | `https://github.com/lihongzhao99/ADMMDG`, HEAD `844185be76b3ee5dcd5c8657c203f45df278e47c` | MMDG method/journal extension | Verify protocol; not run in B1A | Journal-level activity; code snapshot not audited. |
| **SSMDG** | CVPR 2026; peer-reviewed main | `https://github.com/lihongzhao99/SSMDG`, HEAD `9d37fff0ffc9e2659189a4e797d7d1c9b26bba90` | MMDG method | Verify protocol | Recent main-conference preemption. |
| **GMP** | AAAI 2026; peer-reviewed main; arXiv:2603.14175 | No official repo verified in B1A | MMDG method | Verify protocol | Recent main-conference activity. |
| **MJAT** (Modality-Domain Joint Adversarial Training) | ACM MM 2025; peer-reviewed main; DOI `10.1145/3746027.3754954` | `https://github.com/lihongzhao99/MMDG-Joint-Adversarial-Training` (repo located; no revision frozen in B1A notes) | Joint modality/domain adversarial training for MMDG | Verify protocol | Directly in ACM MM venue; shows MMDG method preemption at target venue. |
| **MMDG-Bench** | NeurIPS 2026; peer-reviewed main; arXiv:2605.06643 | `https://github.com/lihongzhao99/MMDG_Benchmark`, local pinned commit `82180e88b18004c8a21de79c02d7044424b0cbb9` | Benchmark for multimodal domain generalization; reports that many MMDG methods give marginal gains over ERM and are vulnerable to corruption/missing modalities (literature-reported; not reproduced in B1A) | Benchmark includes shift, corruption, and modality-availability stress; verify exact task protocol in full text | **Primary preemption threat to a generic MMDG benchmark or “robustness gap” claim.** Also supplies official HAC/HUST baseline code context. |
| **Competing MMDG-Bench** | arXiv:2606.00891; preprint | `https://github.com/qszhan/MMDG-Bench`, HEAD `da764b1db5cb8b9733236160476e1868aa58704a` | Separate 2026 MMDG benchmark preprint with similar name | Preprint; not peer-reviewed; verify scope | Shows benchmark crowding and name ambiguity; not used as peer-reviewed evidence; signals need for sharper differentiation. |
| **ModalBed / Modality Generalization** | ACM MM 2025; peer-reviewed main; DOI `10.1145/3746027.3758174`; arXiv:2412.18277 | `https://github.com/Xiaohao-Liu/ModalBed`, HEAD `d155883257e3e214fbde0327f0a8b13937dfd389` | Benchmark/taxonomy for modality generalization | Benchmark evaluation; verify target/unseen-modality protocol | Preempts broad “new robustness benchmark” framing unless B1A/B1B defines a genuinely distinct question and controls. |
| **Survey on multimodal distribution generalization** | TPAMI 2026; arXiv:2501.18592 | Not applicable | Survey-level synthesis of multimodal OOD/DG | Survey | Useful orientation only; not treated as an independent method result. |

**Synthesis:** MMDG is not an empty niche. Representation-level methods, benchmark suites, corruption/missing-modality stress tests, and recent 2025–2026 main-conference work already occupy the broad space. The specific B0 decomposition (`U`, `I`, `M` relative to a source-selected strong unimodal predictor and strong additive pool) is not obviously identical to any single MMDG method, but a **generic** claim that multimodal fusion can fail under shift is already well known and benchmarked. Novelty cannot be based on the observation that shift or missingness hurts multimodal models.

---

### 2.2 Modality imbalance, negative transfer, and complementary learning

| Work | Venue / source integrity | Official code / revision | Reported focus | Relationship to B0 candidate problem |
|---|---|---|---|---|
| **Gradient Blending / What Makes Training Multimodal Classification Networks Hard?** | CVPR 2020; peer-reviewed main | No official repo verified in B1A | Optimization difficulties and gradient balancing in multimodal training | Establishes that naive multimodal optimization can underperform and that modality dynamics matter; source-side optimization, not target risk certification. |
| **OGM-GE** | CVPR 2022; peer-reviewed main | No official repo verified in B1A | On-the-fly gradient modulation against modality dominance | Preempts generic “dominant modality suppresses weak modality” remedies. |
| **MMPareto** | ICML 2024, PMLR 235; peer-reviewed main | No official repo verified in B1A | Pareto-optimal multimodal learning/tradeoffs between modalities | Preempts generic multi-objective/Pareto balancing novelty. |
| **DGL** | ICCV 2025; peer-reviewed main; arXiv:2507.10213 | `https://github.com/shicaiwei123/ICCV2025-GDL`, HEAD `0251e69c111253b91aa862beaede29f288ddc6bc` | Decoupled/guided multimodal learning | Source-side/complementary-learning preemption. |
| **MNL (Multimodal Negative Learning)** | NeurIPS 2025; peer-reviewed main; DOI `10.52202/085713-5125`; authors Baoquan Gong, Xiyuan Gao, Pengfei Zhu, Qinghua Hu, Bing Cao (proceedings metadata) | `https://github.com/BaoquanGong/Multimodal-Negative-Learning`, HEAD `64cea5624d5894ade5f087ec8d72623b0adb9f13` | Negative learning for modality imbalance (weak modalities learn from negative labels rather than forced positive alignment) | Directly occupies “negative transfer / weak modality” framing; not the same as target-domain additive risk decomposition, but reduces naming/positioning novelty. |
| **M-SAM** | NeurIPS 2025; peer-reviewed main | Code to be released per repository record; not available in B1A | Modality-imbalance optimization/SAM-style method | Preempts generic imbalance remedy; unavailable code limits reproduction. |
| **GMML** | ACM MM 2025; peer-reviewed main; DOI `10.1145/3746027.3755198` | `https://github.com/zhangzikai-security-ML/GMML`, HEAD `3cdb4709571a637612ec0db1eff605f953dc8721` | Multimodal imbalance/learning method | ACM MM venue preemption of imbalance learning. |
| **ARL** | NeurIPS 2025; peer-reviewed main | `https://github.com/yan9qu/NeurIPS25-ARL`, HEAD `f8c3c94dcd9f7d3686697f1df2899495cf4705d7` | Adaptive/rebalanced multimodal learning | Source-side adaptive learning; relate carefully to any “risk-constrained” candidate. |
| **READ** | ICLR 2024; peer-reviewed main; authors Mouxing Yang, Yunfan Li, Changqing Zhang, Peng Hu, Xi Peng (B1A metadata) | `https://github.com/XLearning-SCU/2024-ICLR-READ`, HEAD `2f11912fe6959535928ba5754ce4d5a2cb2661b7` | Multimodal reliability bias / test-time adaptation framing | **Threat to novelty of reliability-aware adaptation/TTA claims**; target-information protocol must distinguish source-only vs TTA. |
| **EBMC** | CVPR 2026; peer-reviewed main; arXiv:2604.12518 | `https://github.com/kangverse/EBMC`, HEAD `18ee1f2e1993d87748c0033b496eeba983c2ce81` | Multimodal learning under imbalance/conflict | Recent main-conference competition in complementary/conflict handling. |
| **AdaPCL** | ICMR 2026; peer-reviewed main; DOI `10.1145/3805622.3810771`, pp. 487–496; arXiv metadata not needed | `https://github.com/yuhongcqupt/AdaPCL`, HEAD `ac5b37d3ce27beee052ef3b55d5b112e7b31cc0a` | Evidential uncertainty-modulated adaptive predictive contrastive learning for multimodal fusion | Directly preempts evidential/uncertainty-adaptive fusion positioning. |
| **BalanceBenchmark** | arXiv:2502.10816; preprint | `https://github.com/GeWu-Lab/BalanceBenchmark`, HEAD `4c1482fca5aaa8d4278af8e26020daa039e3ccf3` | Benchmark for multimodal imbalance | Benchmark preemption for imbalance; not peer-reviewed main at access date. |

**Synthesis:** The literature already separates and attacks modality dominance, negative transfer, weak-modality underlearning, and multimodal conflict. The candidate phrase “risk-constrained complementary learning” risks collapsing several prior threads into a broad umbrella without a distinct formal object. Any residual novelty would have to be sharply defined against these methods (and against the safe/risk-constrained methods below), not merely by combining keywords.

---

### 2.3 Uncertainty, reliability, safe/unimodal-relative risk, and robust fusion

This is the most directly preemptive cluster for Paper B's emerging “reliability/risk-constrained fusion” idea.

| Work | Venue / source integrity | Official code / revision | Reported focus / mechanism | Preemption assessment |
|---|---|---|---|---|
| **CML** | ICML 2023, PMLR 202; peer-reviewed main | `https://github.com/QingyangZhang/CML`, HEAD `9d2496e6f37ad5571d44165da0a35b4e46c8a1e6` | Confidence/reliability-aware multimodal learning; B1A screening notes unimodal-relative confidence non-increase when a modality is removed; verify full formal statement from paper | **High preemption** of monotonic unimodal-relative confidence/reliability claims. |
| **QMF** | ICML 2023, PMLR 202:41753–41769; peer-reviewed main | `https://github.com/QingyangZhang/QMF`, HEAD `fe6c4c6ef7cb23f0a89594ee413d485f1854268b`; alternate `https://github.com/HaitaoWuTJU/QMF-v1`, HEAD `a5c6f00f657fbcbd9db596f9abb52d054b16ebb3` | Quality-aware multimodal fusion / robust fusion | **High preemption** of quality/reliability-weighted fusion. |
| **CRMT / Modality Preference** (`Certifiable Robust Multi-modal Training`) | ICLR 2024; peer-reviewed main | `https://github.com/GeWu-Lab/Certifiable-Robust-Multi-modal-Training`, HEAD `5c17d927a971af45f982427c9f694824c4f132ea` | Certifiable unimodal margins/modality preference in robust multimodal training | **Very high preemption** of “certifiable/safe multimodal fusion relative to unimodality” positioning. |
| **EAU** | CVPR 2024; peer-reviewed main | No official repo verified in B1A | Evidential/uncertainty-aware multimodal fusion | High preemption of evidential uncertainty fusion. |
| **SimMLM** | ICCV 2025; peer-reviewed main | `https://github.com/LezJ/SimMLM`, HEAD `c9be74ba913db08013b8e573ce6cbda25da9ea1a` | Simple multimodal learning; B1A notes modality-availability monotonicity / MoFe framing | **High preemption** of modality-availability monotonicity and reliability-routing claims. |
| **ACR** | CVPR 2026; peer-reviewed main; arXiv:2603.02200 | `https://github.com/mona4399/ACR`, HEAD `dba53b0ba1aabea4d8e37148cabfb5ba9934792d` | Confidence-degradation penalty/adaptive fusion | **High preemption** of confidence/reliability-degradation penalties. |
| **CoRiM** | CVPR 2026; peer-reviewed main; CVF pp. 37821–37830; authors Shihao Zou and Wei Wei (B1A metadata) | No official repo located in targeted search | Direct risk-minimization formulation for multimodal learning | **Very high preemption** of generic “risk-constrained multimodal learning” claims; obtain full text before any future claim. |
| **HAF** | ICML 2026, PMLR 306:15638–15657; peer-reviewed main | No official repo verified in B1A | One-way safe directed refinement for multimodal learning | **Very high preemption** of “safe directed refinement / one-way non-degradation relative to unimodal or reference” claims. |
| **CPSC** | CVPR 2026; peer-reviewed main; arXiv:2605.03820 | `https://github.com/XunCHN/CPSC`, HEAD `bd92f20751d75a0f8169d1277c0324529784a910` | Robust/safe multimodal predictive learning (full mechanism needs full-text verification) | High preemption; verify exact constraint/guarantee. |
| **CaRot** | NeurIPS 2024; peer-reviewed main | No official repo verified in B1A | Calibration robust fine-tuning under distribution shift | High preemption of generic calibration-under-shift fix positioning. |
| **AdaPGC** | CVPR 2026; peer-reviewed main; arXiv:2604.19093 | `https://github.com/XuJinglinn/AdaPGC`, HEAD `fc341d6b078c222a1a31727a059ffa06330d4eb0` | Adaptive calibration under reliability/availability shifts | **High preemption** of adaptive calibration under modality shift. |
| **Unified Confidence Adjustment** | UAI 2026, PMLR 337; metadata-only / uncertain citation details | Not verified in B1A | Confidence adjustment/calibration | Screening item only; verify full citation before use. |
| **Conformal calibration for multimodal regression with missing modalities** | PMLR 329, 2026; metadata-only / uncertain full title | Not verified in B1A | Conformal calibration with missing modalities | Screening item only; shows conformal/calibration competition. |
| **Knowledge Bridger** | CVPR 2025; peer-reviewed main | Not verified in B1A | Missing-modality robustness/completion | Preempts generic missing-modality completion remedies. |
| **Missing modality transformers** | CVPR 2022; peer-reviewed main | Not verified in B1A | Transformer-based missing-modality learning | Earlier missing-modality baseline; not new. |
| **DREAM** | EMNLP Findings 2025; findings/peer-reviewed status to verify | Not verified in B1A | Multimodal robustness/benchmarking under missing or degraded modalities | Benchmark/threat to generic degradation evaluation novelty. |
| **Modality Fault Lines / SCEVAL** | EMNLP Findings 2026; findings/peer-reviewed status to verify | Not verified in B1A | Evaluation of modality fault lines/shift behavior | **Threat to evaluation-only novelty**; verify full protocol. |
| **MWAM** | ICLR 2026; peer-reviewed main | `https://github.com/a6103121/MWAM`, HEAD `1cea4f7f6035ca76f78b848efa2a720c2f117f4e` | Modality-aware/uncertainty-aware multimodal method | Recent main-conference preemption. |
| **Defending Multimodal Fusion against Single-Source Adversaries** | CVPR 2021; peer-reviewed main | Not verified in B1A | Robust fusion under single-modality adversaries | Early robust-fusion preemption under modality corruption. |
| **GMF** (Geometry-based Schrödinger Bridges for Trustworthy Multimodal Fusion) | ICML 2026, PMLR 306:140525–140542; peer-reviewed main | Not verified in B1A | Trustworthy fusion detecting low-quality/conflicting inputs via geometry rather than prediction confidence | **Threat to “reliability without circular confidence” novelty**; recent ICML 2026. |
| **Reliability-Aware Probabilistic Fusion for Multimodal Learning with Incomplete Evidence** | arXiv:2610.29621; preprint (access 2026-10-21); authors Patitapaban Palo, Abhisek Tiwari, Mattia Carletti, Anshul Thakur, Xiao Gu, David A. Clifton | `https://github.com/patitapabanpalo/reliability-aware-probabilistic-fusion`, HEAD `d14af2440fabe19a4118edabf061782f03cb877e` | Reliability-aware Gaussian Product-of-Experts with input-dependent reliability weights tempering latent precision | **High preprint-level preemption** of reliability-aware probabilistic fusion; not peer-reviewed main at access date. |

**Synthesis:** The exact language of “reliability/uncertainty-aware fusion,” “unimodal-relative confidence,” “certifiable safe multimodal training,” “one-way safe directed refinement,” “risk minimization,” and “confidence degradation penalties” is already represented in top-venue work from 2023–2026. Paper B cannot claim these as new mechanisms or assert that reliability weighting is an unexamined idea. A candidate direction must either identify a genuinely distinct formal problem/constraint/target-information regime and prove it against these works, or move to a non-method contribution (with correspondingly high benchmark/evaluation novelty bar).

---

### 2.4 Distributionally robust optimization (DRO) and robust multimodal learning

| Work | Venue / source integrity | Code availability | Reported focus | B1A assessment |
|---|---|---|---|---|
| **DRMM** (Distributionally Robust Multimodal Machine Learning) | NeurIPS 2025 Workshop on Machine Learning and Optimization (MLxOR); **workshop**; arXiv:2511.05716; authors Peilin Yang and Yu Ma (B1A metadata) | No official repo verified in B1A | Distributionally robust formulation for multimodal learning | Directly occupies DRO-for-multimodal space; workshop status is weaker than main conference but still priority evidence. |
| **WDRO-MRO** | OpenReview `Omf1As3tZt`; ICLR 2026 submission / **under review**, submitted 2025-09-02 | Not verified in B1A | Wasserstein/DRO-style multimodal robust optimization | **Under-review record; cannot be treated as archival acceptance**, but signals competing work and requires formal distinction. |
| **MEDRO** | NeurIPS 2025; peer-reviewed main | No official repo verified in B1A | Multi-expert DRO for OOD robustness | Main-conference DRO preemption; verify multimodal-specific scope from full text. |
| **MRCF** | arXiv:2608.03611; **preprint** 2026 | Not verified in B1A | Robust multimodal fusion/optimization preprint | Preprint only; monitor status. |
| **TIER-MoE** | arXiv:2607.27289; **preprint** 2026 | Not verified in B1A | Robust/MoE multimodal learning preprint | Preprint only; monitor status. |
| **Reliability-Aware Probabilistic Fusion** | arXiv:2610.29621; preprint 2026 | Official repo SHA snapshot as above | Reliability-aware probabilistic fusion | Overlaps reliability/DRO-adjacent fusion positioning; preprint. |
| **Decision-dependent ambiguity sets / “multimodal” DRO** | Math Programming 2026 journal record (screening note) | Not applicable | DRO over multimodal **probability distributions** | **Terminology collision:** “multimodal” here is not multimodal data modalities; excluded from data-modality preemption/gap claims. |

**Synthesis:** DRO is also not a blank space, though its intersection with strong-unimodal/additive relative risk and target-information budgets is less cleanly settled in the located metadata. Workshop/under-review/preprint records mean priority is uncertain and full-text comparison is mandatory. A proposal cannot claim “first DRO for multimodal fusion” from this search, and must not exploit the operations-research terminology collision. DRO would need a specific new ambiguity set/objective/theorem and empirical evidence beyond generic robust weighting.

---

### 2.5 Calibration under shift and missingness

Calibration is a genuine alternative explanation for observed target risk changes, not automatically a novel method hook. Relevant located work includes **CaRot** (NeurIPS 2024, calibration robust fine-tuning), **AdaPGC** (CVPR 2026, adaptive calibration under reliability/availability shifts), **Unified Confidence Adjustment** (UAI 2026, metadata-only), **conformal calibration for multimodal regression with missing modalities** (PMLR 329, 2026, metadata-only), and the calibration/uncertainty components of **CML, QMF, CRMT, SimMLM, ACR, CoRiM, HAF, GMF, and Reliability-Aware PoE**. B0's own calibration audit already shows why calibration cannot be reduced to a single scalar “fix”:

- HAC TIL-1H has 105 source-only bounded temperatures in range 1.073–1.603 with zero boundary/near-flat fits; target ECE is substantially worse than source ECE, and raw/temperature-scaled NLL differ.
- HAC TIL-1P has 480 temperatures in range 0.955–2.559 with zero boundary/near-flat fits, but ECE was not persisted.
- HUST TIL-1V has 160 persisted temperatures (140 for approved 7 families, 20 for historical MRO); 30 hit the frozen lower bound `T≈0.049787`, mostly near-ceiling source folds; applying target temperature-scaled logits can explode NLL and flip `U/I/M` signs (for example `5HZ` target `U_temp=+13.78`, `I_temp=-30.88`).
- Balanced accuracy/macro-F1 are invariant to temperature scaling while NLL/Brier/ECE change. That makes discrimination vs calibration a required separation, not a reason to reinterpret one score as the other.

Accordingly, calibration is heavily populated as a method area and is simultaneously a confound in B0. Any claim that calibration alone explains or fixes the observed failure mode requires a predeclared source-only calibration/ECE/Brier/bAcc analysis on every family; target recalibration is not a legitimate selection/fix under the frozen source-only protocol.

---

### 2.6 Evaluation validity, benchmark provenance, and dataset landscape

The literature increasingly emphasizes that benchmark protocol choice can dominate method differences. **MMDG-Bench (NeurIPS 2026)** reports marginal gains of many MMDG methods over ERM and vulnerability to corruption/missing modalities; **ModalBed (ACM MM 2025)** systematizes modality generalization; **SCEVAL / Modality Fault Lines (EMNLP Findings 2026)** and **DREAM (EMNLP Findings 2025)** target evaluation under modality fault/degradation conditions; **BalanceBenchmark (arXiv 2502.10816)** addresses imbalance benchmarking. These are warning signs against claiming generic “robustness benchmark” novelty.

For the candidate panel, public metadata and official repositories indicate:

- **HAC:** existing development asset (3,357 clips; RGB/audio features; three rotating LODO domains). B0 established severe interpretation limits: approximate physical group independence, 24-fps timing mismatch (`297/3357` clips exactly 24 fps; corrected timing differs in `3,053/3,357`), no established native cross-modal bin correspondence, finite group counts, and official MMDG ERM only single-seed/shims with distinct protocol context. It is one measurement family, not independent confirmation.
- **HUST:** existing raw development asset (24 TXT files; 6 classes × 4 speed conditions; source roles are chronological blocks of the same 18 physical recordings; historical target block `[136,160)` vs source `[111,135)`; 6 target groups; official baseline fidelity is **partial/architecture-only**). It is one measurement family and cannot support population or cross-family claims.
- **EPIC-KITCHENS-100:** official annotations and download scripts located; 45 kitchens, ~100 h, ~20 M frames, video/audio/flow; full data reported ~`741.2 GiB`; official splits leave participants unseen in val/test, but SimMMDG/MMDG-Bench adaptation splits (D1/D2/D3; MM-SADA-style) require separate split/leakage audit. Too large and provenance/leakage-audit-heavy for initial B1B; secondary scale-up only.
- **CREMA-D:** 7,442 clips, 91 actors, 6 emotions, audio/video; official repo located (ODbL/DbCL metadata; request form; clone ~7.55 GB); original repo has no single official train/val/test split, many actor-independent variants exist, and metadata/speaker grouping must be predeclared. Natural-shift validity is weaker than controlled degradation unless a predeclared actor/demographic/corpus stratum is approved; identity leakage risk is high.
- **AVE:** 4,143 10-second videos, 28 categories, audio/video; ECCV 2018 / CVPRW 2019 lineage; official repo located; official split reported in external tables as 3,339/402/402 (verify against official repo before use); features ~7.7 GB; YouTube/AudioSet provenance creates overlap/leakage hazards; no official domain labels; license file not confirmed. Promising for natural audio-video domain diversity only after split/source-channel/leakage audit.
- **FakeAVCeleb:** 500 real + ~19,500 fake clips (paper counts; later subsets differ), VoxCeleb2 real clips, 4 authenticity cells (RR/RF/FR/FF), 4–5 synthesis methods; NeurIPS Datasets & Benchmarks 2021; code MIT / data CC BY 4.0 non-commercial with request form/DUA (per metadata, confirm); 500 identities with source-target swaps make identity-level leakage critical; official train/val/test splits are not strictly fixed and must be made identity-disjoint; storage size not numerically confirmed in B1A. Strong natural real-vs-fake/forgery-method shift but high licensing/leakage uncertainty.

**Synthesis:** There is ample benchmark room to *test* a sharper problem, but generic “new benchmark” or “more datasets” claims are not novel, and new dataset risks (license, leakage, unverified size, source-based splits) are substantial. Any B1B benchmark revision must define a genuinely distinct question and must pass strict predeclared license/split/leakage/feature-provenance gates. See `B1A_BENCHMARK_FEASIBILITY.md` for the feasibility matrix and recommended gated panel.

---

## 3. Priority Competitor Profiles (Detailed Screening)

The table below records the minimum profile needed for novelty comparison. “Target-data access” is explicitly provisional where full-text/published protocol was not inspected in B1A. **Every entry must be full-text audited before a formal related-work claim.**

| Competitor | Objective / mechanism | Key assumptions / target-data access (provisional) | Optimization / protocol summary | Datasets/protocol as located | Main limitations for our comparison |
|---|---|---|---|---|---|
| **SimMMDG** | MMDG representation learning | Source-only DG; assumes aligned multimodal domains | End-to-end/training recipe; full text verify | MMDG benchmark suites; verify protocol | Broad MMDG method; does not establish B0's strong-unimodal/additive relative risk decomposition. |
| **CMRF** | Cross-modal representation flattening for MMDG | Source-only DG | Representation flattening objective; full text verify | MMDG benchmarks; verify | Method-level preemption; protocol details need full-text. |
| **UR** | Unified representation for multimodal generalization | Source-only DG per metadata | Representation learning; full text verify | MMDG benchmarks; verify | Recent ICCV 2025; no code located. |
| **MER-DG / ADMMDG / SSMDG / GMP / MJAT** | Family of 2025–2026 MMDG methods (joint adversarial, representation, etc.) | Mostly source-only DG per metadata; verify each | Full-text needed; not run in B1A | MMDG/HAC/EPIC/HUST-style benchmarks vary; verify | Collectively preempt generic MMDG method novelty; individual mechanisms not fully compared. |
| **MMDG-Bench** | Standardized benchmark for MMDG methods | Benchmark evaluation; may include corruption/missing-modality stress; verify | Evaluates ERM and MMDG methods across domains/datasets | Multimodal domain generalization suites; pinned official HAC/HUST code context | **Most direct benchmark preemption.** Reports marginal gains/vulnerability to stress (literature-reported), weakening generic “robustness failure” novelty. |
| **ModalBed** | Benchmark/taxonomy for modality generalization | Benchmark evaluation; verify unseen-modality settings | Standardized evaluation framework | Modality-generalization tasks | Preempts broad new benchmark framing. |
| **CRMT / Modality Preference** | Certifiable unimodal margins/modality preference in robust multimodal training | Training-time robustness assumption; target access to verify | Certified/robust training objective; full text verify | Multimodal robustness benchmarks; verify | **Most direct preemption of safety/certification relative to unimodality.** |
| **CML** | Confidence/reliability-aware multimodal learning | Source-only training assumption; verify monotonic formal claim | Confidence-aware objective; full text verify | Multimodal benchmarks; verify | Preempts “confidence should not increase when modality removed” style claims. |
| **QMF** | Quality-aware multimodal fusion | Reliability/quality estimation; verify | Quality-conditioned fusion objective | Multimodal benchmarks; verify | Preempts quality/reliability-weighted fusion. |
| **CoRiM** | Direct risk-minimization framing | Full-text target access to verify | Risk minimization; verify | Multimodal benchmarks; verify | Preempts generic risk-constrained multimodal learning language. |
| **HAF** | One-way safe directed refinement | Safety direction/assumption to verify in full text | Safe refinement objective; verify | Multimodal benchmarks; verify | Preempts one-way non-degradation/safe refinement claims. |
| **SimMLM** | Modality-availability monotonicity / simple multimodal learning | Assumes availability/removal behavior; verify | Availability-aware training; verify | Multimodal benchmarks; verify | Preempts monotonicity/availability claims. |
| **ACR** | Confidence-degradation penalty | Confidence/reliability signal; verify target access | Adaptive reliability penalty; verify | Multimodal benchmarks; verify | Preempts confidence-degradation penalties. |
| **CPSC** | Robust/safe multimodal predictive learning (acronym expansion/mechanism needs full-text verification) | Verify | Verify | Verify | Treat as high-priority preemption until full-text compared. |
| **AdaPCL** | Evidential uncertainty-modulated adaptive predictive contrastive learning | Evidential uncertainty; verify target access | Adaptive predictive contrastive objective | Multimodal fusion tasks; verify | Preempts evidential/uncertainty-adaptive fusion. |
| **EAU / MWAM / GMF** | Evidential/uncertainty/modality-aware or geometry-based trustworthy fusion | Input quality/conflict assumptions vary; verify | Evidential/geometry/trustworthy fusion objectives | Multimodal benchmarks; verify | Preempt “trustworthy/reliability without ordinary confidence” positioning, especially GMF (ICML 2026). |
| **READ** | Multimodal reliability bias / test-time adaptation | TTA or reliability adaptation; verify protocol | TTA/reliability method | Multimodal benchmark suites; verify | Preempts generic reliability-adaptation novelty; target-info taxonomy essential. |
| **EBMC / ARL / MNL / DGL / GMML / MMPareto / OGM-GE / Gradient Blending** | Imbalance, conflict, negative-transfer, decoupled, Pareto/negative learning | Mostly source-side training objectives; verify | Optimization/objective methods | Multimodal recognition/affect benchmarks; verify | Broadly preempts imbalance/negative-transfer method language; source-side focus differs from target-risk certification but not enough for keyword novelty. |
| **CaRot / AdaPGC / Unified Confidence Adjustment / conformal calibration** | Calibration robust fine-tuning/adaptive/confidence/conformal calibration under shift/missingness | Calibration assumptions vary; verify target/data access | Calibration objectives/post-hoc methods | Robustness/missing-modality benchmarks; verify | Preempts calibration-under-shift novelty; also an alternative explanation to test, not automatic contribution. |
| **DRMM / WDRO-MRO / MEDRO / MRCF / TIER-MoE** | Distributionally robust optimization variants for multimodal or OOD learning | Ambiguity-set/transport assumptions vary; verify | Min-max/robust optimization; full text verify | Varies; verify | Preempts generic DRO-for-multimodal framing; statuses range workshop/under review/main/preprint; terminology collision caution. |
| **Reliability-Aware Probabilistic Fusion** | Input-dependent reliability-weighted Gaussian PoE for incomplete evidence | Preprint; probabilistic latent precision assumption; verify | Product-of-experts variational/probabilistic training; verify | Multimodal incomplete-evidence benchmarks; verify | Preprint-level preemption of reliability-weighted probabilistic fusion. |
| **BalanceBenchmark** | Multimodal imbalance benchmark | Benchmark evaluation | Standardized pipeline | Imbalance datasets/tasks; verify | Preempts generic imbalance benchmark contribution. |

---

## 4. Implications for Paper B Novelty and Problem Qualification

1. **No defensible conceptual method novelty survives the targeted search as of 2026-12-19.** Adaptive/reliability/uncertainty weighting, unimodal-relative confidence monotonicity, certifiable robust multimodal training, risk minimization, one-way safe refinement, evidential and quality-aware fusion, cross-modal calibration, imbalance/negative-transfer optimization, and DRO-style robust multimodal learning are all represented by recent peer-reviewed work (with additional workshop/under-review/preprint activity). The B1A search is targeted rather than exhaustive, so this is a strong risk finding, not an impossibility proof.
2. **The B0 decomposition is a diagnostic/evaluation contribution candidate, not yet a method contribution.** `U_e`, `I_e`, `M_e`, source-only strong-unimodal/additive selection, and paired controlled degradation can make a rigorous problem-qualification study. However, MMDG-Bench, ModalBed, SCEVAL/DREAM, BalanceBenchmark, and related work occupy much of the generic benchmark space. A benchmark/evaluation paper would need a genuinely distinct question, strong multi-family evidence, and careful differentiation; it cannot be justified solely by “we also measure robustness.”
3. **The B0 evidence is too narrow for a universal claim.** Two development families (HAC, HUST), configuration-specific results, protocol/representation variants that are not independent families, calibration/temperature instability, and unresolved benchmark/official-baseline gaps do not support broad claims of universal negative transfer or demonstrated modality-reliability causality.
4. **Any future candidate must distinguish target-information regime.** Source-only DG, unsupervised adaptation, and test-time adaptation are different claims with different assumptions and leakage risks. A method that uses target unlabeled data cannot be presented as source-only DG, and source-only calibration cannot be repaired by target recalibration.
5. **Do not manufacture a gap from terminology.** Exclude operations-research “multimodal distribution” DRO papers from data-modality novelty claims; do not treat terminology absence as conceptual absence.

**B1A disposition:** The literature review supports the final decision **NOVELTY OR BENCHMARK REVISION REQUIRED**, with the detailed preemption mapping in `B1A_NOVELTY_MATRIX.md` and candidate assessment in `B1A_CANDIDATE_RESEARCH_DIRECTIONS.md`. No B1B or B2 work is authorized by this document.
