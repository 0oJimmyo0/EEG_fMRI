# ACM MM progress tracker

Updated 2026-12-13, after MM-0/MM-1 v2 documentation review. Statuses are scoped to planning/source qualification, not experimental validity.

| Stage | Objective/dependencies | Authorized scope | Status | Deliverables / source pins | Verification and unresolved issues | Resource / next action |
|---|---|---|---|---|---|---|
| MM-1.0/F0 | Recover local work and skill/policy context | Read-only recovery and scoped docs commit | VERIFIED | Recovery ledger and skill report; commit `559201cea08b5d3ee702a57b6a096a22ee384770` | Local only; no remote backup. | 0 GPUh; preserved. |
| MM-1.1 | Initial dataset qualification | Historical record | PARTIAL (preserved) | NeuroSync-informed docs retained | Original claims/rationale not rewritten; rankings no longer govern v2. | No new action unless a specific claim is needed. |
| MM-1.1R | Replace unreproducible mandatory benchmark | Public sources and documentation | PARTIAL | BrainFLORA/CineBrain/Brain-OF/UBM audits | BrainFLORA preflight does not establish native foundation alignment; old semantic-first direction superseded provisionally. | 0 GPUh. |
| MM-1.1F/F1 | Exact BrainFLORA preflight | Metadata/source review only | PARTIAL | Contracts, manifest, proposal; F1 commit `9619a2844e2eef5645f62121b85f464d9e5fc53a`; HF metadata revision `697e09930aaa1bfdcda995b8079f72dfe0be743c` | No signal/weight/inference; checkpoint/split scoring and native-input issues persist. F2 paused pending v2 review. | 0 GPUh; do not run. |
| MM-0.1–0.4 | Recover, preserve, reposition, publication-overlap review | Current docs/source inspection | VERIFIED for bounded documentation; overlap resolution PARTIAL | v2 positioning, publication-scope matrix, decision/handoff/audit updated | ICME/ICML untouched. Researcher review needed for any ICML overlap/consolidation decision. | 0 GPUh; local docs commit recorded in handoff. |
| MM-1.1–1.7 v2 | Targeted official literature, mechanism novelty, claim/evidence, diagnostic proposal | Public paper/code metadata/source and documentation only | PARTIAL | Literature/source/novelty/claim matrices, datasets, baselines, diagnostic plan; pins in `LITERATURE_REGISTRY.md` | Bounded, not exhaustive. Some newest threats have no verified implementation. Native model/data path unqualified. Novelty remains provisional. | 0 GPUh; researcher review next. |
| Old MM-1.2 generic novelty stage | Superseded by v2 MM-1 | Covered in new literature/novelty files | SUPERSEDED | See `LITERATURE_NOVELTY_MATRIX.md` | Do not duplicate or mark old sequence independently complete. | — |
| MM-2 native feasibility | Verify simultaneous dataset and model input contracts | NOT AUTHORIZED | NOT STARTED | None | Need exact CineBrain then NATVIEW run/product/lag/CIFTI and native model compatibility. | Proposed <=10 GPUh envelope after approval. |
| MM-3 data/evaluation infrastructure | Pinned inputs, splits, leakage and caches | NOT AUTHORIZED | NOT STARTED | None | Requires MM-2 and separate permission. | CPU primarily; no work now. |
| MM-4 baselines | Official/source-matched and conventional baselines | NOT AUTHORIZED | NOT STARTED | Registry proposal only | Freeze protocol and publication ownership first. | Provisional 35 GPUh. |
| MM-5 diagnosis | RQ1/RQ2 controlled temporal study | NOT AUTHORIZED | NOT STARTED | `DIAGNOSTIC_EXPERIMENT_PLAN.md` proposal | Requires native features and frozen baselines. | Provisional 25 GPUh. |
| MM-6 method | One justified view-learning intervention | NOT AUTHORIZED | NOT STARTED | No architecture approved | Requires G3 residual limitation and ICML overlap review. | Provisional 50 GPUh. |
| MM-7/MM-8 | Confirmation, manuscript, reproducibility | NOT AUTHORIZED | NOT STARTED | Roadmap only | Locked tests remain locked; no held-out use without explicit approval. | Provisional 80 GPUh + contingency. |

Statuses: NOT STARTED, IN PROGRESS, PARTIAL, BLOCKED, VERIFIED, FROZEN, SUPERSEDED. Here VERIFIED means only bounded documentation/source checks passed; it does not mean a model, pipeline or scientific result was validated.
