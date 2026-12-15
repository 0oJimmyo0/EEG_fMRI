# S0 source, novelty, and feasibility report

**As of:** 2026-12-13
**Scope:** S0 metadata and literature review only
**Decision:** **PAUSE** pending a narrower, defensible claim and a verified CBraMod checkpoint path.

## Executive decision

The motivating question is worthwhile: can synchronized fMRI be used only during adaptation to improve later EEG-only performance, while preserving fast EEG information? It is not a new learning paradigm. Privileged-information learning and generalized teacher–student distillation already formalize extra training-time information with restricted inference inputs. More directly, CMD-AD transfers knowledge from a fused fMRI–EEG teacher into unimodal encoders for EEG-only diagnosis; a separate MICCAI 2026 work uses an fMRI teacher and EEG student for functional-connectivity translation and downstream diagnosis; MCSP already studies cross-modal, cross-domain self-supervision and distillation. Consequently, “fMRI privileged supervision for an EEG student” alone is not a defensible novelty claim.

The potentially defensible gap is narrower and remains unverified: a controlled test of whether *temporally aligned* fMRI supervision improves **independent EEG-only downstream tasks**, beyond matched EEG-only adaptation, EEG-derived pseudo-targets, static BOLD, and shifted BOLD, with task-dependent effects on slow physiological-state versus fast transient decoding. The supplied literature points to this distinction, but S0 did not establish that no prior work has already done this exact comparison. No architecture or retention method is proposed as novel. RQ3 remains conditional and must not begin unless RQ1/RQ2 demonstrate both a repeatable benefit and a meaningful retention problem.

Technical feasibility is conditional. The verified NeuroBOLT training cohort and P0 baseline registry exist. LaBraM's expected generic checkpoint is present and its hash matches the pinned value. The required official CBraMod checkpoint file was not found in the audited project/model/cache locations; this blocks independent native CBraMod initialization or fresh feature extraction until supplied or explicitly retrieved in a later approved stage. Existing P0 feature caches are not equivalent to possession of the checkpoint. Downstream data eligibility, local raw-data availability, source licenses, and foundation-model pretraining overlap remain incomplete for several candidate cohorts.

No signal arrays were opened, no dataset/checkpoint was downloaded, no package was installed, no GPU was allocated, and no locked participant was accessed. The S0 gate does **not** authorize S1.

## Required skills and verification mode

Read the installed `.agents/skills/{source-driven-development,verification-before-completion,systematic-debugging}/SKILL.md` files and checked all three entries in `skills-lock.json`. They were **applied manually**; this session did not automatically activate them. Installed skill-file SHA-256 values did not match the hashes declared by `skills-lock.json`: source-driven-development `36d95022095067b424c533041132e03577be99d4eb8165d30d76f1bb719e04c8` vs `7ea94f5b906ddc3d02ee198fe73aa255b1b15cc2c5af3cc85147d4f2e86a0781`; verification-before-completion `2befe7fc55bcadaa3d97dd9e8efeb633d2561c0ebe74c5a8b17c4d9e7e4520b3` vs `09b0e3a4689c1c38a3b8fc6ef57a1d4165aa33c0013d546dbde9dd348941a319`; systematic-debugging `4dde5f76c1be1fa303299b7396dfe628ea91ed46e77287886894192647ef7ea8` vs `14693affd1af7c3c480d49856f25f3315dd19c418d9ec554da4890f533825153`. The lock pins upstream repositories/commits, but this mismatch means the installed copies are not verified as byte-identical to the lock. The S0 documentation-only work used those local instructions; no claim of automatic activation is made. The hash mismatch is an audit limitation to resolve before a later implementation stage.

## Research contract

| Question | Estimand | Evidence that would weaken/falsify it |
|---|---|---|
| RQ1: incremental paired supervision | On held-out NeuroBOLT training participants, does aligned EEG predict release-direct BOLD better than train-only spectral/covariance controls, static run references, and prespecified temporal shifts? | No participant-macro improvement over the strongest inexpensive EEG feature control, or comparable performance under timing shifts/static references. This is only a diagnostic of target predictability, not proof of a downstream learning benefit or neural specificity. |
| RQ2: EEG-only transfer | With equal EEG exposure, architecture, optimization, paired-example budget, and downstream label budget, does aligned-BOLD adaptation improve participant-disjoint EEG-only downstream performance over EEG-only and matched alternative-supervision arms? | No repeatable gain over strongest matched controls, no benefit after transfer to independent participants/tasks, or benefit explained by static/shifted targets. |
| RQ3: retain EEG utility | Conditional on a replicated RQ2 gain and observed fast-task degradation, can one minimal retention mechanism preserve the gain while reducing degradation versus standard retention controls? | No reproducible trade-off, or no advantage over ordinary feature distillation / fixed regularization / matched residual adaptation. No method is authorized now. |

Falsification is not repaired by changing seeds, splits, targets, or tasks after seeing results. Any proposed thresholds in the execution plan are screening gates, not significance claims. Report paired participant effects and uncertainty, and distinguish EEG-to-BOLD prediction (P0) from BOLD-supervised EEG-only downstream learning (this project).

## Closest-work audit

| Work | Actual contribution relevant here | Overlap / remaining gap |
|---|---|---|
| LUPI / generalized distillation | Formalizes training-time privileged features and teacher–student transfer when privileged inputs are unavailable at inference. | Establishes that the broad paradigm is prior art. No modality-specific novelty from calling fMRI “privileged.” |
| CMD-AD (MICCAI 2026) | Fused EEG/fMRI teacher with cross-modal distillation to unimodal encoders; EEG-only diagnosis is reported across multiple cohorts. Its original GitHub URL is archived and points to a maintained TMI/MICCAI codebase. | Directly occupies fMRI-assisted EEG-only representation learning for diagnosis. A narrower difference could be time-aligned supervision and task-family/temporal-retention analysis, but exact protocol comparison and code revision audit remain outstanding. |
| EEG-to-fMRI functional-connectivity translation (MICCAI 2026) | fMRI teacher and EEG student; paired latent alignment with modality-specific reconstruction and downstream Alzheimer’s diagnosis. | Direct teacher/student and EEG-only downstream precedent. The paper page does not provide a code link. |
| MCSP | Cross-modal and cross-domain self-supervised representation learning, including cross-modal distillation, with EEG/fMRI applications. | Occupies broad cross-modal SSL/distillation claims; proposed work must state a sharper estimand and matched controls. |
| UniEFS | Context-aware EEG-to-fMRI synthesis using a pretrained fMRI decoder, with downstream transfer. | Closely related modalities and direction; it predicts BOLD rather than asking whether paired BOLD improves a separate EEG-only downstream task. |
| NeuroSync-Bench (arXiv 2612.10634) | Source-aware simultaneous EEG-fMRI dataset pipeline and same-run temporally offset retrieval with nuisance/shortcut controls. | Makes synchronization, nuisance and timing controls essential. Do not duplicate its retrieval objective or make same-run retrieval the primary claim. It does not establish downstream benefit from privileged fMRI supervision. |
| Promises & Perils of EEG Foundation Models | Across many encoders/tasks, frozen pretraining gains vary; spectral/cross-spectral controls explain much of the gain in studied settings, while fast ERP/MI decoding is sensitive to temporal information. | Motivates strong spectral/covariance and transient-task controls. It does not itself test synchronized fMRI supervision. This is a new preprint and should be treated as provisional evidence. |
| ERP-FM | Fine-grained temporal tokenization and large ERP evaluation. | Signals that temporal resolution in transient tasks is a live and potentially occupied area; the proposed work cannot claim temporal preservation itself as novel. |
| Universal Brain Model / Brain-OF | Unified or joint modeling across neural measurement modalities. | Rules out novelty based on simply combining neural modalities or using a shared neural backbone. |

### Novelty boundary and candidate claim

Do **not** claim novelty for: privileged information, teacher–student distillation, fused multimodal teachers, EEG-to-fMRI translation, cross-modal alignment, multi-modal neural pretraining, generic feature retention, adapters, EEG foundation-model benchmarking, or same-run retrieval.

Candidate contribution, contingent on an expanded final search and positive evidence: *a controlled empirical characterization of when paired, time-aligned fMRI supervision improves EEG-only transfer across slow-state and transient tasks, with equal-exposure EEG-only, pseudo-target, static-target and shifted-target controls.* This is a contribution hypothesis, not a novelty conclusion. The direct MICCAI precedents make the gap high-risk. A publication should be deferred if the exact distinction is already covered or if required paired/downstream evidence is unavailable.

## Publication separation

The reviewed latest local ACM MM worktree is `codex/acmmm-mm11` at `98645cc` (local worktree; not part of this branch). Its current planning documents center on cross-modal representation geometry, temporal observability/effective support, pair-efficient predictive temporal views, and retrieval/functional transfer, with CineBrain/NATVIEW as candidate paired data. It has no approved architecture or completed primary experiment in the inspected public-safe planning documents. The historical BrainFLORA semantic retrieval path is distinct and is not adopted here.

| Dimension | ICML privileged-fMRI project | Latest ACM MM worktree | Boundary assessment |
|---|---|---|---|
| Research question | Does paired fMRI supervision during training improve later EEG-only downstream utility without sacrificing EEG-native temporal utility? | How to learn/use cross-modal neural representation geometry and predictive temporal views for retrieval/functional transfer. | Distinct estimands; both use paired neural recordings. |
| Central hypothesis | Aligned BOLD may supply complementary supervision; effect and negative transfer depend on downstream temporal scale. | Geometry/temporal-view structure supports robust cross-modal matching or transfer. | Do not claim representation alignment or retrieval here. |
| Training method | Candidate matched adaptation arms (EEG-only, pseudo-BOLD, static, shifted, aligned); no new method yet. | Pair-efficient temporal-view/representation alignment proposal; exact method pending. | No method, adapter, or loss may be reused as a claimed contribution. |
| Datasets | NeuroBOLT train cohort for paired supervision; candidate EEG-only sleep/ERP cohorts; NATVIEW conditional. | CineBrain/NATVIEW candidates and other cross-modal data under separate QA. | Shared dataset may be reused only with separate preregistration, roles, targets, and non-overlapping claims. |
| Primary results | EEG-only downstream classification under matched training-time supervision. | Retrieval/functional transfer/representation geometry. | No result or table reuse. |
| Figures/tables | New participant-disjoint downstream and control analyses. | New geometry, temporal support, retrieval/transfer analyses. | Do not reuse primary figures or results. |
| Novelty claim | Potential empirical evidence about value/scope of aligned fMRI privileged supervision. | Potential cross-modal geometry/temporal-view contribution. | Separate manuscripts only if both scopes remain materially distinct after full local review. |

Overlap is not zero: both projects may use paired EEG-fMRI and feature backbones. The separation rests on different target estimands and evaluation, not vocabulary. The current inspected ACM MM artifact is planning rather than empirical evidence. ICASSP and TMLR prior work also overlaps at the EEG classification/adaptation task level; their public scopes study EEG-only model adaptation/feature probes on EEG task benchmarks. This project must not reuse their adapter methods as novel, or reuse their figures/tables/results. The new factor must be training-only fMRI supervision. The overlap is documented in `ACMMM_OVERLAP_MATRIX.md`.

## Resource and feasibility findings

| Resource | S0 evidence | Feasibility/blocker |
|---|---|---|
| NeuroBOLT D1 | Existing pinned release and verified P0 registry: 12 train participants / 15 scans, 5 development / 6 scans, 5 locked / 8 scans; 8,505 verified training windows. Existing verified registry is authoritative for split and P0 feature provenance. | Feasible for training-only RQ1/S3 when separately approved. Test stays sealed. P0 EEG-to-BOLD metrics do not support RQ2. |
| CBraMod | Official repo pin `b9e961003214326972c567eff390e75b0287e32a`; checkpoint revision pinned in plan. Expected checkpoint SHA is `0792…7178`, but checkpoint file absent from checked model/cache locations. | **Blocker** for reinitializing the official model or fresh extraction. Provide the file or later authorize an explicit download after storage/license review. Existing P0 cache does not resolve this. |
| LaBraM | Official repo pin `c431221e6cfd23dbfa9950e0180682fb322b0548`; local generic checkpoint exists and SHA matches plan (`7c5058…37c`). No weights were loaded in S0. | Available as secondary model, but does not unblock primary CBraMod. Must re-verify production load path in an approved implementation stage. |
| NATVIEW D2 | Official source and preprocessing repository identified; source describes simultaneous rest and task recordings and artifact correction. No eligible resting scan pair has been qualified here. | Dataset volume, eligible participants, exact access/terms and paired scan eligibility remain unverified. Do not download. |
| ISRUC D3 | Official source and task identified. Historical experiment outputs exist in workspace, but raw source/labels and current split provenance were not verified. | Previously used, therefore development not untouched confirmation. Source usage terms require confirmation before reuse. |
| Lee2019 ERP D4 | MOABB loader documents 54 participants, two sessions, 62 EEG channels, 1000 Hz and 1-second target/non-target trials. | Original GigaDB rights and NEMAR derivative metadata differ; resolve licensing/provenance and pin loader before use. No local raw copy confirmed. |
| HMC D5 | Official PhysioNet source identified; four native EEG derivations require montage compatibility review. | Conditional independent sleep confirmation only. No local raw copy confirmed; no download. |
| ERP CORE D6 | Official repository and OSF identified; P3 task is a possible transient confirmation. | Exact eligible event subset, storage, file checksums, consent/terms and model compatibility not established. No download. |
| Storage/compute | Shared filesystem reports ample global free capacity, but per-user/project quota was not retrievable. Existing `.work` contains environments and model clones; no new environment was made. | Personal quota and dataset-specific additional storage must be checked before any approved download. GPU budget is not exercised or requested in S0. |

The machine-readable matrix, including modality, context, channel, split and provenance status, is `DATASET_MODEL_COMPATIBILITY.json`.

### Blocking item to report first

The official CBraMod checkpoint file is missing locally. The URL/revision is documented, but no file was fetched. This is the immediate missing model resource for a fresh official encoder path. Dataset D2/D3/D4/D5/D6 eligibility is also incomplete, but no such data is needed to finish this S0 review. Do not start S1/S2/S3 until the checkpoint path and downstream-cohort eligibility are resolved.

## Protocol proposal (draft, not authorized)

See `PROPOSED_CONFIGURATION.json`. The current plan's preferred pilot is frozen CBraMod tokens with matched EEG exposure and adaptation arms. S0 does not select an optimizer, seed, fold, task subset or checkpoint based on outcomes. The next protocol should be frozen before scores and must include:

1. Participant-grouped outer CV on the 12 training participants for RQ1; all transforms, scaling, dimensionality reduction and regularization fit within training folds.
2. Complete-scan scoring; participant-macro MSE as the primary RQ1 score, with correlation, both R² definitions, RMSE, output variance and participant-level changes.
3. Prespecified timing shifts and static run references. These are diagnostics, not deployable inference methods.
4. For RQ2, A0 untouched pretrained; A1 EEG-only objective; A2 cross-fitted EEG-feature pseudo-BOLD (explicitly count paired BOLD used to fit teacher); A3 static run BOLD; A4 within-run shifted BOLD; A5 aligned BOLD. Equal exposure, architecture, optimizer steps, target scaling, auxiliary-head capacity, label budgets and downstream heads.
5. Slow-state and fast transient downstream families, participant-disjoint splits, labels only for task heads, no fMRI or BOLD statistics at inference. No final test until separately authorized.
6. RQ3 only after a repeatable fMRI-specific gain and measured retention loss. Candidate retention methods must be compared against standard controls and not be claimed novel from their form.

## Stage status

- **Technical verification:** partial. Source revisions and available metadata were inspected; no source code/model load/runtime checks were authorized or executed. Checkpoint availability is incomplete.
- **Scientific hypothesis:** open; there is no empirical evidence yet for RQ2. P0 is a different EEG-to-BOLD task.
- **Novelty:** high risk. Direct prior fMRI-teacher-to-EEG-student works exist. A narrowly controlled temporal/task-family empirical distinction remains unverified.
- **Feasibility:** conditional; D1 train cohort and P0 registry available; official CBraMod weights and several downstream cohorts/access terms unresolved.
- **Decision:** **PAUSE**. No S1–S6 work is authorized by this report.
- **Next action:** human review of this novelty boundary; resolve CBraMod checkpoint access and downstream dataset permissions/eligibility; then request explicit approval for S1 only if the specific empirical gap survives review.

## Sources

- [LUPI: Similarity Control and Knowledge Transfer (JMLR)](https://www.jmlr.org/papers/v16/vapnik15b.html)
- [Generalized Distillation (ICLR 2016)](https://openreview.net/forum?id=ryp0d-WAb)
- [CMD-AD (MICCAI 2026)](https://papers.miccai.org/miccai-2026/0175-Paper1174.html); [maintained official code repository](https://github.com/yizhixiaolinya/Code-TMI2026_fMRI-EEG)
- [Semi-supervised EEG-to-fMRI functional-connectivity translation (MICCAI 2026)](https://papers.miccai.org/miccai-2026/0130-Paper0924.html)
- [MCSP (Neural Networks)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11802293/)
- [UniEFS (ICML 2026)](https://proceedings.mlr.press/v306/li26gp.html)
- [NeuroSync-Bench (arXiv 2612.10634)](https://arxiv.org/abs/2612.10634)
- [Promises & Perils of EEG Foundation Models (arXiv 2611.37346)](https://arxiv.org/abs/2611.37346)
- [ERP-FM (arXiv 2609.32796)](https://arxiv.org/abs/2609.32796)
- [Universal Brain Model](https://github.com/facebookresearch/universal-brain); [Brain-OF](https://arxiv.org/abs/2602.23410)
- [CBraMod pinned source](https://github.com/wjq-learning/CBraMod/tree/b9e961003214326972c567eff390e75b0287e32a); [pinned model release](https://huggingface.co/weighting666/CBraMod/tree/500543c7e30bda1b22bfd51a49301b238dee21fd)
- [LaBraM pinned source](https://github.com/935963004/LaBraM/tree/c431221e6cfd23dbfa9950e0180682fb322b0548)
- Internal scope sources: `pilot/ACMMM_POSITIONING.md`, local ACM MM handoff/positioning/scope docs, `EEGxPlore-ICASSP/README.md`, `EEGxPlore-TMLR/README.md` (local, not included as external links).


## S0R addendum — 2026-12-14

This addendum preserves the original S0 findings and corrects only the items resolved by S0R. The initial `PAUSE` rationale that the CBraMod checkpoint was missing is superseded: the user supplied the official checkpoint, and its project-local copy now matches the pinned SHA-256 and exact byte count. The checkpoint is not loaded in S0R, so production initialization remains unaudited.

The original skill verification compared per-file hashes with lock directory hashes. That was an invalid comparison. S0R verified all eight locally installed files (root and isolated worktree copies) against the latest committed Git entries; inventories are exact, with no additions, omissions, mismatches, or symlinks. See `SKILL_VERIFICATION.json`. No reinstallation or lock modification was needed.

FRIST and Band2Net add close prior art: simultaneous task-specific fMRI-informed EEG-only finger decoding (FRIST), and separately acquired condition-matched fMRI-to-EEG-only session decoding with matched-condition correspondence shuffles (Band2Net). Together with the simultaneous-recording methods review, these foreclose generic fMRI privilege, fast-task transfer, structured target, and shuffle-control novelty claims. The remaining candidate is the exact downstream-value increment from within-recording temporal correspondence under matched EEG-only, EEG-proxy, and state-matched fMRI controls in independent EEG-only tasks. This gap remains high-risk and is not a novelty conclusion.

P0 cache/target manifests and checkpoint provenance are summarized in `S0R_RESOURCE_INVENTORY.json`. P0 stores 21 permitted-scan rows per registered family (15 train plus six development) for band-power, pretrained CBraMod, random CBraMod, and LaBraM; only training rows are permitted for an S1-only diagnostic. The planned covariance comparator is not registered as an existing P0 cache. Dataset arrays and targets were not opened. ISRUC-derived files exist but have unresolved source/split provenance; Lee2019 is a credible future transient-task candidate through MOABB, with source/derivative license and payload-size issues unresolved.

The current ACM MM worktree at `feabb11d94665df8903b36aebc08f31af36dd19a` retains a distinct representation-geometry/retrieval endpoint. The new S0R overlap matrix records adjacency and a stop condition if either track shifts toward the other’s core contribution.
