# S0R — Resolve S0 blockers and finalize the research contract

**Date:** 2026-12-14
**Base:** latest `origin/main`, `26ea851fef9041fdd3e70e033ad4db5ee4b30905`
**Scope:** S0R only: documentation, literature/source records, metadata and file-presence/checksum verification.
**Decision:** **Recommend a separately approved S1-only CPU diagnostic, conditionally.** This is not approval to execute S1. No signal arrays or labels were loaded, no checkpoint tensors were deserialized or model initialized, no development target arrays were read, and no locked participants, GPU, or new dataset payloads were accessed. No new analysis or selection used existing development outcomes.

## 1. Executive findings

The original skill audit used the wrong comparison: `computedHash` in `skills-lock.json` is a directory-tree hash and cannot be compared with the SHA-256 of one `SKILL.md`. The S0R verification compared the installed directory inventories and each file’s content against the latest committed Git tree. Both installed copies contain exactly the eight committed files, with no missing files, extra files, content differences, or symlinks. The lock was not changed and skills were not reinstalled. The original audit remains in the record; an addendum corrects its interpretation.

The official CBraMod checkpoint is now available at the project-local path `.work/weights/cbramod/pretrained_weights.pth`. It is **19,775,842 bytes** and SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`, matching the pinned Hugging Face revision `500543c7e30bda1b22bfd51a49301b238dee21fd`. The ignored, run-local `local.sh` exports `CBRAMOD_CHECKPOINT` to this canonical file and a shell check confirmed it resolves. No checkpoint tensor was loaded; production-path loading is still unverified.

The narrowed temporal-correspondence question remains **plausible but high-risk**, not established as novel. FRIST establishes simultaneous fMRI-informed EEG-only finger decoding and transfer across recordings through shared labels; Band2Net establishes EEG-only decoding from separately acquired, same-subject/condition-matched fMRI and already includes correspondence shuffles and teacher controls. The 2021 simultaneity review already explains when within-recording temporal correspondence matters. Thus none of “fMRI helps EEG,” “structured teacher,” or “shuffle control” is novel. The remaining candidate is the *incremental downstream value of precise temporal correspondence under matched exposure/optimization, task-independent EEG adaptation, and independent EEG-only transfer*, over EEG-only adaptation, EEG-derived proxy teachers, and state-matched asynchronous fMRI supervision. The reviewed papers do not plainly establish this exact estimand, but full methods-level closure—especially for MCSP and other close distillation papers—remains required before a novelty claim.

P0 manifests and the corrected registry record existing permitted-cohort features for band power, pretrained CBraMod, random CBraMod, and LaBraM (15 training plus six development scans per family) with aligned release-direct DiFuMo-64 target metadata. The P0 training partition is recorded as 8,505 windows. This supports an S1 CPU analysis using the already verified cached families without re-extracting those features. However, **covariance is not a registered P0 feature family**; the controlling S1 plan calls for a covariance control and says it requires separately authorized train-only extraction if no verified cache exists. Therefore “S1 with no feature regeneration” is feasible only if the covariance arm is excluded by explicit review or a verified cache is identified. No such exclusion is made here.

ISRUC-derived `seq/` and `labels/` trees exist locally by file metadata, but source/version/checksum/split lineage was not found; treat them as a development candidate, not independent confirmation. A local generic `metadata/Recording_info.csv` is not linked to this ISRUC copy and is not accepted as provenance. Lee2019 ERP has an official MOABB access path and published dataset metadata, but no local raw copy was found; MOABB lists CC0 while NEMAR lists GPL-3.0 and a 132-GB ERP resource. Resolve source/derivative licensing and selected-subject storage before using it. Neither dataset is needed to run the proposed S1 diagnostic, but downstream task confirmation is a prerequisite for a credible later RQ2 paper.

The latest inspected ACM MM worktree remains distinct at the estimand/endpoint level: cross-modal geometry, temporal observability/views, and retrieval/functional transfer versus ICML’s training-only fMRI supervision and independent EEG-only task utility. The scopes are adjacent and must be rechecked if either moves toward the other’s central method or outcome.

## 2. Required skill verification

Skills were **applied manually**, not automatically activated. The local copies under the main repository and the isolated S0R worktree each match the tracked content in the latest-main commit for all eight files. The machine-readable evidence is `SKILL_VERIFICATION.json`.

Do not compare an individual file digest to a lock `computedHash`. The prior hashes printed in the original S0 report were ordinary file SHA-256 values; their difference from directory hashes is not evidence of drift. The pinned upstream tree comparison recorded in `ICML_S0_REVIEW.md` remains the upstream provenance evidence. `skills-lock.json` is unchanged.

## 3. Direct closest-work comparison

| Work | Correspondence | Supervision and endpoint | Existing controls / limitation relative to candidate |
|---|---|---|---|
| **CMD-AD** (MICCAI 2026) | Paired multimodal training; not a within-window correspondence study in the reviewed abstract. | Fused EEG/fMRI teacher distills to unimodal encoders; EEG-only Alzheimer’s diagnosis. | Directly establishes fMRI-assisted EEG-only downstream diagnosis. Does not settle synchronized-vs-state-matched temporal correspondence. |
| **MCSP** (Neural Networks 2025) | Cross-modal and cross-domain SSL/distillation across EEG/fMRI representations. Exact acquisition pairing and temporal correspondence controls require a final methods audit. | Broad representation pretraining and clinical downstream classification. | Removes novelty for generic cross-modal SSL/distillation. Do not assert the absence of every timing control until full methods/source audit is completed. |
| **FRIST** (arXiv 2026) | Simultaneous EEG-fMRI informs learned projections; transfer to held-out recordings does not require paired trials. | fMRI class geometry guides residual refinement for finger movement/imagery; EEG-only inference; session-held-out evaluation. | Precludes broad fast-task transfer and “paired trials are unnecessary” claims. Task-specific class geometry differs from the proposed task-independent adaptation. |
| **Band2Net** (arXiv 2026) | EEG and fMRI are separately acquired but matched by participant and condition, not time-locked. | Frequency-specific EEG graphs receive transported targets from a frozen fMRI network teacher; subject-grouped EEG-only session-condition decoding. | Already has condition-matched and unrestricted shuffles, random teacher, and KD/descriptor comparisons. Its clean condition-matched shuffle is especially close; the paper reports a nominal 2.6 AUC-point difference (95% interval [0.4, 4.9]) from the main method. It is still one task/endpoint, not the proposed cross-task task-independent transfer. |
| **When Is Simultaneous Recording Necessary?** (2021) | Reviews the rationale for simultaneous versus separate acquisition; spontaneous or trial-varying states can require same-session correspondence. | Methods guidance, not a privileged-learning model. | Scientific rationale for synchrony is established; only the controlled downstream-learning increment remains candidate. |
| **UniEFS** (ICML 2026) | EEG predicts fMRI; not an fMRI teacher to independent EEG-only task transfer study. | Context-aware, full-brain BOLD synthesis. | Related modality pair and reverse direction, distinct endpoint. |

**No novelty claim is made.** If full methods review finds an existing matched comparison of the candidate contrast and independent EEG-only downstream endpoints, recommend **STOP** or **REDIRECT**. A benefit in S1 (EEG-to-BOLD predictability) cannot establish RQ2 downstream learning value.

## 4. Resources and feasibility

| Item | S0R evidence | Status / boundary |
|---|---|---|
| NeuroBOLT source data | Pinned revision `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`; P0 role/access manifest and QA summaries retained. | Use training partition only. No S0R array reads; five test participants remain inaccessible. |
| P0 cached feature families | Corrected P0 identity record: 21 permitted scans/family (15 train + six dev), four model families; file inventory and manifest hashes checked, no `.npz`/`.npy` contents opened. | S1 can use the training-only rows. No dev selection and no locked-test rows. Fresh S1 cache receipt is still mandatory. |
| BOLD target metadata | Pinned release metadata checksum recorded in resource inventory; P0 registry specifies aligned release-direct DiFuMo-64 target and 8,505 training windows. | Metadata only. No target arrays/values inspected in S0R. |
| Official CBraMod | Pinned official repo `b9e961003214326972c567eff390e75b0287e32a`; checkpoint hash and byte count verified locally. | Available. Loading completeness, parameter fingerprints, forward parity, and production initialization are not verified by S0R. Binary remains local and ignored. |
| Random CBraMod | Corrected P0 identity record contains random encoder fingerprint and independent feature family across 21 scans. | Historical cache identity evidence exists; no random model execution in S0R. |
| LaBraM | Corrected P0 registry marks official features verified; Stage-D manifests record 21 runs in each of three extraction modes. | Available by prior evidence; no cache tensors loaded here. Use only the verified intended P0 family. |
| Band power | Corrected P0 feature registry contains 21 authorized-scan rows. | Available by prior evidence; no raw signal or cache arrays loaded here. |
| Covariance control | No covariance feature family listed in the verified P0 registry. | Missing/unverified for a complete S1 comparator matrix. Requires separate authorization for train-only feature extraction unless an existing sealed covariance cache is located. |
| ISRUC | 100 group folders and 4,462 files in each derived `seq/` and `labels/` tree by names/stat only. | Dataset provenance, exact upstream version, subject split, label mapping, and checksums unresolved. Not ready as independent confirmation. |
| Lee2019 ERP | Official MOABB page specifies 54 participants, two sessions, 62 EEG channels, 1000 Hz, one-second Target/NonTarget trials. MOABB loader can retrieve; NEMAR metadata reports 132 GB/GPL-3.0 while MOABB metadata reports CC0. | No local copy found. Resolve license/source and subset size before any download. Not required for S1. |
| Storage | Last ACCRE quota report returned: group storage at 24.0/25.5 TiB; user home 39.9/186.3 GiB. | Group headroom is finite. No bulk downloads or new environments were created. |

## 5. Publication boundary

Latest local ACM MM handoff/positioning at `codex/acmmm-mm11`, commit `feabb11d94665df8903b36aebc08f31af36dd19a`, says MM-2A.1 is partial and MM-2A.2 is blocked/not run. ACM MM centers independent encoder geometry, temporal observability/predictive views, pair efficiency, retrieval and functional transfer. ICML centers the causal *training protocol contrast* of time-locked fMRI supervision and EEG-only downstream task utility. Different primary estimands and endpoints remain defensible; shared modalities, encoders, or paired data do not establish separate novelty. Request a publication-scope decision if the methods or primary evidence converge.

## 6. Decision by category

1. **Technical verification — PARTIAL.** Skills match committed files; checkpoint checksum/size/env path pass; P0 cache and data manifests are present by metadata. Model production loading, data-array replay, and covariance-cache existence are not verified here.
2. **Model and dataset availability — PARTIAL/CONDITIONAL.** CBraMod checkpoint, LaBraM, and P0 feature/target metadata are available. ISRUC provenance is incomplete; Lee2019 is accessible through official metadata/loader but absent locally and has an unresolved license/size discrepancy.
3. **Scientific motivation — SUPPORTED AS A QUESTION.** Prior methods work says synchrony can matter when state varies; this supports testing, not assuming, a benefit.
4. **Novelty — HIGH RISK, UNRESOLVED.** Existing work already covers fMRI-assisted EEG-only performance, simultaneous and asynchronous supervision, structured targets, and correspondence shuffles. The narrower task-independent, matched, cross-task downstream estimand is not plainly closed by the reviewed abstracts/methods, but requires final full-method comparison.
5. **Publication overlap — CURRENTLY DISTINCT, ADJACENT.** ACM MM’s representation geometry/retrieval endpoint differs from ICML’s supervised EEG-only downstream endpoint. Stop and request scope review if that separation erodes.
6. **Recommended next experiment — S1 ONLY, CONDITIONAL REVIEW.** The verified P0 cached feature families allow a training-only CPU diagnostic without regenerating those caches. The full planned S1 includes covariance, whose cache is unverified; either identify a sealed cache or explicitly authorize the minimum training-only covariance extraction before S1. S1 only tests predictive BOLD information and cannot validate downstream transfer. Do not start S2/RQ2 or any model adaptation under this recommendation.

## 7. Verification scope and limits

Checks rerun for this S0R revision: latest-main worktree identity; exact file inventories and content comparison for installed skills; checkpoint checksum, size, and environment variable resolution; JSON parsing; source/manifest hashes and cache file counts; no signal-array or label-array reads; no model-weight loading; no development-target analysis; no locked-test access; no GPU, installation, or dataset download; `git diff --check`. Historical P0 manifests are evidence from their own approved runs, not newly repeated experiments. The S0R documentation does not supersede production model audits or authorize a new data read.

Primary literature/source links:

- [FRIST, arXiv:2609.12298](https://arxiv.org/abs/2609.12298)
- [Band2Net, arXiv:2611.01548](https://arxiv.org/abs/2611.01548) and [full HTML](https://arxiv.org/html/2611.01548)
- [When Is Simultaneous Recording Necessary?](https://doi.org/10.3389/fnins.2021.636424)
- [CMD-AD, MICCAI 2026](https://papers.miccai.org/miccai-2026/0175-Paper1174.html)
- [MCSP, Neural Networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC11802293/)
- [UniEFS, ICML 2026](https://proceedings.mlr.press/v306/li26gp.html)
- [MOABB Lee2019 ERP loader documentation](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Lee2019_ERP.html)
- [NEMAR Lee2019 ERP dataset/version and license](https://nemar.org/dataset/nm000323)
