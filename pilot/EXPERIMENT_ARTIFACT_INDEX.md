# Experiment findings and artifact index

This index collects the public research findings and identifies which execution artifacts are published. Reports distinguish paper results, faithful reproductions, authorized-split bridges, and matched-task comparisons. The five locked test participants remain inaccessible.

## Findings and public result artifacts

| Work | Findings and status | Public evidence |
|---|---|---|
| ICML S1 RQ1 predictability diagnostic | Training-only nested participant-grouped comparison across 12 participants/15 scans; covariance features extracted and independently verified; prespecified pretrained-feature increment screen failed; timing sensitivity observed for conventional and augmented models; scientific decision PAUSE before S2 | [S1 report](icml_privileged/S1_RQ1_REPORT.md), [sealed configuration](icml_privileged/S1_CONFIG_V1.json), [aggregate results](icml_privileged/S1_RESULTS_SUMMARY.json), [covariance provenance](icml_privileged/S1_COVARIANCE_PROVENANCE.json), [final verification test log](icml_privileged/S1_FINAL_VERIFICATION_TEST_LOG.txt), [audit receipt](icml_privileged/S1_AUDIT_RECEIPT.json), [execution receipt](icml_privileged/S1_EXECUTION_RECEIPT.json), [publication receipt](icml_privileged/S1_PUBLICATION_RECEIPT.json), and [tests](icml_privileged/S1_FINAL_VERIFICATION_TEST_LOG.txt), [repair ledger](icml_privileged/S1_REPAIR_LEDGER.md) |
| Earlier pilot comparisons | Four-person feasibility results, timing controls, and limitations | [ICME pilot report](ICME_PILOT_REPORT.md), [Round 2](ROUND2.md), [Round 3](ROUND3.md), [Round 4](ROUND4.md) |
| Dataset and P0 cohort audit | 21 permitted training/development scans verified; P0 random-CBraMod cache dispatch defect corrected; original v1 random result invalidated; corrected v2 metrics independently replayed | [Dataset QA](DATASET_QA_REPORT.md), [source review](P0_CODE_REVIEW.md), [P0 report](PRIMARY_COHORT_BASELINE_REPORT.md), [`p0/results`](p0/results/) |
| NeuroBOLT | Authorized four-person bridge and 12-person scaling diagnostic; exact paper split blocked by locked-partition policy; scaling is consistent with data scarcity but does not establish causality | [Four-person report](BASELINE_NEUROBOLT_REPORT.md), [scaling report](BASELINE_NEUROBOLT_SCALING_REPORT.md), [curve plots](neurobolt/) |
| UnEBOLT | Official architecture and training engine run on the authorized four-person split; native and release-direct target arms and matched controls reported separately; results are partial reproductions | [UnEBOLT report](BASELINE_UNEBOLT_REPORT.md), [implementation and safeguards](unebolt/) |
| CBraMod | Frozen, random, trained-head, pretrained fine-tuning, and random full-training arms; corrected aggregate curves, participant-paired differences, connectivity, and compute are reported | [CBraMod report](BASELINE_CBRAMOD_REPORT.md), [`cbramod/results`](cbramod/results/) |
| F0 baseline fidelity | Official-source audits, launch gates, production checkpoint loading, patched-code inventory, and completed F0.2 parity verification of the exact LaBraM feature family used by P0; historical unused `ctx16` cache identity remains unresolved | [F0 fidelity report](BASELINE_FIDELITY_AUDIT_REPORT.md), [F0.2 report](F0_2_LABRAM_CACHE_REPORT.md), [verified P0 registry](p0/results/verified-baseline-registry.json), [F0.2 repair ledger](audit/F0_2_REPAIR_LEDGER.md), [F0.2 aggregate replay evidence](audit/evidence/F0_2_LABRAM_REPLAY_EVIDENCE.json), [test log](audit/F0_TEST_LOG.txt), [F0.1 test log](audit/F0_1_TEST_LOG.md), [F0.1 repair ledger](audit/F0_1_REPAIR_LEDGER.md), [F0.1 GPU replay evidence](audit/evidence/F0_1_GPU_REPLAY_EVIDENCE.md) |

The P0 and CBraMod result directories contain machine-readable aggregate results and training curves. NeuroBOLT training curves are included as plots; UnEBOLT's complete 20-epoch train/validation/MSE curve values are tabulated in its report. The Stage C and Stage D reports preserve their tested comparisons and decision outcomes.

The machine-readable script inventory is the 843-file snapshot from the final F0.1 integrated audit, captured before this public evidence bundle was added. The subsequent source change affecting the replay classifier was included in that audit; the files added afterward are documentation and already-validated evidence exports.

## Private execution archive

At the time of this inventory, `.work/runs` held 1,220 files totaling 22,217,359,212 bytes (about 20.7 GiB). It includes derived EEG/BOLD arrays, feature caches, prediction arrays, checkpoints, scan-keyed metrics, manifests, and job logs. The dataset itself is not copied into GitHub.

The public record includes the aggregate scientific results, versioned configurations, source patches, regression tests, repair history, machine-readable F0 inventory and static test evidence, and sanitized LaBraM replay metrics. Raw scan arrays, participant/scan-keyed manifests, per-scan predictions, trained checkpoints, cache tensors, and logs with environment paths remain local under `.work` under the repository's data-access and provenance rules. No such private artifact was used as a GitHub upload.

The superseded P0 seal generator drafts `seal_correction_v5.py` through `seal_correction_v8.py` remain in the original local checkout. They embed private workspace paths and scan identifiers; the [P0 repair ledger](p0/REPAIR_LEDGER.md) records why they remain local and that the published v9 generator supersedes them. The five official model repositories are linked and revision-pinned in the reports; their cloned source trees are not duplicated in this repository.

## Reproduction and interpretation limits

- The original NeuroBOLT and UnEBOLT paper splits include scans that are locked here. Their public reports therefore label the executed results as authorized-split bridges or partial reproductions.
- NeuroBOLT's 12-participant diagnostic is a single seed/subset comparison on a reused development cohort, not a causal learning-curve estimate.
- UnEBOLT's native target transformation uses run statistics from each evaluated run; the release-direct arm has a different scale and is reported separately.
- The historical ROUND2 `ctx16` LaBraM cache does not match the exact current A6000 extractor replay within predeclared tolerance. Its checkpoint and source hashes were not recorded when produced. The failure and source-parity pass remain documented; the unused cache was not replaced. F0.2 separately replayed P0's Stage D pooled feature family from the pinned official checkpoint and found exact equality on all 21 allowed scans.
- Earlier result artifacts, including the invalid P0 v1 random-CBraMod output, are retained with explicit validity labels. Corrected results supersede only the affected result family.
