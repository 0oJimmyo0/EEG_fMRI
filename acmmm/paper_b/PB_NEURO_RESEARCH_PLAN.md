# Paper B | When does physiological evidence remain useful?

**ACM Multimedia 2027 · Method paper · Research plan v1 · 2027-01-01**

Decision record based on Paper B commit `5f6f220de9565fedf8f58c55cea4da8bdaf65fef`. This document sets the problem and test sequence. No new results, dataset access or final algorithm are implied. Each experiment gets a separate pre-outcome protocol.

## Claim to earn

At the end of each 30-second epoch, predict W, N1, N2, N3 or REM once for an unseen participant. Given current physiological measurements, can a model learn **which modality's history to retain** and respond to stage changes better than a model with one shared retention decision?

A useful system should suppress isolated mistakes without simply repeating the preceding stage. A modality can be confidently predictive of the previous state yet redundant or misleading now. Test that distinction using actual recordings. The target is expert-scored stage, with uncertainty around boundaries. Interpret effects as predictive evidence, without inferring physiological causation.

## Four datasets, four tests

| Cohort and release | Planned use | What it tests |
|---|---|---|
| [HMC 1.1](https://physionet.org/content/hmc-sleep-staging/1.1/) · 151 recordings | Develop on EEG, EOG, chin EMG and ECG. Preserve 90 train, 20 validation, 20 previously explored development and 21 sealed. | Is history useful beyond the current epoch and a persistence model? |
| [PhysioNet 2018 / MGH 1.0.0](https://physionet.org/content/challenge-2018/1.0.0/) · 994 public training records | Large independent replication using the same modality families. Use sleep-stage annotations in .arousal, exclude undefined targets. Leave challenge test data untouched. | Does the locked algorithm scale to another institution and acquisition system? |
| [CAP Sleep 1.0.0](https://physionet.org/content/capslpdb/1.0.0/) · 108 recordings | Clinical diversity in Parma. Use macrostructure annotations and audit channel availability per record. Exclude CAP events and diagnoses from inputs. | Does the method work amid heterogeneous sleep disorders and montages? |
| [Sleep-EDF Expanded 1.0.0](https://physionet.org/content/sleep-edfx/1.0.0/) · 197 recordings | Reduced montage using EEG and EOG. Report Sleep Cassette (153) and Telemetry (44) separately within one dataset. No ECG. Cassette EMG is a 1 Hz envelope. | Does the same retention principle survive fewer modalities and a different scoring convention? |

These are published counts, pending local eligibility checks. Count repeated nights once for participant splitting and uncertainty. Freeze subject identities, study strata, eligibility, units, reference derivations, epoch alignment and channel mappings before outcomes. Map R&K S3/S4 to N3, document scoring differences and exclude movement/unknown targets. Avoid label-defined sleep cropping. Missing labels alone must never trigger an observable model reset. Reset at new recordings and actual signal discontinuities. Keep contiguous unlabeled signal as context only where available. Report coverage, exclusions and effective sample sizes.

Use the full eligible cohort per study. For external within-cohort replication, predeclare participant-disjoint folds for CAP and Sleep-EDF and a fixed train/validation/test split for MGH. Keep the method and tuning budget fixed. Compare EEG+EOG on all four and expanded montages where available. A separate frozen-source HMC → MGH test requires an agreed common montage and no target fitting. Distinguish it from within-cohort retraining. No four-modality generalization claim from Sleep-EDF. EEG–fMRI remains optional.

## Work sequence

| Stage | Action and deliverable |
|---|---|
| 0 | Verify the HMC allowlist, raw receipts, cache, timestamps, preprocessing and checkpoints. Map CMJ, WEAR and ICME reuse briefly. Only HMC dependencies can block 1A. |
| 1A | Run the full nonsealed HMC comparison below immediately after readiness and a pushed freeze. Return effects, uncertainty, failure cases and resource usage. |
| 1B | Test individual modalities and history lengths 0, 1, 2, 4, 8, 16, 32 epochs. Add causal GRU/TCN, attention and duration-aware filtering. Audit external dataset manifests and storage separately before authorized acquisition. |
| 2 | Review closest full texts and public code against the observed failure modes. Specify the proposed learning objective and strongest competing explanation. |
| 3 | Iterate on the method on HMC. Test cross-fitted utility supervision against direct NLL, confidence gating and matched-capacity shared memory. Confirm on a second encoder or end-to-end training. |
| 4 | Freeze the method and external protocols. Replicate on MGH, CAP and Sleep-EDF. Report all cohorts, negative results, costs and transfer separately. |
| 5 | After independent verification and explicit authorization, evaluate HMC final once. Publish claim-to-experiment mapping, reproducible protocols and limitations. |

## 1A | First real-data experiment

Use [CMJ-0B](cmj0b/CMJ_0B_FINAL_REPORT.md) cache and all three frozen checkpoints (2027, 2028, 2029). Verify eval-mode epoch-local outputs, source-only normalization and exact channel order. Extract four 128-D branch vectors and fused logits once per checkpoint. These are jointly trained features. Source features are in-sample and validation informed checkpoint selection. Treat this as an exploratory comparison on learned representations. Train probes on 90, select on 20 validation, evaluate all 20 development participants after selection. Never access the 21 final subjects.

**Inputs.** Standardize branch vectors using source statistics only. For each modality form two past-only means over lags 1–2 and 3–8 (up to four minutes). Use only available contiguous epochs. Supply identical counts and masks to all temporal arms, zero unavailable summaries and fall back to current features at cold start. Keep the same evaluation rows. No history from another participant, current labels, past true labels, future samples, full-night statistics, block adaptation or retroactive revision.

| Arm | Purpose |
|---|---|
| Legacy frozen fusion | Check source-only prediction parity on matched rows |
| E / C | Current EEG branch only / all current branches with learned readout |
| P | C with causal probability EMA, validation-select current weight from 0.25, 0.5, 0.75, 1 |
| H | C plus historical EEG only |
| F | C plus all historical summaries with fixed unit weights |
| S | C plus one learned retention weight per lag band shared across modalities |
| M | C plus one learned retention weight per modality and band |

Use the same small readout family throughout. For F/S/M concatenate current vectors and weighted summaries into the same classifier. For S/M use one identical gate network seeing current vectors, candidate summaries and availability. Produce eight sigmoid weights. S averages across modalities within each band before applying the weights. M keeps them separate. This isolates the sharing constraint with identical parameter count and input access. Verify S weights are tied and M gradients can differ. Train directly by cross-entropy, identical budgets, five paired seeds [42, 1027, 3407, 67, 666] per checkpoint. This gate is a diagnostic prototype. Learned weights alone do not measure utility.

**Readout.** Primary contrast M−S on participant-mean macro-F1 using the [legacy definition](cmj0b/metrics.py). Also show fixed-five F1, NLL, per-stage F1, and paired M−F, M−P, M−H, F−C and C−E. Average paired effects over seeds and checkpoints within participant before participant bootstrap (95% intervals). Show individual effects and seed spread. Never count epochs or seeds as independent subjects.

Separate first epochs after true stage changes from stable interiors for evaluation only. Report exact transition recall, false changes per hour, one-to-one onset matches within one epoch with correct destination, signed delay and missed events, plus recall of one- and two-epoch runs. Exclude ambiguous boundaries across label gaps from event denominators. Report counts. Evaluate the accuracy versus stability trade-off, including sensitivity to matching false-change rates on validation.

## How results change the method

- If M improves over S and simple persistence controls without losing short stages, prioritize modality-specific retention and check which bands drive gains.
- If F improves over C but M resembles S, investigate gate optimization, redundancy and per-epoch predictability of benefit. Compare static modality weights and a stronger shared temporal model.
- If P explains the gain, test duration-aware filtering and isolate residual evidence around transitions. A smoothing gain alone supports no modality-specific claim.
- If history adds little, check representation bottlenecks with independently trained encoders, longer context and cardiac features before revising the hypothesis. A null 1A result bounds this prototype only.
- If effects reverse by cohort, report heterogeneity and narrow the claim. Four datasets cannot substitute for a convincing matched comparison.

For later explicit supervision, compare held-out log scores with and without candidate history under matched training and context. Use participant cross-fitting through preprocessing, encoders and heads. Exclude the candidate from all indirect context paths. Test whether observable features predict held-out gains. Distinguish realized model-dependent log-score changes from intrinsic information. Compare against direct training, confidence, static retention and a competitive causal sequence model. Verify closest published competitors before claiming novelty.

## Execution and evidence

Use real cohorts for scientific comparisons. Synthetic fixtures are for correctness only. Preserve earlier outputs, negative findings and sealed splits. Commit and push protocol, implementation and verifier before fitting or scoring. For 1A independently replay selected predictions, chronology, prefix invariance and paired metrics. At definitive milestones use independent artifact reconstruction and genuine mutation tests. Record hashes, split counts, resources, latency and peak memory. Keep private data and identifiers outside Git. The research team decides claims and redesign. ACCRE implements and audits each authorized stage.
