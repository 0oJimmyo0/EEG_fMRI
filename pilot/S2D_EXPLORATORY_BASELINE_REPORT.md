# S2D — Exploratory downstream baseline execution

**Status: PARTIAL EXECUTION; no completed downstream baseline metrics.** This closeout preserves the approved S2D exceptions and all S0–S2C evidence. S1's negative result is unchanged. No S3 work was started, and locked test participants were not opened.

**Historical snapshot note (Dec 15, 2026):** The status above records the initial S2D closeout before the separately approved final classifier-only continuation. That continuation completed all 20 candidates with convergence limitations; see the [S2D-FIT completion report](S2D_FIT_COMPLETION_REPORT.md) and [public aggregate results](icml_privileged/s2/S2D_FIT_AGGREGATE_RESULTS.json). The original failure, cancellation, ERP smoke gate, and S0–S2C evidence remain unchanged.

## Decision summary

| Area | Result |
|---|---|
| ISRUC cache QA | Training-only anomaly checks found no prespecified gross signal flags. The historical cache remains source-, units-, channel-semantics- and label-alignment-unverified. Results are eligible only for exploratory cache-derived use. |
| CBraMod features | Frozen pretrained and independently initialized random representations were extracted on authorized train/validation epochs using the pinned official encoder path. The corrected feature receipt validates all feature arrays and split-aligned labels/groups. |
| ISRUC conventional features | The sealed V2 band-power and covariance features were computed for train and validation roles. |
| ISRUC classifiers | **Incomplete.** One fit reached validation aggregation and exposed a `val`/`validation` role-name defect. The defect was fixed and regression-tested. A later corrected launch passed preflight but was canceled before a completed baseline matrix or metrics were produced. No classifier metrics are accepted. |
| ERP CORE P3 | **Stopped at the authorized smoke gate.** The prespecified no-ICA rejection pipeline retained 28.5% of eligible correct-response trials in its existing training-only smoke sample, below its frozen retention criterion. No further participant files were acquired and no ERP classifier was fit. |
| Scientific conclusion | No evidence about downstream utility or S3 is produced by S2D. The data/model path is partly executable, but the requested matched baseline matrix is not complete. **PAUSE for review.** |

## Frozen scope and provenance

The immutable execution contract is `icml_privileged/s2/S2D_EXCEPTION_CONFIG.json`; the ISRUC classifier contract is `icml_privileged/s2/S2D_ISRUC_CLASSIFICATION_CONFIG_V2.json`. The latter supersedes V1 because V1 specified untransformed band power contrary to the parent plan. V1 artifacts are preserved and invalidated; V1 validation metrics were not inspected.

ISRUC access was limited to the existing historical 70 training and 15 validation participants. The 15 historical test participants remained inaccessible. The pinned CBraMod source is `b9e961003214326972c567eff390e75b0287e32a`; checkpoint SHA-256 is `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`. Strict loading, parameter equality and the S2B downstream `proj_out = Identity` representation path were reused. The checkpoint and participant-derived arrays remain local.

The experiment uses the author loader's `seq/100` convention exactly once. The six stored channels are treated as ordered positions; their derivations and physical units are not established. The readout pools native CBraMod tokens within six ordered five-second bins, averaging over channel and patch dimensions to 1,200 features. This is a project-specific frozen linear-probe representation, not the authors' complete ISRUC classifier.

## ISRUC execution

The preserved split has 70 training, 15 validation and 15 locked-test participants. The authorized arrays contain 60,340 training and 14,760 validation epochs. Exact filename pairing, role counts, finite values, label IDs and checksums were inherited from the S2C QA. The training-only S2D anomaly audit checked ranges, flat channels, saturation, spectra and gross label-associated patterns and did not flag substantial corruption. Those checks do not establish source lineage, true units, channel identity or EEG-label alignment.

The corrected-v2 CBraMod feature manifest records 60,340 pretrained and random training embeddings and 14,760 validation embeddings, with aligned labels and participant groups. Feature dimension is 1,200. The reconciler hashed every output and checked finite values, dimensions, frozen split membership and exact role-aligned label/group arrays. A later corrected-v3 execution receipt records a measured native-forward maximum absolute difference of 0.0; all eight train/validation pretrained, random, label and group arrays in that receipt match the reconciled corrected-v2 arrays byte-for-byte. The original corrected-v2 receipt still lacks its own numeric parity value; the later matching execution record supplies it without modifying that historical receipt.

The conventional V2 extractor created 30-dimensional log band-power features and 21-dimensional Ledoit–Wolf log-covariance features for the same samples. The V2 transform is `log10(max(integrated_power, 1e-12))`, with the prespecified inclusive band endpoints. Standardization and classifier fitting were configured to use training participants only; validation participants were reserved for the frozen C-selection rule.

### Classifier attempt and repair

The production launcher verified model/checkpoint identity, feature hashes and shapes, source/split/configuration binding, train/validation counts, locked-test denial, and the full synthetic suite. The first real-data candidate fit then failed during metric aggregation: the frozen split calls the validation role `val`, while the scorer filtered for `validation`. It failed before predictions or metrics were saved. The failed log and receipt are preserved privately and are not accepted as results.

A regression test reproduced the role mismatch with 15 synthetic validation groups and perfect predictions. The scorer was corrected to accept both frozen spellings. A static audit also found that the strengthened fit gate required the exact extraction receipt but the launcher did not pass it; the launcher was corrected and its source test now checks that binding. The fresh S2D regression suite passed **57 tests**. The latest corrected real-data launch passed preflight, but was canceled after 108 wall-clock seconds (216 allocated CPU-seconds) to preserve the aggregate CPU cap; its private receipt remains `PREFLIGHT_PASS_EXECUTION_PENDING`, and its output directory contains no accepted classifier result. We stopped without changing the model, solver, search grid, labels or protocol. There is no ISRUC validation score, confusion matrix or participant-level result in this report.

| Planned ISRUC arm | Status | Accepted validation metrics |
|---|---|---|
| Frozen pretrained CBraMod | Feature extraction complete; classifier matrix incomplete | None |
| Frozen random CBraMod | Feature extraction complete; classifier matrix incomplete | None |
| Band power | Conventional features complete; classifier matrix incomplete | None |
| Covariance | Conventional features complete; classifier matrix incomplete | None |
| Band power + covariance | Conventional features complete; classifier matrix incomplete | None |

## ERP CORE P3 execution

The existing training-only smoke artifact and the previously frozen 24/8/8 train/validation/locked-test assignment were reused. No remaining participant files were acquired. Test-role files were not retrieved or opened. Local research follows the more restrictive CC BY-SA 4.0 terms in the source metadata; original recordings and derived participant data are not redistributed.

The existing smoke used the versioned, no-ICA task-specific pipeline: one display-delay correction, P9/P10 average reference, ordered 28 scalp channels, 0.1-Hz high-pass, antialiased 1024-to-200-Hz resampling, a half-open 200-sample −200-to-800-ms epoch, baseline correction, correct-response inclusion and the frozen amplitude/flatness/EOG rejection criteria. It is an adaptation and does not reproduce the author's ICA pipeline. The smoke retained 28.5% of eligible trials, below the frozen pilot retention gate, so the remaining raw acquisitions, feature extraction, xDAWN/LDA, pretrained/random CBraMod and EOG-only nuisance baseline were not run. Detailed participant- and class-level rejection counts remain in the private smoke record.

The low retention is a pipeline feasibility result, not a model performance result. The task can also contain response-related and ocular signals; even a future classifier result would not by itself establish purely neural ERP information.

## Verification and audit

- Full suite: **57 tests passed** in a fresh run on December 14, 2026. The tests cover allowlists, locked-test denial, preprocessing, cache identity, model-feature gates, the V2 spectral transform, numerical metrics and the corrected participant-role aggregation.
- The role-name regression failed before the correction and passed after it. The complete suite also passed after the correction.
- The failed real-data attempt is invalidated for metrics; its raw outputs were not overwritten. The complete corrected classifier run remains unexecuted.
- Model initialization and feature extraction used the pinned official repository/checkpoint contract. No architecture or training modification was made.
- The runtime was the existing project Python 3.11.5 environment. Its recorded package origins are mixed: NumPy/SciPy are in the project environment, while scikit-learn, PyTorch and threadpoolctl resolve through the existing `labram-accre` environment wiring. No packages or environments were changed in S2D; this is not described as a fully isolated environment.
- No GPU training occurred. A6000 allocation was used for frozen feature extraction/profile jobs only.

## Resource use

Fresh Slurm accounting for all S2D jobs gives **5,548 allocated CPU-seconds (1.541 CPU-hours)** and **4,447 elapsed job-seconds**. S2C used one 8-CPU job for 61 seconds (488 allocated CPU-seconds). The S2C+S2D total is **6,036 allocated CPU-seconds (1.677 of the 2.000 aggregate CPU-hour cap)** and 4,508 elapsed job-seconds (1.253 hours); the latter is informational. This leaves **1,164 allocated CPU-seconds (0.323 CPU-hours)** under the authorized cap. The role-mismatch fit attempt used 1,574 allocated CPU-seconds before it failed during validation aggregation; the latest corrected launch used 216 allocated CPU-seconds before cancellation. The complete five-arm/four-C classifier matrix remains unexecuted, and the remaining cap is insufficient for a defensible complete run based on observed fit runtime. Local test processes are not Slurm allocations. Fit jobs were billed at two CPUs each despite requesting one, so future CPU estimates must use allocated rather than requested CPU counts.

S2D Slurm records account for **0.525 aggregate A6000 GPU-hours**, including failed and cancelled profile/extraction allocations. This is below the two-hour cap. No new raw data were acquired in S2D. The S2C/S2D local output trees total **2,703,954,841 bytes** (about 2.52 GiB), below the 10-GiB additional-storage limit. Exact participant-derived cache hashes, file paths and logs remain private.

## Limitations and next decision

1. No downstream baseline metric was completed, so S2D cannot establish which model performs best or whether pretrained CBraMod helps.
2. ISRUC is a historical cache with unresolved raw-source, physical-unit, channel-semantic and label-alignment provenance; any completed result must remain exploratory.
3. ERP CORE is blocked at the prespecified trial-retention smoke gate. The complete author ICA/artifact pipeline was intentionally not reproduced.
4. Runtime package origins are mixed and should be made explicit in any future execution receipt.
5. The 15 locked ISRUC test and eight locked ERP participants remain inaccessible; no S3 adaptation was run.

**Technical decision:** the feature pipelines and corrected scorer tests pass, but the end-to-end baseline matrix is incomplete. **Scientific decision:** no S2D hypothesis was evaluated. **Feasibility decision:** ISRUC features are available for exploratory analysis, but the frozen classifier matrix did not fit within the remaining authorized CPU allocation; ERP P3 did not pass its smoke gate.

The latest main-branch [S2D classifier-completion review](ICML_S2D_FIT_COMPLETION_REVIEW.md) proposes one classifier-only continuation: up to 10 additional allocated CPU-core-hours and 10 additional aggregate elapsed job-hours, no GPU, no new data, and exactly the frozen 20 candidates. This is a proposal requiring explicit researcher authorization; it was not part of the executed scope. **Recommended next action:** PAUSE for review. Do not infer a result from the failed or canceled run, and do not begin S3.

## Public artifacts

The public code/configuration and aggregate audit summary are listed in `EXPERIMENT_ARTIFACT_INDEX.md`. The detailed raw ERP smoke counts, participant-keyed metrics (none generated for ISRUC), data/cache manifests and Slurm logs remain under `.work`.
