# ICME 2027 pilot

## Four-participant screening result

The minimum frozen-encoder experiment changed the working hypothesis. Harmonization improved BOLD prediction for both pretrained and random encoders. It reduced the LaBraM pretraining advantage and left the CBraMod advantage essentially unchanged under the primary selection rule. A general claim that input harmonization preferentially helps pretrained encoders is unsupported by these development results.

| Backbone | Pretrained minus random, release | Pretrained minus random, centered 1–45 Hz | Pretraining-by-preprocessing interaction | Development participants with the interaction in the direction of the mean |
| --- | ---: | ---: | ---: | ---: |
| LaBraM | +0.029 | −0.013 | −0.042 | 5/5 |
| CBraMod | +0.070 | +0.071 | +0.001 | 3/5 |

LaBraM correlation improved by 0.047 with harmonization, while random LaBraM improved by 0.089. The interaction's descriptive participant-clustered 95% interval was [−0.062, −0.021]. Participant SD was 0.026 and calibration-draw SD was 0.052. CBraMod improved by 0.063 with harmonization, and random CBraMod improved by 0.062. Its descriptive interaction interval was [−0.055, +0.045], with participant SD 0.065 and draw SD 0.010. The resampling held the three draws together within each participant and averaged seeds before participant comparisons. The independent unit is the participant. These are descriptive intervals from five previously studied development participants.

The practical reference was four-bin band power at r = 0.249 with centered 1–45 Hz EEG. Frozen pretrained CBraMod reached 0.275 with lower squared error on the same windows and targets. Its improvement over matched random features was positive in 5/5 development participants under both preprocessing conditions. Its harmonized improvement over band power was positive in 4/5, with a descriptive interval of [−0.007, +0.074]. The strongest band-power and contextual results exceeded all six timing controls. Release-direct results alone would have ranked band power ahead of both pretrained encoders.

R²-selected readouts retained a CBraMod advantage over random features of +0.053 and +0.074 in ROI correlation for release and harmonized data, respectively. R² selection improved harmonized LaBraM’s squared error and shifted its interaction to −0.011. The primary protocol selected a weakly regularized LaBraM fit in one calibration draw, which contributed to its negative evaluation R². This sensitivity matters for a paper that claims practical prediction performance.

The exact split, checksums, selection protocol and replay are specified in the [pilot protocol](ICME_PILOT_PROTOCOL.md). Grouped selection uses the four calibration participants and no extra paired selection participants. Target coverage across the three draws was 79.38, 99.23 and 119.07 minutes after history trimming. The five development participants supplied 119.07 minutes of evaluation target coverage. The five locked participants and eight scans remained inaccessible to the pipeline.

## Independent dataset feasibility

[NATVIEW](https://www.nature.com/articles/s41597-023-02458-8) has 22 released participants with an eyes-open, fixation-rest recording of about ten minutes per session. The scanner TR is 2.1 s and the original acquisition recorded volume triggers on the EEG clock. The 64-channel cap includes 61 scalp signals, EOG and ECG. Eye tracking, cardiac and respiratory measurements are available. The NKI cohort is distinct from the VU recruitment cohort. Any overlap with EEG foundation-model pretraining remains unverified. Eyes-open rest introduces a condition difference from the primary eyes-closed cohort. [Release and access information](https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html)

The official archive offers cleaned and raw releases, and the authors publish EEG/fMRI processing scripts. A separate derivative release demonstrates a synchronized NeuroBOLT-compatible path on a checkerboard run using cleaned 250 Hz EEG, BOLD in MNI space, motion files and DiFuMo-64 targets. Verify actual rest-run eligibility, common scalp labels and order, trigger counts, timing, ROI order, normalization, and usable motion and physiology covariates before calling this a replication cohort. Stage one to three explicitly authorized rest runs if a later decision permits it. Use compact cache products and budget disk from the selected derivative object sizes. No signal files were downloaded for this feasibility assessment. [Author preprocessing](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI), [NEMAR v1.0.0](https://www.nemar.org/dataset/nm000254), [Derivative metadata](https://huggingface.co/datasets/Yvhang009/eeg-fmri-natview-derived)

The backup ds002739 contains preprocessed fMRI and cleaned EEG for 24 people and 48 perceptual decision runs. NeuroSync-Bench uses shared stimulus onsets for the clock offset because volume triggers are unavailable. It reports no usable anatomical image or confound regression for these released volumes. The data could support task-domain transfer using timing code if released, with a protocol distinct from resting-state replication. [OpenNeuro dataset](https://openneuro.org/datasets/ds002739), [NeuroSync-Bench processing appendix](https://arxiv.org/html/2612.10634v1)

The public INDI object inventory contained 40 rest EEG derivatives and 40 corresponding unsmoothed, temporally unfiltered, no-global-signal-regression MNI BOLD files. The EEG objects total 1.34 GiB and this BOLD variant totals 3.14 GiB, or about 115 MiB per run together, excluding any temporary files and optional variants. The inventory also contains per-run event tables, motion/CompCor regressors, and 100/200/400-parcel Schaefer products. Use the mapped MNI volumes for DiFuMo-64 comparability. Inventory counts are upper bounds on eligible aligned recording pairs until run-level QC. [INDI preprocessed data release](https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html)

## Two-view robustness on LaBraM

The optional CPU experiment used release-direct as the reference input and centered 1–45 Hz as the alternate input. Every transform was fit on calibration reference features inside each split. The difference penalty retained feature offsets, and the intercept was fit separately from the penalty. The synthetic check confirmed that zero penalty recovers ordinary ridge and that equally weighted stacked-view least squares is equivalent to training on averaged views with an implicit consistency penalty of 0.25 in this convention. The comparison used a single feature block.

| Calibration-selected method | Reference r | Alternate r | Worst view r | Reference R² | Alternate R² | Reference RMSE | Alternate RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary ridge | 0.187 | 0.208 | 0.172 | −0.006 | −0.139 | 0.999 | 1.062 |
| Averaged-view training | 0.190 | 0.258 | 0.189 | 0.014 | 0.027 | 0.990 | 0.983 |
| Stacked-view training | 0.182 | 0.226 | 0.175 | −0.069 | −0.039 | 1.028 | 1.014 |
| Consistency ridge | 0.229 | 0.247 | 0.219 | 0.037 | 0.042 | 0.978 | 0.975 |

The worst-view improvement over the strongest conventional control was +0.030 and directionally positive in all five development participants. With R² selection, consistency ridge scored 0.222 worst-view correlation versus 0.197 for stacked views, with improvement in 4/5 participants. Both views together at inference gave 0.248 with consistency ridge and 0.246 with averaged-view training under correlation selection. The penalty selected the largest tested value in all draws. This supports a limited robustness follow-up claim if independently confirmed, with direct harmonized CBraMod and band power as practical references.

## Supervised baseline fidelity

| Comparator | Reference recipe | Pilot treatment | Remaining evidence |
| --- | --- | --- | --- |
| Official NeuroBOLT | Generic LaBraM initializes the spatial-temporal branch. The official multiscale spectral branch and scalar head train end-to-end. Code uses 0.5 Hz EEG high-pass, epoch centering, µV/100 input and BOLD low-pass at 0.15 Hz followed by run-centered 95th-percentile absolute scaling. | Official model class and generic checkpoint. Preserved EEG processing. Shared release BOLD targets, two model families, one exact Thalamus target and one historical draw. Fixed short AdamW and cosine schedule. | Reproduce paper hyperparameters and matched representative targets. The paper lists 30 epochs, five warmup epochs, AdamW betas (0.9, 0.99), 0.65 layer decay and intersubject batch 64. Released defaults use 20 epochs and leave betas unspecified. |
| Supervised LaBraM | The pretrained backbone can be fine-tuned for a downstream readout. | Generic initialization and task-specific head on mean patch tokens. Same four people, target, sample indices and fixed short schedule as the official model. | Include equal-budget tuning and an explicitly scoped matched multi-output baseline. |
| Frozen LaBraM and band power | Internal controls using 16 seconds of EEG. | Native contextual four-bin pooling or four-bin spectral features and grouped-selected ridge on the same Thalamus samples and upstream-style input. | Retain the 64-target internal controls for the distinct main experiment. |
| UnEBOLT | Joint ROI time series and derived connectivity at 64, 128 or 256 targets. | Code audited, no training run. The release describes using generic LaBraM initialization and its own scan split. | Candidate joint-output comparator with a guarded data loader, fixed output definition and authorization for the final protocol. |
| MARBLE | Joint 64-output alternative using temporal Mamba and ROI queries. | Code audited, no training run. Repository includes DiFuMo maps and training scripts. | Pin a project-local Mamba dependency stack, check architecture flags and train on a permitted matched split. Checkpoint release is pending. |

The release BOLD scale and the paper-normalized BOLD scale define different targets. Run-wise normalization in the paper cannot be fitted using held-out BOLD and then presented as deployable prediction in release units. The feasibility run uses the same fixed release targets for all models and keeps its single-ROI metrics separate. The upstream training entry point can load and score test scans, so the feasibility runner directly imports the model and supplies only guarded data. No task-trained NeuroBOLT weights were used. [Official paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/29c294ddc628c94cd2c636383ef106c1-Paper-Conference.pdf), [Pinned NeuroBOLT code](https://github.com/soupeeli/NeuroBOLT/tree/b51b966516a9b0c0a87e6ee6a7b997101a443394)

Both smoke models passed finite-gradient, backbone-parameter update, deterministic repeated evaluation and full-calibration MSE checks. The runs used four epochs and batch size 16. NeuroBOLT reduced calibration MSE from 0.992 to 0.801. Fine-tuned LaBraM reduced it from 1.300 to 0.308. An initial launch exposed an undeclared spectral attention dependency, which was installed in a private pilot-local target. A second launch exposed the official model's intentionally frozen integer channel tensor. The wrapper now leaves its trainability intact. The initial two-epoch run passed gradient checks and did not pass the combined update and loss-reduction check based on the first contiguous calibration segment. The final feasibility check used mean MSE over the entire calibration set and no development feedback to select a checkpoint.

| Thalamus only | Pearson r | Evaluation R² | Calibration-mean skill | RMSE | Trainable parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official NeuroBOLT | 0.280 | 0.055 | 0.055 | 0.970 | 7,906,985 |
| Fine-tuned LaBraM | 0.253 | −0.018 | −0.017 | 1.007 | 5,820,137 |
| Band power + ridge | 0.266 | 0.047 | 0.047 | 0.975 | 521 |
| Frozen LaBraM + ridge | 0.254 | 0.065 | 0.065 | 0.965 | 801 |
| Weighted fusion + ridge | 0.276 | 0.058 | 0.058 | 0.969 | 1,321 |

## Filtering versus centering

In the LaBraM-only factorial, epoch centering improved pretrained r from 0.187 to 0.201 and random r from 0.157 to 0.189. Filtering alone scored 0.234 with pretrained weights and 0.247 with random weights, effectively matching the jointly centered-and-filtered condition (0.234 and 0.247). R²-based calibration selection supports the same ordering of preprocessing gains. Adding the upstream-style 0.5 Hz high-pass plus epoch centering provided an intermediate pretrained reference (r = 0.218). Band-power changes were small because its spectral estimate already detrends each segment. In this dataset, most of the benefit came from the 1–45 Hz filter and extended to random features.

## Joint 64-ROI results

The table uses calibration-only correlation selection. Random-feature rows average the three fixed initializations. The last column is the highest mean ROI correlation among all six timing controls. The SD ratio is prediction divided by target standard deviation. Bias is in released BOLD units. The calibration-mean skill score uses the paired calibration target mean as the reference. The table omits single-ROI results.

| Representation | Initialization | Input | Dim. / rank | Readout parameters | ROI r | R² eval. | Cal. skill | RMSE | SD ratio | Bias | AUROC / R@1 | Best timing r |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Band power | Fixed | Release-direct | 520 / 19.6 | 33,344 | 0.244 | 0.027 | 0.027 | 0.983 | 0.170 | −0.023 | 0.564 / 0.075 | 0.063 |
| Band power | Fixed | Centering only | 520 / 19.6 | 33,344 | 0.244 | 0.027 | 0.027 | 0.983 | 0.170 | −0.023 | 0.564 / 0.075 | 0.063 |
| Band power | Fixed | 1–45 Hz only | 520 / 19.1 | 33,344 | 0.249 | 0.025 | 0.025 | 0.984 | 0.125 | −0.063 | 0.562 / 0.075 | 0.065 |
| Band power | Fixed | Centered 1–45 Hz | 520 / 19.1 | 33,344 | 0.249 | 0.025 | 0.025 | 0.984 | 0.125 | −0.063 | 0.562 / 0.075 | 0.065 |
| Band power | Fixed | 0.5 Hz + centering | 520 / 19.5 | 33,344 | 0.248 | 0.025 | 0.025 | 0.984 | 0.125 | −0.063 | 0.562 / 0.076 | 0.066 |
| LaBraM | Pretrained | Release-direct | 800 / 101.9 | 51,264 | 0.187 | −0.006 | −0.006 | 0.999 | 0.239 | 0.085 | 0.538 / 0.068 | 0.028 |
| LaBraM | Frozen random (3 seeds) | Release-direct | 800 / 100.1 | 51,264 | 0.157 | 0.012 | 0.013 | 0.990 | 0.190 | 0.015 | 0.544 / 0.069 | 0.027 |
| LaBraM | Pretrained | Centering only | 800 / 111.5 | 51,264 | 0.201 | 0.016 | 0.016 | 0.989 | 0.200 | 0.074 | 0.543 / 0.069 | 0.031 |
| LaBraM | Frozen random (3 seeds) | Centering only | 800 / 152.0 | 51,264 | 0.189 | 0.026 | 0.026 | 0.983 | 0.129 | −0.015 | 0.551 / 0.074 | 0.027 |
| LaBraM | Pretrained | 1–45 Hz only | 800 / 107.8 | 51,264 | 0.234 | −0.173 | −0.173 | 1.073 | 0.231 | 0.088 | 0.556 / 0.071 | 0.059 |
| LaBraM | Frozen random (3 seeds) | 1–45 Hz only | 800 / 230.0 | 51,264 | 0.247 | 0.007 | 0.007 | 0.993 | 0.013 | −0.010 | 0.541 / 0.072 | 0.045 |
| LaBraM | Pretrained | Centered 1–45 Hz | 800 / 107.8 | 51,264 | 0.234 | −0.172 | −0.171 | 1.073 | 0.231 | 0.087 | 0.556 / 0.071 | 0.060 |
| LaBraM | Frozen random (3 seeds) | Centered 1–45 Hz | 800 / 230.0 | 51,264 | 0.247 | 0.007 | 0.007 | 0.993 | 0.013 | −0.010 | 0.541 / 0.072 | 0.045 |
| LaBraM | Pretrained | 0.5 Hz + centering | 800 / 110.3 | 51,264 | 0.218 | 0.013 | 0.014 | 0.990 | 0.155 | 0.044 | 0.547 / 0.071 | 0.030 |
| CBraMod | Pretrained | Release-direct | 800 / 47.6 | 51,264 | 0.212 | −0.001 | −0.001 | 0.997 | 0.323 | 0.039 | 0.553 / 0.075 | 0.025 |
| CBraMod | Frozen random (3 seeds) | Release-direct | 800 / 40.9 | 51,264 | 0.143 | −0.040 | −0.040 | 1.016 | 0.283 | 0.055 | 0.551 / 0.072 | 0.011 |
| CBraMod | Pretrained | Centered 1–45 Hz | 800 / 71.2 | 51,264 | 0.275 | 0.031 | 0.031 | 0.981 | 0.060 | −0.010 | 0.565 / 0.080 | 0.097 |
| CBraMod | Frozen random (3 seeds) | Centered 1–45 Hz | 800 / 85.3 | 51,264 | 0.205 | 0.029 | 0.029 | 0.982 | 0.115 | −0.030 | 0.543 / 0.072 | 0.027 |

With R² selection, harmonized CBraMod had r = 0.280, evaluation R² = 0.061 and RMSE = 0.966. Harmonized LaBraM had r = 0.260, evaluation R² = 0.055 and RMSE = 0.969. Harmonized band power had r = 0.253, evaluation R² = 0.023 and RMSE = 0.985. For the interaction itself, the SD across random initializations was 0.030 for LaBraM and 0.028 for CBraMod. All seeds agreed on the negative LaBraM interaction. CBraMod's interaction changed sign across seeds.

The strongest aligned CBraMod score of 0.275 exceeded its strongest timing control (0.097), and the strongest aligned band power score of 0.249 exceeded its strongest timing control (0.065). Timing checks bound specificity at the tested offsets. The primary release did not provide audited motion and physiological covariates sufficient for a nuisance-only control, so specificity against such shared signals remains open.

## Compute and verification

The accounting records 12 minutes 42 seconds of aggregate A6000 allocation (0.212 GPU-hours), including the three unsuccessful supervised attempts. LaBraM extraction used 5 minutes 43 seconds across primary and factorial jobs, and CBraMod used 2 minutes 21 seconds. These are shared extraction times across conditions and seeds. Spectral references, readouts, historical replay, statistics and consistency fitting ran on CPU. The contextual readouts fit 51,264 coefficients including intercepts. Spectral readouts fit 33,344. Each frozen feature encoder used 5.82M LaBraM or 4.88M CBraMod parameters in addition to the fitted readout.

The successful supervised jobs measured approximately 70 seconds for four NeuroBOLT epochs and 39 seconds for four LaBraM fine-tuning epochs, excluding data loading and evaluation. Linear extrapolation on the same draw suggests about 8.7 minutes for a 30-epoch scalar NeuroBOLT fit, about 1.0 A6000-hour for seven targets on one draw and about 3.1 hours for seven on all three draws before calibration-only model selection. A joint 64-output head would require one fit per draw and adds about 12.7k final-layer parameters to the scalar model. Its batch size, accuracy and runtime need direct measurement. Plan separately for temporal controls, nested calibration folds, larger budgets and independent-cohort preparation. This estimate covers training wall time on the measured hardware and is sensitive to the batch size, schedule and number of fit runs.

The six ICME, four Stage D and nine Stage C synthetic tests passed. The frozen extraction manifests validated all 21 authorized scans with unchanged model state and matched frame and trigger arrays. Ninety joint-output prediction archives, two supervised prediction archives and both private figures passed file and shape validation.

## Pilot decision

**CONDITIONAL GO for a revised research question.** The prespecified cross-backbone interaction gate failed under correlation selection. CBraMod met the alternative criterion of a stable pretraining advantage across the two tested inputs and the practical criterion against band power in harmonized EEG. LaBraM's result shows that improved prediction after harmonization can reflect an even larger gain in random features. These findings support asking when a frozen EEG backbone adds predictive information under scarce calibration and testing whether that advantage changes the slope of a paired-data learning curve.

The strongest claim currently supported is a CBraMod advantage in the original development cohort at four calibration participants. The cohort has been evaluated repeatedly, CBraMod's absolute performance depends on its input, and no independent replication or paired-budget slope was measured. The robustness result justifies an optional follow-up under input mismatch if the main transfer claim replicates. Its mathematical form already has a conventional stacked-view analogue.

Before the December 21 submission decision, resolve whether a matched supervised joint-output comparison and synchronized NATVIEW rest replication can be completed with the intended controls. A later scale-up needs explicit approval, prespecified grouped learning curves, an independent cohort, and a single separately authorized locked evaluation. Internal target December 29. [Official deadline, December 30, 2026 AoE](https://ieee-cas.org/files/ieeecass/2026-11/icme27-cfp_web-06.pdf)
