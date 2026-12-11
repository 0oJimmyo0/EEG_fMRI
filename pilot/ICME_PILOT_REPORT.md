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
