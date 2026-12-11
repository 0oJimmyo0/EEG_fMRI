# Stage D · Cross-modal information preservation

Stage D starts from [the Stage C decision](ROUND3.md) at `96ee3ad`. It uses the frozen LaBraM Base, the same audited NeuroBOLT release and DiFuMo-64 targets, and the exact three four-participant calibration draws. All results are exploratory. Ridge selection and comparisons reuse the five development participants. The five locked test participants were excluded. No additional EEG datasets, backbones or self-supervised training were used.

## Methods

- **D0 preprocessing.** Release-direct uses the audited 200 Hz EEG windows. The upstream arm adds the NeuroBOLT cross-subject loader’s 0.5 Hz continuous MNE FIR high-pass and subtracts the mean of the inclusive −16 to 0 s epoch before dropping the trigger sample. The common-passband arm applies a continuous 1–45 Hz MNE FIR bandpass and the same centering. This tests a passband closer to LEMON and leaves differences in montage, acquisition, reference and artifact handling unresolved. Frames, trigger samples and release-direct BOLD values are identical across arms. The 21 authorized runs had no annotations that trigger segmentation under the upstream FIR defaults. Predictions use the intercept and feature standardization learned on calibration participants. [NeuroBOLT preprocessing](https://github.com/soupeeli/NeuroBOLT/tree/b51b966516a9b0c0a87e6ee6a7b997101a443394/dataset_maker)
- **D1 pooling.** All pooling summaries use the same native 16-second contextual patch tokens. Global pooling averages electrodes and seconds. Temporal pooling retains four four-second means. Regional pooling retains five fixed scalp groups. Region-by-time pooling retains both axes. Channel-aware pooling keeps all 26 electrodes and averages time. Full dimensions are 200, 800, 1,000, 4,000 and 5,200, respectively. Width-128 PCA and a seeded Gaussian random projection use feature scaling fitted on the calibration EEG only. PCA is also fitted on that EEG. Full-dimensional references stay in the table.
- **D2 depth probes.** Forward hooks capture twelve-block LaBraM at blocks 3, 6 and 9, and the native return gives the output after the final layer norm. Hooks preserve the channel and one-second axes and exclude the class token. The spectral probe averages four adjacent contextual tokens per channel, then fits one 200-to-five ridge per electrode across bins. It uses all 12 training participants’ EEG with BOLD withheld and fixes normalized regularization at 0.01. The target is the local Welch log power in five bands. The direct spectral reference is the observed target itself, so its r and R² are both 1. BOLD readouts at each depth use identical four-bin pooling at 800 dimensions and matched PCA128, with the same ridge grid as D0 and D1.
- **D3 complementarity.** The best spectral and contextual arms are selected by mean development correlation among the precomputed arms. Fusion standardizes each block on calibration EEG before testing contextual weights of 0.5, 1 and 2. For each held-out calibration participant, the residual model’s spectral prediction uses only the other three calibration participants. The spectral penalty for that outer fold is chosen by leave-one-participant-out validation within those three. The spectral refit on all four participants selects its penalty within calibration. Development scoring compares its predictions with and without the contextual residual correction. This paired comparison isolates the added readout from changes in spectral tuning.
- **Metrics.** Each run produces mean ROI Pearson r, evaluation-mean and calibration-mean R², RMSE and same-run retrieval. Metrics are averaged across runs per participant, across development participants and across the three draws. R² selection has its own configurations. No prediction is recentered or rescaled using development targets. Timing controls use four circular training shifts (±60 and ±120 frames) and two nonwrapping evaluation lags (±30 frames). Retrieval uses 19 fixed candidates at least 30 frames away and accounts for ties. Independent motion and cardiorespiratory confounds remain unavailable.

## What changed performance

**Preprocessing explained the largest observed gap.** Four-bin contextual pooling rose from r = 0.190 with release-direct EEG to 0.228 after the upstream-style high-pass and centering, and to 0.267 with the centered 1–45 Hz passband. All five development participants improved under the common passband compared with release-direct temporal pooling. Four-bin band power stayed near 0.258 across the three protocols. Its evaluation-mean R² improved from −0.003 on release-direct EEG to 0.028 in the common passband. Common-passband temporal LaBraM reached evaluation-mean R² of 0.024 under correlation selection and 0.062 under R² selection. The upstream and common arms share the centering, so their differences reflect the tested filtering. This design does not separate filtering from centering when either is compared with release-direct EEG.

**Temporal order mattered more than added spatial granularity.** With release-direct EEG, retaining both region and time scored 0.184 versus 0.190 for temporal pooling across the full scalp. Under the common passband, region-by-time scored 0.268 and temporal pooling scored 0.267. Adding regions gave little overall correlation benefit once the passband was controlled. The 800-dimensional temporal representation used one fifth as many features and achieved better R² under its own R²-selected configuration. Global, region-only and channel-only pooling all averaged away the four-bin time axis and scored lower. The PCA128 and random-projection controls are included below to show how dimensionality changes the comparison.

**Intermediate layers retained more linearly accessible spectral variation.** Mean probe Pearson r across bands and regions was 0.640 at block 3, 0.670 at block 6, 0.667 at block 9 and 0.565 at the final output. Mean evaluation R² was 0.005, 0.005, 0.022 and −0.247, respectively. The combination of positive correlation and weak R² indicates that the probes tracked some spectral variation while recovering absolute log-power values poorly across participants. The best release-direct layer for BOLD correlation was block 9 at 0.204, against 0.190 for the final output. Block 9 had lower BOLD R² under correlation selection (−0.011 versus 0.026). These four layers provide descriptive evidence that the frozen representation changes across depth. They do not establish irreversible information loss or a causal link between spectral decodability and BOLD prediction. The depth comparison used release-direct EEG.

## Complementarity and alignment

The two finalist blocks both used the centered 1–45 Hz preprocessing. Block-weighted fusion achieved r = 0.276, up 0.018 over band power and 0.007 over contextual pooling. The gains occurred in four and three of five participants, respectively. Fusion also gave the strongest same-run retrieval (AUROC 0.572 and Recall@1 0.082 under correlation selection). Under R² selection, fusion improved evaluation-mean R² from 0.035 for band power to 0.058. The simpler 800-dimensional contextual temporal pool reached 0.062 in that comparison.

The residual arm gained 0.008 ROI r over its exact grouped spectral comparator in three of five participants, while evaluation-mean R² decreased by 0.003 and retrieval weakened. With R² selection, the residual correction raised evaluation-mean R² from 0.023 to 0.035 in four of five participants. The residual result depends on the selection objective and does not establish a robust gain over the strongest separate spectral model. Under correlation selection, the standard deviation of fusion predictions averaged just 5.6% of the target standard deviation. It rose to 17.9% with R² selection. This sensitivity matters when interpreting correlation as predictive accuracy.

Spectral-probe r and BOLD r had a descriptive Spearman correlation of 0.60 across the four depths at both matched widths. The band-by-region plots show positive absolute-scale reconstruction most often in lower bands and poor low-gamma R², particularly at the final output. The four-depth association does not identify which spectral features support alignment.

Aligned correlation cleared every timing control within every draw for the common-passband contextual finalists, fusion and the block 9 temporal readout. Across controls, the largest mean ROI r was 0.041 for common-passband temporal pooling, 0.033 for common-passband region-by-time pooling and 0.039 for fusion, using the correlation-selected fits.

## Consolidated results

The main columns use correlation selection. The final column gives the correlation and evaluation-mean R² of the R²-selected fit. Δr and participant gains reference release-direct band power except for the residual row, which references the grouped spectral comparator. The private comparison file includes per-draw and participant-level differences for both selection rules.

| Representation | Dim. | ROI r | R² eval | R² train | RMSE | AUROC / R@1 | Δr / gains | R²-selected r / R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Release-direct band power | 520 | 0.258 | -0.003 | -0.003 | 0.998 | 0.561 / 0.077 | reference | 0.247 / 0.033 |
| Release-direct band power + PCA128 | 128 | 0.198 | -0.339 | -0.339 | 1.142 | 0.539 / 0.069 | -0.059 / 0/5 | 0.198 / 0.014 |
| Release-direct band power + random128 | 128 | 0.255 | -0.007 | -0.007 | 1.000 | 0.546 / 0.071 | -0.003 / 3/5 | 0.245 / 0.042 |
| Release-direct global | 200 | 0.117 | -0.335 | -0.335 | 1.145 | 0.530 / 0.065 | -0.141 / 0/5 | 0.083 / 0.003 |
| Release-direct global + PCA128 | 128 | 0.105 | -0.215 | -0.215 | 1.092 | 0.524 / 0.065 | -0.153 / 0/5 | 0.105 / 0.006 |
| Release-direct global + random128 | 128 | 0.107 | -0.226 | -0.225 | 1.100 | 0.527 / 0.065 | -0.151 / 0/5 | 0.079 / 0.002 |
| Release-direct 4-bin temporal | 800 | 0.190 | 0.026 | 0.026 | 0.984 | 0.539 / 0.069 | -0.068 / 0/5 | 0.190 / 0.026 |
| Release-direct 4-bin temporal + PCA128 | 128 | 0.170 | -0.069 | -0.069 | 1.030 | 0.533 / 0.064 | -0.087 / 0/5 | 0.170 / 0.018 |
| Release-direct 4-bin temporal + random128 | 128 | 0.165 | 0.000 | 0.000 | 0.997 | 0.530 / 0.067 | -0.092 / 0/5 | 0.159 / 0.020 |
| Release-direct 5 regions | 1000 | 0.134 | -0.407 | -0.407 | 1.169 | 0.535 / 0.068 | -0.124 / 0/5 | 0.090 / 0.006 |
| Release-direct 5 regions + PCA128 | 128 | 0.109 | -0.162 | -0.162 | 1.072 | 0.525 / 0.064 | -0.148 / 0/5 | 0.109 / 0.006 |
| Release-direct 5 regions + random128 | 128 | 0.107 | -0.153 | -0.153 | 1.067 | 0.533 / 0.067 | -0.151 / 0/5 | 0.071 / 0.004 |
| Release-direct 5 regions × 4 bins | 4000 | 0.184 | -0.091 | -0.091 | 1.037 | 0.544 / 0.069 | -0.074 / 0/5 | 0.178 / 0.022 |
| Release-direct 5 regions × 4 bins + PCA128 | 128 | 0.154 | -0.022 | -0.022 | 1.007 | 0.521 / 0.065 | -0.103 / 0/5 | 0.154 / 0.021 |
| Release-direct 5 regions × 4 bins + random128 | 128 | 0.116 | -0.033 | -0.033 | 1.012 | 0.532 / 0.067 | -0.142 / 0/5 | 0.113 / 0.011 |
| Release-direct 26 channels | 5200 | 0.114 | -0.597 | -0.596 | 1.225 | 0.534 / 0.065 | -0.144 / 0/5 | 0.093 / 0.006 |
| Release-direct 26 channels + PCA128 | 128 | 0.099 | -0.068 | -0.068 | 1.028 | 0.515 / 0.060 | -0.159 / 0/5 | 0.099 / 0.005 |
| Release-direct 26 channels + random128 | 128 | 0.079 | -0.045 | -0.045 | 1.019 | 0.524 / 0.061 | -0.179 / 0/5 | 0.067 / 0.005 |
| Upstream-style band power | 520 | 0.257 | -0.002 | -0.002 | 0.997 | 0.560 / 0.076 | -0.000 / 2/5 | 0.248 / 0.034 |
| Upstream-style global | 200 | 0.136 | -0.062 | -0.062 | 1.027 | 0.537 / 0.060 | -0.122 / 0/5 | 0.126 / 0.009 |
| Upstream-style 4-bin temporal | 800 | 0.228 | 0.039 | 0.039 | 0.977 | 0.550 / 0.072 | -0.029 / 2/5 | 0.226 / 0.048 |
| Upstream-style 5 regions | 1000 | 0.149 | -0.030 | -0.030 | 1.011 | 0.539 / 0.059 | -0.109 / 0/5 | 0.134 / 0.011 |
| Upstream-style 5 regions × 4 bins | 4000 | 0.236 | 0.038 | 0.039 | 0.977 | 0.552 / 0.069 | -0.022 / 2/5 | 0.234 / 0.042 |
| Upstream-style 26 channels | 5200 | 0.159 | -0.008 | -0.008 | 1.001 | 0.541 / 0.063 | -0.098 / 0/5 | 0.147 / 0.014 |
| 1–45 Hz band power | 520 | 0.258 | 0.028 | 0.028 | 0.982 | 0.562 / 0.075 | +0.000 / 2/5 | 0.248 / 0.035 |
| 1–45 Hz global | 200 | 0.173 | -0.002 | -0.002 | 0.998 | 0.552 / 0.072 | -0.085 / 0/5 | 0.167 / 0.016 |
| 1–45 Hz 4-bin temporal | 800 | 0.267 | 0.024 | 0.025 | 0.984 | 0.562 / 0.078 | +0.010 / 4/5 | 0.255 / 0.062 |
| 1–45 Hz 5 regions | 1000 | 0.182 | -0.056 | -0.056 | 1.022 | 0.545 / 0.068 | -0.076 / 1/5 | 0.166 / 0.012 |
| 1–45 Hz 5 regions × 4 bins | 4000 | 0.268 | 0.027 | 0.027 | 0.983 | 0.568 / 0.078 | +0.011 / 4/5 | 0.266 / 0.051 |
| 1–45 Hz 26 channels | 5200 | 0.189 | -0.016 | -0.015 | 1.003 | 0.547 / 0.068 | -0.068 / 1/5 | 0.181 / 0.018 |
| Block 3 4-bin temporal | 800 | 0.171 | -0.208 | -0.207 | 1.086 | 0.540 / 0.063 | -0.087 / 0/5 | 0.104 / 0.006 |
| Block 3 4-bin temporal + PCA128 | 128 | 0.154 | -0.131 | -0.131 | 1.055 | 0.523 / 0.061 | -0.104 / 0/5 | 0.154 / 0.010 |
| Block 6 4-bin temporal | 800 | 0.191 | -0.092 | -0.092 | 1.039 | 0.546 / 0.069 | -0.067 / 0/5 | 0.130 / 0.009 |
| Block 6 4-bin temporal + PCA128 | 128 | 0.172 | -0.082 | -0.081 | 1.035 | 0.512 / 0.057 | -0.086 / 0/5 | 0.172 / 0.017 |
| Block 9 4-bin temporal | 800 | 0.204 | -0.011 | -0.011 | 1.002 | 0.542 / 0.066 | -0.054 / 1/5 | 0.202 / 0.024 |
| Block 9 4-bin temporal + PCA128 | 128 | 0.186 | -0.097 | -0.097 | 1.043 | 0.524 / 0.059 | -0.071 / 0/5 | 0.186 / 0.023 |
| Final norm 4-bin temporal | 800 | 0.190 | 0.026 | 0.026 | 0.984 | 0.539 / 0.069 | -0.068 / 0/5 | 0.190 / 0.026 |
| Final norm 4-bin temporal + PCA128 | 128 | 0.170 | -0.069 | -0.069 | 1.030 | 0.533 / 0.064 | -0.087 / 0/5 | 0.170 / 0.018 |
| Finalist band power | 520 | 0.258 | 0.028 | 0.028 | 0.982 | 0.562 / 0.075 | +0.000 / 2/5 | 0.248 / 0.035 |
| Finalist contextual | 4000 | 0.268 | 0.027 | 0.027 | 0.983 | 0.568 / 0.078 | +0.011 / 4/5 | 0.266 / 0.051 |
| Block-weighted fusion | 4520 | 0.276 | 0.029 | 0.029 | 0.982 | 0.572 / 0.082 | +0.018 / 4/5 | 0.267 / 0.058 |
| Spectral, grouped calibration tuning | 520 | 0.249 | 0.025 | 0.025 | 0.984 | 0.562 / 0.075 | -0.008 / 1/5 | 0.253 / 0.023 |
| Spectral + cross-fitted context residual | 4520 | 0.258 | 0.022 | 0.022 | 0.985 | 0.557 / 0.074 | +0.008 / 3/5 | 0.262 / 0.035 |

## Decision

**Prioritize preprocessing and the simple four-bin temporal readout before changing the encoder or architecture.** The final LaBraM output already matches or slightly exceeds band power in correlation after preprocessing. Block 9 and fusion merit further matched comparisons if the project revisits this question. The current evidence is stronger for preprocessing and for modest complementarity under direct fusion than for adding spatial features, fitting a residual module, or inferring irreversible spectral information loss. Stop at the four-participant budget.

The audit was reused, all four synthetic regression tests passed, and all scoring jobs and both figure renders were validated. The three extraction jobs used 288 allocated A6000-seconds in total (0.080 GPU-hours). The test cohort stayed locked.

## Reproduction

The existing project-local environment, audit and original caches are prerequisites. Enter the repository root before submitting `pilot/stage_d/job.sbatch`. Use the project's ordinary CPU batch partition for scoring and request one RTX A6000 on the GPU batch partition for each extraction. Set the Slurm output path under `.work/logs`.

| Script arguments | Resource | Prerequisite |
|---|---|---|
| `test_stage_d` | CPU | Existing environment |
| `tokens release`, `tokens upstream`, `tokens common` | One RTX A6000 each | Stage C audit and local pinned checkpoint |
| `pool` | CPU | All three extraction manifests |
| `spectral` | CPU | Release patch tokens |
| `residual` | CPU | Pooling and depth results for all draws |
| `report` | CPU | Completed scoring and tests |

Stage D artifacts are under the ignored `.work/runs/stage-d-v1` directory. It contains extraction checksums, the full participant-level differences, complete ridge grids, layer-wise figures and logs in the companion `.work/logs` directory. Stage C caches were replayed to check provenance and left intact.
