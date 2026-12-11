# Stage C v1 · Controlled Platonic representation learning

## Audit

- The checkout started clean at `8b49ed4`. The NeuroBOLT release was pinned to `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`, the LaBraM fork to `72023b7cad5e864442441855e3e3a1195d7e532c` and the checkpoint to SHA-256 `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c`. The private audit records environment versions, exact cache hashes, split fingerprint and ROI ordering.
- All 21 permitted runs passed release file checksum, EEG channel order, DiFuMo-64 ROI order, scanner trigger sample, target frame and BOLD equality checks against both caches. Each run contributed 567 windows of 3,200 samples ending immediately before its scanner trigger. The original and contextual caches passed shape and finite-value checks. Re-extraction reproduced the native 16-second channel-pooled representation within the declared tolerance before retaining regional features.
- The original extractor exposed the test group as a CLI option. Both pilot data entry points now require the fingerprint of the established participant split and permit only train and development scans. The five locked participants and their eight scans were excluded. The nine synthetic tests cover split enforcement, triggers and windows, channel/time ordering, pooling, standardized weighted ridge against scikit-learn, both R² references, Pearson correlation, retrieval exclusions and ties, cache configuration mismatch, LEMON boundary semantics and synthetic spectral preservation. Slurm accounting confirms the Round 2 view job requested and received one RTX A6000.
- The [NeuroBOLT loader at the audited revision](https://github.com/soupeeli/NeuroBOLT/blob/b51b966516a9b0c0a87e6ee6a7b997101a443394/dataset_maker/get_datasets.py) applies a 0.5 Hz EEG high-pass in its cross-subject pipeline and mean-centers each EEG epoch. It low-passes BOLD at 0.15 Hz and scales each centered ROI by its 95th absolute percentile. In the released targets, the median corresponding centered percentile was 1.972, and median spectral power above 0.155 Hz was 4.07%. Stage C keeps the release-direct EEG and ROI arrays, with the established 250→200 Hz EEG resampling and LaBraM input scaling. On one verified training run, recreating the upstream transform changed BOLD by 0.526 RMS in release units and reduced median centered q95 from 1.967 to 1.000. The added EEG high-pass reduced the median fraction of channel power between 0.1 and 0.5 Hz from 26.9% to 9.4%. The raw release-direct windows had a 26.1 µV median absolute channel mean in a 32-window sample. These diagnostics were run in memory. The exact filters applied before publication of the released arrays remain unresolved.
- The release contains EEG and ROI arrays, including two global BOLD summaries. Motion and cardiorespiratory regressors were unavailable, so there is no nuisance-only control. Above-shift performance indicates time-specific association. It does not identify a neural source.

## Protocol

Every forward readout predicts the same 64 BOLD ROIs. Ridge uses feature-wise calibration-only standardization, normalized penalties from 1e−7 to 1e3, and mean development ROI Pearson correlation for primary selection. The fusion grid multiplies the standardized contextual block by 0.5, 1 or 2. The sensitivity analysis selects on evaluation-mean R². Both R² values average per-ROI scores, with the null prediction tied to either the evaluation-run target mean or the calibration target mean. Metrics are averaged across runs within each participant, across development participants and then across draws. Effective rank is the exponentiated entropy of the calibration feature covariance spectrum after preprocessing for the readout.

Retrieval uses cosine similarity after within-vector centering. Each query gets its same-run target and 19 fixed-seed negatives at least 30 frames away, with fractional credit for ties. Timing controls refit with circular training shifts of ±60 and ±120 frames and evaluate aligned models at nonwrapping lags of ±30 frames. The HRF prior integrates a fixed gamma density across the four history bins. B5 concatenates whole-window pooled tokens from five fixed scalp regions. This retains regional information and averages away time. B3 fits PCA on EEG from the 12 training participants with BOLD withheld. External PCA uses only the independent EEG training partition.

## Fixed-reference gate

Four-bin band power achieved mean ROI r of 0.258. Fusion achieved 0.253, with better squared-error performance and stronger same-run retrieval. Its correlation-selected configuration used contextual block weight 0.5 in all three draws. The largest mean timing-control correlations were 0.028 for band power and 0.049 for fusion. In every draw, aligned correlation exceeded the strongest timing control by at least 0.146 for band power and 0.136 for fusion. The C0 gate passed.

Both the HRF-inspired reductions and the first regional pooling control scored below unrestricted contextual four-bin pooling. The regional comparison changes temporal pooling as well as spatial granularity. It cannot isolate the contribution of scalp topography. B3 compression also lost predictive performance relative to its full-dimensional input in each family on the primary protocol.

## Independent EEG

The preprocessed, eyes-closed LEMON release is publicly accessible through GWDG and documented by Pycrostates. The INDI LEMON data release lists PDDL. The NEMAR distribution of raw LEMON EEG separately lists CC BY 4.0. All downloaded files and derivatives stayed local. [LEMON descriptor](https://doi.org/10.1038/sdata.2018.308) · [Pycrostates download documentation](https://pycrostates.readthedocs.io/en/main/api/generated/pycrostates.datasets.lemon.data_path.html) · [INDI data license](https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html#data-sharing-license) · [NEMAR entry](https://www.nemar.org/dataset/nm000179)

The smoke test retained 72 non-overlapping 16-second windows across three participants. The expanded cohort retained 574 windows (2.55 h) across 24 eligible participants. Training used 479 windows (2.13 h) across 20 participants. Unimodal validation used 95 windows (0.42 h) across four other participants. Nine cohort candidates were excluded for missing channels or annotation incompatibility. The original LEMON study recorded at 2,500 Hz with an FCz acquisition reference. The released derivatives are 250 Hz, 1–45 Hz band-passed and retain variable channels after bad-channel rejection, interval removal and ICA artifact cleanup. Stage C reads microvolts, keeps the released reference, resamples each uninterrupted segment to 200 Hz and uses 20 shared, observed electrodes without interpolation.

The first smoke attempt treated all markers as breaks and required a channel missing in two of the three recordings. The final protocol uses the EEGLAB boundary markers, whose durations describe removed samples. It cuts the concatenated data at each join and never treats those duration values as times to drop from the delivered signal. Missing electrodes led to a fixed shared montage. The same ordered channels were used for the common-montage paired controls and adapters. The full-montage C0 references remain in the comparison.

LEMON and NeuroBOLT are distinct acquisition cohorts. No common subject identity key is available. Appendix D of the original LaBraM paper does not list LEMON among its pretraining datasets. The checkpoint lacks a record-level training manifest, so overlap through an undeclared source cannot be ruled out. [LaBraM paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/47393e8594c82ce8fd83adc672cf9872-Paper-Conference.pdf) · [NeuroBOLT cohort](https://openreview.net/pdf/bdea46a673736c763526ec0b31ddac30ab558611.pdf)

## Waveform and contextual-view QC

Each view perturbs the original waveform before native 16-second LaBraM encoding. Both families target 0.30 relative waveform change and use the same four-second supports and boundary taper. The phase family rotates Fourier coefficients with a common phase shift across channels at each frequency. The generic family adds band-limited noise. Welch log-band-power was measured after reconstruction, including the effects of the taper.

| Unimodal group and view | Relative perturbation | Four-second channel log-power MAE | Global log-power MAE | Relative covariance change | Relative encoder change | Boundary jump ratio | Amplitude q99 ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training, generic | 0.300 | 0.346 | 0.319 | 0.0382 | 0.158 | 1.000 | 1.044 |
| Training, phase | 0.300 | 0.045 | 0.014 | 0.0050 | 0.114 | 1.000 | 0.997 |
| Validation, generic | 0.300 | 0.311 | 0.286 | 0.0379 | 0.146 | 1.000 | 1.047 |
| Validation, phase | 0.300 | 0.044 | 0.014 | 0.0046 | 0.109 | 1.000 | 1.000 |

The phase family passed the preservation gate in both groups. It changed the frozen embeddings less than generic noise at the same waveform norm. This difference in embedding-space difficulty matters when interpreting a difference between learned methods. Representative waveform and Welch plots are in the private run directory.

## LeJEPA training and rank gate

Both view methods used two global waveform views, a frozen native-context encoder, the same 128-dimensional adapter and projector, 600 AdamW updates, learning rate 0.001, and matched participant-balanced batches. The clean-input scaler used only the independent EEG training windows. Checkpoint selection used unpaired validation loss. No NeuroBOLT outcomes were used for training, normalization, augmentation settings or checkpoint selection.

The initial 64-window batches and SIGReg weight 0.02 yielded low effective rank. The selected generic checkpoint had adapter/projector ranks 5.06/6.59 and the phase checkpoint had ranks 5.91/8.06. Both missed the requirement for both outputs to have rank ≥8 and nontrivial variance. A separate matched configuration increased the batch to 128 and SIGReg weight to 0.05. It kept the data, views, dimensions, architecture and schedule fixed.

| Recovery checkpoint | Validation step | Adapter effective rank | Projector effective rank |
|---|---:|---:|---:|
| L0 generic | 350 | 6.03 | 8.24 |
| L1 phase | 550 | 6.65 | 12.55 |

The recovery job still failed the joint rank gate. Both projector outputs individually cleared the floor and were separately revalidated on independent EEG before the paired probe. The under-ranked adapters are reported as diagnostics. The 128-dimensional nominal width does not describe the number of active directions. The rank floor is a practical control for this screen.

## Paired scores and decision

All rows use four calibration participants per draw and the same five development participants for selection. The three calibration draws contain 4, 5 and 6 scans, contributing 79.38, 99.23 and 119.07 usable minutes, respectively. Selection uses six scans and 119.07 usable minutes. Across draws, nine distinct calibration participants contribute 11 runs. The protocol was developed with historical access to all 12 NeuroBOLT training participants (15 runs, 297.68 usable minutes) and the five development participants. These results describe development performance after tuning.

Δr and wins compare participant-level performance averaged across draws with B0. Individual differences remain in the private run bundle. The fitted-weight count excludes ridge and counts neural weights. Each ridge has 64 × (dimension + 1) fitted coefficients including intercepts. A LeJEPA arm trains 237,952 adapter weights and 65,920 projector weights. Reported per-arm GPU times are training-loop wall times. Shared allocated time was 72 s for LEMON view caching and 266 s for common-montage paired extraction. Including topography and all three training attempts, the total was 419 A6000-seconds (0.116 GPU-hours). Stage C reused the older full-montage caches.

| Method | Dim / rank | External EEG | Non-readout fitted weights / GPU | ROI r | R² eval | R² train | RMSE | SD ratio | Bias | AUROC / R@1 | Δr vs B0 / wins | R²-selected r / R² |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 Four-bin band power | 520 / 19.6 | — | 0 / cache or CPU | 0.258 | -0.003 | -0.003 | 0.998 | 0.228 | -0.077 | 0.561 / 0.077 | reference | 0.247 / 0.033 |
| B1 Native 16 s contextual LaBraM | 800 / 101.9 | — | 0 / cache or CPU | 0.190 | 0.026 | 0.026 | 0.984 | 0.169 | 0.066 | 0.539 / 0.069 | -0.068 / 0/5 | 0.190 / 0.026 |
| B2 Spectral–contextual fusion | 1320 / 45.5 | — | 0 / cache or CPU | 0.253 | 0.031 | 0.031 | 0.981 | 0.193 | -0.059 | 0.565 / 0.080 | -0.005 / 1/5 | 0.217 / 0.041 |
| B3 Band power PCA128 | 128 / 108.5 | — | 0 / cache or CPU | 0.209 | -0.297 | -0.297 | 1.119 | 0.458 | -0.009 | 0.559 / 0.074 | -0.049 / 1/5 | 0.196 / 0.019 |
| B3 Band power PCA256 | 256 / 220.9 | — | 0 / cache or CPU | 0.170 | -0.476 | -0.476 | 1.192 | 0.492 | -0.171 | 0.556 / 0.075 | -0.088 / 0/5 | 0.161 / 0.013 |
| B3 Contextual PCA128 | 128 / 118.1 | — | 0 / cache or CPU | 0.171 | -0.138 | -0.138 | 1.061 | 0.305 | 0.160 | 0.526 / 0.060 | -0.087 / 0/5 | 0.155 / 0.024 |
| B3 Contextual PCA256 | 256 / 233.4 | — | 0 / cache or CPU | 0.145 | -0.237 | -0.237 | 1.103 | 0.364 | 0.141 | 0.524 / 0.063 | -0.112 / 0/5 | 0.134 / 0.012 |
| B3 Fusion PCA128 | 128 / 113.4 | — | 0 / cache or CPU | 0.198 | -0.143 | -0.142 | 1.062 | 0.434 | 0.032 | 0.548 / 0.072 | -0.060 / 0/5 | 0.192 / 0.029 |
| B3 Fusion PCA256 | 256 / 227.8 | — | 0 / cache or CPU | 0.171 | -0.157 | -0.157 | 1.069 | 0.355 | 0.070 | 0.535 / 0.070 | -0.086 / 0/5 | 0.170 / 0.017 |
| B4 HRF spectral | 130 / 7.1 | — | 0 / cache or CPU | 0.136 | -0.062 | -0.062 | 1.026 | 0.169 | -0.088 | 0.544 / 0.067 | -0.122 / 0/5 | 0.112 / 0.004 |
| B4 HRF contextual | 200 / 31.6 | — | 0 / cache or CPU | 0.123 | -0.148 | -0.148 | 1.066 | 0.347 | 0.162 | 0.534 / 0.068 | -0.135 / 0/5 | 0.094 / 0.004 |
| B4 HRF fusion | 330 / 26.1 | — | 0 / cache or CPU | 0.132 | -0.168 | -0.168 | 1.067 | 0.281 | -0.070 | 0.549 / 0.069 | -0.125 / 0/5 | 0.119 / 0.006 |
| B5 Scalp-region pooling | 1000 / 74.4 | — | 0 / 49 s | 0.134 | -0.407 | -0.407 | 1.169 | 0.435 | 0.194 | 0.535 / 0.068 | -0.124 / 0/5 | 0.090 / 0.006 |
| Common-montage contextual LaBraM | 800 / 104.1 | — | 0 / shared | 0.190 | 0.029 | 0.029 | 0.982 | 0.163 | 0.061 | 0.534 / 0.064 | -0.068 / 0/5 | 0.190 / 0.029 |
| LEMON-fitted PCA128 | 128 / 65.9 | LEMON 2.13 h | 0 / shared | 0.193 | 0.028 | 0.028 | 0.983 | 0.215 | 0.075 | 0.538 / 0.063 | -0.065 / 0/5 | 0.185 / 0.028 |
| Untrained adapter | 128 / 42.3 | LEMON 2.13 h | 0 / shared | 0.128 | -0.010 | -0.010 | 1.001 | 0.221 | 0.045 | 0.529 / 0.059 | -0.129 / 0/5 | 0.117 / 0.012 |
| Generic augmentation average | 800 / 99.3 | LEMON QC | 0 / shared | 0.197 | 0.033 | 0.033 | 0.980 | 0.169 | 0.054 | 0.536 / 0.064 | -0.061 / 0/5 | 0.197 / 0.033 |
| Phase augmentation average | 800 / 99.5 | LEMON QC | 0 / shared | 0.199 | 0.032 | 0.032 | 0.981 | 0.167 | 0.061 | 0.536 / 0.067 | -0.059 / 0/5 | 0.199 / 0.032 |
| Generic augmentation average + PCA128 | 128 / 64.0 | LEMON 2.13 h | 0 / shared | 0.197 | 0.032 | 0.032 | 0.981 | 0.222 | 0.062 | 0.537 / 0.063 | -0.060 / 0/5 | 0.197 / 0.032 |
| Phase augmentation average + PCA128 | 128 / 63.7 | LEMON 2.13 h | 0 / shared | 0.203 | 0.032 | 0.033 | 0.980 | 0.220 | 0.074 | 0.539 / 0.063 | -0.055 / 0/5 | 0.203 / 0.032 |
| L0 Generic adapter (diagnostic) | 128 / 10.5 | LEMON 2.13 h | 303,872 / 2.18 s + shared | 0.151 | -0.071 | -0.070 | 1.030 | 0.350 | 0.106 | 0.524 / 0.059 | -0.107 / 0/5 | 0.120 / 0.013 |
| L0 Generic projector | 128 / 9.0 | LEMON 2.13 h | 303,872 / 2.18 s + shared | 0.121 | -0.003 | -0.003 | 0.998 | 0.154 | 0.000 | 0.515 / 0.053 | -0.136 / 0/5 | 0.119 / 0.013 |
| L1 Phase adapter (diagnostic) | 128 / 12.0 | LEMON 2.13 h | 303,872 / 1.47 s + shared | 0.164 | -0.014 | -0.014 | 1.003 | 0.197 | 0.068 | 0.522 / 0.061 | -0.094 / 0/5 | 0.155 / 0.018 |
| L1 Phase projector | 128 / 11.6 | LEMON 2.13 h | 303,872 / 1.47 s + shared | 0.147 | 0.012 | 0.012 | 0.991 | 0.065 | 0.026 | 0.520 / 0.060 | -0.110 / 0/5 | 0.147 / 0.014 |

In the secondary BOLD→EEG direction, the matched external PCA gave AUROC 0.508 and Recall@1 0.057. Generic and phase projectors yielded 0.504/0.055 and 0.506/0.055, respectively. The corresponding adapter diagnostics were 0.506/0.053 and 0.506/0.057. Chance is 0.500/0.050. There is no clear evidence that LeJEPA improved latent retrieval over PCA.

**Decision. Stop at the four-participant screen.** The phase projector improved ROI r over the generic projector by 0.026. Three of five development participants improved, and evaluation-mean R² rose from −0.003 to 0.012. That is limited within-family evidence. Against external PCA and the dimension-matched phase average, it lost 0.046 and 0.055 ROI r, respectively, with lower r for all five participants in each comparison. It trailed unrestricted spectral features by 0.110. The under-ranked adapters also trailed fixed controls.

Band power leads the primary correlation comparison. Fusion provides a better squared-error and retrieval trade-off. Retain both as baselines and prioritize understanding which spectral information the encoder loses and which contextual information complements it. The approximately +0.02 criterion over the strongest applicable control was missed. No additional calibration budgets or datasets were initiated.

## Reproduction

Run from the repository root with the established project-local profile and Round 2 caches. Put every log and run output below the ignored `.work` directory. Use a new output configuration if changing the protocol. CPU commands use the ordinary batch partition. Every GPU invocation requests one RTX A6000, with Stage C limited to five aggregate allocated GPU-hours. Wait for each listed prerequisite to finish successfully.

| Task arguments for `pilot/stage_c/job.sbatch` | Resources | Prerequisite |
|---|---|---|
| `audit` and `test` | CPU | Existing release, profile and caches |
| `check_release` | CPU | Audit and pinned NeuroBOLT source |
| `c0` | CPU | Audit |
| `features` | 1 RTX A6000 | Audit |
| `c0 --topography` | CPU | Topography extraction |
| `lemon smoke`, then `lemon cohort` | CPU | Three successful smoke downloads and source checks before expansion |
| `augment --waveform-only`, then `augment` | CPU, then 1 RTX A6000 | C0 timing gate, cohort and waveform QC |
| `objective` | CPU | Pinned dependency below |
| `learn`, then `learn --setup recovery` | 1 RTX A6000 | Contextual view QC and reference objective verification |
| `paired extract` | 1 RTX A6000 | Contextual view QC |
| `learn --setup recovery --validate-saved` | CPU | Serialized recovery checkpoints, including diagnostics from a joint rank-gate failure |
| `paired calibrate --setup recovery`, then `summary` | CPU | Validated recovery projections and paired extraction |

Example Slurm GPU request: `sbatch -p batch_gpu --gres=gpu:nvidia_rtx_a6000:1 --output=.work/logs/stage-c-%j.log pilot/stage_c/job.sbatch augment`. Supply the project account where required.

Use the existing [Platonic Reasoning reference](https://github.com/galilai-group/platonic-reasoning/blob/214d2d8e9025b4cea17d89783381f972a8bfdb9d/platonic/lejepa.py). Fetch [stable-pretraining at the pinned revision](https://github.com/galilai-group/stable-pretraining/tree/e10d4279c607b8068f7fcf08946e61117e1880a6) into the project-local ignored upstream directory. `objective.py` verifies its revision and file hash, then runs only the reference loss definitions. It checks the invariance, SIGReg and gradients against an independent characteristic-function calculation. This workflow uses the existing environment without installing the text training stack.
