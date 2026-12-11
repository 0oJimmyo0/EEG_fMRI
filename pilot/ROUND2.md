# Round 2 implementation audit

The round uses the same 21 train and development scans and the same three
four-participant calibration draws. All feature scaling, PCA, and ridge
fitting use training participants. Ridge selection uses the five
development participants. Eight scans from five locked participants were
absent from both caches and were excluded from extraction and scoring.

## Stage A — existing representation

| Check | Mean development ROI Pearson r |
|---|---:|
| Ordered four-bin baseline, 800 dimensions | 0.129 |
| Same bins shuffled independently per window, 800 dimensions | 0.057 |
| Mean-pooled LaBraM, 200 dimensions | 0.064 |
| Whole-window band power, 130 dimensions | 0.123 |
| Ordered bins with training-EEG PCA, 128 dimensions | 0.116 |
| Structured adapter hidden vector, 128 dimensions | 0.121 |
| Ordered bins with training-EEG PCA, 256 dimensions | 0.118 |
| Structured adapter hidden vector, 256 dimensions | 0.119 |
| Structured adapter decoder output, 800 dimensions | 0.121 |
| Structured adapter eight-mask ensemble, 128 dimensions | 0.117 |
| Structured adapter mixed-mask training, 128 dimensions | 0.085 |

The 800-dimensional order control preserves each window's bin values.
Its drop supports a contribution from ordered temporal information. The
learned vectors show small matched-dimensional differences, while the
decoder output remains below ordered pooling. Across three draws, generic
masking scored 0.119 at 128 dimensions and 0.100 at 256 dimensions.
The 800-column decoder is a linear head on 128 hidden values, which
limits its effective rank to 128.

The original pilot saved metrics and caches. Round 2 reproduced the
128-dimensional training schedule and saved weights privately for each
variant. The fixed 50%-visible models were evaluated on full windows and
eight independently masked views. The mixed-ratio arms included full
windows during training and used an expected 50% visibility. No masking
variant exceeded ordered fixed pooling on the primary metric.

The expanded normalized ridge grid started at 1e-5 through 10 and
extended to 1e-7 or 1000 when the optimum hit an endpoint. The strongest
fixed baseline retained penalties 1.0, 0.1, and 1.0 across the draws.
Four lower-end selections were flat to six decimals at 1e-6 and 1e-7.
The per-run, per-ROI outputs include R², prediction and target variances,
and mean prediction error. Fixed pooling produced positive R² for
29.6% of run-by-ROI entries across draws. Its median predicted standard
deviation was 0.34 times the target standard deviation. These are
descriptive development diagnostics that reuse participants and runs.

## Stage B — contextual encoding and resolved band power

| Feature extraction and pooling | Dimensions | Mean ROI r | Mean R² |
|---|---:|---:|---:|
| Independent one-second tokens, ordered bins | 800 | 0.129 | −0.094 |
| Native four-second blocks, global mean | 200 | 0.092 | −0.295 |
| Native four-second blocks, ordered bins | 800 | 0.142 | −0.197 |
| Native 16-second context, global mean | 200 | 0.117 | −0.335 |
| Native 16-second context, ordered bins | 800 | 0.190 | +0.026 |
| Four-bin log band power | 520 | 0.258 | −0.003 |

Both 16-second contextual ordered pooling and four-bin band power
exceeded the previous strongest fixed baseline in all three draws.
Contextual ordered pooling and four-bin band power now serve as the
primary fixed controls for subsequent view learning. Their ranking
differs by metric. The faster spectral baseline led mean correlation,
and contextual pooling led held-out squared-error performance within
the development split. The five test participants remain locked.

An independent one-second forward pass removes cross-second attention
and uses a single repeated temporal position. In the local LaBraM fork
that position is interpolated from the checkpoint rather than sliced
from its first slot. The native-context runs use the leading four or
16 checkpoint positions. Fully contextualized tokens were used only
for fixed baselines. Future token masking should be applied before
cross-time attention or between separately encoded blocks.

Round 2 used 94 Slurm GPU seconds on one A6000 at a time. The native
context cache contains 21 scans and takes approximately 218 MiB.

## Protocol checks and limits

- Channel scaling uses microvolts divided by 100, as in the checked
  LaBraM and NeuroBOLT training code. Scanner triggers select the same
  16-second pre-trigger support. Full NeuroBOLT training additionally
  high-passes EEG at 0.5 Hz and applies per-epoch centering. Its loader
  low-passes BOLD and applies 95th-percentile scaling. This pilot uses
  the released numerical targets directly, so it retains their scale
  and filtering. The median centered absolute 95th percentile was 1.97
  across the cached run-by-ROI series, consistent with a scale difference
  from the loader's unit-95th-percentile output.
- The previous training objective reconstructs fixed four-bin summaries.
  The structured mask changes coverage across four time bins. It does
  not manipulate spectral envelopes or implement an HRF model.
- The reference Platonic Reasoning checkout uses cross-view latent
  invariance and SIGReg through its LeJEPA implementation. The original
  system fits a map from a frozen modality anchor to a learned latent.
  Here the readout maps EEG to fixed BOLD ROI targets. The checked
  diagnostics support decisions about the proxy objective.
- Adapter training used only training-split EEG with fMRI withheld.
  Independent unpaired EEG and motion or physiology-only readouts remain
  open. Time-shift and far-lag checks from the first round do not rule
  out shared artifacts or arousal effects.

The LeJEPA experiment is a separate next stage. An independent
eyes-closed cohort such as LEMON can supply unpaired EEG after checking
pretraining overlap and montage, recording, and artifact differences.
Use the same calibration dimensions and budget for generic and
spectral-envelope views, and include fixed physiological filtering
alongside the contextual and band-power baselines.

## Run

Reuse the first-round frozen cache and split by placing them under a new
ignored run directory. The `cache` stage uses the CPU. The `views` stage
uses one GPU to reproduce and save adapters. Then use `pilot/extract.sbatch`
with `--contextual` to create the native-context cache in the new run
directory. Finally run `pilot/round2.sbatch <run> context` on CPU. The
context stage verifies that the two caches have identical frame indices,
scanner triggers, ROI labels, and numerical BOLD targets.
