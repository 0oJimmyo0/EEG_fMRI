# NeuroBOLT Gate 1 pilot

> **R0 historical label (2026-12-18):** Early exploratory pilot report/rerun
> instructions, not current scope or authorization. See `../CURRENT_STAGE.md`,
> `../PROJECT_SCOPE.md`, `../docs/LEGACY_INDEX.md`; do not launch the old
> rerun commands from this file.

See the [round 2 audit](ROUND2.md) for the controlled implementation checks.

## Development results

Using 12 calibration participants, fixed four-bin pooling reached mean ROI
Pearson r of 0.216 across five development participants. All three baselines
exceeded both timing controls for every development participant.

| Method | Mean ROI Pearson r at four calibration participants |
|---|---:|
| Fixed four-bin LaBraM + ridge | 0.129 |
| Structured predictive masking | 0.121 |
| Band power + ridge | 0.120 |
| Generic predictive masking | 0.119 |
| Direct paired MLP | 0.080 |
| Frozen mean-pooled LaBraM + ridge | 0.061 |

The matched-budget table averages three calibration draws on the same
development group. Structured masking fell short of the 0.02 improvement
target, and every method had negative mean R² at this budget. The five test
participants remain locked. Independent unimodal data and nuisance-only
controls remain unverified.

## Rerun

Run from this checkout. Set the local profile at `.work/env/local.sh` to the
absolute locations of the Python interpreter (`EEGFMRI_PYTHON`), read-only
NeuroBOLT data (`NEUROBOLT_DATA`), LaBraM checkout (`LABRAM_ROOT`), and base
checkpoint (`LABRAM_CHECKPOINT`). Keep that profile, release metadata, all
participant-level files, and job output under the ignored `.work/` directory.
The data root must have the local NeuroBOLT layout `EEG/` and
`fMRI_difumo/`.

The project-local environment reads installed LaBraM packages through a
site-packages path file. NumPy, SciPy, pandas, matplotlib and missing MNE
dependencies are installed in the overlay. It does not require modifying the base
environment. Job scripts disable the Python user site and use local cache and
temporary directories.

```bash
mkdir -p .work/{data,logs,cache,tmp,runs}
curl -fsSL 'https://huggingface.co/api/datasets/NeurdyLab/NeuroBOLT?blobs=true' \
  -o .work/data/neurobolt-release.json
sbatch --output=.work/logs/extract-%j.log pilot/extract.sbatch \
  --run .work/runs/neurobolt-gate1 --smoke 3
# After reviewing the smoke test, reuse the same cache.
sbatch --output=.work/logs/extract-%j.log pilot/extract.sbatch \
  --run .work/runs/neurobolt-gate1
# After extraction completes successfully:
sbatch --output=.work/logs/gate1-%j.log pilot/evaluate.sbatch \
  .work/runs/neurobolt-gate1
# After reviewing above-control development signal:
sbatch --output=.work/logs/views-%j.log pilot/views.sbatch \
  .work/runs/neurobolt-gate1 --seed 42 --seed 43 --seed 44
```

Extraction validates publisher checksums before reading the data and indexes
each ROI row to its NeuroBOLT scanner trigger. Every method receives the same
16 pre-trigger seconds. LaBraM encodes each second independently so a token
cannot attend to a second that a later masked-view experiment may hide.
The cached token dimensions are BOLD frames × 16 seconds × 200 features.
The analysis uses the provided ROI targets without another fMRI filter or
lag, and drops both global-signal columns.

Gate 1 uses 12 training and 5 development participants for 64-ROI prediction.
It leaves the 5 test participants locked. Ridge regularization uses a common
three-value grid and train-fitted feature scaling. The primary metric averages
ROI Pearson correlations within run, then averages runs within participant
and participants equally. R² uses the training ROI means as its reference.
Same-run retrieval uses 19 negatives at least 63 seconds from each positive
with a fixed seed. Additional timing controls use a 126-second circular
shift in training and a 63-second lag in evaluation. Filtering support and
residual physiological confounds limit what these controls can establish.

The view screen uses the same 8 out of 16 visible seconds per view and two
views per training example. The structured mask samples two seconds per
four-second bin. Both adapters predict the same frozen four-bin summaries,
using only EEG from the training split. The direct paired MLP has a comparable
parameter count. All paired models share the four calibration participants
for each seed. The five development participants support method selection.
Independent unimodal data and locked test performance are outside this
development screen.
