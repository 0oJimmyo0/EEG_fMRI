# T1-P source map and provenance contract

## Repository state

Prepared in local branch `codex/t0-transfer`, worktree based on `main` commit `85cec5b2b77a33c682c8f6bb3d4de833e271431b`, with T0 commit `f3783c05a87c9f1af3c088acae2eb2874fef11a2`. The clean official source checkouts inspected for this preparation are listed below; no upstream checkout was modified or installed into an environment.

## Primary code sources

| Component | Official source and exact revision | Files/API inspected | Use in T1-P | Fidelity/adaptation statement |
|---|---|---|---|---|
| NeuroBOLT target processing | [soupeeli/NeuroBOLT](https://github.com/soupeeli/NeuroBOLT), `b51b966516a9b0c0a87e6ee6a7b997101a443394` | `dataset_maker/get_datasets.py`, filter setup around lines 86–92 and repeated around 205–212 | Fix order, normalized cutoff, BA transfer-function coefficients, fs=1/TR, and `filtfilt(..., axis=1)` conventions | T1 applies the 0.15 Hz low-pass only to release-direct stored targets to isolate filtering. It deliberately omits the separate paper-native run normalization. 0.10/0.05 Hz are project stress tests. |
| Banded-ridge methodology | [Feature-space selection with banded ridge regression](https://pmc.ncbi.nlm.nih.gov/articles/PMC9807218/), peer-reviewed NeuroImage 2022 | Paper and the associated official Himalaya API below | Motivates block-specific regularization as the required fusion control | It is a methodological comparator, not evidence that T1's particular global gamma/alpha search exactly reproduces every paper experiment. |
| Official banded ridge | [gallantlab/himalaya](https://github.com/gallantlab/himalaya), tag v0.4.11, commit `8d7a5218081c611ca56687f5d9e466845005744e`, clean checkout | `himalaya/ridge/_random_search.py`, `solve_banded_ridge_random_search`; `himalaya/kernel_ridge/_random_search.py`, `generate_dirichlet_samples`; `himalaya/ridge/_sklearn_api.py`, `Ridge` | Official candidate scoring implementation and official Ridge refit | Grouped folds are materialized externally because this solver's checker invokes `cv.split(Y)` without a `groups` argument. T1 explicitly selects one global gamma/alpha over participant- and ROI-macro validation loss. This is a project adaptation, not a claim to reproduce the default target-specific GroupRidgeCV objective. |
| Independent ordinary Ridge reference | scikit-learn, runtime module `sklearn.linear_model.Ridge` | `solver='svd'`, multi-output fitting and predictions | Independent synthetic parity for single-block Ridge and weighted concatenated-block/tied-penalty solutions | Project readout convention follows existing P0/S1 normalized alpha scaling and fold-fitted standardization. |
| Filtering reference | SciPy `scipy.signal.butter`, `scipy.signal.filtfilt` | Runtime implementations and official API documentation | Synthetic coefficient, frequency-response, impulse and edge checks | SOS was not substituted for the official BA coefficient path. Runtime NumPy/SciPy versions are recorded in the verification report. |
| Dataset and P0 split source | NeuroBOLT release `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`; `pilot/p0/guard.py` and `pilot/p0/config.json` | `folds()` with sorted participant keys and `default_rng(42)`; verified P0 role manifest | Preserve original training participants and grouped four-fold assignment | The exact participant-to-scan manifest remains private and must be sealed/checked before any real-data load. No identifier list is committed here. |
| Feature provenance | `pilot/p0/results/verified-baseline-registry.json`, P0 report and T0 `TRANSFER_DATA_FEASIBILITY.md`; S1 report on draft PR #2 | Existing cache registry claims, including F0.2 LaBraM source/feature identity audit | Plan reuse only; no feature tensor opened during T1-P | Local file existence alone is not re-verified in this stage. The future launch gate must verify each cache hash and metadata receipt against its exact source manifest before reads. |

## Feature-family identity and dimensions from existing verified records

| Family | Feature blocks | Recorded dimensions / identity | T1 status |
|---|---|---|---|
| F1 | four-bin band power | 520 dimensions; five log-power bands × 26 channels × four temporal bins | Existing verified training cache; no regeneration |
| F2 | four-bin covariance | 1,404 dimensions; four × 351 unique channel-pair values after S1's matrix-log transform | Existing S1 training cache; same preprocessing family, no regeneration |
| F3 | F1 + F2 | 1,924 concatenated input dimensions, block-scaled independently | Banded ridge |
| F4 | random CBraMod | 800 pooled dimensions; one corrected official random initialization consistently used across cached training scans | Limited one-seed control |
| F5 | pretrained CBraMod | 800 pooled dimensions; official source at `b9e961003214326972c567eff390e75b0287e32a`; P0 registry feature identity verified | Existing verified training cache |
| F6 | pretrained LaBraM | 800 pooled dimensions; official source at `c431221e6cfd23dbfa9950e0180682fb322b0548`; F0.2 parity reported | Existing Stage D training cache |
| F7 | F1 + F2 + F5 | 2,724 concatenated dimensions | Banded ridge |
| F8 | F1 + F2 + F4 | 2,724 concatenated dimensions | Included: S1/T0 registry records support this family; no new extraction |

These dimensions/provenance are inherited from existing versioned reports and registries, not remeasured from arrays here. Cache identity, checksums, exact file paths, timestamps, and payload hashes must be revalidated by the future authorized loader. A random LaBraM cache and independent random-CBraMod seeds are not available.

## Implementation and environment provenance

T1 preparation files are `pilot/transfer/t1/core.py`, `runner.py`, and `test_core.py`. The runner imports only NumPy, SciPy, scikit-learn, and the pinned Himalaya source tree. Himalaya was cloned at its exact tag/revision but **not installed**. The test command supplies its source path by `T1_HIMALAYA_SOURCE` and `PYTHONPATH`.

At test time the active modules report Python 3.11, NumPy 2.4.2, SciPy 1.17.0, and scikit-learn 1.8.0; Himalaya reports 0.4.11 from the pinned checkout. This is the current synthetic verification environment, not an approved production environment specification. The shell emitted an ACCRE Lmod `StdEnvACCRE/2023.lua` `check_vm` initialization warning, but Python commands and tests completed; that host warning must be resolved or dispositioned before any future allocation. No dependency or shared environment was changed.

## Provenance gaps to close before a real-data request

1. Produce a fresh private, read-only cache manifest for the 15 authorized training scans, with per-file SHA-256, scan key, participant-role token, feature family/model identity, frame order, target ROI order and cache-preprocessing version.
2. Verify no development or test cache path is opened by the loader; the current runner's in-memory role guard is necessary but is not a substitute for loader-level authorization.
3. Confirm the P0 source-manifest digest and fold mapping at execution time; do not infer identifiers from this public document.
4. Record the full Python executable path, package versions/module paths, Himalaya source HEAD and clean status, code/configuration hashes and output namespace in a fresh run receipt.
5. Independently recompute saved prediction metrics after a future real-data run. No scientific result exists in this preparation report.
