# T1-R source map

## Pinned references

| Component | Source | Revision / evidence | Use |
|---|---|---|---|
| NeuroBOLT target preprocessing | `soupeeli/NeuroBOLT`, `dataset_maker/get_datasets.py` | `b51b966516a9b0c0a87e6ee6a7b997101a443394` | Exact fifth-order Butterworth BA coefficients and SciPy `filtfilt` convention used by T1 target operators. |
| Himalaya banded ridge | `gallantlab/himalaya`, `himalaya/ridge/_random_search.py`, `himalaya/kernel_ridge/_random_search.py` | `8d7a5218081c611ca56687f5d9e466845005744e`, clean checkout | Reference gamma sampling, solver score semantics, scalar-alpha reference parity. |
| Historical participant guard | P0 `pilot/p0/guard.py` | Bound by historical P0 role manifest SHA-256 `dc542c4f…9bc120` | Participant parsing and deterministic four-fold assignment. |
| P0 feature identities | P0 correction-v2 feature verification, feature identity, code seal | Bound by local S1 config and checksummed receipts | Cache family identity, source association, authorized-role evidence. Private receipt contents and file digests remain under `.work`. |
| S1 data protocol | S0R branch artifacts, `S1_CONFIG_V1.json`, `S1_COVARIANCE_PROVENANCE.json` | Local verified branch artifacts; no arrays copied | Channel/ROI order digests and covariance provenance. |

## T1 implementation map

| File | Role |
|---|---|
| `pilot/transfer/t1/core.py` | Target filtering, common support, folds, metrics, Ridge and banded-ridge reference/optimized candidate paths. |
| `pilot/transfer/t1/runner.py` | Synthetic-first nested participant-grouped experiment; strict endpoint coverage; Q0 and filtered timing controls; candidate selection and fold resume. |
| `pilot/transfer/t1/data.py` | Fail-closed, read-only training-role cache resolver and integrity preflight. Resolves hashes/provenance before `np.load(..., allow_pickle=False)`. |
| `pilot/transfer/t1/archive.py` | Atomic non-pickle archives, output cap, immutable fold state, identity and replay-gated completion. |
| `pilot/transfer/t1/verify_archive.py` | Independent SciPy/NumPy transformation, normalization, metrics, aggregation, screening and candidate-selection replay. |
| `pilot/transfer/t1/profile_resources.py` | Real training feature matrices with independently generated synthetic targets only; bounded timing and solver parity profile. |
| `pilot/transfer/t1/execute_real.py` | Future T1-E launcher gated by a GO receipt, exact config/code/dependency fingerprints, private authorization, CPU-only Slurm envelope and allocation ledger, training-only loader, and output cap. Rechecks the tested local Python/package origins and pinned clean Himalaya source before arrays. Not invoked during T1-R. |
| `pilot/transfer/t1/env_probe.sbatch` | CPU-only batch environment probe; records package origins and actual BLAS/OpenMP backend/thread counts without model fitting. |
| `pilot/transfer/t1/test_core.py`, `test_t1r.py` | Synthetic, integration, provenance-denial, archive, numerical parity, resume and resource-cap tests. |

## Data binding and scope

The private preflight resolves exactly 15 training scans from 12 participants, verifies the historical role digest and four-fold manifest, then checks five base feature families and their source-context hashes. F3/F7/F8 are concatenations of those base families. It opens only allowlisted training arrays, with pickle disabled, and checks 567 frames, 64 targets, exact frame/trigger correspondence, ROI-order digest and finite values. Real target arrays are only read for integrity in T1-R; the profile constructs every solver target from a separate seeded Gaussian generator.

Private identities, paths, cache hashes, feature arrays, targets, predictions and Slurm logs are not tracked in Git. The public readiness receipt contains only code/config/source identities and aggregate verification status.
