# P6-A0 — Strong Conventional Baseline Specification (Band Power + Log-Covariance)

Status: **prospective P6-A1/P6-B0 baseline specification only; no new features, fits, or scoring were executed in P6-A0.** Historical band-power and covariance implementations were inspected read-only; historical artifacts are preserved unchanged. The baseline is project-matched, not a published author reproduction.

## 1. Historical implementation audit

### 1.1 Historical band power

- **Source path/implementation:** `pilot/stage_d/tokens.py::band_power`, `pilot/extract.py::embed/embed_context`, `pilot/transfer/t1/data.py` (`EXPECTED_DIMS["band_power"]=520`), `P5B0_CONFIG.json.eeg_contract` and `pilot/transfer/p5/P5B0Q_CONFIG.json`/`p5b1_production_loader.py` production extraction.
- **Exact historical contract:** 26 channels in frozen order; 200 Hz; 16-s pre-trigger epoch at each of 567 aligned frames (common support frames 33–533 inclusive =501 frames). Split 16-s window into four chronological 4-s blocks (`4×800=3200` samples). Per channel and block compute `scipy.signal.welch(blocks, fs=200, nperseg=400, axis=-1)` (400-sample Hann/detrending defaults). Sum Welch density over five bands `[0.5,4), [4,8), [8,13), [13,30), [30,45)` Hz and take `log(max(sum, 1e-12))`. Historical stored order from upstream Stage-D cache is `[time_block, channel, band]` transposed to `(frame, 520)`; four blocks ×26 channels ×5 bands = **520 dimensions**.
- **Result in P5-B1:** historical `band_power` (520-d) is the exact conventional comparator for the frozen primary interaction and is not altered by this proposal.

### 1.2 Historical covariance

- **Source path/implementation:** `pilot/icml_privileged/covariance.py` and extraction/provenance manifest from S1 (`covariance-v1-repair5`); `pilot/transfer/t1/data.py` expects `covariance` dimension `1404`; documented in `TRANSFER_T1_SOURCE_MAP.md`, `ICML_S1_DIAGNOSTIC_PLAN.md`, and historical S1 covariance provenance (`S1_COVARIANCE_PROVENANCE.json`, preserved outside active worktree; no modification).
- **Exact historical specification:** for each chronological 4-s block `(800 samples ×26 channels)`:
  1. Estimate SPD covariance with `sklearn.covariance.LedoitWolf(assume_centered=False)` (Ledoit–Wolf analytic shrinkage; `sklearn=1.8.0` expected), retaining amplitude (no per-window trace normalization).
  2. Symmetric eigendecomposition; construct the **matrix logarithm** by flooring eigenvalues at `λ_max × 1e-12` and forming `V diag(log(max(λ, λ_max·1e-12))) V^T`. This is a matrix log of the covariance itself; no whitening by a cross-subject reference covariance is applied.
  3. Vectorize the upper triangle in row-major `(i,j), i≤j` order, multiplying off-diagonal entries by `√2` so the Euclidean squared norm of the vector equals the Frobenius norm of the log-covariance matrix.
  4. Four chronological bins concatenated (bin-major then vector index) → `4×351 = **1404**` features/scan; float32 cache, finite/entropy/permutation tests in S1 provenance.
- **Correct mathematical classification:** this is **log-Euclidean sensor-space covariance** with a fixed identity reference (matrix log followed by Euclidean vectorization). It is **not** the Riemannian tangent-space (affine-invariant) covariance map at an estimated reference covariance.
  - *Log-Euclidean:* `Log_E(C) = log(C)` via symmetric eigendecomposition, Euclidean vectorization; geodesic distance `||log(C1) − log(C2)||_F`.
  - *Riemannian affine-invariant tangent space:* choose SPD reference/reference mean `P` fitted on training data; map to tangent space at `P` via `Log_P(C) = P^{1/2} log(P^{-1/2} C P^{-1/2}) P^{1/2}` (equivalently whitening by `P^{-1/2}` before log), then vectorize with `√2` off-diagonals. The reference `P` changes with training fold and must be fitted only on the corresponding fitting subset.
  - *Other variants:* Euclidean vectorization of raw covariance, shrinkage-only covariance, or trace/log-trace normalization are distinct and must not be conflated with either method. Do not silently relabel historical log-Euclidean features as Riemannian tangent-space features.

## 2. Proposed reproducible conventional baseline: band power + log-covariance

### 2.1 Primary representation

- **Family name:** `band_power_plus_logcov` (project-matched conventional baseline).
- **Definition:** concatenate in fixed order:
  1. Historical-style band-power vector per frame: four chronological 4-s blocks × channel × five log-power bands (Welch `nperseg=400`, natural log, floor `1e-12`; exact order frozen in config), and
  2. Four chronological 4-s block log-Euclidean covariance vectors (Ledoit–Wolf SPD covariance with `assume_centered=False`; symmetric eigendecomposition matrix log with λ floor `1e-12 × λ_max`; upper triangle row-major, diagonal weight `1`, off-diagonal weight `√2`; no learned across-subject covariance reference in the primary representation).
- **Dimensions:** historical 26-channel montage: `520 + 1404 = **1924**`; harmonized 19-channel montage: 380 band + `4×19×20/2 = 760` log-covariance = **1140**.
- **Block/frame alignment:** both feature blocks are computed from the exact same 4-s blocks of the same 16-s pre-trigger interval per frame and concatenated per frame; no temporal shifting or target-derived alignment. Same `µV` input units as source/release; no extra trace normalization unless explicitly declared as a sensitivity.
- **Dtypes:** extraction may compute in float64 and cache float32 only if deterministic rounding/precision is frozen and independently checked against float64 recomputation; default proposal is **float64 computation, float32/float64 cache choice frozen in P6-A1**, with numerical parity tolerances before fitting.

### 2.2 Regularization and numerical safeguards

- **Covariance estimator:** `LedoitWolf(assume_centered=False)` with sklearn version pinned in environment/fresh receipt; analytic shrinkage formula verified against independent NumPy Ledoit–Wolf implementation on synthetic SPD matrices. If a stable deterministic reimplementation is used instead of sklearn, document exact formula/version and verify equivalence within predeclared tolerance.
- **Eigenvalue floor:** `λ_max × 1e-12` (inherited historical S1 convention) ensures finite matrix log for nearly singular/zero channels; additionally define a zero-variance/constant-channel fallback: if `λ_max ≤ 1e-12` (all-zero/near-constant covariance), replace block covariance by a predeclared deterministic default (e.g., identity scaled by `1e-12`, or skip/flag feature) only after freeze; do not allow non-finite outputs. Record zero-variance feature counts in P6-A1 QA.
- **Exact engineering specification to freeze before P6-B1:** fit each 4-s covariance on all 800 time samples × selected channels for that frame/block; matrix log uses symmetric eigendecomposition (`numpy.linalg.eigh`, ascending eigenvalues, deterministic vector orientation not needed because reconstruction `V diag(log λ) V^T` is basis-invariant); vectorization order row-major upper triangle `[(i,j) for i in range(C) for j in range(i,C)]`; off-diagonal multiplier `sqrt(2)`; block order chronological 0→3; concatenate band block then logcov block.
- **Verified tests before P6-B1:** symmetry, positive definiteness/shrinkage eigenvalues, finite log, agreement with `scipy.linalg.logm` on synthetic SPD up to predeclared tolerance, channel permutation equivariance, constant/zero-channel handling, exact shapes/dimensions 1924/1140, independent replay selected frames, deterministic repeated extraction.

### 2.3 Reference covariance / fitted transforms: fold-local only

- **Primary log-Euclidean baseline has no fitted reference covariance, no across-subject covariance mean, no PCA reference and no learned scaler outside the Ridge readout fold.** Any scaler (StandardScaler) is fitted only on the allocated fitting observations of the corresponding inner/outer fold.
- **If a Riemannian tangent-space variant is evaluated later (optional/separate baseline, not a silent replacement):** fit the SPD reference/reference mean (e.g., Riemannian/Log-Euclidean mean or specified shrinkage mean) and whitening `P^{-1/2}` **inside each inner training fold** for inner selection and **refit on the allocated outer training observations only** before transforming outer held-out observations. Never compute a reference covariance using unallocated discovery observations, evaluation participant BOLD or any development/exposed-test data. Label it explicitly `riemannian_tangent_cov` and report separately from historical log-Euclidean.
- **Any PCA transformation of conventional features is a readout control, not part of the conventional feature definition:** fit PCA only on allocated training observations within each inner fold; refit on allocated outer training observations; never on all 12 discovery participants/unallocated frames (see `P6A0_READOUT_PROTOCOL_PROPOSAL.md`).

## 3. Avoiding unnecessary baseline disadvantage

1. **Same observation support and preprocessing as candidate comparison:** use the exact historical 16-s pre-trigger support/501-frame common support and same 19-channel or 26-channel source signals as the corresponding candidate bridge; do not truncate conventional features to a shorter context, add extra filtering, or use event-locked target-derived windows unavailable to candidates. Where candidate Track A uses native preprocessing, report a Track B common-release-input sensitivity so conventional baseline is not disadvantaged or advantaged solely by filtering/scaling differences.
2. **Same readout family and extended grid:** all representations use the same Ridge class/objective (training-only standardization, intercept, normalized-alpha grid extended to `1e-7…1e5`, frozen tie rule, same participant-grouped inner validation) unless a model requires only format conversion; do not restrict conventional baseline to historical fixed alpha=1/10 or a narrow grid, and do not give it fewer inner folds or different target normalization. Report boundary-hit rates; historical P5-B1 boundary hits (16/48 BP_N3 at upper alpha=1000) motivate extended grid without retrospective change.
3. **Fair block weighting sensitivity:** concatenation of 520 band +1404 logcov (or 380+760 for 19ch) gives logcov more raw dimensions. To prevent this from being an accidental disadvantage, prespecify as secondary/sensitivity (i) band-power-only, (ii) logcov-only, (iii) concatenated standard columns, and (iv) a **training-only block-balanced scaling** where each block is standardized within its fitting fold and multiplied by `1/sqrt(block_dim)` (or scaled to equal total block variance) before Ridge; all fitted only on allocated training rows. Report all variants; primary combined baseline remains plain concatenation with training-only column StandardScaler, matching candidate scaling convention. Do not select a favorable variant using outer/exposed-test outcomes.
4. **No target leakage or feature-identity shortcuts:** do not use BOLD variance/reference statistics inside feature extraction; common-reference variance is evaluator-only at scoring; do not fit covariance shrinkage/vectorization reference from target; don't choose covariance off-diagonal weighting after seeing outcomes (use historical `√2`).
5. **Dimensionality/geometry controls:** report nominal dims, singular-value spectra, effective rank/participation ratio, condition number; include dimension-matched PCA controls fitted only on allocated training observations, explicitly without claiming PCA matching fully isolates learned geometry. Historical D0 found band power PR≈7.3/520 and band+covariance correlated; do not claim covariance is an independent orthogonal feature family solely from concatenation.

## 4. Provisional baseline qualification checklist for P6-A1/P6-B1

- Source/replay of historical 26ch conventional pipeline from existing caches matches historical 520-d/1404-d features within predeclared tolerance (no refit/score in P6-A0).
- Fresh 19ch extraction on authorized training-role checks produces exact 380/760/1140 dims, finite values, deterministic replay, correct channel order/mapping, no zero-variance failures beyond declared handling.
- Same support/frame/trigger alignment as 19ch candidates; feature hashes, code hashes, environment/version, config frozen before any scientific model fitting.
- Independent conventional baseline feature/value verification and Ridge input contract tests; no target/dev/exposed-test access in P6-A1 qualification.
- If any source disagreement or numerical tolerance failure occurs, stop/repair under systematic debugging; do not silently change matrix-log/regularization definition.
