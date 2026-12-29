# P6-A1 — Conventional Baseline Verification (C1 and C2)

Status: **C1 and C2 SOURCE_AND_RUNTIME_QUALIFIED for 19-channel harmonized support and historical 26-channel parity (CPU).** Qualification used only the three private-allowlist training-role scans, EEG inputs and timing metadata only; no BOLD target pickle was opened/decoded, no development/exposed-test scan was accessed, and no scientific Ridge fitting/scoring was performed. Private feature archive stored only under task-private qualification storage (hash withheld from public artifacts; 10,493,191 B compressed). Final config-v4 conventional Slurm job: `15454031` COMPLETED `1:49` elapsed, allocated 1 CPU core, receipt wall `97.79 s`, process CPU `80.92 s`, max RSS `2,934,092 kB`; final receipt config SHA-256 `983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b`. Earlier failed/superseded conventional attempts are preserved and counted in `P6A1_RESOURCE_LEDGER.md`.

## 1. Implemented contracts (`p6a1_conventional.py`, `p6a1_data.py`)

### C1 — Historical band power
- Input: authorized release 250 Hz → event-preserving 200 Hz; full-record 0.5-Hz zero-phase FIR high-pass; 16-s pre-trigger interval `[t−16s,t)`; inclusive 3201-sample epoch mean-centering retaining 3200 samples; 19 harmonized channels exact order; no extra model filter; microvolt input.
- Features: four chronological 4-s blocks (800 samples each) × 19 channels × five Welch bands `(0.5–4, 4–8, 8–13, 13–30, 30–45 Hz)` with `nperseg=400`, band sum `>=lo & <hi`, `log(max(sum, 1e-12))`; flatten `[time_block, channel, band]`.
- Dimensions verified: **19-channel ordered `380-d`** (`501×380` per authorized scan); supporting global mean-over-blocks `95-d`; historical 26-channel parity `520-d` (`567×520` full scan).
- Precision: float64 Welch/log computation on float32 centered windows, stored float32.

### C2 — Band power + log-Euclidean Ledoit-Wolf covariance
- Input: same release-derived 19-channel 200-Hz epoch-centered waves as C1.
- Per 4-s block (800 time points × channels): `sklearn.covariance.LedoitWolf(assume_centered=False)` fitted on `(800, channels)` → covariance symmetrized `(Σ+Σᵀ)/2` → `scipy.linalg.eigh` → eigenvalue floor `max(λ, λ_max·1e-12)` → matrix log `V diag(log λ) Vᵀ` → symmetrized → row-major upper triangle `i≤j` with off-diagonal multiplied by `√2`. Four chronological blocks concatenated. This is **log-Euclidean covariance**, explicitly not Riemannian tangent-space covariance; no learned across-subject reference covariance is fitted in P6-A1.
- Feature layout: band power (`380-d`) concatenated with block-major log-covariance (`760-d`) = **`1140-d`** for 19 channels (`501×1140` per scan); supporting global mean-of-block diagnostic `285-d`; historical 26-channel combined parity dimension **`1924-d`** (`520 + 1404`, `567×1924` full scan).
- Precision: float64 covariance/eigendecomposition/log/vectorization, stored float32.

## 2. Synthetic and independent numerical verification (executed receipt results)

All checks passed in the qualification receipt (no tolerance relaxation; independent reference functions are implemented separately in `p6a1_conventional.py` and compared against production outputs after matching storage dtype precision contract):

| Check | Result |
|---|---|
| C1 shape/dtype/finite | `(2,380)` float32 finite; global `(2,95)` |
| C1 independent loop Welch/log reference (float64 → stored float32) | max abs diff **0.0**, relative RMSE **0.0**, cosine ~1.0, within `atol=1e-10, rtol=1e-10` |
| C1 channel permutation | flattened feature order changes (channel order explicit) |
| C2 shape/dtype/finite | `(2,1140)` float32 finite; global `(2,285)`; logcov `(2,760)` |
| C2 independent manual Ledoit-Wolf formula + eigen log + `sqrt(2)` reference | max abs diff **0.0** (within `atol=1e-8, rtol=1e-8`); shapes match |
| Manual non-blocked Ledoit-Wolf vs sklearn `LedoitWolf` covariance | max abs diff **0.0** |
| Matrix log symmetry | max abs diff **0.0** |
| Isometric vectorization identity `||vec||² = ||log Σ||_F²` | max abs diff **0.0** |
| Independent eigen-log vs `scipy.linalg.logm` on SPD | max abs diff **0.0** |
| Covariance channel permutation equivariance | pass (`atol=1e-10`) |
| Constant all-channel bin behavior | fails closed with `DataContractError` (no positive variance) |
| Rank-deficient (19 columns rank ≤10) input | finite SPD-shrunk log-covariance output |
| Near-singular (`1e-8` scale) input | finite output |
| Single constant channel + noise | finite output |
| Historical support fixtures (impulse/ramp/index-coded/boundary/context) | all 14 boolean fixtures PASS (including full-record filter context expansion demonstration) |

## 3. Bounded authorized-scan qualification (3 slots; no target decode)

All three authorized training scans passed before feature storage:

- Source metadata (training-only release metadata digest withheld from public artifacts) and `.set/.fdt` source-object LFS SHA-256/byte-size verification before EEGLAB decode; real MNE parser/resampling/trigger mapping; no target object resolved/opened.
- Frame/timing audit per slot: 567 valid frames (`frames` labels **8..574**); support **row indices 33–533 inclusive = 501 rows**; underlying support frame labels **frames[33:534] = 41..541**; support trigger samples **17220..227220** (spacing 420 ± 2; bounds with inclusive endpoint valid); wave index identity `start=end−3200`, retained 3200 samples; all support booleans PASS.
- 19-channel harmonized order selected without duplication; finite EEG; feature non-degeneracy: `C1` min per-dimension std `0.203–0.232`, `C2` min per-dimension std `0.038–0.086`; 0 zero-variance feature dimensions, all finite.
- Repeated extraction consistency: fresh source decode/re-extraction for `slot_1` produced exact equality (`C1 max_abs_diff=0.0`, `C2 max_abs_diff=0.0`, bitwise equal arrays); all features deterministic in replay.
- Historical 26-channel read-only cache parity (3 selected scans; no cache modified):
  - Stage-D upstream `spectral` band-power cache `(567,520)` flatten `[time_block,channel,band]` vs fresh 26-channel C1: max abs diff **`0.0–9.54e-7`** (all three slots), relative RMSE `3.4e-8–3.8e-8`, tolerance `atol=2e-5, rtol=0`, **0 tolerance-failing elements**, all within tolerance.
  - S1 `covariance-v1-repair5` log-covariance cache `(567,1404)` vs fresh 26-channel logcov: max abs diff **`0.0–3.73e-9`**, relative RMSE `≤3.7e-12`, tolerance `atol=2e-5, rtol=2e-4`, **0 tolerance-failing elements**, all within tolerance.
  - 26-channel combined C2 shape `(567,1924)` finite verified; historical cache frame/trigger alignment checked against fresh loaded scan timing.
- 19-channel C1/C2 support features saved privately only; no raw target/outcome data and no full-cohort extraction.

## 4. Classification and limitations

- **C1: `SOURCE_AND_RUNTIME_QUALIFIED`** for both 19-channel harmonized support (`380-d` ordered primary; `95-d` global supporting) and historical 26-channel parity (`520-d`).
- **C2: `SOURCE_AND_RUNTIME_QUALIFIED`** for 19-channel harmonized support (`1140-d` ordered primary; `285-d` global supporting) and historical 26-channel parity (`1924-d` combined; logcov `1404-d`).
- C2 remains a fixed project-matched conventional baseline following historical S1 covariance specification, not a claim of published author reproduction. It uses no across-subject learned reference covariance; any future fitted reference/scaler/PCA must be training-fold-only.
- Both are CPU features derived from the target cohort; overlap concept does not apply to conventional baselines.
- Historical P5-B1 26-channel result remains separate and unchanged; no Ridge fitting, model selection or outcome scoring occurred in P6-A1.
