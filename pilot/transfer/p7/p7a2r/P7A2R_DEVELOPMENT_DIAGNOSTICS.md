# P7-A2-R — Development Diagnostics and Candidate Selection

Stage: **P7-A2-R**. Evidence: `P7A2R_DEVELOPMENT_SPEC.json`, `P7A2R_DEVELOPMENT_RESULTS.json`, `p7a2r_development.py`, `p7a2r_qualify_lib.py`. This was a **development-only** evaluation; fresh held-out fixtures (seeds 7301–7312) were not generated or read by the development runner. Protocol V2 was then frozen (`P7A2R_FREEZE_MANIFEST.json`) before held-out execution.

## 1. Candidate set and development fixtures

Official MNE 1.13.2 AAS symmetric windows `(4,4)`, `(8,8)`, `(12,12)`, `(16,16)`, `(24,24)`, `(32,32)` were evaluated on 10 gating development fixtures plus 2 report-only stress fixtures:

- Gating standard: alpha carriers 8.0, 9.0, 10.0, 11.0, 12.0 Hz; stochastic 1/f broadband, nonstationary envelopes, beta bursts, transient events; gradient drift 0.08–0.14, phase jitter 2.0–3.5°, amplitude 60–75 µV; TR 1.94 and 1.95 s; 200 Hz plus one native **5000 Hz** fixture (19 channels, 84 TRs).
- Gating combined: gradient + rank-2 BCG (`ssp_rank2`, frozen from P7-A2-P) non-overlap (ρ=0.05) and overlap (ρ=0.50) fixtures.
- Report-only stress: severe nonstationarity (drift 0.25, jitter 7°); narrowband alpha at exact `16/TR = 8.2474 Hz` harmonic.

Predeclared thresholds: gradient template residual ≤0.10; per-TR temporal residual RMS ratio ≤0.20; aggregate/alpha slope 0.95–1.05; all band/narrowband power ratios 0.90–1.10; spatial covariance relative Frobenius error ≤0.10; waveform correlation ≥0.98; temporal autocovariance error ≤0.05; transient slope 0.90–1.10 and correlation ≥0.95; mapping residual ≤2.5 ms; expected support at V661 ≥501; combined non-overlap slope 0.95–1.05 and alpha narrowband power 0.90–1.10; combined BCG matched residual ≤0.30, INPS ≥4.0, QRS pass.

## 2. Candidate results and frozen selection

| Window | Eligible (all gating gates pass) | Gating fixtures failed | Worst abs log neural power ratio | Selected |
|---|---:|---:|---:|---:|
| (4,4) historical | No | 9 / 10 | 0.3896 | No |
| (8,8) | No | 7 / 10 | 0.1797 | No |
| (12,12) | No | 1 / 10 (`alpha9p0`) | 0.1338 | No |
| (16,16) | No | 1 / 10 (`alpha12p0`) | 0.1014 | No |
| (24,24) | **Yes** | 0 | 0.0717 | No |
| (32,32) | **Yes** | 0 | **0.0468** | **Yes** |

Selection rule (frozen): among eligible candidates choose minimum worst absolute log neural power ratio across alpha/narrowband/broadband band-power gates; tie-break smaller window/edge loss. `(32,32)` beats `(24,24)` on spectral fidelity (0.0468 vs 0.0717) while both pass all gates. `(4,4)`/`(8,8)` show broad failure (correlation, covariance, alpha and broadband power); `(12,12)` and `(16,16)` fail only at specific alpha-frequency fixtures, illustrating why selecting by 10 Hz alone (where `(8,8)` looks good) would be scientifically unsafe.

Linearity check on the standard `dev_grad_alpha10p0` fixture: paired `F(A+N)-F(A)` vs isolated `F(N)` max abs diff **0.0** for `(32,32)` (verified for every candidate in development).

## 3. Selected `(32,32)` development diagnostics

| Fixture | Template residual | Temporal residual RMS | Alpha NB power ratio | Alpha slope | Whole slope | Spatial cov error |
|---|---:|---:|---:|---:|---:|---:|
| alpha8.0 | 0.0026 | 0.0711 | 1.0473 | 1.0219 | 1.0009 | 0.0244 |
| alpha9.0 | 0.0011 | 0.0899 | 1.0403 | 1.0187 | 0.9991 | 0.0216 |
| alpha10.0 | 0.0016 | 0.1056 | 1.0300 | 1.0144 | 0.9995 | 0.0177 |
| alpha11.0 | 0.0001 | 0.1279 | 1.0259 | 1.0123 | 0.9956 | 0.0125 |
| alpha12.0 | 0.0003 | 0.0951 | 1.0104 | 1.0053 | 0.9977 | 0.0096 |
| bursts/transients | 0.0015 | 0.1077 | 1.0293 | 1.0142 | 0.9998 | 0.0167 |
| TR=1.95 s | 0.0018 | 0.0901 | 1.0070 | 1.0034 | 0.9975 | 0.0090 |
| native 5000 Hz | 0.0170 | 0.0704 | 1.0326 | 1.0146 | 0.9905 | 0.0157 |
| combined non-overlap | 0.0011 | 0.0905 | 1.0278 (combined) | 1.0117 (combined) | — | — |
| combined overlap (ρ=.5) | 0.0046 | 0.0951 | 0.5700 (combined) | **0.7549** | — | — |

Combined `ssp_rank2` artifact checks for `(32,32)` dev: non-overlap BCG matched residual 0.0164, INPS 301.4, QRS pass; overlap BCG matched 0.0174, INPS 249.6, QRS pass. Overlap alpha attenuation remains adverse (power ratio 0.570, slope 0.755 <0.75 threshold; P7-A2-P overlap risk reproduced), even though artifact suppression passes.

Band-power ratios (broadband source, all five bands + total) for `(32,32)` standard dev fixtures ranged 0.966–1.029, within `[0.90,1.10]`; all remaining gates (whole waveform correlation, temporal autocovariance error, transient slope/correlation, native/combined criteria) passed. Full per-fixture summary/gate-failure details are in `P7A2R_DEVELOPMENT_RESULTS.json`.

## 4. Report-only stress results (reported, not selection/veto)

- **Severe nonstationarity** (drift 0.25, jitter 7°): `(32,32)` temporal residual RMS ratio **0.226** >0.20 gating bound, while gradient template residual remains 0.0025 and neural spectral metrics remain near unity (alpha NB 1.031, slope 1.014, covariance 0.020). `(24,24)` was 0.239. This documents the intrinsic template-length vs nonstationarity trade-off; the severe regime lies outside the predeclared gating envelope (drift ≤0.15, jitter ≤4°). Real-data stability must be tested in any future technical pilot.
- **Exact TR-harmonic notch** (narrowband 8.2474 Hz =16/TR): `(32,32)` alpha NB power **0.0313**, alpha slope **0.0371**, covariance error 0.967. This confirms the analytical null space intrinsic to periodic AAS; not fixable by changing K. Any future real-data analysis must disclose and monitor harmonic-locked spectral features.

## 5. Development conclusion

`(32,32)` is selected as the sole primary V2 candidate under the predeclared development rule; `(24,24)` also passed development but had higher worst power distortion. Historical `(4,4)` remains the unchanged comparator/report reference. Protocol V2/config and code were frozen before fresh held-out generation. These development results do **not** establish held-out qualification or real-data validity.
