# P7-A2-R — Prospective Qualification Methodology for Gradient Remediation

Stage: **P7-A2-R**. This document defines the scientific framework and predeclared thresholds used for development and frozen before fresh held-out generation (`P7A2R_FREEZE_MANIFEST.json`, `P7A2R_FROZEN_CONFIG_V2.json`). Historical P7-A2-P/P7-A1a thresholds and decisions are preserved unchanged for historical comparison and are not retroactively altered.

## 1. Scientific problem and why simpler metrics failed

Gradient AAS is a periodic neighbor-template operator. It has three distinct risk classes that must not be conflated:

1. **Systematic gradient residual** (artifact left after subtraction): the historical gradient-locked average-template RMS ratio ≤0.10 measures coherent residual, but under per-TR amplitude/phase nonstationarity the coherent average can cancel and hide large per-TR residual spikes. Residual spikes overlap EEG frequencies and can distort waveform, spectral-power and covariance features (Steyrl & Müller-Putz 2018; Benigno et al. 2020).
2. **Neural signal transfer distortion:** AAS is a linear operation on neural signals, giving frequency-dependent amplification/attenuation `H_K(f)` plus per-TR detrending and boundary effects. Exact TR-harmonic notches are intrinsic to any periodic template method. Comparing a single combined regression slope can hide severe band-specific distortion and depends on the spectral mix of a fixture.
3. **Residual-artifact contamination of the metric:** in a naive mixture, residual gradient artifact can bias waveform correlation/relative error and covariance metrics; this is separate from true neural transfer. Paired counterfactuals isolate transfer from residual artifact.

A qualification framework must separately test (i) gradient suppression, (ii) isolated neural amplitude/spectral/temporal/spatial transfer, (iii) downstream conventional band-power features, (iv) nonstationarity/edge/support trade-offs, and (v) combined gradient + rank-2 BCG behavior.

## 2. Paired synthetic counterfactual design

Every gradient/neural fixture contains deterministic, known arrays `A` (gradient artifact only), `N` (known multi-source neural truth), and common independent sensor noise `E`. Because official MNE AAS (linear detrending + linear neighbor averaging) is linear in the data for fixed triggers,

```
F(A + N) - F(A) = F(N)
```

on the corrected interior. We verified this numerically (`max abs diff = 0.0`) for K=4,8,16,32 in the Task-1 audit. Qualification therefore computes:

- **Artifact residual condition**: apply AAS to `A` alone; evaluate template residual ratio and per-TR temporal residual RMS ratio. Sensor noise/cardiac are not counted as gradient residual.
- **Isolated neural transfer**: apply AAS to `N` alone (equivalently paired counterfactual `F(A+N)-F(A)`); compare the interior result to truth `N` cropped identically. This removes residual-artifact contamination from neural-transfer metrics.
- **Combined nonlinear pipeline (qualification caveat identified during independent verification):** for gradient + cardiac/BCG (where SSP projectors depend on the data mixture), two full pipelines are run with identical artifacts and common noise: artifact-only (`A+C+E`) and mixture (`A+C+N+E`). Their output difference is the **incremental full-pipeline effect** of adding neural signal while SSP projectors are re-estimated separately per condition (`O_M - O_A = P_M G N + (P_M - P_A) G A`), not a same-projector linear isolation `P G N`. Thus the combined neural-transfer numbers can be confounded by projector adaptation/artifact leakage; artifact/QRS/BCG suppression gates (artifact-only condition and isolated gradient channel) remain valid. Independent verification flags the missing fixed-projector control/projector matrices as insufficient evidence for combined neural preservation; a future repair/reanalysis must hold the projector fixed or store/apply mixture-fitted projectors to both conditions and re-run combined qualification (not done in P7-A2-R).

Neural truth uses orthogonal spatial columns (orthonormal random mixtures) for alpha narrowband, broadband 1/f, beta oscillatory bursts and transient/ERP-like events, allowing source projection without cross-source leakage for linear gradient AAS. Fixtures vary spatial mixing, neural amplitude, artifact amplitude, drift, phase jitter, TR (1.94 and neighboring 1.93/1.95 s), sampling rate (200 Hz and native 5000 Hz), noise and gradients/BCG overlap.

## 3. Why the historical 0.95–1.05 retention criterion is preserved but reinterpreted

- **Preserved for historical comparisons:** P7-A2-P/P7-A1a fixtures using 0.95–1.05 amplitude retention remain reported with those thresholds; the P7-A2-P `(4,4)` failure is not re-scored or erased. The V2 config records historical thresholds separately.
- **Scientific applicability:** 0.95–1.05 was applied to a single aggregate regression slope; on realistic stochastic neural processes it is a reasonable **aggregate and component waveform amplitude tolerance**. It is **not** applicable as a pointwise dense frequency response bound: all finite symmetric AAS windows have exact zeros at TR harmonics and nonzero ripple; even a 64-TR-each-side window exceeds 1.05 at some non-harmonic peaks and leaves almost no support slack. Pointwise stationary-tone sweeps are therefore **stress diagnostics**, not pass/fail preservation gates.
- **New prospective tolerances derived from the same scientific target:**
  - Power is amplitude squared: historical amplitude `0.95–1.05` maps to power `0.9025–1.1025`, operationalized as **power ratio `[0.90, 1.10]`** (rounded two-decimal bounds).
  - Aggregate/alpha source waveform retention slope retains **`[0.95, 1.05]`**.
  - Waveform correlation **≥0.98** and normalized temporal autocovariance error **≤0.05** require temporal shape/correlation structure preservation beyond a global scale factor.
  - Spatial covariance relative Frobenius error **≤0.10**, consistent with a 10% power/covariance tolerance, protects multi-source spatial relationships and correlation-based downstream features.
  - Narrowband alpha power is evaluated at multiple predeclared alpha carriers away from exact TR harmonics using a finite bandwidth (±0.75 Hz; realistic nonstationary envelope/phase modulation), on the isolated source. Exact TR-harmonic carriers are reported only as intrinsic-limitation stress.
  - Conventional downstream band-power features use Welch PSD (8 s Hann, 50% overlap) integrated over **delta 1–4 Hz, theta 4–8 Hz, alpha 8–12 Hz, beta 12–30 Hz, gamma 30–45 Hz** and total **1–45 Hz** on the broadband 1/f source; each must lie in `[0.90,1.10]`.
  - Transient/ERP-like events require slope `[0.90,1.10]` and correlation `≥0.95` (direction/amplitude/shape preservation for brief nonstationary events, allowing finite-burst variability).
- **Gradient suppression tolerances:**
  - Historical gradient-locked average template residual ratio **≤0.10** is retained.
  - New per-TR temporal residual RMS ratio **≤0.20** relative to per-TR detrended input (≥96% variance attenuation) catches nonstationary/spike residual invisible to averaged templates while acknowledging inherent nonstationarity. Stress beyond the declared drift/jitter envelope is report-only and explicitly documented; it is not hidden or used to select.
- **Support:** expected Charité V=661, TR=1.94 s must leave at least S=501 potential valid frames under the 16-s history rule. Selected window is also required to pass native/TR-perturbation alignment/mapping (`≤2.5 ms`), finite output, and reproducibility; no silent support relaxation is allowed. Support slack is reported and used only as a deterministic tie-break.

## 4. Candidate set, development envelope, and selection rule (frozen)

- **Candidate configurations:** official MNE 1.13.2 AAS symmetric windows `(4,4)` historical comparator/control, `(8,8)`, `(12,12)`, `(16,16)`, `(24,24)`, `(32,32)`. Only MNE's official gradient implementation is available; no custom/off-label gradient algorithm is eligible. Windows larger than 32 TRs each side were not included because edge/support slack collapses (e.g. `(64,64)` leaves 524 potential frames, only 23 slack before any QC/contamination).
- **Gating nonstationarity envelope:** drift fraction ≤0.15, per-TR phase jitter ≤4°, amplitude jitter ≤4%, gradient amplitude 55–80 µV, neural 9.5–12 µV scale, noise 1.5 µV, alpha 8–12 Hz away from exact TR harmonics. Fixtures include 200 Hz and native 5000 Hz, TR 1.93/1.94/1.95, broadband 1/f, oscillatory bursts and transient events, combined rank-2 BCG non-overlap and overlap.
- **Report-only stress fixtures:** severe nonstationarity (drift 0.25, jitter 7°) and a narrowband carrier at exact 16/TR = 8.2474 Hz. These document intrinsic limitations; they do not select or veto a candidate.
- **Frozen selection rule:** a candidate is eligible only if it passes every gate on every non-report-only development fixture; among eligible candidates select the one minimizing the worst absolute log power ratio across all neural power gates (alpha narrowband, alpha band 8–12, broadband 5 bands + total) over standard gating fixtures; tie-break smaller window/less edge loss. Report-only stress does not enter selection.
- **Freeze rule:** candidate, thresholds, implementation hashes and fixture-generation code are frozen in `P7A2R_FREEZE_MANIFEST.json` before any fresh held-out fixture is generated. The held-out script verifies all hashes; any mismatch stops. Any held-out gating failure rejects V2 (no tuning/re-seeding). Held-out seeds are unseen and disjoint from development and P7-A2-P seeds.

## 5. Trade-off analysis covered

The development design explicitly quantifies:
- **Spectral ripple vs window length:** larger K narrows notches and lowers ripple away from harmonics (max outside harmonics 1.38→1.11 from K=4→32) but never removes harmonic nulls.
- **Nonstationarity vs template length:** larger K leaves larger per-TR residual under slow drift/phase jitter (development temporal residual up to ~0.23 for K=32 under severe stress; ≤0.133 on gating held-out). This is the core reason not to choose an arbitrarily large window.
- **Usable support vs edges:** each additional TR of window removes 2 TRs of interior support and increases minimum V for S=501 (K=32: max 588 at V661, min V 574, slack 87). `(32,32)` was selected with adequate 2.8-min slack at V661, but real-data contamination can reduce support; technical pilots must meet S=501 or STOP.
- **Gradient + BCG:** combined pipeline artifact checks preserve rank-2 BCG suppression gates (matched residual 0.015–0.017, INPS 274–284) and, on the held-out overlap fixture, paired full-pipeline alpha power was 0.580 and slope 0.762 (V2 frozen report-only `overlap_adverse_alpha_power_ratio_below=0.75` flag true because 0.580<0.75; historical P7-A2-P amplitude-slope <.75 was false/borderline for 0.754 in P7-A2-P and 0.762 here). These neural numbers are descriptive/full-pipeline incremental effects subject to the projector-refitting caveat above; they are not independent proof of pure neural attenuation or preservation. The overlap risk remains explicit and unqualified.

## 6. Failure semantics

- Any gating gate failure on any held-out gating fixture rejects Protocol V2 for this stage; all failures/contradictions must be reported.
- Any report-only stress failure is reported as documented limitation, never silently dropped.
- Synthetic PASS means **eligibility for future technical-pilot review only**; it does not establish real-data validity, cohort support, access/license compliance or authorization for P7-A2-E.
- In any future authorized P7-A2-E, any real-data failure of the predeclared thresholds triggers STOP and reporting, not ad hoc parameter/threshold/window switching; EBRAINS access/licensing/exposure/FreeSurfer/resource gates remain independent blockers.
