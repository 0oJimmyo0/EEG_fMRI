# P7-A2-P — Synthetic Fixtures Specification

Status: **synthetic-only fixtures and task-local implementation; no participant data, no neural payload, no model fitting.** Fixture parameters/seeds are frozen in `P7A2P_FROZEN_PILOT_CONFIG.json`; implementation in `p7a2p_preprocessing.py` and `p7a2p_synthetic_fixtures.py`; qualification in `p7a2p_synthetic_qualify.py`.

## 1. Separation of development and held-out fixtures

- **Development fixtures** (`seeds 1101–1103` for BCG; `seed 1301` gradient) are used only to develop/debug components and perform development-only diagnostics (e.g., AAS window sensitivity). They are not used for pass/fail claims in the final held-out qualification.
- **Held-out qualification fixtures** (`seeds 2201–2207` for BCG; `2301–2302` gradient; alignment/QC/support fixture seeds fixed separately) are generated independently with different parameter ranges/seeds and evaluated once under frozen thresholds. No held-out tuning, fixture replacement or threshold relaxation occurred after the frozen qualification run; any implementation repair is recorded in `P7A2P_SYNTHETIC_QUALIFICATION_REPORT.md` §6 and applied deterministically to both development and held-out runs only when it corrected a fixture/script bug (not threshold tuning).
- **Synthetic success cannot establish real-data validity.** All fixtures are approximations; adverse cases and limitations are reported.

## 2. BCG/neural fixtures (`generate_bcg_fixture`)

Each fixture has 19 standard EEG channels at 200 Hz (same exact ordered 19 names required by C1/C2/CBraMod/LaBraM), synthetic ECG channel, synthetic EOG channel (not used in BCG gate), and known ground-truth components:

- **Cardiac artifact:** `cardiac_rank` (2–4) orthonormal spatial modes with distinct temporal kernels (fast 8 Hz pulsatile, slow Gaussian, 14 Hz oscillatory, slow 4th mode), beat-to-beat amplitude/latency/width variation, slow temporal envelope per mode, slow baseline drift, and variable RR intervals generated with respiratory sinus arrhythmia plus stochastic RR variation (`rr_cv`); mean HR 60–92 BPM. Not rank-1, not stationary.
- **ECG:** realistic P/Q/R/S/T morphology (uV), variable RR, optional per-beat timing jitter (`qrs_jitter_ms`) and QRS errors (`qrs_error_rate`: missed beats plus false spikes away from true beats); true ECG peak times stored for sensitivity/precision/time-error evaluation.
- **Neural truths:**
  - **Narrowband alpha-like:** nonstationary 10 Hz carrier with slow amplitude modulation, phase drift and noise-like phase modulation; spatial pattern with controlled overlap `alpha_overlap_rho` with dominant cardiac spatial vector (non-overlap fixtures 0.05; held-out overlap fixture 0.50; dev fixture ranges).
  - **Broadband neural:** 1/f-like band-limited (1–45 Hz) temporal signal on an orthogonal spatial pattern.
  - **Transient neural:** multiple Gaussian-windowed 5–11 Hz bursts/ERP-like transients on an orthogonal spatial pattern (present when `transient=true`).
  - **Noise:** independent Gaussian measurement noise (`noise_uv` 2–5 uV).
- **Fixture list:**
  - Development: `dev_rank2_orth` (rank2, HR72, 120 s), `dev_rank3_nonstationary` (rank3, HR68, 150 s, slow drift), `dev_qrs_noisy` (rank2, HR82, 120 s, QRS error 4%).
  - Held-out: `held_rank2_variable_rr` (rank2, HR60, rr_cv .18, 150 s), `held_rank3_nonstationary_slow` (rank3, HR70, 180 s, strong slow drift), `held_rank4_dense` (rank4, HR88, 150 s, QRS error 2%), `held_broadband_transient` (rank3, HR64, 150 s, strong broadband/transient), `held_qrs_errors` (rank2, HR92, 120 s, QRS error 5%, jitter 18 ms), `held_low_snr` (rank2, HR74, 120 s, noise 5 uV, weak alpha), `held_overlap_alpha` (rank2, HR76, 120 s, alpha spatial ρ=0.50 with cardiac dominant mode).

## 3. Gradient, synchronization and sampling fixtures

- **Gradient fixtures** (`generate_gradient_fixture`): constant spatial gradient topography across TRs with slow amplitude drift, per-TR phase jitter, high-frequency 23/55/113 Hz gradient waveform plus exponential transient; independent-orthogonal neural 10 Hz nonstationary alpha + broadband; noise; TR 1.94 s. `dev_gradient_200hz` (50 volumes, 200 Hz), `held_gradient_200hz` (64 volumes, 200 Hz), `held_gradient_native_5000hz` (24 volumes, 5000 Hz native chain). Fixtures test AAS template residual and symmetric neural retention; native 5000 Hz verifies native AAS/interior crop chain before resampling.
- **Resampling fixture:** 20 s 5000 Hz 19-channel 10 Hz + 150 Hz input; verifies 200 Hz passband amplitude error ≤1%, alias 150 Hz→50 Hz ratio <1e-3, bitwise determinism, and 661-trigger mapping residual ≤2.5 ms.
- **Five-dummy/alignment fixture cases** (`make_alignment_cases`, TR1.94, 5000 Hz spacing 9700 samples): H0 661/661; H1 666 triggers/661 BOLD leading evidence; H2 666/661 trailing evidence; H3 666/666 BOLD dummies present; H4 ambiguous 666/661 no evidence (must FAIL/STOP); missing trigger; duplicate trigger; jitter >2 raw samples; 500 ppm clock drift (must FAIL).
- **EOG fixture:** 19 EEG + EOG channel, 90 s, 10 Hz neural tone + repeated synthetic blinks; tests official EOG SSP blink reduction ≥0.90 and neural retention ≥0.95.
- **Channel QC cases:** good 19 channels; flatline required channel; nonfinite required channel; RMS outlier channel; missing/renamed required channel.
- **TR 1.94 s contamination/support fixture:** 19-channel 200 Hz synthetic record representing V=661 saved volumes / 653 corrected interior TR frames after AAS `(4,4)` crop; clean record should yield exactly 644 contiguous valid frames (trigger indices 13–656); single injected direct contamination frame 300 should propagate to HRF-positive contaminated frames 300–305 and reduce longest contiguous valid support; channel QC false must yield 0 valid; refractory cluster rule unit test with synthetic detected events `[100,101,102]` (retain 101); boundary-straddling ECG probe.

## 4. Known fixture limitations (explicit)

- Synthetic EEG has 19 scalp channels (Charité raw has 61) and simplified volume-conduction/spatial topographies (random orthonormal subspaces plus controlled overlap) rather than real forward-modeled head anatomy; realistic multi-rank/nonstationary breadth is targeted but cannot capture real sensor noise/electrode impedance/artifact complexity.
- Synthetic cardiac waveforms are simplified kernels; real BCG may include additional mechanical/respiration harmonics, electrode motion, and rank variability beyond tested modes.
- Synthetic neural ground truth is known and noise is additive Gaussian; real neural signals have non-Gaussian, subject-specific and state-dependent structure; no external-scanner reference EEG is available in this task.
- Synthetic gradient fixture models amplitude drift/phase jitter/harmonics but not slice-level switching waveforms or real scanner gradient nonlinearity; native 5000 Hz chain verified only on a short 24-volume fixture.
- Synthetic 10 Hz alpha carrier interacts with TR phase via fixed-window AAS templates; this exposed a real method limitation (see qualification report), not a real-data validation.
- EOG/ECG synthetic morphologies are simplified; real artifact/trigger files and montage/channel labels remain payload-unverified.
- Synthetic success is necessary-but-not-sufficient; no real-data validity claim is made.
