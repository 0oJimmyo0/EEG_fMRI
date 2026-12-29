# P7-A2-P — Synthetic Qualification Report

Status: **synthetic qualification executed task-locally (CPU only, 8-core cap respected via 1-thread setting; no real participant data, no neural payload, no model fitting/GPU/checkpoint).** All numeric results are deterministic and stored in `P7A2P_SYNTHETIC_QUALIFICATION_RESULTS.json`; development-only AAS window/component diagnostics in `P7A2P_DEV_DIAGNOSTICS.json`. Config: `P7A2P_FROZEN_PILOT_CONFIG.json`. Independent verification: `p7a2p_verify.py` → `P7A2P_VERIFICATION_RECEIPT.json`.

## 1. Overall summary

| Component / check | Result | Notes |
|---|---|---|
| Trigger alignment / five-dummy hypotheses / sync error cases | **ALL 9 TEST CASES PASS** | H0/H1/H2/H3 unique mappings pass; ambiguous 666/661 without evidence fails/STOP; missing/duplicate/jitter/>100 ppm drift fail; mapping residual 0.0 ms; support max 644 for V661 TR1.94 `(4,4)` |
| Sampling conversion 5000→200 Hz | **PASS** | passband error 1.07e-5 ≤0.01; alias ratio 1.05e-5 <0.001; bitwise deterministic; trigger mapping residual 0.0 ms |
| EOG SSP blink/neural | **PASS** | 1 projector; blink reduction 0.999992 ≥0.90; neural retention 0.99904 ≥0.95 |
| Channel QC cases (good/flatline/nonfinite/outlier/missing) | **ALL 5 PASS** | expected flags detected exactly; no interpolation |
| QRS detection/refractory on held-out ECG fixtures | **ALL 7 PASS** | sensitivity 0.977–1.000; precision 0.994–1.000; median timing error 1.04–1.45 ms; no retained RR <0.25 s; refractory cluster rule retains 101 from [100,101,102] |
| Contamination/support TR1.94 | **PASS** | clean 644 valid contiguous frames [13–656]; single outlier at frame 300 gives HRF-positive contaminated frames 300–305 and longest valid 342; channel QC fail → 0 valid |
| Gradient AAS residual ≤0.10 | **PASS all 3 fixtures** | residual 0.00935 (dev 200 Hz), 0.00487 (held 200 Hz), 0.03380 (held native 5000 Hz) |
| Gradient AAS symmetric neural retention 0.95–1.05 | **FAIL all 3 fixtures** | combined neural retention 1.151–1.175; component alpha retention 1.185–1.194; broadband ≈0.997 → **methodology blocker** |
| BCG held-out hard gates | **Only `ssp_rank2` passes 7/7** | OBS/SSP rank1/rank3/ICA alternatives fail artifact or neural preservation; overlap fixture alpha retention 0.754 (report/adverse-risk) |
| **Overall implementation qualification** | **Implementation/synthetic harness PASS** | arithmetic, alignment, resampling, EOG, QC, support, QRS and BCG comparisons verified; no crashes/fabrication |
| **Overall methodology qualification** | **FAILED / BLOCKED** | gradient AAS `(4,4)` narrowband distortion fails symmetric neural-preservation criterion; BCG overlap attenuation risk unresolved; synthetic pass not real-data validity |

## 2. Trigger alignment / dummy hypotheses / synchronization

`resolve_dummy_alignment` validated all 9 synthetic cases (config frozen hypotheses H0–H4; TR 1.94 s; 5 kHz spacing 9700 samples):

| Case | Expected | Observed | Key metrics |
|---|---|---|---|
| H0 no-dummy 661/661 | PASS | PASS_UNIQUE_ALIGNMENT (H0) | residual 0.0 ms; drift 0 ppm; support 644 |
| H1 leading5 666/661 + leading evidence | PASS | PASS_UNIQUE_ALIGNMENT (H1) | drops first 5 triggers; effective 661; support 644 |
| H2 trailing5 666/661 + trailing evidence | PASS | PASS_UNIQUE_ALIGNMENT (H2) | drops last 5 triggers; effective 661; support 644 |
| H3 BOLD dummies 666/666 | PASS | PASS_UNIQUE_ALIGNMENT (H3) | discards first 5 BOLD + first 5 triggers; effective 661; support 644 |
| H4 666/661 no evidence | FAIL/STOP | FAIL_AMBIGUOUS_DUMMY_ALIGNMENT | H1 vs H2 count degeneracy detected; requires sidecar/timestamp evidence |
| H4 missing trigger (660/661) | FAIL | FAIL_TRIGGER_VALIDATION | jitter/interval/nonlinear residual/drift failures |
| H4 duplicate trigger | FAIL | FAIL_TRIGGER_VALIDATION | duplicate/non-increasing/jitter/residual |
| H4 jitter >2 raw samples | FAIL | FAIL_TRIGGER_VALIDATION | jitter_samples=3 >2 |
| H4 500 ppm clock drift | FAIL | FAIL_TRIGGER_VALIDATION | drift 499.999 ppm >100; cumulative 640.2 ms >50 ms |

Note: 8 ppm linear drift (P7-R0 scenario) passes with tiny residual after linear fit; config now explicitly bounds absolute linear drift ≤100 ppm and cumulative ≤50 ms. H1/H2 ambiguity is a real payload-resolution requirement: no mapping will be chosen from counts alone.

## 3. BCG method comparison (held-out fixtures; frozen thresholds before held-out)

Thresholds: matched-domain template residual ≤0.30; INPS harmonic ratio ≥4.0; non-overlap narrowband/transient neural retention 0.95–1.05; broadband 0.90–1.05; overlap fixture (`held_overlap_alpha`) narrowband report-only with adverse flag <0.75.

| Method | Held-out pass count | Worst matched residual | Worst INPS | Min alpha retention (all) | Min broadband | Min transient | Adverse / failure notes |
|---|---:|---:|---:|---:|---:|---:|---|
| no_correction | 0/7 | 1.000 | 1.00 | 0.997 | 0.996 | 0.963 | artifact negative control fails |
| ssp_rank1 | 0/7 | 0.603 | 2.48 | 0.997 | 0.996 | 0.963 | under-removes multi-rank BCG |
| **ssp_rank2** | **7/7** | **0.282** | **5.59** | **0.754** (overlap only; non-overlap ~0.995) | **0.996** | **0.963** | passes hard gates; overlap alpha 0.754 = 24.6% attenuation risk (just above 0.75 adverse flag); real-data preservation unproven |
| ssp_rank3 | 4/7 | 0.071 | 10.84 | 0.034 | 0.032 | 0.964 | over-removes neural on multiple fixtures |
| obs_rank1 | 0/7 | 0.189 | 4.93 | 0.597 | 0.835 | 0.806 | temporal basis attenuates neural |
| obs_rank2 | 0/7 | 0.183 | 5.79 | 0.246 | 0.798 | 0.753 | severe alpha/broadband attenuation |
| obs_rank4 | 0/7 | 0.173 | 8.17 | 0.149 | 0.679 | 0.660 | best artifact suppression but severe neural loss |
| ica_ecg_top1 | 0/7 | 0.965 | 1.11 | 0.985 | 0.952 | 0.963 | fails artifact suppression |
| ica_ecg_top2 | 6/7 | 0.803 | 1.48 | 0.986 | 0.952 | 0.963 | fails `held_rank4_dense` artifact |

Per-fixture `ssp_rank2` (held-out): matched residual 0.046 / 0.060 / 0.282 / 0.053 / 0.091 / 0.060 / 0.054; INPS 10.00 / 10.61 / 5.59 / 11.08 / 9.63 / 11.98 / 9.75; narrowband retention ~0.995–1.000 except overlap 0.754; broadband 0.996–1.002; transient 0.963–1.018; all finite. Development summary: `ssp_rank2` 3/3 pass; `ica_ecg_top2` 3/3 pass; `ssp_rank3` 1/3; others 0/3—consistent with held-out adverse behavior. QRS sensitivity/precision passes all held-out (see §4).

**Adverse cases / limitations:**
- PCA-OBS rank 4 reduces matched template residual to ~0.173 and raises INPS to ~8.2 but destroys narrowband (min 0.149), broadband (0.679) and transient (0.660) neural components—demonstrating why a single template-RMS criterion is scientifically invalid and why temporal OBS is rejected as sole method.
- SSP rank 3 over-removes neural because higher spatial components include neural/noise directions—showing multi-rank SSP must be limited to predeclared rank with neural checks; rank 2 hurts alpha by 24.6% on partially overlapping fixture (ρ=0.5) vs theoretical spatial bound √(1−0.25)=0.866; real overlap unknown.
- ICA-ECG top2 passes 6/7 but fails dense rank-4 cardiac artifact; adding more ICA components would be post-held-out method tuning and was not done.
- CWL reference regression is not applicable to Charité (no CWL channels; only 2 ECG + 1 EOG), documented limitation; synthetic fixtures cannot establish real-data validity; all methods require predeclared real-data diagnostics/STOP rules in any future authorized P7-A2-E.

## 4. QRS / ECG results

Held-out fixtures: sensitivity 0.977–1.000, precision 0.994–1.000, median absolute timing error 1.04–1.45 ms, detected=retained events (refractory duplicates not triggered by these ECG morphologies; the dedicated boundary/refractory rule test retained 101 from synthetic [100,101,102]); all pass sensitivity ≥0.95, precision ≥0.95, error ≤20 ms. Real Charité ECG with 2 ECG channels remains to be checked for noise/polarity/QRS detection; protocol uses 'ECG' exact channel after payload mapping verification.

## 5. Gradient AAS adverse finding and development-only remedy evidence

All three gradient fixtures pass gradient residual criterion ≤0.10 (0.00935 dev 200 Hz; 0.00487 held 200 Hz; 0.03380 held native 5000 Hz) but fail symmetric neural retention because a narrowband 10 Hz alpha-like component is amplified:
- Combined neural retention: dev 1.175; held 200 Hz 1.163; held native 5000 Hz 1.151 (allowed 0.95–1.05).
- Component decomposition (development diagnostic): alpha retention 1.194–1.205; broadband retention 0.996–0.998. Root cause: MNE AAS `(4,4)` neighbor-template averaging at TR1.94 s produces a coherent negative-phase template for 10 Hz carrier (phase step 0.4 cycles/TR); subtractive correction adds ~20% alpha amplitude. This is a real method-frequency interaction, not an API bug.
- **Development-only** AAS window sensitivity (`dev_gradient_200hz` seed 1301 only; held-out not tuned):

| Window | Gradient residual ratio | Alpha retention | Broadband retention |
|---|---:|---:|---:|
| (4,4) frozen | 0.00935 | 1.205 | 1.000 |
| (8,8) | 0.01582 | 1.029 | 1.001 |
| (16,16) | 0.04466 | 1.037 | 1.002 |
| (20,20) | 0.08642 | 1.003 | 0.996 |

- This suggests a large-window AAS or approved alternative could remedy the neural distortion, but changing `(4,4)` after held-out observation would be silent tuning of the frozen protocol. **Frozen v1 remains failed**; remedy requires a versioned pre-access protocol v2 with fresh independent held-out fixtures, adjusted edge/support arithmetic (`window=(8,8)` → max support `V−16−ceil(16/TR)=636` for V=661; min V for S=501 is 526), and independent verification. Alternatively retain `(4,4)` and record the methodology blocker (current classification).

## 6. Implementation repairs / bug record (transparent, deterministic)

During synthetic implementation/qualification, the following root-caused issues were fixed before final synthetic results; failed intermediate runs/logs preserved in task-local scratch/not committed; none changed thresholds after held-out freeze:
1. **Gradient fixture spatial-topography rotation bug:** initial fixture rotated spatial gradient pattern across TRs (`Q[:, k%4]`), making AAS neighbor template average cancel the artifact and producing a misleading residual ratio; fixed to constant spatial topography across TRs (realistic fixed geometry) with per-TR phase/amplitude jitter; also separated gradient/neural spatial bases with independent QR to avoid metric interference.
2. **Gradient neural metric inflation from stationary 10 Hz tone:** initial pure stationary carrier had deterministic AAS phase interaction; fixture updated to nonstationary amplitude/phase-modulated alpha; separate alpha/broadband truth arrays added for component diagnostics. The adverse AAS frequency interaction remained (correctly detected as failure).
3. **Alignment clock-drift criterion:** initial 8 ppm linear drift test passed because linear fit residual is near-zero; added explicit absolute linear drift ≤100 ppm and cumulative drift ≤50 ms gates and changed test to 500 ppm; 8 ppm remains accepted with tiny residual (negligible 10 ms over 22 min) and documented.
4. **Support contamination test shape bug:** `np.outer` order corrected; synthetic support test then verified 644 clean / 342 contaminated / 0 QC-fail.
5. **Overlap-fixture gate bug:** qualification script initially applied narrowband hard gate to `held_overlap_alpha` despite frozen config marking overlap report-only; corrected to match frozen config (`broadband`, `transient` hard; overlap narrowband report/adverse flag; `is_overlap` flag). No threshold change.
6. **QRS boundary/refractory test:** initial boundary-straddle probe did not create duplicates; added explicit `dedup_refractory_events` helper and unit test with 1-sample cluster `[100,101,102]` (kept highest filtered amplitude 101, dropped 100/102), plus QRS error/jitter held-out fixtures.
7. **Statistical scripts separate (see statistical report/repair record):** fixed Holm adjustment axis/order and simulated effect sign bugs before final operating-characteristic results; no statistical threshold weakening.

## 7. Unresolved limitations and prerequisites

- **Gradient AAS methodology blocker** (above) prevents `READY_FOR_PILOT_REVIEW`.
- **BCG overlap risk**: `ssp_rank2` overlap alpha retention 0.754 near 0.75 adverse flag; real-data overlap and neural preservation unverified; no real-data reference. A future P7-A2-E must predeclare real-data artifact + neural-preservation proxy criteria and STOP on failure, with no post-outcome rank/method tuning.
- **Real EEG channel mismatch**: fixtures use 19 EEG channels; Charité raw has 61 EEG +2 ECG+1 EOG. Need payload channel mapping/required-19 audit, per-channel flatline/QC, exact ECG selection among 2 ECG channels, montage/reference verification.
- **Real QRS/ECG and trigger/dummy** behavior cannot be fully validated synthetically; H1/H2 ambiguity requires sidecar/timestamp evidence.
- **fMRIPrep/DiMo target** not executed; resource/container/SDC decisions remain unverified (see resource plan).
- **No real-data validity, cohort eligibility or external replication claim** is made; synthetic pass is not a substitute.
