# P7-A2-R — Fresh Held-Out Synthetic Qualification Report

Stage: **P7-A2-R**. Evidence: `P7A2R_HELDOUT_QUALIFICATION_RESULTS.json`, `P7A2R_FREEZE_MANIFEST.json`, `P7A2R_FROZEN_CONFIG_V2.json`, `p7a2r_heldout_qualify.py`. **Single pre-registered run after freeze**; freeze hashes verified before held-out generation; no parameter/threshold/window changes after held-out observation. MNE **1.13.2**. No real data, payload, container, GPU, checkpoint, model fitting/scoring or outcome access.

## 1. Freeze and independence checks

- Freeze manifest verified config, development spec/results, preprocessing, fixtures, qualification library and held-out script SHA-256 hashes before any held-out fixture was generated.
- Development seeds `{5101..5112}` and held-out seeds `{7301..7312}` disjoint; both disjoint from P7-A2-P gradient seeds `{1301,2301,2302}`. No seed replacement.
- Selected primary candidate: AAS `(32,32)`. Historical comparator: AAS `(4,4)` (report/comparison only).
- Fresh frequency-response check on unseen pure-tone frequencies `[3.37, 8.73, 10.0, 13.42, 28.6] Hz`: max abs empirical-vs-analytical error **0.00254** for `(32,32)` and **0.00275** for `(4,4)` (tolerance 0.015); pass.

## 2. Primary `(32,32)` held-out results

**Stored frozen-gate result: 10/10 gating held-out fixture records PASS; fresh frequency check PASS.** These 10 records are **not** 10/10 full neural-preservation tests; separate them as follows:

| Category | Count | Gates applied | Neural preservation included? |
|---|---:|---|---|
| Standard 200 Hz gradient/neural (alpha 8.5/9.5/10.5/11.5, bursts/transients, TR 1.93/1.95) | 7 | full frozen suite: gradient template+temporal, alignment/support/finite, whole slope/corr/cov, alpha NB+band+slope+autocov, broadband 5 bands+total, transient slope/corr | **Yes — full suite 7/7 PASS** |
| Native 5000 Hz gradient/neural | 1 | gradient template+temporal, alignment/support/finite, whole slope/corr/cov, alpha slope+autocov; **frequency-specific alpha NB/band, broadband bands, transient gates excluded by `native` mode** | Partial subset only (1/1 subset PASS) |
| Combined non-overlap gradient+rank-2 BCG | 1 | gradient template+temporal, alignment/QRS/BCG artifact/support/finite, combined whole slope + alpha NB power | Limited/partial; **combined neural metrics confounded by data-dependent projector refitting (see below)** |
| Combined overlap gradient+rank-2 BCG | 1 | artifact/QRS/BCG/support/finite/gradient only; **no neural preservation gates applied** (`combined_overlap` report-only overlap risk) | **No — artifact-only qualification record** (1/1 artifact gates PASS; alpha power 0.580, slope 0.762 adverse risk) |
| Report-only stress (not among 10 gating records) | 2 | none | Reported failures/limitations below |

Independent verification therefore reports the headline as **7/7 full neural-suite standard + 1/1 native subset + 1/1 combined artifact/partial-confounded + 1/1 combined artifact-only**, not unqualified "10/10 neural preservation". Report-only stress diagnostics show the two documented intrinsic limitations below.

### Standard/native gradient-neural gating fixtures

Metric ranges across the 7 standard 200 Hz held-out fixtures (heldout alpha carriers 8.5, 9.5, 10.5, 11.5, bursts/transients, TR=1.93, TR=1.95):

| Metric | Held-out range | Gate | Result |
|---|---:|---|---|
| Gradient template residual ratio | 0.0011–0.0041 | ≤0.10 | PASS |
| Gradient temporal residual RMS ratio | 0.0665–0.1332 | ≤0.20 | PASS |
| Whole retention slope | 0.9969–1.0045 | 0.95–1.05 | PASS |
| Whole waveform correlation | 0.9915–0.9944 | ≥0.98 | PASS |
| Spatial covariance relative Frobenius error | 0.0083–0.0356 | ≤0.10 | PASS |
| Alpha narrowband power ratio | 1.0112–1.0595 | 0.90–1.10 | PASS |
| Alpha source retention slope | 1.0046–1.0288 | 0.95–1.05 | PASS |
| Broadband band power ratios (5 bands + total) | 0.9659–1.0285 | 0.90–1.10 | PASS |
| Transient slope | 0.9937–1.0021 | 0.90–1.10 | PASS |

Native **5000 Hz** held-out fixture (`held_grad_native5000`, 84 TRs, 19 channels): template residual 0.0140, temporal residual 0.0768, whole slope 1.0012, alpha narrowband power 1.0217, alpha slope 1.0108, mapping residual pass, support gate pass.

Combined gradient + `ssp_rank2` BCG:
- **Non-overlap** (`rho=0.05`): QRS pass (sensitivity 0.9925, precision 1.0, median abs time error 1.26 ms), BCG matched-domain residual 0.0150 (gate ≤0.30), INPS 274.3 (gate ≥4.0), gradient template 0.0006, temporal residual 0.0930, combined whole slope 0.9958, combined alpha narrowband power 1.0277, combined alpha slope 1.0128; all gates PASS.
- **Overlap** (`rho=0.50`, report-only overlap preservation): QRS pass (sensitivity 0.9919, precision 1.0, median abs error 1.50 ms), BCG matched 0.0172, INPS 283.6, gradient artifact gates pass; **combined alpha narrowband power 0.5803, slope 0.7621**. Frozen V2 config defines the report-only flag as `overlap_adverse_alpha_power_ratio_below=0.75`, and the code evaluates narrowband power ratio (`0.5803<0.75` → flag **true**); the historical P7-A2-P amplitude-slope `<0.75` threshold would be false/borderline here (0.7621>0.75; P7-A2-P itself reported 0.754 with adverse false). Both power (-42%) and slope (-24%) indicate substantial attenuation risk; correction/clarification of wording does not change frozen results. Artifact suppression gates remain satisfied; neural values are not pure isolated transfer (see projector caveat).

### Combined AAS+BCG data-dependent projector caveat

The combined code (`_run_combined_condition`) runs `compute_proj_ecg`/`apply_ssp_bcg` separately for the artifact-only and mixture conditions, so the fitted SSP projectors depend on the condition data (`P_A` vs `P_M`). The paired difference is

`O_M − O_A = P_M G N + (P_M − P_A) G A`

(gradient AAS linear operator `G`, artifact `A`, neural `N`), i.e. a **full-pipeline incremental effect** including projector adaptation and possible artifact leakage, **not** same-projector isolated neural transfer `P G N`. No projector matrices, fixed-projector control, or `(P_M−P_A)G A` term were stored, so these combined neural metrics cannot be independently recomputed/separated from projector adaptation. Combined **artifact/QRS/BCG/support** gates (artifact-only condition and isolated gradient condition) remain valid, but combined neural-preservation gates/numbers are confounded and are not counted as verified neural preservation; a repair/reanalysis with a fixed projector (or applying mixture-fitted projectors to both conditions and storing them) is required before any combined neural preservation claim.

## 3. Report-only stress results (reported every failure/limitation; not selection/veto)

| Stress fixture | Result | Interpretation |
|---|---|---|
| Severe nonstationarity (drift 0.25, jitter 7°, beyond gating envelope) | Gradient template residual 0.0044 PASS, neural metrics near unity (alpha NB 1.0273, slope 1.0136), **temporal residual RMS ratio 0.2285 > 0.20** | Intrinsic template-length vs nonstationarity trade-off; real scanner stability unproven; future technical pilot must STOP/monitor if temporal residual exceeds bound. |
| Exact TR-harmonic alpha carrier (8.2474227 Hz = 16/TR) | **alpha narrowband power 0.0313, alpha slope 0.0371, whole slope 0.1004, covariance error 0.9665** | Intrinsic mathematical null space of all periodic template-subtraction methods at TR harmonics; not fixable by window choice; must be disclosed for any real-data spectral feature near `m/1.94 Hz`. |

These are **failed preservation/stress conditions** in the adverse regimes above and are explicitly not claimed as passed. They define the boundary of synthetic qualification.

## 4. Historical comparator `(4,4)` held-out results

The unchanged P7-A2-P comparator `(4,4)` **fails 9/10 gating held-out fixtures** (passes only `combined_overlap` artifact-only gate mode which does not require preservation). Most frequent failed gates: whole waveform correlation (8), spatial covariance error (8), broadband band powers (7 each for theta/alpha/beta/gamma/total), transient correlation (6), whole/alpha retention slope and alpha power ratio (4 each), combined non-overlap criteria (1 each). Example alpha narrowband power ratios: 1.0729 at 8.5 Hz and 1.4614 at 10.5 Hz; both violate 0.90–1.10. This independently confirms the P7-A2-P blocker for `(4,4)` and shows that the V2 `(32,32)` selection resolves the tested realistic stochastic distortion without changing historical records.

## 5. Qualification conclusion

- **Gradient-only Protocol V2 `(32,32)`:** synthetic PASS on 7/7 standard full neural-suite held-out fixtures, 1/1 native partial-subset fixture and fresh frequency-response check; historic `(4,4)` fails 9/10 gating records.
- **Combined AAS+BCG:** artifact/QRS/BCG suppression gates pass in both combined records (1/1 non-overlap, 1/1 overlap artifact-only), but **combined neural preservation is insufficiently qualified** because the paired difference is confounded by data-dependent projector refitting; requires repair/reanalysis before pilot. Overall provisional decision is revised accordingly (see `P7A2R_SCIENTIFIC_DECISION.md`).
- **Reported contradictory/adverse results:** severe nonstationarity temporal residual failure (0.2285>0.20), exact TR-harmonic null-space failure (power 0.0313/slope 0.0371), overlap attenuation (power 0.5803/slope 0.7621; V2 power-ratio adverse flag true), combined-projector confounding, and historical `(4,4)` failure; none hidden or post-hoc tuned.
- Synthetic PASS portions establish **eligibility for future technical-pilot review only**; combined-interaction repair and real-data validation remain unresolved. EBRAINS access/licensing/exposure, FreeSurfer license, resource caps and payload metadata/SDC/slice-timing/dummy decisions remain independently blocked/unknown. **P7-A2-E is NOT AUTHORIZED.**
