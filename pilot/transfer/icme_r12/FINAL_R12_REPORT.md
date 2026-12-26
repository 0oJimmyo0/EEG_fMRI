# ICME-R12 Final Report — Prediction-Energy Theory and Methodological Validation

**Stage:** ICME-R12 (R12A–R12E). **Starting verified HEAD:** `3d1088a704a80b3541849a98db60aa3e4d6af1e6` on `codex/t0-transfer` (PR #3). **Pre-execution freeze commit:** `6c5e321e93d93a57dc153e176d2fc2032774b625` (`R12_PROTOCOL.md`, `R12_FROZEN_CONFIG.json`, `R12_PROTOCOL_FREEZE_MANIFEST.json`). **Scope:** public literature/official implementations, analytical derivations, controlled synthetic validation, train-only diagnostic/control evaluation, and frozen retrospective ds007216 diagnostics; no new participant data, downloads, checkpoints, neural training, GPU jobs, manuscript drafting, or third-dataset worktree/outcome access.

**Final decision:** `PREDICTION_ENERGY_THEORY_ESTABLISHED_CONTROL_AND_RETROSPECTIVE_IID_PROXY_NOT_SUPPORTED` (`R12_SCIENTIFIC_DECISION.json`).
**Independent verification:** **PASS** (75/75 checks, 0 failures; `R12_INDEPENDENT_VERIFICATION_RECEIPT.json`).

## 1. R12A — Focused novelty review

Thirteen primary works/implementations were compared (`R12A_NOVELTY_REVIEW.md`, `R12A_LITERATURE_MATRIX.csv`). Nearest work: Bomatter & Gouk (NeurIPS 2025) on participant diversity vs segments in EEG; Ooi et al. (Nature 2025) on sample-size/scan-time prediction scaling; NeuroBOLT (NeurIPS 2024) and NeuroSync-Bench (arXiv:2612.10634) on EEG–fMRI representation/leakage-aware evaluation; and statistical work on random-X Ridge risk, effective/predictive degrees of freedom and representation risk decomposition (Hsu et al.; Mourtada; Tsigler & Bartlett; Janson et al.; Kaufman & Rosset; Ye; Luan et al.; Dubois et al.; Hewitt & Liang).

**Established:** Ridge risk/spectrum dependence; effective df as a scalar shrinkage summary and its limitations under selection; participant-count vs segment-count non-equivalence; leakage/shortcut controls. **No direct prior work** was found that derives and validates the conditional null prediction-energy mechanism for participant-allocation/representation comparisons under the frozen standardized intercept-inclusive Ridge readout, or evaluates a train-only null-energy-budget complexity control against matched effective df/fixed normalized penalty with known-signal preservation. The defensible novelty is bounded methodological synthesis + exact diagnostic/counterexample + validation/mitigation test, not a new general learning theorem; no exact NeuroBOLT replication claim.

## 2. R12B — Analytical mechanism and exact counterexamples

Derivations: `R12B_ANALYTICAL_DERIVATIONS.md`; numerical fixtures: `R12B_DERIVATION_VERIFICATION.json` (**PASS, 35/35 checks, 0 failures**).

For standardized, centered, intercept-inclusive Ridge with training design $X$, evaluation design $X^{(e)}$ and fixed/target-independent penalty $\lambda$, predictions are $\hat P=L_\lambda Y$ with
$L_\lambda=\mathbf1_m w^T+M_\lambda$, $w=\mathbf1_n/n$, $M_\lambda=\tilde Z^{(e)}(Z_c^TZ_c+\lambda I)^{-1}Z_c^T$.
For null training targets with mean $\mu_r$ and covariance $\Sigma_r$:
$$\mathbb E[\mathcal E(\hat P)\mid X,X^{(e)},\lambda]
=\frac1q\sum_{r=1}^q\frac1{V_r}\left[\mu_r^2+\frac1m\operatorname{tr}(L_\lambda\Sigma_rL_\lambda^T)\right].$$
For i.i.d. zero-mean rows this becomes
$$\frac1q\sum_r\frac{\sigma_r^2}{V_r}\left[\frac1n+\frac1m\|M_\lambda\|_F^2\right]
=\frac1n+\frac1m\sum_i\|T_e(:,i)\|^2\frac{s_i^2}{(s_i^2+\lambda)^2}\quad(\sigma_r^2=V_r),$$
with $d_{\mathrm{eff}}=\sum_i s_i^2/(s_i^2+\lambda)$ and random-X matched-spectrum energy governed by $d_2=\sum_i(s_i^2/(s_i^2+\lambda))^2$, plus the $1/n$ intercept term. Under block/temporal target covariance $\Sigma_r$, the exact block trace replaces the scalar $d_2$ and is not a universal multiple of the i.i.d. formula.

**Null algebra:** $\mathrm{NMSE}_r=\mathrm{ZeroNMSE}+\mathcal E_r+\mathcal A_r$; $\mathcal A=-2/(mq)\sum Y^{(e)}P/V$. For participant-disjoint zero-mean null targets, $\mathbb E[\mathcal A]=0$, so
$G_r=\Delta\mathcal E_r+\Delta\mathcal A_r$ has $\mathbb E[G_r]=\mathbb E[\Delta\mathcal E_r]$, and $I_{r,\mathrm{ref}}=\Delta\mathcal E_r-\Delta\mathcal E_{\mathrm{ref}}$ (+ alignment), while Arm A−C difference is an energy difference plus alignment difference. Thus null-target allocation interactions can be pure prediction-energy artifacts.

**Exact counterexamples:**
- Same $d_{\mathrm{eff}}=1$ at $\lambda=1$: spectra $S_A^2=(1,1)$ and $S_B^2=(49,19/981,1/999)$ give random-X energy $K_A=0.01500$ vs $K_B=0.01961$ (**+30.7%**) because $d_2=0.500$ vs $0.961$.
- Same train spectrum, same $d_{\mathrm{eff}}=1$: evaluation covariance aligned to direction 1 vs direction 3 gives centered energy weight ratio **19.6×** ($0.0196$ vs $0.000999$).
- Fixed normalized penalty $\alpha_{\mathrm{norm}}=1$ gives different achieved df at $p=60$ vs $p=200$; fixed-df bisection matches df ($<10^{-7}$) across dimensions while its realized energy still varies through $d_2$, eval covariance, and temporal correlation.
- Data-dependent CV selection: 4,000-draw small-design MC selected mean energy 0.0643 (SE 0.0014) vs best fixed-alpha 0.0452, a positive selection excess +0.0191; selection counts spread over alphas.

## 3. R12C/R12D — Synthetic mechanism validation and diagnostic/control evaluation

**Frozen design:** 8 null scenarios × 600 independent repetitions (i.i.d. and AR(1) targets; dimensions 380/800/1140; isotropic, power-law/Toeplitz, rank-8 spiked, participant shifts, temporal redundancy); 3 known-signal scenarios × 4 SNR levels × 200 repetitions; 13 evaluation participants × 64 ROIs; N3=3×120 vs N9=9×40. Eight readouts: tuned Ridge Arm A, matched df $\rho=.01/.05$, fixed normalized $\alpha=100$, and null-energy-calibrated controls NEC with $\rho_0\in\{.01,.05,.10,.25\}$ (primary NEC_0.05). The train-only diagnostic uses inner participant-fold held-out features and no evaluation features/targets.

**Analytic validation:** on all 84 i.i.d.-target fixed-arm cells the analytic $K_{\mathrm{exact}}$ agrees with synthetic realized energy within tolerance (**84/84 = 100%**; median observed/predicted ratio 1.0000). Under AR(1) target correlation, realized energy exceeds the i.i.d. proxy by **median 4.47×** (range 1.40–5.52×), confirming the block-covariance term. Pooled across i.i.d.+correlated fixed-arm cells, Spearman rank calibration is only **0.740** ($K_{\mathrm{train}}$; $K_{\mathrm{exact}}$ 0.743) because temporal inflation changes the cross-scenario rank scale, although within-i.i.d. descriptive rank correlation is 0.984 ($K_{\mathrm{train}}$) / 0.997 ($K_{\mathrm{exact}}$) and within-correlated cells 0.958. The predeclared pooled rank criterion ($\ge0.80$) is **not met**. NEC_0.05 realized-energy max/min across scenarios/allocations is 4.64 (predeclared target ≤1.25) → calibration failure.

| Readout | $H_{\mathrm{null}}$ = mean pair $|\bar I|$ | mean scen $|\bar G|$ | null t-CI sig rate | sign-positive rate | sign reversal vs A |
|---|---:|---:|---:|---:|---:|
| A_tuned_ridge | 4.51e-5 | 2.18e-4 | 0.294 | 0.510 | 0.000 |
| fixed_df_0.01 | 9.14e-5 | 2.58e-4 | 0.260 | 0.517 | 0.063 |
| fixed_df_0.05 | 1.50e-3 | 1.17e-3 | 0.242 | 0.663 | 0.293 |
| fixed_norm_100 | 1.84e-4 | 3.22e-4 | 0.230 | 0.528 | 0.107 |
| NEC_0.01 | 4.44e-5 | 2.20e-4 | 0.283 | 0.509 | 0.037 |
| **NEC_0.05 (primary)** | **1.14e-4** | **2.26e-4** | **0.222** | **0.494** | **0.124** |
| NEC_0.10 | 2.18e-4 | 2.98e-4 | 0.156 | 0.476 | 0.217 |
| NEC_0.25 | 1.23e-3 | 9.70e-4 | 0.161 | 0.486 | 0.379 |

**Null mitigation criteria:** NEC_0.05 did not satisfy the predeclared reduction versus tuned Ridge or matched df: $H_{\mathrm{NEC}}/H_A=2.53$ (paired-bootstrap difference 95% CI includes 0), $H_{\mathrm{NEC}}/H_{\mathrm{df0.01}}=1.25$, no ≥50% null-significant-rate reduction versus any comparator (8.3–24.5% nominal reductions), and only met the ratio vs fixed_df_0.05 (0.076) while still failing the ≥50% significant-rate reduction (8.3%). Against fixed_norm_100 ratio 0.62 >0.50 and CI includes 0. Null significant rates remain 22–29% for all readouts despite zero true target signal (systematic prediction-energy component and participant-level finite-sample variability). Null interaction magnitudes in synthetic i.i.d./AR geometries are small (~1e-4), consistent with R11's 10-draw null SD ~1.1e-3 but smaller than R11's observed real Arm A interaction +0.00449.

**Known-signal preservation (learned improvement `ZeroNMSE − NMSE`, allocation-pooled):**

| Scenario / SNR | A_tuned_ridge | fixed_df_0.01 | fixed_df_0.05 | fixed_norm_100 | NEC_0.05 |
|---|---:|---:|---:|---:|---:|
| iso, SNR 0.5 | 0.0290 | -0.0003 | 0.0095 | 0.0027 | 0.0121 |
| iso, SNR 2 | 0.1342 | 0.0023 | 0.0225 | 0.0083 | 0.0284 |
| iso, SNR 8 | 0.2715 | 0.0043 | 0.0330 | 0.0128 | 0.0415 |
| powerlaw, SNR 0.5 | 0.1396 | 0.0210 | 0.0887 | 0.0418 | 0.0432 |
| powerlaw, SNR 2 | 0.3981 | 0.0446 | 0.1866 | 0.0868 | 0.0896 |
| powerlaw, SNR 8 | 0.6464 | 0.0635 | 0.2651 | 0.1229 | 0.1268 |
| shift+temporal+AR noise, SNR 0.5 | 0.0166 | -0.0288 | 0.0081 | -0.0186 | -0.0136 |
| shift+temporal+AR noise, SNR 2 | 0.1578 | -0.0411 | 0.0506 | -0.0189 | -0.0075 |
| shift+temporal+AR noise, SNR 8 | 0.3652 | -0.0520 | 0.0845 | -0.0199 | -0.0033 |

Pooled retention of tuned-Ridge improvement by NEC_0.05 is **0.225** at SNR 0.5, **0.160** at SNR 2, and **0.129** at SNR 8 (predeclared ≥0.75 threshold failed); in the temporal-correlation+shift scenario NEC_0.05 is significantly *worse than the zero predictor* at SNR 0.5 and 2.0 while tuned Ridge is positive. NEC energy is nonzero (>1e-6) so it is not the trivial zero predictor; the failure is over-regularization/tradeoff, not degeneracy. Known-signal preservation **failed**.

**Uncertainty coverage fixture (600 draws/cell, fixed features, analytic truth):** 95% participant-$t$ CIs covered the conditional expected null energy only **2.5–35%** of the time (mean **12.3%**): i.i.d. N3 7.0–35.0%, i.i.d. N9 7.2–31.3%, AR N3 2.8–13.5%, AR N9 2.5–14.5%. Shared training-target realization and participant-clustered features make 13 evaluation participants an inadequate independence unit for absolute null-energy uncertainty. This coverage failure is a substantive limitation for per-rep CI-based null-significance claims.

**R12D conclusion:** the train-only energy diagnostic is analytically exact under i.i.d. targets but not calibrated across correlated-target geometries; the tested energy-budget control does not satisfy null-reduction and destroys known-signal prediction. `R12C_SYNTHETIC_SUMMARY.json` classification: **`NOT_SUPPORTED`** under the frozen criteria (and no `MITIGATION_SUPPORTED`/`NULL_CONTROL_TRADEOFF` claim is made). The experiment reports this negative result rather than tuning scenarios, budgets, or thresholds.

![Mechanism and coverage](R12_FIG_mechanism_theory.png)
![Null mitigation](R12_FIG_synthetic_null_mitigation.png)
![Known-signal preservation](R12_FIG_synthetic_known_signal.png)

## 4. R12E — Retrospective application to frozen ds007216 caches

All 14 representations × 10 universes × 36 B360 allocations were fitted/evaluated with the frozen 8 readouts and diagnostics (`R12E_RETROSPECTIVE_SUMMARY.json`, CSVs). Replay parity against frozen R10/R11 private participant metrics: fixed_df_0.01 max abs diff **7.58e-11**; fixed_df_0.05 **2.70e-10**; Arm A **1.35e-10**; numerical closure max **2.66e-15**. No R10/R11 file was modified.

**Analytic diagnostic validation against R11 synthetic-null (10 phase-surrogate draws, 50,400 cells per arm):**

| R11 arm | observed mean energy | $K_{\mathrm{exact}}$ mean | Spearman $K_{\mathrm{exact}}$ | Spearman $K_{\mathrm{train}}$ | median obs/$K_{\mathrm{exact}}$ |
|---|---:|---:|---:|---:|---:|
| A_r11 (adaptive) | 0.006537 | 0.003308 | **0.292** | 0.289 | 1.33 |
| C_rho0.01 (matched df) | 0.006527 | 0.003508 | **0.171** | 0.167 | 1.33 |

N3−N9 gap validation across 1,400 cells per arm: predicted-vs-observed gap Pearson **0.640** (A) and **0.420** (C), sign match 0.604/0.339. All predeclared retrospective thresholds failed → **`RETRO_DIAGNOSTIC_NOT_SUPPORTED`**. Reason: the i.i.d.-unit-variance proxy ignores strong real-target temporal correlation, participant mean/heteroscedasticity and target-ROI spectrum; observed/ predicted ratio IQR is ~0.8–2.4 with nonzero phase-null alignment mean −0.00165/−0.00170. The general R12B covariance term (not the i.i.d. proxy) is required for real targets; the frozen i.i.d. diagnostic is rejected as a valid real-data allocator.

**Real ds007216 primary F1−C1 Arm interaction (participant $n=13$; 120 allocations per N averaged; frozen R10/R11 inference conventions):**

| Readout | $I_{F1-C1}$ NMSE | 95% t CI | t p | sign-flip p | neg/pos | energy | alignment |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_tuned_ridge | **+0.004487** | [0.002819, 0.006155] | 7.7e-5 | 2.44e-4 | 0/13 | +0.004634 | -0.000147 |
| fixed_df_0.01 | -0.003916 | [-0.006667, -0.001165] | 0.00917 | 0.0100 | 10/3 | -0.005701 | +0.001785 |
| fixed_df_0.05 | -0.040725 | [-0.059693, -0.021756] | 5.3e-4 | 9.8e-4 | 11/2 | -0.042388 | +0.001664 |
| fixed_norm_100 | -0.004014 | [-0.006616, -0.001412] | 0.00566 | 0.00586 | 11/2 | -0.005040 | +0.001026 |
| NEC_0.01 | -0.000364 | [-0.000799, 0.000071] | 0.0932 | 0.0928 | 10/3 | -0.000519 | +0.000155 |
| **NEC_0.05** | **-0.004114** | [-0.006375, -0.001853] | 0.00188 | 0.00269 | 11/2 | -0.004091 | -0.000023 |
| NEC_0.10 | -0.011642 | [-0.017565, -0.005720] | 0.00106 | 0.00171 | 11/2 | -0.008905 | -0.002737 |
| NEC_0.25 | -0.027402 | [-0.049806, -0.004998] | 0.0206 | 0.0229 | 9/4 | -0.021058 | -0.006344 |

Absolute C1/F1 N3/N9 NMSE for Arm A reproduces R11 values (e.g., C1 N3 0.97507 [0.53005,1.42008], F1 N9 0.97829 [0.53246,1.42412]); all CIs still include NMSE >1 (absolute predictive validity remains inconclusive/unfavorable). Real control effect: NEC_0.05 flips the sign of the primary Arm A interaction (+0.00449 → −0.00411), magnitude ratio 0.917 → frozen label **`REAL_INTERACTION_SIMILAR`** with sign reversal; it behaves like matched-df/fixed-normalized controls (energy-dominated negative interaction) rather than attenuating both components or preserving the tuned-Ridge direction. Because real signal truth is unknown, this is descriptive only: no claim that either sign is artifact or true neural signal.

![Retrospective diagnostics](R12_FIG_retrospective.png)

## 5. Independent verification, resources, caveats and STOP

- **Verification:** `R12_INDEPENDENT_VERIFICATION_RECEIPT.json` (final status and check counts authoritative; independent derivation fixtures, synthetic regeneration/replay, direct production readout replay, summary/CI recomputation, closure, frozen-hash/amendment, privacy and resource checks).
- **Resources:** conservative CPU **4.247 core-hours** (≤180), max workers 8, max recorded RSS 0.219 GB (≤48), GPU 0 (≤4 A6000-h), incremental private storage **0.084 GB** (≤20), new participant payload 0, downloads/checkpoints/training 0, third-dataset/ACM MM access 0 (`R12_RESOURCE_LEDGER.md/.json`). Timed-out attempt-001 CPU counted conservatively.
- **Caveats/failures disclosed:** freeze amendment V1 before R12E (privacy path hygiene only; original manifest preserved); synthetic attempt-001 shell timeout after 6 completed null scenarios (outputs reused, preserved log/attempt); post-freeze analysis decision-condition bug repaired from identical private arrays (attempt-001 summary preserved); coverage fixture and analysis/decision/figure scripts are additive post-freeze code implementing protocol-predeclared estimands without changing frozen readouts; trained-control null reduction failed; pooled train-only rank calibration failed; known-signal retention failed; participant-t coverage severe undercoverage; retrospective i.i.d. proxy failed; ds007216 n=13, fragmented quasi-rest recordings and unknown real signal truth; no prospective validation; no manuscript drafting.
- **Strongest defensible claim:** finite-sample prediction-energy theory and exact matched-df counterexamples are established and validated; these show that representation-dependent allocation interactions and readout contrasts contain a prediction-energy component that matched effective df does not eliminate. A principled train-only complexity control that both removes null interactions and preserves useful signal was **not** demonstrated; the i.i.d. proxy is inadequate for temporally/participant-correlated real targets, and prospective covariance-aware validation is required before any applied methodological recommendation.

**STOP after ICME-R12.** No manuscript drafting, no third-dataset execution, no R13/exploratory expansion, no additional participant data/checkpoints; all prior frozen artifacts, exposures, blockers and decisions preserved.
