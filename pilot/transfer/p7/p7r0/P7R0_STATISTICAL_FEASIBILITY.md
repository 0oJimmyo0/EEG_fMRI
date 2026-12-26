# P7-R0 — Statistical Feasibility and Precision Assessment

Status: **analytical/synthetic statistical assessment only; no experimental outcome, participant data, model fit or scoring occurred.** All calculations are public-safe and independently recomputable with `pilot/transfer/p7/p7r0/p7r0_verify.py`. Historical P4/P6 criteria are preserved; changed budgets/support/preprocessing in Designs B/C are explicitly labeled different estimands.

## 1. Analysis units, independent n, and uncertainty hierarchy

- **Independent unit:** participants. In Design A/B/C, the inferential sample size is the number of eligible participants (`n_total = n_train_core + n_eval`), with `n_train_core=10` and `n_eval≥10` required (≥20 eligible). Evaluation participants are untouched and participant-disjoint from all training cores and universes.
- **Repeated/correlated measurements (never independent n):** 12 BIBD allocation draws per universe, 10 leave-one-core-out training universes (overlapping 9-of-10 core participants), 3 inner participant folds per allocation, 64 DiMuFo ROIs, contiguous temporal frames (16-s windows overlapping at 2.1-s TR step), random encoder seeds (5 seeds are repeated initialization controls, not biological replicates), and outer folds/training universes. Frames/ROIs/draws/seeds must never be used to inflate `n` or p-values.
- **Participant-level score:** for evaluation participant `i`, representation family `r`, budget `b`, allocation `N`, draw `d`, training universe `u`, ROI `k=1..64`, frame `t=1..S_eval`:
  - `MSE_{i,s,r,b,N,d,u,k} = (1/S_eval) Σ_t (y_{s,k,t} − ŷ_{i,s,r,b,N,d,u,k,t})²`.
  - `NMSE_{i,s,r,b,N,d,u} = (1/64) Σ_k MSE / Var_{u,k}`, where `Var_{u,k}` is the training-only common reference ROI variance from all scans of the 9 training-universe participants (evaluator-only; never used in scaling/fitting/selection).
  - Average scans within participant equally, then draws, then training universes: `NMSE_{i,r,b,N}`. `I_i = [NMSE_{i,r,b,N3}−NMSE_{i,r,b,N9}] − [NMSE_{i,C1,b,N3}−NMSE_{i,C1,b,N9}]`; `I_r(b) = mean_i I_i`.
- **Uncertainty:** participant-level paired interactions `I_i`; exact one-sided sign-flip test enumerating `2^{n_eval}` assignments (under symmetry/exchangeability assumption; exactness conditional on assumption), two-sided version reported descriptively; paired-t 95% CI (`df=n_eval−1`) and participant bootstrap percentile interval (10,000 resamples, fixed seed; descriptive because discrete at small n); leave-one-participant-out mean range; training-universe range (descriptive, not population CI); per-draw/per-fold/per-ROI summaries descriptive. If multiple primary contrasts/budgets are prespecified, Holm-Bonferroni step-down at FWER 0.05 over the fixed family; all reported regardless of outcome.
- **Practical/confirmation rule (for prospective protocol, preserving P4/P6 style):** negative `I_r(b)`, `|I_r(b)|≥0.01` (threshold not lowered), ≥75% of evaluation participants (ceil(0.75 n_eval)) negative, and conditional 95% CI upper bound <0 (negative direction; equivalently one-sided α=0.025 paired t / exact sign-flip p≤0.05 single contrast; if Holm family is primary, adjusted p≤0.05 required). Failure of the CI criterion with directional point estimate is labeled directional/underpowered, not absence or confirmation. Non-significance is never equivalence.

## 2. Independent recomputation of feasibility arithmetic

### 2.1 Allocation arithmetic and allocation manifest

Exact integer budgets are preserved:

| Budget B | N3 frames | N6 frames | N9 frames | Exact equality | Duration at historical TR 2.1 s (N3/N6/N9) |
|---:|---:|---:|---:|---|---|
| 1440 | 480 | 240 | 160 | 3·480 = 6·240 = 9·160 = 1440 | 1008 / 504 / 336 s |
| 720 | 240 | 120 | 80 | 3·240 = 6·120 = 9·80 = 720 | 504 / 252 / 168 s |
| 360 | 120 | 60 | 40 | 3·120 = 6·60 = 9·40 = 360 | 252 / 126 / 84 s |

Independent check of the AG(2,3) BIBD: 9 slots, 12 blocks of size 3; each slot appears in 4/12 blocks; each unordered pair co-occurs in exactly 1 block; N6 complement blocks each have size 6, each slot appears in 8/12, each pair co-occurs in 5/12; N9 all 9 slots every draw. Common-quantile placement `start=floor(q·(S−L+1))` with `q = uint64(sha256("p6b0-start|20261222|u|d|slot")[:8])/2^64` is nested across lengths for fixed `(u,d,slot)` and stays within support `S`; inner 3-fold partitions depend only on `(universe, sorted allocated slot set)` (N/3 validation, 2N/3 fit). `p7r0_verify.py` reconstructs/validates these balances from the public manifest rule without participant identifiers.

### 2.2 Corrected support capacity formula and minimum volumes

Under P7-A1a AAS first/last-4-TR edge rule and 16-s pre-trigger history, `max_possible = V − 8 − ceil(16/TR)` for a run with `V` one-to-one saved volumes/triggers. Minimum volumes for support `S` are `8 + ceil(16/TR) + S`. Corrected P7-A0/P7-A1 arithmetic: ds003768 `V=286, TR=2.1` → max **270**, not 278/283–286; earlier P7-A0 capacity floor omitted AAS edge loss. At TR 2.1 s, a target requires 16 s history = ceil(7.619)=8 frames; AAS edges = 4+4=8 frames; total 16 frames overhead.

| TR (s) | edge+history overhead | min V for B1440/N3 480 | min V for P6 S=501 | min V for B720/N3 240 | min V for B360/N3 120 |
|---:|---:|---:|---:|---:|---:|
| 0.80 | 28 | 508 | 529 | 268 | 148 |
| 1.05 | 24 | 504 | 525 | 264 | 144 |
| 1.94 | 17 | 497 | 518 | 257 | 137 |
| 2.00 | 16 | 496 | 517 | 256 | 136 |
| 2.10 | 16 | 496 | 517 | 256 | 136 |
| 2.50 | 15 | 495 | 516 | 255 | 135 |
| 3.52 | 13 | 493 | 514 | 253 | 133 |

Realized support must be measured after contamination/QC. Under the frozen bad-interval rule, an isolated direct outlier produces ~6 HRF-positive contaminated frames at TR 2.1 s (pilot_C: 1 direct → 6 contaminated), and the 16-s window-overlap rule excludes `c + ceil(16/TR) = 6+8 = 14` contiguous frames. With only 30-frame slack above B720/N3=240 for ds003768, two separated outliers can break contiguity; ds003768’s 3-pilot strict eligibility was 0/3 under the frozen pipeline.

### 2.3 Participant attrition and eligibility probability

Requirements: ≥20 eligible participants (10 training-core + ≥10 untouched evaluation), all with predeclared contiguous support `S` and passing channel/quality gates. Let `p_elig` be the per-participant metadata/payload eligibility probability (unknown before payload qualification; no favorable assumption). Exact binomial probability of ≥20 eligible:

| Nominal N | p=0.40 | p=0.50 | p=0.60 | p=0.70 | p=0.80 | p=0.90 |
|---:|---:|---:|---:|---:|---:|---:|
| 33 (ds003768) | 0.013 | 0.148 | 0.547 | 0.912 | 0.997 | 1.000 |
| 34 (MULTI-CLARID) | 0.020 | 0.196 | 0.627 | 0.943 | 0.999 | 1.000 |
| 39 (ATR) | 0.102 | 0.500 | 0.898 | 0.996 | 1.000 | 1.000 |
| 50 (Charité) | 0.554 | 0.941 | 0.999 | 1.000 | 1.000 | 1.000 |

- For N=33, reliable reaching ≥20 (~90%) requires `p_elig≈0.70`; at p=0.5 probability is only 0.148. For N=50, p=0.5 gives 0.941 and even p=0.4 gives 0.554; N=50 provides 30 attrition slots, much more robust to unknown QC/support loss.
- P7-A1a ds003768 pilot observed strict eligibility (channel QC pass + longest contiguous ≥240 under frozen pipeline) 0/3. Exact Clopper-Pearson 95% upper bound for 0/3 is 0.708 (two-sided) / 0.632 (one-sided); the data cannot prove `p_elig<0.6`, but they show high risk and no positive evidence of adequate attrition. One run had a flatline required channel (1/3) and longest contiguous supports were 115, 0, 238 (0/3 reached 240). Cohort-wide feasibility is not assumed.
- Charité/ATR/MULTI-CLARID have no payload pilot evidence in P7-R0; feasibility must be tested in a separately authorized metadata/payload qualification gate with predeclared PASS/STOP thresholds, no post-outcome exclusion/interpolation.

## 3. Precision and detectable interaction magnitude

### 3.1 Analytical detectable interaction (MDD)

Primary confirmation requires a conditional 95% CI upper bound <0 for a negative interaction (one-sided α=0.025) and power 0.80. With `n_eval` independent evaluation participants and participant-level interaction SD `σ`, exact noncentral-t power solves `P(T'_{df,δ} > t_{0.975,df}) = 0.80` with `δ = |I|√n_eval/σ`, giving `MDD = δ·σ/√n_eval`. (The earlier P4 SAP table used a normal approximation 2.802·σ/√n; exact t is ~10–12% larger at n=10–12 and is used here conservatively.)

| Evaluation n_eval | Exact noncentrality δ (80% power, two-sided 95% CI upper<0) | MDD at σ=0.025 | MDD at σ=0.030 | MDD at σ=0.0375 (P4/P3 proxy) | MDD at σ=0.050 |
|---:|---:|---:|---:|---:|---:|
| 10 | 3.150 | 0.0249 | 0.0299 | 0.0374 | 0.0498 |
| 12 | 3.078 | 0.0222 | 0.0267 | 0.0333 | 0.0444 |
| 15 | 3.013 | 0.0195 | 0.0233 | 0.0292 | 0.0389 |
| 20 | 2.954 | 0.0165 | 0.0198 | 0.0248 | 0.0330 |
| 25 | 2.920 | 0.0146 | 0.0175 | 0.0219 | 0.0292 |
| 30 | 2.899 | 0.0132 | 0.0159 | 0.0198 | 0.0265 |

Background: P4 SAP used a same-cohort P3 planning proxy σ=0.03752 (median; mean 0.04081, range 0.02231–0.06379); P6-B1 Arm A observed participant-level interaction SDs for C2/F1/F2 across B1440/B720/B360 were median 0.0271 (mean 0.0273, range 0.0129–0.0461), with B1440/B720 means −0.0245…−0.0475 and B360 means −0.0098…−0.0142. These are same-cohort context only, not external SD guarantees; planning must report a sensitivity range and not select an optimistic SD.

### 3.2 Power at practical/observed effect magnitudes

Two-sided 95% CI / one-sided α=0.025, exact noncentral t:

| Effect | SD=0.0375: power n_eval=10/12/15/20/30 | SD=0.0271: power n_eval=10/12/15/20/30 |
|---:|---|---|
| 0.01 (historical practical threshold) | 0.11 / 0.13 / 0.16 / 0.20 / 0.29 | 0.18 / 0.21 / 0.27 / 0.35 / 0.50 |
| 0.02 | 0.33 / 0.39 / 0.48 / 0.62 / 0.81 | 0.55 / 0.64 / 0.76 / 0.88 / 0.97 |
| 0.03 | 0.62 / 0.71 / 0.82 / 0.92 / 0.99 | 0.87 / 0.94 / 0.98 / 1.00 / 1.00 |
| 0.04 | 0.85 / 0.92 / 0.97 / 0.99 / 1.00 | 0.98 / 1.00 / 1.00 / 1.00 / 1.00 |
| 0.05 | 0.96 / 0.99 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 |

Consequences: an external cohort with n_eval=10–12 is underpowered (~11–21% at SD 0.027–0.0375) for the practical threshold 0.01; even n_eval=30 has only ~29–50% power at 0.01. Larger evaluation pools (Charité/ATR potential n_eval=15–30) meaningfully improve power for 0.02–0.04 but cannot make 0.01 reliably detectable without much larger samples or lower noise. Non-significance at small effects must be reported as inconclusive/underpowered, not absence.

### 3.3 Multiplicity (Holm/Bonferroni) precision cost

Primary family should be fixed before outcomes. Prioritizing C1/C2/CBraMod/LaBraMod and one primary budget gives 3 non-reference contrasts (C2, F1, F2 vs C1) at B=primary; if M1/M2 added, 5; if two budgets both primary, 6 or 10. Holm first-step α=0.05/m increases required noncentrality relative to single-contrast α=0.025 criterion by roughly:

| Primary family size m | First-step one-sided α | Approx normal noncentrality z_{1−α}+z_{0.8} | Multiplier vs single 95% CI z sum 2.802 |
|---:|---:|---:|---:|
| 1 | 0.025 | 2.802 | 1.00 |
| 3 | 0.0167 | 2.970 | 1.06 |
| 5 | 0.0100 | 3.168 | 1.13 |
| 6 | 0.0083 | 3.236 | 1.15 |
| 10 | 0.0050 | 3.417 | 1.22 |

Thus for m=3, MDD is ~6% larger than the single-contrast table; for m=5, ~13%; for m=10, ~22%. Exact sign-flip/Holm operating characteristics should be simulated prospectively for the chosen final family; no post-hoc dropping of hypotheses.

### 3.4 Temporal autocorrelation, overlapping windows and ESS

Adjacent 16-s windows at TR 2.1 s overlap by ~13.9 s (~7.6-fold window overlap). P6-D-A Task-1 diagnostics (primary K=10 Bartlett/Newey-West ESS) found ordered representation prediction ESS/T ≈0.29–0.37 (C1 0.329, C2 0.292, F1 0.366, F2 0.353; residual ESS/T ≈0.31; M1 0.183). For an AR(1) illustration `ESS ≈ L(1−ρ)/(1+ρ)`:

| Nominal contiguous frames L | ESS at ρ=0.2 | ESS at ρ=0.3 | ESS at ρ=0.5 | ESS at ρ=0.7 | Empirical ~0.31·L | Role in designs |
|---:|---:|---:|---:|---:|---:|---|
| 40 | 26.7 | 21.5 | 13.3 | 7.1 | 12.4 | B360 N9 |
| 60 | 40.0 | 32.3 | 20.0 | 10.6 | 18.6 | B360 N6 |
| 80 | 53.3 | 43.1 | 26.7 | 14.1 | 24.8 | B720 N9 |
| 120 | 80.0 | 64.6 | 40.0 | 21.2 | 37.2 | B360/B720 N3 |
| 160 | 106.7 | 86.2 | 53.3 | 28.2 | 49.6 | B1440 N9 |
| 240 | 160.0 | 129.2 | 80.0 | 42.4 | 74.4 | B1440 N6 / B720 N3 |
| 480 | 320.0 | 258.5 | 160.0 | 84.7 | 148.8 | B1440 N3 |
| 501 | 334.0 | 269.8 | 167.0 | 88.4 | 155.3 | P6 evaluation support |

Implications: (i) nominal frame budgets overstate independent temporal information by ~3×; B720/N3=240 corresponds to ~74 empirical ESS frames, B360/N3=120 to ~37; (ii) this increases NMSE estimation variance for condition means and should be accounted for by conservative interaction SD assumptions, not by claiming smaller effective n for p-values (participants remain independent units); (iii) predictors and targets share full-record filtering (0.5 Hz FIR, resampling, model-native filters, UBM scaler) and smoothed BOLD, so windows are not causally isolated; report ESS/autocorrelation diagnostics as contextual, never rescale p-values; (iv) reduced-budget/temporal-shortened designs (especially ATR TR 0.8 s where 480 frames span 384 s) need explicit temporal-dependence sensitivity reporting.

## 4. Synthetic verification of proposed statistical procedures

The independent verifier (`p7r0_verify.py`) and synthetic audit results include:

- **MDD/power reproduction:** noncentral-t calculations reproduced by independent bisection and Monte Carlo (10,000 synthetic participant-level interaction draws under normal/t models) within simulation tolerance; nominal one-sided type-I error ~0.025 for exact t/CI criterion and ≤0.05 after Holm under global null with independent participant interactions; sign-flip exact enumeration matches combinatorial counts at small n.
- **Attrition simulation:** exact binomial checks vs Monte Carlo; monotonicity in N and p; demonstration that N=33 requires ~0.68–0.70 p_elig for ~90% chance of ≥20 eligible whereas N=50 requires ~0.47–0.50.
- **BIBD/manifest verification:** pair co-occurrence counts and slot incidence exact; common-quantile placement range/anchor invariants and nesting verified by independent hash implementation; inner fold disjointness verified.
- **Synthetic boundary tests:** multi-rank BCG and PCA-OBS probes reproduce the residual lower bound `√(1−EV)` and signal-loss mechanism described in `P7R0_TECHNICAL_AUDIT.md`; `p7r0_verify.py` checks stored synthetic numeric results against those analytic assertions rather than trusting execution alone.

## 5. Interpretation rules and reviewer-facing limitations

- All primary contrasts, absolute metrics and negative/contradictory results are reported with full denominators; no selective rescue, no threshold lowering, no outcome-dependent participant/run/budget/method selection.
- Small-cohort uncertainty must be stated with CIs and power/MDD: a non-significant external interaction is inconclusive unless the CI excludes practically relevant effects; a significant negative interaction at one representation/budget does not establish general pretraining superiority or generality beyond the tested cohort/domain.
- Dataset-specific findings: results are conditional on one external cohort/acquisition/TR/preprocessing/state; multi-cohort replication or careful transportability labeling is required for broader claims.
- Temporal redundancy/leakage: report overlap, ESS, full-record dependence, participant-disjoint folds, shared allocation manifests and no frame/draw/seed pseudo-replication; common-reference variance is evaluator-only and perturbing it must not change fits/selection.
- Representation/readout confounding: F1/F2 are bundled pretrained pipelines; without external matched random encoders no pretraining-specific attribution; absolute performance, decomposition, α/df boundaries, PCA/fixed-df sensitivity and pooling variants are reported alongside G/I.
- Practical relevance of supervision budget: B1440/B720/B360/N3/N6/N9 frame arithmetic and duration/TR differences must be explicit; reduced-budget B720/B360 cannot be presented as exact B1440 confirmation; ATR TR 0.8 s exact observation-count changes temporal span and autocorrelation and cannot be silently called duration-matched.
- Inconclusive outcomes are reported as directional/underpowered/not confirmed, never as absence or equivalence; external validation is not claimed until a separately authorized prospective protocol completes and is independently verified.
