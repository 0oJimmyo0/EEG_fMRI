# ICME-R12F-A — Shared-Manifest Synthetic Sensitivity Results

**Experiment A (post-freeze execution).** Eight R12 null scenarios × 600 repetitions × eight frozen arms; feature seeds identical to R12 (`r12-synth-feat|scenario|rep`), target seeds identical to R12 (`r12-synth-target|group|rep`, shared within group), and **one common allocation manifest per rep shared by all scenarios** (`make_manifest_from_seed(hash_u64('r12f-shared-alloc|'+rep))`: same N3 participant subset, N9 temporal offsets, N3/N9 inner folds). Feature/target generation, allocation segmentation, readouts and metrics otherwise match the frozen R12 engine. `max_closure = 6.66e-16`; 60/60 chunks completed; worker CPU 2692.2 s.

## 1. Original vs shared-manifest null interaction bias

`H_null = mean over five primary pairs |mean I_pair|` (participant-average NMSE interaction; 600 reps):

| Arm | Original R12 | Shared manifest | Ratio shared/orig |
|---|---:|---:|---:|
| A_tuned_ridge | 4.51e-5 | 9.36e-6 | 0.21 |
| fixed_df_0.01 | 9.14e-5 | 6.03e-5 | 0.66 |
| fixed_df_0.05 | 1.50e-3 | 1.48e-3 | 0.99 |
| fixed_norm_100 | 1.84e-4 | 1.56e-4 | 0.85 |
| NEC_0.01 | 4.44e-5 | 6.14e-6 | 0.14 |
| NEC_0.05 | 1.14e-4 | 9.45e-5 | 0.83 |
| NEC_0.10 | 2.18e-4 | 1.85e-4 | 0.85 |
| NEC_0.25 | 1.22e-3 | 1.27e-3 | 1.04 |

All paired shared-minus-original mean differences were within 3 MC SE (predeclared `all_diffs_within_3se=True`), and primary interactions remained small (~1e-4–1e-3) under both manifest schemes. However, the predeclared stability rule also required unchanged mean signs and >0.90 mean per-repetition sign agreement; mean per-repetition sign agreement was **0.536** (range ~0.48–0.54 across pairs/arms) and at least one near-zero mean changed sign, so the frozen label is **`SHARED_MANIFEST_SENSITIVE`**. This reflects the fact that null interactions are small/noisy relative to representation geometry; the exact allocation manifest materially affects paired-interaction variance and sign.

## 2. Rejection of I=0 vs false positives under a correctly specified nonzero null

Per-repetition participant-t rejection rates (13 evaluation participants; 2-sided 95%):

| Representative pair/arm | zero-rejection original | centered-rejection original | zero-rejection shared | centered-rejection shared |
|---|---:|---:|---:|---:|
| pl_p800-iid vs iso_p800, fixed_df_0.01 | 0.245 | 0.245 | 0.050 | 0.050 |
| pl_p800-iid vs iso_p800, fixed_norm_100 | 0.190 | 0.198 | 0.052 | 0.052 |
| pl_p800-iid vs iso_p800, Arm A | 0.260 | 0.250 | 0.158 | 0.333 |
| shift_p800-iid vs pl_p800, fixed_df_0.01 | 0.267 | 0.267 | 0.057 | 0.048 |
| ar_shift vs ar_iso, fixed_df_0.01 | 0.267 | 0.272 | 0.108 | 0.082 |
| ar_shift vs ar_iso, Arm A | 0.290 | 0.288 | 0.213 | 0.290 |

Interpretation (predeclared distinction): rejecting `I=0` is **not** the same as a false positive under the correct null. In the original scenario-specific allocation experiment, fixed-arm zero-rejection (~11–39%) and centered-rejection vs the MC null mean (~11–31%) were both far above nominal 5%, showing that participant-t intervals were severely miscalibrated under the mismatched allocation manifest; in the shared-manifest contract, fixed-arm rejection of `I=0` and centered/correct-null rejection drop near nominal for most cells (e.g., all three fixed arms on `pl_p800_iid` vs `iso_p800_iid`: zero/centered rejection 0.048–0.053; across fixed arms and five pairs shared centered rejection ranges 0.042–0.093, except `fixed_df_0.05` AR `shift_pl_p800` at 0.090). Some cells with large nonzero null interaction show high rejection of `I=0` while centered rejection stays near nominal—most clearly `fixed_df_0.05` on `shift_p800_iid` vs `pl_p800_iid` (zero rejection 0.483 vs centered 0.073; shared mean interaction +1.91e-3) and on `ar_shift_pl_p800` vs `ar_iso_p800` (zero rejection 0.622 vs centered 0.090; mean interaction +5.41e-3)—precisely the case where rejecting `I=0` is not evidence of a false positive under the correct null (shared `fixed_norm_100` on the AR pair: zero 0.138 vs centered 0.075). The tuned Arm A retains 16–23% zero rejection and 19–33% centered rejection even under shared manifest, because outcome-dependent inner CV selection and training-target uncertainty remain outside participant-t intervals. Thus the high original rejection rates are largely allocation-manifest/uncertainty artifacts; genuine false positives relative to a correctly specified nonzero null are assessed by centered rejection/interval coverage, not by counting rejections of zero.

## 3. Readout reversal rates and uncertainty

Readout sign-reversal rates between Arm A and fixed-df .01/.05/fixed-norm 100 were computed per pair/repetition for original vs shared manifest (`R12F_A_SHARED_REVERSALS.csv`). Original and shared datasets both show near-chance per-rep sign disagreement for tiny null interactions, while ensemble mean signs of near-zero interactions can flip; under shared manifest, fixed-arm participant-t coverage improves sharply whereas Arm A remains undercovered. Full per-pair/arm values and paired CIs are in `R12F_A_SHARED_INTERACTIONS.csv` and `R12F_A_SHARED_G.csv`; the private shared-manifest metrics are archived outside Git.

**Conclusion (A):** representation comparisons in the original R12C synthetic grid did **not** share participant subsets, temporal offsets, or inner folds across scenarios; implementing a real-contract shared manifest changes rejection/coverage behavior materially (fixed arms ~20–27% → ~5–11%) and yields `SHARED_MANIFEST_SENSITIVE` under the predeclared stability rule, while mean interaction magnitudes remain in the same small range. Historical R12 findings/decision remain preserved; this additive sensitivity clarifies their scope. R12F-C uses only the shared-manifest contract.
