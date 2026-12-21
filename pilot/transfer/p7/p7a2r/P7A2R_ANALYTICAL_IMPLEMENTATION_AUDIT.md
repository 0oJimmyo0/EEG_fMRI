# P7-A2-R — Analytical and Implementation Audit of Gradient AAS

Stage: **P7-A2-R** (authorized preparation/diagnostics only). Evidence: `P7A2R_ANALYTICAL_AUDIT_RESULTS.json`, official MNE-Python **1.13.2** source at `mne/preprocessing/_fmri_gradient.py` (`sha256` in `P7A2R_SOURCE_MANIFEST.json`), `p7a2r_analytical_audit.py`. No real data or payload accessed. Historical P7-A2-P artifacts/decisions are preserved unchanged.

## 1. Independent source inspection: official MNE 1.13.2 AAS

Inspected `mne/preprocessing/_fmri_gradient.py` (MNE 1.13.2) and `remove_fmri_gradient_artifact` / `GradientRemover`:

- `GradientRemover(window=(4,4))` is the official AAS implementation (Allen et al., 2000); `remove_fmri_gradient_artifact` is a Raw wrapper around it. MNE source line 60 uses `int(np.round(np.median(np.diff(tr_events))))` as fixed `tr_spacing`; each epoch is anchored at its own trigger onset (`[trigger[n], trigger[n]+tr_spacing)`), so cumulative trigger timing does not shift the epoch grid.
- Every epoch is linearly detrended with `scipy.signal.detrend` (`type="linear"`, axis=-1) **before** template construction and subtraction (`get_tr_detrended`, `get_tr_template`, `get_tr_corrected`). Delivered data outside the corrected interior are still detrended, not artifact-subtracted.
- For a `(before, after)` window, template = `w_before * mean(detrended epochs n-before..n-1) + w_after * mean(detrended epochs n+1..n+after)`, with `w_before=before/(before+after)`, `w_after=after/(before+after)`. For `(K,K)`: template equals the equal-weight average of the K previous and K next neighbors (2K neighbor epochs total). At `n < before` or `n >= n_tr - after`, template is exactly zero (`get_tr_template` lines 146-147).
- `tr_tol` checks maximum deviation of every consecutive trigger difference from the median spacing; `tr_tol=1` accepts ≤1 native sample spacing deviation. `method` supports only `AAS` in MNE 1.13.2.
- Raw wrapper vs direct `GradientRemover` on a random 60-TR, 3-channel array: max abs difference `≤1.33e-15` (machine precision) for K=4,8,16. Template construction reproduced manually to max abs error `0.0`; edge templates zero and edge corrected data equal per-TR detrended input (max error `0.0`).

## 2. Analytical frequency response and verification

For a phase-coherent stationary sinusoid, without per-TR detrending, the symmetric `(K,K)` neighbor-template subtraction yields exactly

```
H_K(f) = 1 - (1/K) * sum_{k=1..K} cos(2*pi*f*k*TR)
```

(General asymmetric form: `1 - [sum_{k=1..a} cos(2πfkTR) + sum_{k=1..b} cos(2πfkTR)]/(a+b)`.) At TR = 1.94 s:

- `K=4`: `H_4(10 Hz) = 1.2500000000` (error `8.9e-16` vs exact 1.25).
- `K=8`: `H_8(10 Hz) = 1.0238728757` (error `0.0` vs analytical value).
- `K=12`: 1.041667; `K=16`: 1.050564; `K=24`: 1.041667; `K=32`: 1.015625 at 10 Hz.

MNE implementation satisfies this formulation up to finite-record/per-TR linear-detrending effects. Empirical pure-tone transfer measured with official `GradientRemover` over 140 TRs and corrected interior, fitting sin/cos over the interior:

| Window | K=4 empirical/analytic at 10 Hz | K=8 | K=32 | max abs diff f≥3 Hz (17 tones 3–45 Hz) | 2 Hz diff (detrending) |
|---|---:|---:|---:|---:|---:|
| (4,4) | 1.2496 / 1.2500 | — | — | 0.0104 | -0.0237 |
| (8,8) | — | 1.0236 / 1.0239 | — | 0.0084 | -0.0204 |
| (32,32) | — | — | 1.0153 / 1.0156 | 0.0080 | -0.0202 |

Fresh held-out pure-tone check (`p7a2r_heldout_qualify.py`) at unseen frequencies [3.37, 8.73, 10.0, 13.42, 28.6 Hz], 90 TRs: max abs diff `0.00254` for `(32,32)` and `0.00275` for `(4,4)` (pass tolerance 0.015). Low-frequency (<~3 Hz) deviations are caused by MNE's per-TR linear detrending, not template arithmetic.

### Boundary, trigger and sample-rounding checks

- Global common trigger offset of +5 samples: cropped corrected output identical (`max abs diff = 0.0`).
- Valid bounded trigger-onset jitter accepted by `tr_tol=1` at 200 Hz (gaps repeating 387/388/389 native samples; triggers within 0/-1 sample of ideal grid): gradient-locked template residual ratio rises from `0.00040` clean to `0.01936` jittered, still below 0.10, but shows that misalignment between artifact clock and trigger samples becomes residual artifact. At native 5000 Hz one sample is only 0.2 ms; at 200 Hz synthetic sampling one sample is 5 ms, so 200 Hz trigger jitter overstates native timing error.
- Non-integer native TR `1.9403 s` at 5000 Hz gives nominal spacing 9701.5 samples, rounded trigger diffs `{9701, 9702}`, MNE `tr_spacing=9701` (median rounding); accepted under `tr_tol=1`; per-TR sample rounding ≤0.5 native sample = 0.1 ms at 5000 Hz. Valid bounded ±1 native-sample trigger jitter (gaps 9699/9700/9701) is accepted under `tr_tol=1`. MNE anchors each TR at its own trigger sample; the small fixed epoch length rounding means the final sample of an epoch can differ from the true continuous TR edge by ≤1 sample, negligible at 5000 Hz.
- Corrected interior is exactly `[before, n_tr - after)` TRs; crop starts at `trigger[before]` and ends at `min(trigger[last_corr]+spacing, trigger[n_tr-after])`; all code in V2 returns dynamic window metadata.

## 3. Frequency-specific, not universal, nature of the `(8,8)` improvement

Dense analytical grid 1–45 Hz excluding ±0.02 Hz around TR harmonics (`m/TR`, spacing 0.51546 Hz, where every symmetric AAS has exact zeros):

| Window | max amp | min amp | fraction outside 0.95–1.05 | fraction outside 0.90–1.10 | alpha 8–12 Hz max/min amp (away ≥0.03 Hz harmonic) |
|---|---:|---:|---:|---:|---:|
| (4,4) | 1.380 | 0.211 | 0.742 | 0.641 | 1.380 / 0.440 |
| (8,8) | 1.296 | 0.613 | 0.638 | 0.399 | 1.296 / 0.921 |
| (12,12) | 1.269 | 0.906 | 0.523 | 0.150 | 1.269 / 0.906 |
| (16,16) | 1.256 | 0.898 | 0.410 | 0.079 | 1.127 / 0.898 |
| (24,24) | 1.115 | 0.889 | 0.156 | 0.028 | 1.115 / 0.947 |
| (32,32) | 1.109 | 0.888 | 0.084 | 0.013 | 1.075 / 0.943 |

Key conclusions:

1. **`(8,8)` helping 10 Hz is a frequency coincidence, not a general fix.** `H_8(10 Hz)=1.0239`, but `(8,8)` still amplifies some alpha frequencies up to ~1.30 and other bands up to ~1.30; it attenuates some frequencies to ~0.61 outside harmonics and to zero at exact TR harmonics.
2. **Exact TR-harmonic notches are intrinsic.** At any `m/TR` (e.g. `16/TR = 8.2474 Hz`, near the alpha band), a phase-coherent stationary signal is indistinguishable from the gradient artifact in the average template; all windows produce zero gain. This null space cannot be removed by selecting K.
3. **Larger windows progressively reduce ripple away from harmonics** (`(24,24)`/`(32,32)` max outside harmonics ~1.11; fraction outside 0.90–1.10 ≤2.8%/1.3%), but notches remain and edge loss grows. `(32,32)` still has ±~10% amplitude ripple at some frequencies outside harmonics; therefore a pointwise dense 0.95–1.05 criterion is not attainable by any practically supported AAS window at TR1.94 (even K=64 leaves ~±5% peaks and almost no support slack). The historical 0.95–1.05 threshold is applicable to aggregate/realistic stochastic retention and historical comparisons, not to pointwise dense tone transfer.
4. **Detrending adds a low-frequency effect** (`~2%` at 2 Hz and stronger below) independent of template window; this is an official MNE AAS behavior and must be included in real-data caveats.

## 4. Audit findings by category

### 4.1 Hardcoded `(4,4)` metadata defect
`pilot/transfer/p7/p7a2p/p7a2p_preprocessing.py:214` returned `"method": "MNE 1.13.2 remove_fmri_gradient_artifact AAS window=(4,4) tr_tol=1"` regardless of configured window. In P7-A2-P development diagnostics the configured MNE window was applied correctly (the MNE `window=` argument came from config), so signal results were valid; the provenance string could falsely record `(4,4)`. V2 uses fully dynamic window metadata (`meta_dynamic_window`) and the source-audit verification checks it. This is an **implementation/provenance defect**, not the cause of the P7-A2-P neural-preservation failure.

### 4.2 Combined versus frequency-specific neural retention, and residual contamination
P7-A2-P used a closed-form regression slope of corrected EEG onto known neural truth. That combined slope blends all frequencies; an amplified 10 Hz tone plus broadband component can produce a combined slope ~1.15–1.18 while the alpha component is ~1.19–1.21. More importantly, in a mixture containing residual gradient artifact, the naive slope/correlation can be contaminated if residual artifact is spectrally/spatially correlated with truth. On an audit fixture with gradient-neural spatial overlap ρ=0.85 (seed 9001), linearity of MNE AAS is exact: paired-counterfactual `F(A+N)-F(A)` equals isolated `F(N)` to `0.0` max abs diff for K=4,8,16,32. Yet naive mixture correlations vs isolated neural-only correlations were:

| Window | naive whole corr | paired whole corr | naive alpha corr | paired alpha corr | temporal residual RMS ratio | template residual |
|---|---:|---:|---:|---:|---:|---:|
| (4,4) | 0.940 | 0.961 | 0.958 | 0.994 | 0.055 | 0.0012 |
| (8,8) | 0.951 | 0.979 | 0.947 | 0.998 | 0.057 | 0.0026 |
| (16,16) | 0.931 | 0.988 | 0.899 | 0.999 | 0.087 | 0.0145 |
| (32,32) | 0.906 | 0.994 | 0.840 | 0.999 | 0.112 | 0.0139 |

Residual-to-neural RMS ratios were ~0.23–0.45 on this overlap stress fixture. Conclusion: the gradient-locked **template residual ratio alone can look excellent while per-TR residual artifacts still contaminate naive neural-retention metrics**. V2 therefore (i) uses paired counterfactual/isolated neural transfer, (ii) gates both gradient-locked template residual ≤0.10 and per-TR temporal residual RMS ratio ≤0.20, and (iii) reports residual-to-neural ratios. Naive mixture metrics are not used for qualification.

### 4.3 Corrected interior cropping and support arithmetic
With corrected interior `[before, n_tr−after)` and full 16-s pre-trigger history, valid frames satisfy `first = before + ceil(16/TR)` and `last = V - after - 1`, giving `max_possible = V - before - after - ceil(16/TR)`. For TR=1.94 s, `ceil(16/1.94)=9`; verified against brute-force trigger arithmetic for V=661:

| Window | interior TRs at V=661 | first/last valid trigger | max possible support at V=661 | min V for S=501 | slack vs S=501 |
|---|---:|---:|---:|---:|---:|
| (4,4) | 653 | 13 / 656 | 644 | 518 | 143 |
| (8,8) | 645 | 17 / 652 | 636 | 526 | 135 |
| (12,12) | 637 | 21 / 648 | 628 | 534 | 127 |
| (16,16) | 629 | 25 / 644 | 620 | 542 | 119 |
| (24,24) | 613 | 33 / 636 | 604 | 558 | 103 |
| (32,32) | 597 | 41 / 628 | **588** | **574** | **87** |

The P7-A2-P `(4,4)` arithmetic was correct (644/518). For selected V2 `(32,32)`, 588 frames remain at expected V=661 (87 frames = ~169 s slack) and minimum saved volumes for S=501 rises to **574**; actual trigger-jitter support must be checked from real trigger times in any future technical pilot.

### 4.4 Synthetic development/held-out independence
P7-A2-P development and held-out seeds were disjoint (1301 vs 2301/2302) and its held-out thresholds were not tuned, but its held-out fixtures were later inspected in development diagnostics for component-reporting only. P7-A2-R therefore treats all P7-A2-P fixtures as historical/non-eligible for fresh held-out qualification and freezes a new split: development seeds 5101–5112, fresh held-out seeds 7301–7312, no overlap with each other or P7-A2-P. `P7A2R_FREEZE_MANIFEST.json` hashes Protocol V2 config, evaluation code and fixture-generation code before held-out generation/evaluation; the held-out script verifies those hashes before generating any held-out fixture.

## 5. Separation of implementation defects, intrinsic limitations and synthetic limitations

**Implementation/provenance defects found and handled:** hardcoded P7-A2-P gradient metadata string; V2 evaluation initially misclassified mixed cardiac/gradient energy in the temporal residual metric (fixed by isolating gradient-only condition in V2 code before freeze); overlap-type labeling threshold and selection-score inclusion of BCG INPS fixed during development (see `P7A2R_REPAIR_RECORD.md`). None requires changing historical P7-A2-P data/signal results; the P7-A2-P `TECHNICAL_NO_GO`/blocker record remains preserved.

**Intrinsic AAS algorithmic limitations:** exact null space at TR harmonics; unavoidable frequency ripple for finite windows; per-TR detrending low-frequency attenuation; nonstationary drift/phase-jitter trade-off (larger windows narrow spectral ripple but leave larger temporal residual under strong drift/jitter); template subtraction assumes repeatable artifact.

**Synthetic-fixture limitations:** synthetic artifacts are not real scanner recordings; real head motion/impedance/electrode-contact/field-map interactions are unknown; true neural activity cannot be observed in real EEG-fMRI; synthetic PASS is only eligibility for future technical-pilot review, never proof of real-data validity.
