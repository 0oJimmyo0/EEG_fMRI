# A3-6R Gate 4 — Noise Sensitivity Audit Report

**Status:** `A3_6R_GATE4_NOISE_VERIFIED`  
**Receipt:** [A3_6R_GATE4_NOISE_RECEIPT.json](receipts/A3_6R_GATE4_NOISE_RECEIPT.json)  
**Scope:** preserve A3-4R original results and test noise semantics/variance control in a bounded controlled sensitivity audit (CoMM `B8190`, `NL_ADD` vs `CONCAT`, tasks A/B, 5 seeds, mappings M0/M1, sigmas `{0,1,2}`).

## 1. Counts, parity and semantics verification

- **Frozen count correction:** the frozen protocol's reported cell/fit counts omitted the model factor (`2`); the factorized design was retained unchanged and the arithmetic corrected pre-outcome in the frozen analysis addendum: `3 conditions × 5 seeds × 2 mappings × 2 tasks × 2 models × 3 sigmas = 360` new cells (`720` fits) + `24` historical replay cells (`48` fits) = `384` cells / `768` fits.
- **`HIST_REPLAY` parity (24 cells, exact historical corruption/RNG/training):** `max_logits_diff = 0.0`, `max_raw_nll_diff = 0.0`, `max_raw_acc_diff = 0.0`, epoch/lr mismatches `0`, label mismatches `0`.
- **New conditions:** 360/360 files (`120` per condition `OCC_SHARED`, `IMG_SHARED`, `STDVAR`), 0 missing; labels `0` errors; raw NLL/acc reconstruction `max_err = 2.22e-16`; selection mismatches `0`; per-candidate lr grid `[1e-3, 3e-3]`, `pen=0` exact.
- **Noise-semantics probe:** 160 exact array hashes regenerated independently (`0` mismatches): shared occurrence base tensors across sigma (`OCC_SHARED`/`STDVAR`), shared image-level base tensors (`IMG_SHARED`), historical RNG draws, and `STDVAR = (clean + sigma·z)/sqrt(1+sigma²)`.
  - Image-level noise: rows sharing an image ID have **identical** perturbation vectors (`allclose` exact); occurrence-level perturbations are unique per occurrence row.
  - `sigma=0` arrays are bit-identical to clean arrays for all corruptions; `sigma=0` trained outputs are identical across `HIST_REPLAY`, `OCC_SHARED`, `IMG_SHARED`, `STDVAR` (`max_logit_err = 0.0`).
- **Saved checkpoints:** 96 seed42 checkpoints verified by independent forward (`max_err = 7.63e-6`), including regenerated corrupted eval features.
- **Historical reconstruction:** all 5 historical sigmas reproduce the A3-4R curve; full 5-sigma slope `−0.138813 [−0.17667,−0.10096]` (`p=0.0005`), sigma2−sigma0 drop `−0.264949`, matching A3-4R receipts.

## 2. `D_arch` by condition (raw NLL; 5 seed-level units, df=4)

`D_arch = mean_mappings[(NLL_B(NL_ADD)−NLL_B(CONCAT)) − (NLL_A(NL_ADD)−NLL_A(CONCAT))]`.

| Condition | D_arch σ=0 | D_arch σ=1 | D_arch σ=2 | slope σ{0,1,2} | drop σ2−σ0 |
|---|---|---|---|---|---|
| **HIST (original, σ{0,1,2})** | **+0.2956** [+0.2118,+0.3794] | +0.1695 [+0.1446,+0.1943] | +0.0307 [+0.0072,+0.0542] | **−0.1325** [−0.1796,−0.0854] | −0.2649 |
| **OCC_SHARED** | +0.2956 [+0.2118,+0.3794] | +0.1700 [+0.0718,+0.2682] | +0.0483 [+0.0264,+0.0702] | **−0.1237** [−0.1693,−0.0780] | −0.2473 |
| **IMG_SHARED** | +0.2956 [+0.2118,+0.3794] | +0.1891 [+0.1383,+0.2398] | −0.0031 [−0.0423,+0.0360] | **−0.1494** [−0.1888,−0.1100] | −0.2988 |
| **STDVAR** | +0.2956 [+0.2118,+0.3794] | +0.1870 [+0.1364,+0.2376] | +0.0448 [+0.0175,+0.0722] | **−0.1254** [−0.1697,−0.0811] | −0.2508 |

*CIs above are nominal 95% descriptive (`m_bonf=1`); formal family inference is F10/F11 below. HIST full 5-sigma slope is `−0.1388`.*

## 3. Formal noise-contrast families

**F10 — each condition vs HIST (`m_bonf=9`):** all 9 contrasts non-significant
- OCC_SHARED vs HIST: ΔD(σ1) `+0.0006 [−0.191,+0.192]` p=1; ΔD(σ2) `+0.0176 [−0.018,+0.053]` p=0.491; Δslope `+0.0088 [−0.009,+0.027]` p=0.491.
- IMG_SHARED vs HIST: ΔD(σ1) `+0.0196 [−0.068,+0.108]` p=1; ΔD(σ2) `−0.0338 [−0.138,+0.070]` p=1; Δslope `−0.0169 [−0.069,+0.035]` p=1.
- STDVAR vs HIST: ΔD(σ1) `+0.0176 [−0.097,+0.132]` p=1; ΔD(σ2) `+0.0141 [−0.021,+0.049]` p=0.846; Δslope `+0.0071 [−0.011,+0.025]` p=0.846.

**F11 — semantic contrasts (`m_bonf=6`):**
- **IMG_SHARED vs OCC_SHARED:** ΔD(σ1) `+0.0191 [−0.215,+0.254]` p=1; ΔD(σ2) `−0.0514 [−0.119,+0.016]` p=0.123; Δslope `−0.0257 [−0.059,+0.008]` p=0.123. Direction (image-level noise attenuates faster at σ=2) is non-significant.
- **STDVAR vs OCC_SHARED:** ΔD(σ1) `+0.0170 [−0.164,+0.198]` p=1; ΔD(σ2) `−0.0035 [−0.019,+0.012]` p=1; Δslope `−0.0017 [−0.0096,+0.0061]` p=1; slope contrast TOST-equivalent within ±0.01 (`tost_p_bonf=0.0211`).

## 4. Accuracy, train/validation gaps and optimization

| σ | Mean raw acc range (all conditions/tasks/models) | Typical selected epochs | Epoch-1 selection | Train–val NLL gap |
|---:|---|---|---|---|
| 0.0 | 0.743–0.949 (mean 0.894) | ~4–16 | 0% | ~0.09–0.14 |
| 1.0 | 0.658–0.860 (mean 0.783) | ~1.1–3.6 | 0–90% (IMG high) | ~0.28–0.42 |
| 2.0 | 0.557–0.643 (mean 0.599) | ~1.0–1.9 | **40–100%** | ~0.20–0.42 |

- Historical σ=2 epoch-1 fractions: Task_A NL_ADD 100%, CONCAT 60%; Task_B NL_ADD 100%, CONCAT 10%. New conditions show more severe early collapse at σ=2 (e.g. IMG_SHARED epoch-1 100% in every task/model cell; OCC/STDVAR NL_ADD 100%, CONCAT 40–50%).
- Train–validation gaps rise sharply with noise and remain large under variance standardization (STDVAR σ=2: Task_A CONCAT 0.322, NL_ADD 0.203; Task_B CONCAT 0.314, NL_ADD 0.196) vs clean (~0.09–0.14), documenting concurrent optimization/convergence degradation.
- Accuracy declines monotonically with σ in every condition; image-level shared noise shows the largest point-estimate decline at σ=2 (`D_arch ≈ 0`, `NL_ADD`/`CONCAT` accuracy ~0.56).

## 5. Separate noise verdicts (frozen rules)

- **Remaining representation attenuation:** **`ATTENUATION_PERSISTS`** — both `OCC_SHARED` and `HIST` satisfy `D_arch(σ=0)>0` with CI lower >0 and negative σ-slope with CI upper <0; all four conditions show monotone attenuation (HIST slope `−0.1325`, OCC `−0.1237`, IMG `−0.1494`, STDVAR `−0.1254` on σ{0,1,2}).
- **Variance inflation contribution:** **`VARIANCE_INFLATION_CONTRIBUTES = false`** — variance standardization changes neither slope nor σ=2 `D_arch` significantly (`Δslope −0.0017`, `ΔD(σ2) −0.0035`, both p=1; slope TOST-equivalent). Historical marginal variance inflation `(1+σ²)` is **not** a significant driver of attenuation.
- **Image-level vs occurrence-level semantics:** **`IMAGE_SEMANTICS_DIFFER = false`** — no F10/F11 contrast reaches Bonferroni significance; point estimates suggest modestly steeper attenuation/accuracy loss for image-level shared noise at σ=2, but CIs are wide with 5 seed pools.
- **Optimization degradation (descriptive):** **`OPTIMIZATION_DEGRADATION_DOCUMENTED`** — epoch-1 selection ≥0.5 and/or median ≤2 occurs at σ=2 across conditions/models; train–val gaps enlarge; these are descriptive co-occurrences, not causal separations.

Overall frozen verdict string: **`ATTENUATION_PERSISTS`** (no significant variance-inflation or image-semantics contribution detected; non-significance is not reported as equivalence except the prespecified STDVAR-vs-OCC slope TOST).
