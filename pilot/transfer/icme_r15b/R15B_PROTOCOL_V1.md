# ICME-R15B Frozen Retrospective Protocol — ds007216 Real-Data Allocation Decision Audit

**Stage:** ICME-R15B (retrospective audit; STOP after R15B).  
**Starting verified HEAD:** `3b34b5b77b5bc3933f569467364637ef2ce94763` on `codex/t0-transfer` (PR #3).  
**Read-only external ref:** `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`.  
**Explicit disclosure:** Preferences and contrasts for `A/H/C` on `ds007216` were already observed in `R10`/`R11`. All R15B analyses are **retrospective** and conditional on the frozen 10-participant training core and 10 overlapping universes / 360 B360 manifests.

## 1. Cohort, Representations, and Frozen Allocations
- Dataset: existing authorized `ds007216` v1.2.0 B360 private features, targets, and allocations (`runs/icme-r10-internal/` and `runs/icme-r9b-internal/`, read-only).
- Independent evaluation unit: **`n = 13` untouched evaluation participants** (never counting seeds, frames, ROIs, or universes as independent units).
- Seed aggregation: `R1` and `R2` average their 5 seed-specific scores **within each evaluation participant** before participant-paired inference.
- Representations (14 cached = 6 reported): `C1`, `C2`, `F1`, `F2`, `R1` (seeds `11,23,47,89,137`), `R2` (seeds `11,23,47,89,137`).
- Allocations: 360 B360 manifests (10 LOO universes × 12 draws × `{N3, N6, N9}` = `120/60/40` frames/participant, `360` total frames). Common-reference variance `V` from each universe's 9 training-core participants.

## 2. Five Readout Arms (Unchanged R10/R12H Definitions)
1. **A:** 13-point extended grid `{1e-7..1e5}` normalized alpha, participant-grouped 3-fold inner CV (`r10-inner3|20261222|...`), min mean loss, outer refit.
2. **H:** same inner curves restricted to historical 11-point grid `{1e-7..1e3}`.
3. **C_rho0.01:** fixed effective df `rho * n_train` (`rho = 0.01`), 300-step bisection on outer singular values.
4. **fixed_norm100:** fixed normalized penalty `alpha_norm = 100.0` (target-independent).
5. **CV_1SE:** 13-point inner CV, largest eligible alpha with `mean_loss <= best_mean + SE_best` (`SE_best = SD(ddof=1) / sqrt(3)`).

## 3. Primary & Secondary Comparisons, Uncertainty, and Interventions
- **Primary mechanism comparison:** `F1` adaptive `A` vs matched-df `C_rho0.01`.
- **Primary practical robustness comparison:** `F1` `A` vs `CV_1SE`.
- **Secondary:** `C1`, `C2`, `F2`, `R1`, `R2` (all 5 readouts, all 6 primary arm pairs).
- **Sign convention (R11 preserved):** `G = NMSE(N3) - NMSE(N9)` (`G > 0` means `N9` improves over `N3`); `I_r = G_r - G_C1`; `D_{a,b} = G_a - G_b` (and `NMSE_a - NMSE_b` clearly distinguished).
- **Uncertainty:** participant-paired two-sided `t` 95% CI (`df=12`), exact sign-flip `p` (`n=13`, min `2/8192 = 0.000244`), shared-index participant bootstrap (`10,000` resamples, seed `20261225`), leave-one-evaluation-participant-out (LOO-13) stability, Holm multiplicity adjustment across prespecified families.
- **Fixed-model interventions (zero target-dependent eval transforms for fitting):**
  - **Original:** `P`
  - **Intercept-preserving feature-offset removal:** `P_offset = P - mean_time(P) + Ybar_allocated_train` (allocation-specific training-target mean per ROI)
  - **Prediction centering diagnostic:** `P_c = P - mean_time(P)`
- **Metric sensitivity:** compare allocation preferences on identical fitted predictions under `common_reference_nmse`, temporal `pearson_r`, and `r2_eval`.

## 4. Resource Caps & Scope Boundary
Caps: CPU ≤40 core-hours, ≤6 workers, RAM ≤16 GB, GPU 0, ≤4 GB incremental private storage, downloads 0 B. **STOP after R15B.** No R12J, R14C, new datasets, neural training, mitigation search, or manuscript drafting.
