# ICME-R5 — Reporting Corrections and Defect Classification

Status: original frozen ICME-R2B–R4 artifacts under `pilot/transfer/icme_internal/` are preserved unchanged; all corrections are additive under `pilot/transfer/icme_r5/`. No new scientific fitting, feature extraction or methodological change was performed.

## Correction A — E6 metric agreement (moderate reporting/aggregation defect)

**What was wrong:** The E6 implementation stored a single simultaneous three-way agreement flag across NMSE, Pearson r and R² (`cross_metric_*_direction_agreement`), and the E6 receipt counted those flags across all 162 primary condition rows, repeating each unique representation × arm × budget comparison three times (N3/N6/N9 rows). Some reporting described the count as NMSE-versus-R² agreement. Underlying condition NMSE/R²/r means and marginal gains were unchanged.

**Corrected method:** Recompute from original P6B1 condition means (`metric_means`) using unique representation × arm × budget contexts (54 for all primary arms A/C/H; 18 for Arm A) and pairwise direction agreement separately: NMSE benefit = NMSE(n1)−NMSE(n2); r/R² benefit = metric(n2)−metric(n1); ties = exact zero; also report three-way all-agree/mixed/tie and magnitude/disagreements separately. See `METRIC_AGREEMENT_CORRECTED.csv` and `task1_findings.json`.

| Scope | Transition | Contexts | NMSE/R² agree | NMSE/r agree | r/R² agree | 3-way all agree / mixed / tie |
|---|---|---:|---:|---:|---:|---|
| All primary arms (A,C,H) | N3→to→N6 | 54 | 53/54 | 37/54 | 38/54 | 37/17/0 |
| All primary arms (A,C,H) | N6→to→N9 | 54 | 54/54 | 30/54 | 30/54 | 30/24/0 |
| Arm A only | N3→to→N6 | 18 | 18/18 | 12/18 | 12/18 | 12/6/0 |
| Arm A only | N6→to→N9 | 18 | 18/18 | 12/18 | 12/18 | 12/6/0 |

- Expected-count verification: all counts match the prompt expectations exactly (all arms N3→N6 53/54 & 37/54; N6→N9 54/54 & 30/54; Arm A both transitions 18/18 & 12/18) and were computed directly from source condition means, not hardcoded.
- Ties: 0 exact-zero benefits in all 108 unique contexts. Near-zero magnitudes are retained: smallest |NMSE benefit| is 3.54e-6 (≪ any 1e-4 tie threshold; threshold sensitivity reported in `task1_findings.json`/audit probe).
- Single NMSE-vs-R² disagreement: arm C, C2_ordered, B720, N3→N6: benefit NMSE = −1.855e-4, benefit R² = +1.169e-5, benefit r = +9.960e-3 (R² and r improve slightly while NMSE worsens).
- NMSE-vs-r disagreements are numerous (17/54 for N3→N6, 24/54 for N6→N9 across all arms; 6/18 each for Arm A) and are reported explicitly in `METRIC_AGREEMENT_CORRECTED.csv`.
- Magnitude summary (all arms): N3→N6 mean |ΔNMSE| 0.00830 (range 3.54e-6 to 0.05993), mean |Δr| 0.00672, mean |ΔR²| 0.00833; N6→N9 mean |ΔNMSE| 0.00466 (range 2.04e-4 to 0.02999), mean |Δr| 0.00550, mean |ΔR²| 0.00464 (Arm A subset means: 0.00740/0.00550 NMSE for N3→N6/N6→N9; see CSV for all per-context values).
- **Affected artifacts:** `METRIC_AGREEMENT.csv` E6 rows, E6 receipt counts `cross_metric_*` (`111/162`, `90/162`), figure/table/report statements of metric agreement. Superseded for submission-facing use by `METRIC_AGREEMENT_CORRECTED.csv`, `table_metric_agreement_corrected.tex`, `fig_metric_agreement_corrected.pdf/svg`, `FINAL_VERIFIED_RESULTS.csv`, and `FINAL_CLAIM_EVIDENCE_MATRIX.md`.
- **Severity:** Moderate reporting/aggregation defect; no change to condition metrics, allocation marginals or scientific effect estimates.

## Correction B — E2 closure precision (minor reporting defect)

**What was wrong:** E2 verification receipt reports `closure_scan_roi_max_abs = 5.329070518200751e-15` and `closure_scan_roi_max_rel = 4.818869859816425e-15` over 2,165,760 scan/ROI values, but some summaries/claim text stated closure `0.0` (and `0`). The aggregated `ERROR_DECOMPOSITION.csv` component closure max is `1.1102230246251565e-15` (condition/effect averages).

**Corrected statement:** closure residual is finite floating-point round-off ~5.33e-15 at scan/ROI and ≤1.11e-15 in aggregated CSV rows, far below the frozen tolerance 1e-8; not mathematically zero. Independent recomputation (Task 4) reproduces `5.329070518200751e-15` exactly across 9024 records / 33840 scan predictions and confirms aggregated closure and covariance/formula equivalence.

**Affected wrong-zero claim hits found in preserved originals:** `CLAIM_EVIDENCE_MATRIX.md`, `CURRENT_STAGE.md`, `MEMORY.md`, `PROJECT_SCOPE.md`, `docs/EVIDENCE_REGISTRY.md` (plus earlier in-progress prose preserved). Original receipts and files remain untouched; corrected claim/result records are in this directory and governance docs will record corrected value.

**Severity:** Minor reporting precision error; no scientific result changes.

## Interpretation correction — Error decomposition correlation term (Task 4)

The term `2*sd_y*sd_pred*(1-r)` is not purely a correlation quantity: it also depends on prediction scale `sd_pred` (and target scale `sd_y`), equals `2*(sd_y*sd_pred - cov(y,pred))`, and changes with `sd_pred` alongside the scale-mismatch term `(sd_y-sd_pred)^2`. Scale and correlation components are therefore not independent causal mechanisms or additive variance shares. The algebraic identity is exact and verified numerically; causal mediation attribution is explicitly prohibited.

## Other audit results (no scientific implementation defect found)

- **Task 2:** all 15 primary Arm A interactions across B360/B720/B1440 have zero leave-one-participant-out sign reversals; these are separate from the broader 79/480 E3 sensitive effects (zero overlap). Sign conventions, participant n=12 effective unit, shared training cores, descriptive bootstrap, seed handling and exploratory-only multiplicity diagnostics audited.
- **Task 3:** adversarial E4 audit found no implementation defect in allocations, scans, blocks, nested validation counts, training-only scaling/regularization/effective-df matching or common-reference isolation; six B−C interactions independently reproduced (5 negative CI-exclusive, 1 inconclusive for F1 Arm A; 0 positive). Design limitations (inner-fold participant composition mismatch, B/C participant nesting, shared full-record preprocessing, replay coverage gaps) are documented in `E4_ADVERSARIAL_AUDIT.md`.
- **Severity classification summary:** E6 metric agreement = moderate reporting/aggregation defect (corrected counts; no underlying metric change); E2 closure 0.0 = minor reporting precision defect (corrected to 5.33e-15; tolerance passed); error-decomposition interpretation = moderate interpretation correction (scale dependence clarified; no numerical change or causal claim); E4/primary-interaction implementation = no scientific implementation defect found, but design/reporting limitations listed in `UNRESOLVED_REVIEWER_CONCERNS.md`.

