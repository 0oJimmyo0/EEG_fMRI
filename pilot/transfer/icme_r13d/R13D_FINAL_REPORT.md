# ICME-R13D Final Report — Prediction-Mean Mechanism, Representation Ranking Stability, and Allocation Regret

**Stage:** ICME-R13D (`codex/t0-transfer-r11b`). **Starting HEAD:** `01a84db847342d69bd4cbf58961dfdd6ad20beeb`.  
**Scope:** Strictly **retrospective** analysis on existing authorized R13B/R13C caches. All historical artifacts, freeze records, exposures, and failed attempts preserved byte-identically. Zero R12H access, zero new datasets, zero architecture/mitigation search, zero manuscript drafting.  
**Status:** Complete; **explicit STOP after ICME-R13D**.

---

## 1. Task 1 — Prediction-Mean Attribution (All 4 Anchors Exact)

Identity verified unrounded (`max_D_closure_abs <= 2.49e-15`, `max_linear_mean_ident_rel <= 1.48e-15`):
$$D = D_{\text{mean\_error}} + D_{\text{centered}}, \quad D_{\text{centered}} = D_{\text{var\_energy}} - D_{\text{cov\_align}}$$
$$\overline{P}_{\text{eval}} = \overline{Y}_{\text{train}} + \overline{Z}_{\text{eval}}\,\beta$$

| Dataset | Budget | `D` (`t_p` / `sf_p`) | `D_mean_error` | `D_centered` (expected anchor) | `D_var` | `D_cov` | `y_tr²` | `fs²` (`Z̄_ev β`)² | `cross` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ds003768` | `B270` | `+0.001711` (`0.022`/`0.015`) | **`+0.002368`** | **`-0.000657`** (`-0.000657` ✓) | `+0.000830` | `+0.001487` | `0.000000` | **`+0.002322`** | `+0.000038` |
| `ds003768` | `B180` | `-0.000607` (`0.518`/`0.608`) | `+0.000856` | **`-0.001463`** (`-0.001463` ✓) | `+0.000302` | `+0.001765` | `0.000000` | **`+0.001736`** | `-0.001154` |
| `ds002725` | `B360` | `-0.005871` (`0.154`/`0.063`) | `+0.000163` | **`-0.006034`** (`-0.006034` ✓) | `+0.002762` | `+0.008796` | `0.000000` | **`+0.002112`** | `-0.000580` |
| `ds002725` | `B180` | `+0.005404` (`0.331`/`0.312`) | `+0.001324` | **`+0.004080`** (`+0.004080` ✓) | `-0.000110` | `-0.004190` | `0.000000` | **`+0.000624`** | `+0.002118` |

**Core finding:** The training target mean term `y_tr²` cancels **identically (`0.000000`)** between `F1` and `C1` across every dataset and budget. The observed prediction-mean energy difference in `D` is driven by **evaluation feature-distribution shift acting through `beta` (`(Z̄_eval @ beta)² / V`)**, plus cross terms with `Ȳ_train` in `ds003768 B180` and `ds002725`.

---

## 2. Task 2 — Controlled Centering Sensitivity (4 Non-Redundant Variants)

| Dataset / Budget | Variant | `D` (`t_p` / `sf_p`) | `D_mean_err` | `D_centered` | `F1 N3 A` *r* | `F1 N3 A` *R*² | `F1 N3 A` NMSE | `gesvd_fb` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ds003768 B270` | `orig_intercept` | `+0.001711` (`0.022`/`0.015`) | `+0.002368` | `-0.000657` | `+0.0907` | `-0.0176` | `0.9277` | `0` |
| `ds003768 B270` | `eval_centered_scoring` *(non-deployable)* | `-0.000657` (`0.125`/`0.134`) | `0.000000` | `-0.000657` | `+0.0907` | `+0.0028` | `0.9145` | `0` |
| `ds003768 B270` | `train_centered_zero_intercept` | `+0.001673` (`0.005`/`0.006`) | `+0.002330` | `-0.000657` | `+0.0907` | `-0.0125` | `0.9251` | `0` |
| `ds003768 B270` | `part_centered_transductive` *(unlabeled eval)* | `-0.000066` (`0.947`/`0.947`) | `0.000000` | `-0.000066` | `+0.0882` | `-0.0196` | `0.9227` | `4` |
| `ds003768 B180` | `orig_intercept` | `-0.000607` (`0.518`/`0.608`) | `+0.000856` | `-0.001463` | `+0.0980` | `-0.0381` | `0.9520` | `0` |
| `ds003768 B180` | `eval_centered_scoring` *(non-deployable)* | `-0.001463` (`0.035`/`0.010`) | `0.000000` | `-0.001463` | `+0.0980` | `+0.0030` | `0.9171` | `0` |
| `ds003768 B180` | `train_centered_zero_intercept` | `+0.000547` (`0.482`/`0.491`) | `+0.002010` | `-0.001463` | `+0.0980` | `-0.0283` | `0.9483` | `0` |
| `ds003768 B180` | `part_centered_transductive` *(unlabeled eval)* | `+0.003805` (`0.073`/`0.075`) | `0.000000` | `+0.003805` | `+0.0953` | `-0.0476` | `0.9527` | `0` |
| `ds002725 B360` | `orig_intercept` | `-0.005871` (`0.154`/`0.063`) | `+0.000163` | `-0.006034` | `+0.0654` | `-0.0020` | `1.9991` | `0` |
| `ds002725 B360` | `eval_centered_scoring` *(non-deployable)* | `-0.006034` (`0.033`/`0.063`) | `0.000000` | `-0.006034` | `+0.0654` | `+0.0038` | `1.9887` | `0` |
| `ds002725 B360` | `train_centered_zero_intercept` | `-0.005291` (`0.198`/`0.188`) | `+0.000743` | `-0.006034` | `+0.0654` | `-0.0016` | `1.9984` | `0` |
| `ds002725 B360` | `part_centered_transductive` *(unlabeled eval)* | `-0.006365` (`0.064`/`0.063`) | `0.000000` | `-0.006365` | `+0.0661` | `-0.0011` | `1.9976` | `1` |
| `ds002725 B180` | `orig_intercept` | `+0.005404` (`0.331`/`0.312`) | `+0.001324` | `+0.004080` | `+0.0696` | `-0.0204` | `2.0669` | `0` |
| `ds002725 B180` | `eval_centered_scoring` *(non-deployable)* | `+0.004080` (`0.508`/`0.750`) | `0.000000` | `+0.004080` | `+0.0696` | `+0.0029` | `2.0234` | `0` |
| `ds002725 B180` | `train_centered_zero_intercept` | `+0.003286` (`0.517`/`0.750`) | `-0.000794` | `+0.004080` | `+0.0696` | `-0.0174` | `2.0625` | `0` |
| `ds002725 B180` | `part_centered_transductive` *(unlabeled eval)* | `+0.004558` (`0.397`/`0.500`) | `0.000000` | `+0.004558` | `+0.0577` | `-0.0210` | `2.0686` | `0` |

*Key note on numerical stability:* `part_centered_transductive` introduces exact rank deficiency (constant-within-participant directions), triggering `LAPACK dgesdd` non-convergence on `4` fits (`ds003768 B270`) and `1` fit (`ds002725 B360`); handled identically via `scipy.linalg.svd(..., lapack_driver="gesvd")` without modifying frozen `p6b1_fitting.py`.

---

## 3. Task 3 — Representation-Ranking Reliability (`A vs C`)

| Dataset / Budget | `G` `tau_b` (boot 95% CI) | `G` `rho` | Reversals | Top (`A`/`C`) | `noC1` `tau_b` (revs) | `absNMSE` `tau_b` | `absR` `tau_b` | Reversals `>= 0.001 / 0.002 / 0.005` |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `ds003768 B270` | `+0.467` (`[-0.33, +0.60]`) | `+0.600` | `4/15` | `C1`/`C2` | `+0.400` (`3`) | **`+1.000`** | `+0.867` | `1 / 0 / 0` |
| `ds003768 B180` | `+0.333` (`[-0.07, +0.73]`) | `+0.371` | `5/15` | `R1_mean`/`F1` | `+0.400` (`3`) | `+0.733` | **`+1.000`** | `2 / 0 / 0` |
| `ds002725 B360` | **`-0.600`** (`[-0.87, +0.20]`) | `-0.714` | **`12/15`** | `F1`/`C1` | **`-0.800`** (`9`) | `+0.867` | **`+1.000`** | `10 / 9 / 2` |
| `ds002725 B180` | `+0.333` (`[-0.07, +0.87]`) | `+0.486` | `5/15` | `R1_mean`/`R1_mean` | `+0.400` (`3`) | `+0.600` | **`+1.000`** | `5 / 4 / 3` |

- **Absolute predictive quality rankings (`absNMSE`, `absR`) are highly robust** across readouts (`tau_b = +0.600` to `+1.000`).
- **Diversity-gain (`G`) rankings are fragile**, especially on `ds002725 B360` (negative correlation `tau_b = -0.600`, worsening to `-0.800` when `C1` is excluded!). On `ds003768`, all `G` ranking reversals are small (`0` reversals `>= 0.002` NMSE).

---

## 4. Task 4 — Complete Allocation Regret (`N3 / N6 / N9`)

- **Across ALL 4 designs, ALL 6 representations, and ALL 4 readouts (`A, H, C, R100`): `max_cross_protocol_regret_nmse = 0.000000`.** `N3` is the point-estimate minimum everywhere.
- Pairwise `F1` differences:
  - `ds003768 B270`: `N3 - N6` is small/non-significant (`A: -0.000384, p=0.796`; `C: -0.001647, p=0.082`), while `N6 - N9` is clearly negative (`A: -0.003835, p=0.0084`; `C: -0.003816, p=3.26e-6`).
  - `ds003768 B180`: both `N3 - N6` (`A: -0.004511, p=0.016`; `C: -0.005945, p=5.84e-7`) and `N6 - N9` (`A: -0.002374, p=0.0011`; `C: -0.002957, p=9.08e-5`) are negative.
  - `ds002725 B360`: `N3 - N6` (`A: -0.007103, p=0.047`; `C: -0.002304, p=0.00068`).
  - `ds002725 B180`: `N3 - N6` (`A: -0.012722, p=0.010`; `C: -0.013634, p=0.00016`).
- *Distinction:* These are observed evaluation-set point-estimate oracle comparisons, **not** claims of population-optimal acquisition policies.

---

## 5. Task 5 — Explicit Classifications

- **Prediction-mean mechanism:** **Evaluation feature-distribution shift acting through `beta` (`(Z̄_eval @ beta)² / V`)**, NOT the fitted `Y_train` intercept (`y_tr² = 0.000000` identically across all 4 designs). Removing `Y_train` intercept (`train_centered_zero_intercept`) does **not** eliminate `D_mean_error` (`+0.002330` vs `+0.002368`), whereas removing each participant's unlabeled EEG feature mean (`part_centered_transductive`) eliminates `D_mean_error` (`0.000000`) and collapses `ds003768 B270` `D` to `-0.000066` (`p = 0.947`).
- **Centered interaction persistence:** **Budget- and cohort-dependent; fragile.** Non-significant at `ds003768 B270` (`-0.000657`, `p = 0.125`), nominally significant at `ds003768 B180` (`-0.001463`, `p = 0.035`), exploratory negative at `ds002725 B360` (`-0.006034`, `sf_p = 0.0625`), positive at `ds002725 B180` (`+0.004080`, `p = 0.508`).
- **Readout-dependent ranking reliability:** **High for absolute quality (`tau_b = 0.60–1.00`), poor for diversity gain `G` (`tau_b = -0.60` to `+0.47`, worsening without `C1` on `ds002725 B360`).**
- **Full allocation-decision robustness:** **High point-estimate robustness** (`0.000000` cross-protocol regret across all `N3/N6/N9` arms, `N3` preferred everywhere).
- **Practical magnitude:** **Small in absolute NMSE (`~0.0004–0.0136`),** and deployable evaluation *R*² remains negative everywhere (turning weakly positive `+0.0028–+0.0038` only under non-deployable `eval_centered_scoring`).
- **Remaining limitations & unsupported claims:** Retrospective only; `ds002725` exploratory (`n = 5`, `p_min = 0.0625`, pseudo-randomized trial order); `eval_centered_scoring` and `part_centered_transductive` are non-deployable/transductive diagnostics; no causal mediation, population-optimal acquisition, or validated R12G diagnostic claims.
