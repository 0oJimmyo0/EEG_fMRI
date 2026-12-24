# ICME-R15A Final Report — Publication Evidence Consolidation & Six-Page Feasibility Assessment

**Stage:** ICME-R15A (STOP after R15A). **Target:** IEEE ICME 2027 Main Track (6 pages).  
**Pinned sources:** `codex/t0-transfer` HEAD `7210eac12dd880afbc5846a43cc972481a172a84` (PR #3); read-only immutable git objects from `codex/t0-transfer-r11b` HEAD `47f8bbe467dbe1e321363976159354eef9cc1f6d`. No external worktree entered, no merges, no private-cache access, no new experiments.

## 1. Evidence Coverage & 68-Participant Qualification
- **Four real cohorts (NEVER pooled):** `FOUR_DATASET_EVIDENCE_MATRIX.csv`.
  - **NeuroBOLT** (`P6-B1` historical discovery, `B360` LOO): **12** evaluated participants (`+10` closed dev/test = `22` total).
  - **ds007216** (`R10`/`R11` prospective/retrospective, `B360`): `10` train-core + `13` untouched eval = **23**.
  - **ds003768** (`R11G`/`R13D`/`R14B3` retrospective, `B270`/`B180` overlapping): `10` train-core + `12` untouched eval = **22**.
  - **ds002725** (`R11G`/`R13D`/`R14B3` exploratory, `B360`/`B180` overlapping, `N3/N6` only): `6` train-core + `5` untouched eval = **11**.
- **68-participant description:** accurately equals **`12 + 23 + 22 + 11 = 68` distinct participants in the primary evaluated designs** (`78` total project cohort including NeuroBOLT's `10` closed dev/test participants; `30` untouched disjoint external evaluation participants). Synthetic `R12H/R12I/R12I-V` reuses `ds007216` feature geometry only (adds `0` participants).

## 2. Verified Headline Results & Usefulness Inventory
- **Independent checker (`r15a_verify.py`, `R15A_VERIFICATION_RECEIPT.json`):** **PASS 11/11** (0 failures) directly against immutable git CSV/JSON objects.
- **Real-data usefulness (`REAL_DATA_USEFULNESS_INVENTORY.csv`):** **0** existing real-data configurations support demonstrably useful deployable prediction across competing readouts and allocation labels (every `ds007216` configuration fails zero/trainmean baselines and has negative `R2`; `ds003768` and `ds002725` have negative deployable `R2`).
- **Key headline results (`HEADLINE_RESULTS.csv`, `CLAIM_EVIDENCE_MATRIX.md`):**
  - `ds007216` prospective `I(F1-C1)` Arm A: `+0.004487 [0.002819, 0.006155]` (`p=7.72e-5`, `13/13` pos; opposite historical NeuroBOLT `-0.011639`).
  - `ds007216` retrospective `A-C`: `+0.008403 [0.005530, 0.011275]` (`p=3.54e-5`, `13/13` pos).
  - `ds003768 B270` `D = +0.001711` (`p=0.022`, `D_mean_err=+0.002368`), curvature `c_D = +0.002322` (`12/12` pos, Holm-4 `1.19e-5`), zero real allocation regret (`max=0.000000` across all 4 real designs).
  - Synthetic stringent usefulness (`R12I-V`): `orig 9/6/6` (`3` distinct settings: `2` `feature_offset_dependent`, `4` `temporal_persistence`), `P_offset 20/11/11`, `P_c 27/16/17`.

## 3. Six-Page Feasibility & Remaining Scientific Blockers
- **Feasibility:** **VIABLE as a focused 6-page methodological warning paper** (`FIGURE_TABLE_PLAN.md`: 3 tables + 3 figures + 3.15 pp text = `6.00` pp).
- **Remaining blockers (`REVIEWER_RISK_REGISTER.md`):**
  - **Essential new experiment ONLY if** claiming real-world optimal allocation / deployable prediction (**R1**: real data fail usefulness baselines). Not essential for the methodological warning framing.
  - All other risks (`R2` `shift60` specificity, `R3` 3 distinct synthetic settings, `R4` teacher dependence, `R5` small/overlapping cohorts, `R6` zero real regret, `R7–R8` conditional inference & errata) are bounded and honestly disclosed without new experiments.

## 4. Resources & STOP
- CPU **<0.02 / 5 core-hours**, workers **1 / 2**, RAM **<0.5 / 4 GB**, GPU **0**, incremental storage **<0.01 / 1 GB**, downloads **0 B**.
- **STOP after ICME-R15A.** No R12J, R14C, new experiments, dataset search, neural training, private cache access, or manuscript drafting.
