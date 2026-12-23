# ICME-R11G Technical Protocol V1 — Partial-Coverage External Dataset Qualification (FROZEN)

**Status:** `FROZEN_BEFORE_NEW_SIGNAL_ACCESS` (2026-12-23).
**Branch / starting HEAD:** `codex/t0-transfer-r11b` / `52b20973b4dff7d6218b8b688c8e614689a267bf`.
**Authorization:** Explicit researcher prompt authorizing ICME-R11G — a **new, separately authorized prospective partial-coverage qualification campaign** for `ds002725` (ClassicalMusic) and `ds003768` (resting run-2) only.
**Historical preservation:** Every ICME-R11B, R11C, R11D, R11E, and R11F decision, failure, exposure, protocol, amendment, receipt, and artifact remains preserved byte-identically and unchanged. The historical R11B/R11C 20-participant gate on `ds002725` and the historical R11F 3/6 B360 continuation NO-GO on `ds003768` are **not** rewritten or erased; they apply to their respective historical campaigns.

## 1. Scope, Permitted Design Dimensions, and Invariants

**Permitted new design dimensions (only):**
1. Cohort size (partial-coverage qualification tiers A–D and `<6` non-qualification).
2. Supervision budget: `B360` (priority where available), `B270` (predeclared intermediate sensitivity), and `B180` (common reduced design across datasets).
3. Allocation endpoints (`N3`, `N6`, `N9` as supported by the tier's feasible sampling design).
4. Experimental coverage (explicitly declaring which historical experiments are supported vs unsupported per dataset and budget).

**Unchanged scientific & technical invariants:**
- 16-second pre-trigger EEG histories (3200 samples at 200 Hz).
- Standard-19 EEG channel contract (`Fp1,Fp2,F7,F3,Fz,F4,F8,T7,C3,Cz,C4,T8,P7,P3,Pz,P4,P8,O1,O2`), exact channel order, no channel replacement, no interpolation, no per-participant preprocessing tuning.
- Temporal contamination propagation: frame RMS (`1–15 Hz` standard-19) threshold `median + 6 * IQR`, direct outlier + SPM HRF propagation (`time_length=32.0 s`, `oversampling=50`, `onset=0.0`), strict target and 16-s history non-overlap, no concatenation across gaps.
- All EEG artifact/QC thresholds preserved verbatim:
  - Gradient AAS template residual ratio `<= 0.10`.
  - BCG matched-domain QRS template residual ratio `<= 0.30`.
  - BCG INPS harmonic power ratio `>= 4.0`.
  - QRS retained >= 2, mean pulse `40–160 bpm`, min RR `>= 0.25 s`.
  - Channel/neural QC: finite, non-flat (`std > 1e-9`), cleaned `1–15 Hz` RMS `<= median + 6*IQR` for every required channel (no bad required channel), five bands `1–45 Hz` finite positive, median std `1–500 uV`.
  - Lowpass ratio `<= 0.01` (where specified in R11F for `ds003768`).
- DiFuMo-64 spatial pipeline invariants: SimpleITK 2.5.7 motion correction and direct mean-EPI-to-MNI152-2009c-sym-2mm registration, full 64-map `NiftiMapsMasker` extraction with independent direct-LS replay (`rel Frob <= 1e-4`, `max abs / max|saved| <= 1e-3`, coord eq `<= 1e-3`), and finite rank-verified nuisance regression.
- Zero outcome-dependent qualification, zero predictive feature extraction, zero model fitting on real data, zero scientific scoring.

## 2. Mathematical Feasibility of Reduced Supervision Budgets

Every budget defines three equal-observation allocations with integer frames per participant:

| Budget | Total `B` | `N3` (`L=B/3`) | `N6` (`L=B/6`) | `N9` (`L=B/9`) | Inner CV fit (`2B/3`) | Inner CV val (`B/3`) | Arm C `target_df` (`0.01*B`) | Centered rank cap (inner fit) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **B360** (priority) | 360 | 120 | 60 | 40 | 240 | 120 | 3.6 | 239 |
| **B270** (sensitivity) | 270 | 90 | 45 | 30 | 180 | 90 | 2.7 | 179 |
| **B180** (common reduced) | 180 | 60 | 30 | 20 | 120 | 60 | 1.8 | 119 |

Verification against frozen `p6b1_fitting.py` and `r10_readout_lib.py`:
- **Divisibility:** `360, 270, 180` are all exact multiples of `9`, `6`, and `3`; `2B/3` and `B/3` are exact integers.
- **3-fold participant-grouped inner CV:**
  - `N3`: 2 fit participants / 1 val participant per fold (exact).
  - `N6`: 4 fit participants / 2 val participants per fold (exact).
  - `N9`: 6 fit participants / 3 val participants per fold (exact).
- **Train-only standardization:** `StandardScaler` semantics (`mean`, `ddof=0` scale, zero-var columns centered to 0 with scale 1) strictly inside each inner and outer fit partition; valid for any `n >= 2`.
- **SVD Ridge (`fit_intercept=True`, `alpha_actual = alpha_normalized * n_fit`):** For all historical feature dimensions (`C1=380`, `F1/F2/R1/R2=800`, `C2=1140`), `p > n` in both inner (`120, 180, 240`) and outer (`180, 270, 360`) partitions; SVD Ridge is strictly well-defined and unique for all `alpha > 0`.
- **Arm A / H / C readout definitions:**
  - Arm A (extended 13-point normalized alpha grid `1e-7..1e5`): **FEASIBLE** at all three budgets.
  - Arm H (historical 11-point grid `1e-7..1e3`): **FEASIBLE** at all three budgets.
  - Arm C (fixed effective-df `rho = 0.01`, 300-step bisection): `target_df = 3.6, 2.7, 1.8`, all strictly in `(0, positive_rank)` for non-degenerate features: **FEASIBLE** at all three budgets.
- **Explicitly infeasible optional arms:**
  - Optional `PCA128` sensitivity (not part of R10 primary): **INFEASIBLE** at `B180` inner fit (`centered rank cap = 119 < 128`). `PCA64` fits all three budgets (`64 <= 119`).
  - `N9` allocation arm: **INFEASIBLE** when training-core size `< 9` (applies to Tier C with `train=6` and Tier D with `K <= 9` cross-fitting).
  - Disjoint complementary `N6 = universe \ N3`: **FEASIBLE** when `train >= 9` (Tier A/B); **NOT** disjoint-complementary at `train = 6` (Tier C uses nested `N3 ⊂ N6`).
- **Common-reference variance & error decomposition:** `Var_{u,ROI}` computed with `ddof=0` over `u_train * L_B` frames (evaluator-only); MSE = bias² + scale + corr closure invariant holds for any `L_B >= 2` with non-constant target variance (`var > 1e-12`).
- **Common-eligibility rule:** Within budget `B`, eligibility requires passing ALL signal-integrity gates, ALL spatial core gates, AND `longest_contiguous_valid_frames >= B/3` (`120` for B360, `90` for B270, `60` for B180). Because `B/3 > B/6 > B/9`, every budget-`B` eligible participant simultaneously satisfies `N3`, `N6`, and `N9`, guaranteeing **strictly identical eligible pools** across allocation endpoints within every comparison. By construction, `Eligible(B360) ⊆ Eligible(B270) ⊆ Eligible(B180)`.

## 3. Qualification Tiers, Feasible Sampling Designs, and Precedence

Let `K_dev` = qualified development/training-only participants (previously exposed pilots/screened participants passing all gates for budget `B`), `K_eval_cand` = qualified previously untouched participants for budget `B`, and `K = K_dev + K_eval_cand`.

Role assignment policy (deterministic, exposure-preserving, quality-independent):
- **Never** place any exposed participant (`K_dev`) into `untouched_eval`.
- Sort `eval_candidates` by `SHA256("icme-r11g-role|20261223|<dataset>|<budget>|" + participant_id)` ascending (private map only; public aliases only).
- Assign roles strictly according to the highest attainable tier whose **both** count AND sampling-design feasibility conditions hold:

| Tier | Total `K` | Sampling Design & Role Split | Feasible Endpoints | Independent Eval? | Min 2-sided Exact Sign-Flip `p` |
|---|---|---|---|---|---|
| **A** | `>= 20` | `train=10` (all `K_dev` + first `10-K_dev` untouched), `eval=K-10 >= 10` (requires `K_dev<=10`, `K_eval_cand>=10`). 10 LOO universes of size 9. | `N3, N6, N9` (disjoint `N6=U\N3`), Arms `A/H/C`, readouts, energy/null diagnostics | Yes (`n_eval>=10`) | `<= 2/1024 = 0.00195` |
| **B** | `14–19` | `train=9` (all `K_dev` + first `9-K_dev` untouched), `eval=K-9 ∈ [5,10]` (requires `K_dev<=9`, `K_eval_cand>=5`). 1 fixed universe of size 9 (multiple balanced N3/N6 draws). | `N3, N6, N9` (disjoint `N6=U\N3`), Arms `A/H/C`, readouts, energy/null diagnostics | Yes (`n_eval>=5`; note `n_eval=5` cannot reach `p<0.05`) | `0.0625` (n=5) to `0.00195` (n=10) |
| **C** | `10–13` | `train=6` (all `K_dev` + first `6-K_dev` untouched), `eval=K-6 ∈ [4,7]` (requires `K_dev<=6`, `K_eval_cand>=4`). 1 universe of size 6 (`N3` nested in `N6`). `N9` **INFEASIBLE** for independent eval. | `N3, N6` (nested), Arms `A/H/C`, readout-mechanism & energy/null diagnostics | Yes (`n_eval>=4`; note `n_eval=4` min `p=0.125`, `n_eval=5` min `p=0.0625`) | `0.125` (n=4) to `0.0156` (n=7) |
| **D** | `6–9` | Participant-level cross-fitting across all `K` qualified participants (no untouched holdout). LOPO: `train_fold=K-1` (`N3` always feasible; `N6` feasible iff `K>=7`; `N9` **INFEASIBLE**). | Exploratory cross-fitted prediction-energy / calibration / null diagnostics only | **No** (cross-fitted only) | Descriptive / exploratory only |
| **NONE** | `< 6` | No scientific qualification. | None | No | N/A |

**Tier precedence & cross-budget reporting:**
- Evaluate all three budgets (`B360`, `B270`, `B180`) independently using the identical signal-integrity and spatial gates.
- If a dataset qualifies under multiple tiers, report all three budgets explicitly. Designate primary budget as: highest achieved tier, with tie-break `B360 > B270 > B180`. Always report `B180` as the common reduced cross-dataset design and `B270` as predeclared intermediate sensitivity.
- Cohort size alone never establishes qualification or adequate statistical power; exact `n_eval`, universe count, LOO structure, and minimum achievable two-sided sign-flip `p` are always reported.
- Note on `K_dev > target_train`: if `K_dev` exceeds a tier's `train` cap, all `K_dev` remain in training-only (never eval), and tier feasibility is checked against actual remaining `eval = K - K_dev`.

## 4. Dataset-Specific Frozen Plans (Independent Execution)

Task 2 (`ds002725`) and Task 3 (`ds003768`) are completely independent: failure or early stop of one must not terminate the other.

### Task 2 — `ds002725` v1.0.0 ClassicalMusic
- **Pinned snapshot:** OpenNeuro `ds002725` v1.0.0, commit `ee0e53a63685c3f9c55aedfee1a89456f64412cc`, DOI `10.18112/openneuro.ds002725.v1.0.0`, CC0.
- **Inherited preprocessing/gates:** R11B/R11C verbatim — `r11b_eeg_lib.py` (MNE 1.13.2 AAS `(32,32)`, `tr_tol=1`, 46 non-Status channels, 200 Hz crop, winsorized ECG QRS, SSP rank-2 BCG, standard-19 channel/neural QC), Amendment V2 edge-dummy alignment, `BCG ratio <= 0.30`, `INPS >= 4.0`, R11B spatial pipeline (`r11b_spatial_stage.py`: SimpleITK 2.5.7 motion/registration, DiFuMo-64 LS, task-conditioned 55-column nuisance `trial_hrf_td_24 + behavior4 + motion24 + trend3`).
- **Exposures & order:**
  - `Pilot A`: retained **training-only** (reuse verified R11B cache; never evaluation).
  - `Pilot B`: permanently **excluded** (INPS + Pz channel QC failure).
  - `ds002725_screen_01`: permanently **excluded** (confirmed BCG ratio `0.5324` + INPS `2.012` failure).
  - Remaining **18 previously unattempted** participants in exact frozen R11C SHA-256 order (`ds002725_screen_02..19`).
- **Selective acquisition:** Screen EEG first (EDF + 5 sidecars + 16 KB BOLD gzip header). Acquire complete BOLD + T1w + T1w.json **only** for candidates passing all EEG signal-integrity gates AND at least `B180` support (`longest >= 60`).
- **Continuation / stop rule:** Continue through all 18 remaining participants unless (a) no scientific tier (`>= 6` total qualified) remains mathematically attainable at `B180`, (b) a systematic implementation defect emerges, or (c) resource limits prevent further acquisition.
- **Task-conditioned limitations & required future controls (no outcomes accessed):** All participants share identical classical music stimulus timing. Future scientific evaluations MUST include (i) stimulus-locked vs shifted-stimulus/between-participant cross-matching temporal specificity controls, (ii) leave-one-trial/segment controls alongside shared trial HRF+TD and FEELTRACE behavioral nuisance residualization, and (iii) explicit framing as task-conditioned shared-stimulus extension (not uninterrupted resting-state).

### Task 3 — `ds003768` v1.0.13 Resting Run-2
- **Pinned snapshot:** OpenNeuro `ds003768` v1.0.13, commit `a3b1ccbc491ab764618bda8611311eb710ebbe38`, DOI `10.18112/openneuro.ds003768.v1.0.13`, CC0.
- **Single qualified EEG arm:** **R11F `SSP2+ICA` only** (passed synthetic neural retention seeds 7101/7102: broadband `0.9988/0.9948`, alpha `1.0241/1.0231`). **`OBS3+ICA` remains disqualified** under its existing implementation (failed synthetic neural retention) and is NOT run on new participants.
- **Inherited preprocessing/gates:** R11F verbatim (`r11f_eeg_lib.py` SSP2+ICA branch, `r11f_spatial_stage.py`: SimpleITK 2.5.7 direct mean-EPI-to-MNI152 registration, full DiFuMo-64 LS, resting motion24+trend3 nuisance rank 27; disclosed no-SDC due to EchoNumber-2-only fieldmap and no slice-timing interpolation).
- **Exposures & order:**
  - All 3 historical P7A1A pilot participants: **permanently excluded** completely.
  - First 6 R11F participants (`ds003768_run2_01..06`): audit independently from existing private R11F records for `B180/B270/B360`. Explicitly distinguish **support-only failures** from **signal-integrity failures** (signal-integrity failures remain excluded at all budgets). Qualifying aliases among these 6 are strictly **development/training-only** (never untouched evaluation).
  - Remaining **24 previously untouched** participants in exact frozen R11F SHA-256 order (`ds003768_run2_07..30`).
- **Pre-access checks:** Verify `SSP2+ICA` wrapper equivalence on existing R11F caches before acquiring any of the 24. Do NOT reapply the old R11F `3/6 B360` continuation rule to this separately authorized reduced-budget campaign.
- **Continuation / stop rule:** Continue through the 24 untouched run-2 recordings in frozen order (bounded allowlist acquisition using pinned OpenNeuro GraphQL snapshot `1.0.13` checksum verification) unless (a) no scientific tier (`>= 6` total qualified) remains mathematically attainable at `B180`, (b) systematic technical invalidity is established, or (c) resource limits intervene.

## 5. Resource Limits & Staged Budget Governance

- Combined additional payload: **`<= 25,000,000,000 B` (25 GB)**.
  - Preflight worst-case projection: `ds002725` remaining 18 max **`6,536,043,682 B` (6.54 GB)** (`3.23 GB` EEG screen + `3.31 GB` max BOLD/T1w); `ds003768` remaining 24 max **`6,732,459,327 B` (6.73 GB)**; combined worst case **`13,268,503,009 B` (13.27 GB)** — ~53% of cap.
  - Staging guard: complete EEG screening (and feasibility assessment) before committing bulk BOLD/T1w or exhausting >50% of combined payload on a single dataset.
- Incremental private storage: **`<= 50,000,000,000 B` (50 GB)**.
- CPU: **`<= 150 core-hours`**, max `8` concurrent CPU workers, RAM `<= 48 GB`, **GPU `0`**.
- No new credentials, applications, restricted datasets, author contact, or dataset searches.

## 6. Boundaries, Privacy, Verification, and Explicit STOP

- Never commit raw data, participant identifiers, individual predictions, private manifests/hashes, credentials, private paths, licenses, checkpoints, or caches. Public Git deliverables contain aggregate/alias-only summaries, protocols, configs, scripts, and verifier receipts.
- Every task requires independent verification before claiming completion.
- If qualified, prepare verified private analysis-ready caches, eligibility manifests, and frozen participant roles **without** fitting predictive models, extracting predictive features, or accessing scientific outcomes.
- No R12 modifications, no manuscript drafting, no R13 outcome access, no further dataset acquisition.
- **Explicit STOP after ICME-R11G.**
