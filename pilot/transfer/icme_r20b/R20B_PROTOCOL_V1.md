# ICME-R20B Protocol V1 — Expanded CV Sensitivity and NeuroBOLT Usefulness

**Stage:** ICME-R20B. **Target:** ICME 2027 Main Track. **Branch:** `codex/t0-transfer`.  
**Starting HEAD:** `266aacaf90907d44c1520dc017bdb993dd3cff48` (R20A report commit).  
**Status:** FROZEN BEFORE SCORING; this protocol/config/script freeze must be committed and pushed before any R20B fitting or scoring is executed. Preserve all historical artifacts and unstaged manuscript/figure edits. **No manuscript changes or post-outcome protocol adjustment.**

## Scope and authorization
- **A (ds007216 B360):** Run **30 predeclared additional independent F1 Adaptive CV-only seeds** `[5001..5030]` with historical 360 allocations fixed (original R9B/R10 B360 manifest; same allocations, same 13 evaluation participants, same training cores). Keep existing `0/9` nested design results (including existing CV-only seeds `42,1024,3407`) separate.
- **B (NeuroBOLT discovery):** Re-score **all existing P6-B1/C/D prediction artifacts** for eligible B360/B720/B1440 configurations under the unchanged four-criterion usefulness gate. Retrospective discovery only (12 participants/15 training-role scans; 4 outer folds, 9 fit/3 held; development CLOSED; locked test EXPOSED/unavailable; no external validation/confirmatory claim). **No refitting** in B. Existing authorized caches/artifacts only; zero GPU, zero downloads, no dev/test access.
- **Caps:** CPU ≤ **4.0 core-hours total** across R20B production and independent verification; workers ≤ **8**; RAM ≤ 64 GB; zero GPU; zero downloads; no modification of existing private run dirs/caches (new private outputs only under a new R20B private output directory; public-safe outputs under `pilot/transfer/icme_r20b/`).
- **Stopping:** Stop after R20B closeout; no subsequent stage/manuscript change.

## A. CV-only seed protocol (fixed allocations)
1. **Pipeline identity:** Reuse exact existing R16C-S/R10 hardened code path (`pilot/transfer/icme_r16c_audit/r16c_hardened.py`, `pilot/transfer/icme_r10/r10_common.py`, `r10_readout_lib.py`): F1 CBraMod feature cache, historical targets, participant-grouped 3-fold `inner_folds_seeded(pids, universe=u, master_seed=seed)`, `ridge_cv_select` over 13-point extended grid (`1e-7..1e5`), `design_svd`, SVD Ridge with unpenalized intercept and `alpha_actual=alpha_norm*n_train`, scoring against common-reference training-universe variance `V_{u,r}`. Only inner-CV seed changes; all allocations/feature/target data/readout/scoring rules fixed.
2. **Seeds:** exactly 30 new seeds `[5001,5002,...,5030]`, distinct from historical `20261222` and existing master seeds `42,1024,3407`. All 30 run and reported; no early stopping/seed exclusion/outcome-based selection.
3. **Outputs per seed:** participant NMSE arrays N3/N6/N9 (13 anonymized participant slots), per-universe arrays, selected Adaptive normalized alpha and achieved effective df for each of 360 allocations (120 per label). Derive:
   - preference = argmin mean NMSE over N3/N6/N9 (ties broken N3<N6<N9);
   - preference margin = second-smallest mean minus smallest mean;
   - endpoint gain `G = NMSE_N3 - NMSE_N9` (positive favors N9); secondary `N3-N6` and `N6-N9` reported;
   - participant-level paired-t 95% CI and `p_t` across n=13 for G; exact two-sided sign-flip p over 2^13 patterns reported descriptively (not gate); between-seed statistics reported separately from participant uncertainty;
   - penalty/df distributions per label: min/Q25/median/Q75/max/mean/SD, alpha-grid counts, 1e-7 and 1e5 boundary counts; achieved df summaries;
   - N3 invariance check: N3 participant NMSE, selected alpha, and achieved df must be invariant across all new seeds and match historical N3 mean `0.9804734458232929` within predeclared tolerances (NMSE/mean/df ≤1e-9; alpha range ≤1e-12). All 30 seeds' N3 values also compared to existing CV-only seeds.
   - historical comparison: historical seed `20261222` (FIG1 F1 A rows), existing CV-only 3 seeds (`R16CS_PER_SEED_METRICS.csv`), new 30; existing `0/9` nested count preserved separately; cumulative 33 CV-only descriptive only.
4. **Artifacts:** private per-seed checkpoints under new `runs/icme-r20b-internal/cv_ckpts/`; public `R20B_CV_RESULTS.json`, `R20B_CV_PER_SEED_METRICS.csv`, `R20B_CV_PENALTY_DF_PER_SEED.csv`.

## B. NeuroBOLT discovery P6-B1/C/D re-score protocol
1. **Eligible existing artifacts (all verified present before freeze):**
   - P6-B1 full: 84 prediction shards / 432 condition groups (primary 6 variants×arms A/H/C; global 5×A/C; bridge26 4×A/C; pca 6×A rank 64/128; budgets 360/720/1440; N3/N6/N9).
   - P6-C: 40 shards / 96 groups (80 random encoder groups = 10 encoders×2 arms A/C×2 budgets 720/1440×2 N3/N9; 16 `pretrained_reused` groups duplicate P6-B1 primary and are reported separately as duplicate, not counted in unique aggregate).
   - P6-D: 24 transductive shards / 24 groups (6 variants×2 budgets 720/1440×2 N3/N9; non-deployable) + 192 UBM-alternative shards / 4 groups (M1_ordered×2 budgets×2 N; non-deployable sensitivity). Total public condition rows **556**; unique non-duplicate **540**.
2. **Fold/structure verification:** Verify P6-B1 pre-access freeze/config, 12 participants, 15 training-role scans, 4 participant-disjoint outer folds (9 fit/3 held; each participant held once), P6-C/P6-D same training-role scan scope/training manifest/split/allocation manifest, no dev/test flags. Verify every prediction index schema/count, allocation id, universe/draw/budget/N match manifest, held scan aliases match universe fold, fit scan aliases lie in fit fold, prediction shape `(n_held_scans,501,64)` or transductive `(501,64)`, finite. Verify common-reference variance hashes against P6-B1 stored denominator. Verify record counts: P6-B1 20,736; P6-C 3,840 random records (+16 reused groups copied from P6-B1); P6-D transductive 4,320 scan records; P6-D UBM 192 allocation records. Re-score model NMSE/Pearson r/eval R² from stored predictions and targets; compare recomputed arrays to stored P6-B1/C/D scoring arrays requiring max abs parity `atol=1e-8, rtol=1e-8`.
3. **Baseline definitions (unchanged gate):**
   - **Zero baseline:** `P=0`; per scan/ROI NMSE = mean over time of `Y² / V_{u,r}`, averaged over ROIs, then average over all held scans of each participant, then over 12 draws.
   - **Allocation-specific training-mean baseline:** for each allocation, `ybar_tr` = mean of allocated training target rows per ROI (using exact historical slot segments and budget/N/universe/draw); per scan/ROI NMSE = mean over time of `(Y - ybar_tr)²/V_{u,r}`; same participant/draw averaging.
   - Model participant NMSE = same common-reference formula from stored predictions, averaged over held scans and 12 draws.
   - **Usefulness gate (unchanged):** useful iff lower 95% paired-t participant CI (n=12, df=11) of gain `(baseline - model)` over **zero** >0 AND lower 95% paired-t CI of gain over **allocation-specific training-mean** >0 AND mean participant-averaged Pearson `r` >0 AND mean evaluation `R²` >0. Exact two-sided sign-flip p over 2^12 patterns reported descriptively, not used in gate. Point-estimate counts and individual criteria reported separately.
4. **Allocation preferences, strict reversals, regret:**
   - Preference per trajectory `(source, group, variant, arm, pca_rank, budget)`: argmin mean NMSE across available N (tie smallest N).
   - Strict reversal between arms of same source/group/variant/pca/budget: endpoint gain `G=N3-N9` opposite signs AND different preferred labels. `useful strict reversal` additionally requires both arms' conditions pass gate at every available N label. (Only P6-B1/P6-C arm pairs where both arms exist; P6-D only arm A so no arm pair.)
   - Directional relative regret `(NMSE_b(N_a*) - NMSE_b(N_b*))/NMSE_b(N_b*)`; report both directions/max for all arm pairs and strict reversal pairs.
5. **Comparability labels:** all outcomes retrospective discovery on the same 12-participant/15-scan cohort; P6-C reused groups duplicates; P6-D interventions non-deployable sensitivities; no pooling with ds007216/ds003768/ds002725; no external/confirmatory/FWER/causal claim. B360 exists only in P6-B1; P6-C/P6-D have B720/B1440 only.
6. **Fallback if artifacts unavailable:** fail closed and document exactly what refitting would require; **do not refit** in B. Preflight confirms all 84+40+24+192 index files exist.

## Outputs and verification
- Public-safe outputs: `R20B_CV_RESULTS.json`, `R20B_CV_PER_SEED_METRICS.csv`, `R20B_CV_PENALTY_DF_PER_SEED.csv`, `R20B_P6_RESCORE_RESULTS.json`, `R20B_P6_USEFULNESS_CONDITIONS.csv`, `R20B_P6_PREFERENCES.csv`, `R20B_P6_REVERSALS_REGRET.csv`, `R20B_FINAL_REPORT.md`, `R20B_RESOURCE_LEDGER.json`, `R20B_INDEPENDENT_VERIFICATION_RECEIPT.json`.
- Independent verification must check frozen file hashes, seed/condition counts, N3 invariance, CV summary recomputation, P6 parity/folds/baseline definitions, gate/preference/reversal/regret recomputation, resource caps, privacy/public-safety scan, and absence of manuscript/artifact modifications. All resource usage and any failed attempts preserved.
- Update `CURRENT_STAGE.md`/`MEMORY.md`; commit/push public-safe results; verify remote HEAD. **STOP after R20B.**
