# B0 Final Handoff — ACM MM Paper B Robust Fusion

**Date:** 2026-12-19
**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified Base Commit:** `bcc0ae0ac1db98952f973b640fbc15230576ea3e`
**Status:** **B0 COMPLETE — STOPPED FOR RESEARCHER REVIEW. TIL-2 REMAINS BLOCKED.** No method development, experimental qualification, literature review, new fusion architecture, downloads, training, assessment rescoring, or sealed-partition access was performed.

---

## 1. What Was Completed

All B0 tasks 1–7 are complete and documented under `acmmm/paper_b/`:

1. **Recovered verified HAC and HUST results** (source/target unimodal, additive, interaction risks) from independently replayed artifacts; no rescoring from raw predictions. See `B0_FAILURE_MODE_EVIDENCE.md`.
2. **Consolidated existing calibration evidence:** unclipped group-macro NLL, Brier, balanced accuracy, ECE where saved (HAC TIL-1H selected predictors only), and source-only temperature scaling with bounds/boundary flags. TIL-1P/HUST ECE absence is documented rather than recomputed. See `B0_FAILURE_MODE_EVIDENCE.md` §5.
3. **Separated failure-mode phenomena:** source additive benefit (`U_src>0`), target additive deterioration (`U_tgt<0`), and total multimodal deterioration (`M_tgt<0` for `int_erm` vs selected unimodal), with explicit definitions, seed sign counts, and counterexamples showing they are not equivalent; absolute source→target marginal degradation is kept distinct. See `B0_FAILURE_MODE_EVIDENCE.md` §§2,6.
4. **Audited implementations/fidelity:** additive model definitions/capacity/optimization, source-only normalization/selection/calibration, historical residual-MRO-clipping issues, HAC official MMDG ERM fidelity, HUST partial/architecture-only baseline fidelity, and benchmark limitations. See `B0_IMPLEMENTATION_AUDIT.md`.
5. **Inventoried reusable baselines/assets:** tracked modules, official scripts with hashes/revisions, HAC/HUST private read-only manifests/features/predictions/model states, official ERM workdir, replay/test infrastructure, and hard-coded path/reuse hazards. See `B0_REUSABLE_BASELINES.md`.
6. **Prepared problem-qualification protocol specification** for future multi-dataset evaluation: natural domain shifts, controlled modality degradation, unimodal references, strong source-selected additive baselines, calibration controls, provisional decision rules, and stop/verification requirements. See `B0_PROBLEM_QUALIFICATION_SPEC.md`.
7. **Documented discriminating evidence** for modality reliability changes vs calibration errors vs class-prior shifts vs representation incompatibility vs finite-sample estimation error in `B0_PROBLEM_QUALIFICATION_SPEC.md` §6.

Branch-specific planning files: `acmmm/paper_b/HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md`. Repository-root `MEMORY.md` updated. Historical `acmmm/planning/*` and historical worktrees were not modified.

---

## 2. Key Scientific Findings (Evidence Summary)

- **No universal failure mode.** Across 19 verified config/interface rows, source additive benefit (`mean U_src>0`) is present in all 19 with 4/5–5/5 positive seeds, but target additive deterioration appears on means in only 7/19 rows and total multimodal deterioration in 8/19; some rows differ in sign (notably HAC `HC_TO_ANIMAL` R10: `U_tgt=+0.0075` but `M_tgt=-0.0696` because `I_tgt=-0.0771`).
- **HAC:** Historical TIL-1H R00 shows the full mean candidate pattern only for `AC_TO_HUMAN` (`U_src=+0.0689`, `U_tgt=-0.0802`, `M_tgt=-0.0513`); `HC_TO_ANIMAL` and `HA_TO_CARTOON` show target additive and total multimodal benefit on means (with high `HA` variability). TIL-1P shows the full mean pattern in all four `AC_TO_HUMAN` interfaces and marginally `HC_TO_ANIMAL` R11; `HA_TO_CARTOON` target benefit persists across interfaces. Positive target interaction partially offsets additive harm in `AC_TO_HUMAN`.
- **HUST:** TIL-1V shows source additive benefit in all four speed folds; full mean candidate pattern only in `5HZ` (`U_src=+0.0505`, `U_tgt=-0.6192`, `M_tgt=-0.1462`). On a time-matched target block `[111,135)`, `5HZ` additive deterioration persists (`U_tgt=-0.6380`) but total multimodal deterioration does not on mean (`M_tgt=+0.0373`), showing temporal-block sensitivity.
- **Calibration:** HAC TIL-1H `105` temps in bounds `1.073–1.603` (0 boundary/near-flat); TIL-1P `480` temps in bounds `0.955–2.559` (0 boundary/near-flat). HUST `160` saved temps (140 approved) with `30` at the lower bound `T≈0.049787`; target temp scaling can explode NLL and flip signs, so raw unclipped NLL is primary and source-only temp scaling is a sensitivity/control, not a fix. HAC ECE is available only for TIL-1H selected predictors (raw/temp persisted); not recomputed elsewhere.
- **Implementation/fidelity:** historical TIL-1H residual always extended `add_cap` (fixed only in versioned `models_v3p.py`), historical `fit_and_predict_til_v2` trained unapproved MRO, and historical checkpoint selection used clipped `per_observation_nll` (`EPS=1e-7`), while versioned code uses unclipped selection; historical artifacts preserved. HAC official MMDG ERM executed via shim (single-seed default recipe; official target combined accuracy mean `0.656081`; distinct from TIL). HUST Gate C was architecture-only/project-loop using official `ERM_Model.py::CNN`, not exact `train_HUST_EMR.py` recipe; HUST official fidelity is partial/unestablished and HUST archived artifacts contain no per-fold model state/checkpoints.
- **Historical decisions preserved:** TIL-1H `HAC INTERACTION NOT ESTABLISHED`; TIL-1P `MIXED OR INCONCLUSIVE EVIDENCE`; TIL-1V `CURRENT TIL FORMULATION REQUIRES RESEARCHER REVISION`; TIL-1 `PARTIAL SUPPORT — RESEARCHER REVIEW REQUIRED`; TIL-2 remains blocked. MMSA remains excluded from B0 quantitative evidence due unresolved feature provenance.

---

## 3. Verification Performed at B0 Closeout

- **Scope verification:** worktree/branch/base identity verified at creation; no historical/main/ICME/Paper A worktree modified; B0 changes are documentation/memory/planning only (no model, data, tests, predictions, or official references changed).
- **Evidence verification:** key result/replay receipt statuses and artifact hashes re-read from existing read-only sources; values in deliverables generated from persisted verified aggregates/fields; no assessment rescoring or new model execution. Existing historical verification counts preserved (TIL-1 `6,500` checks; TIL-1V `19,480` checks `1.42e-14`; TIL-1H H5 `31,563` metric/gate + `32,307` provenance checks, 21/21 negative tests; TIL-1P P4 `96,767` checks + `61` gates, 23/23 tests; historical full test receipts 99/99 TIL + 164/164 acmmm).
- **Document checks:** local Markdown links/references checked; no private/raw artifacts, predictions, checkpoints, manifests, or credentials staged; `git diff --check` and `git status` checked before commit. B0 content milestone commit `c23820621d97839c4ec80cc4a97dd9583f4dc73a` was pushed to `origin/codex/acmmm-robust-fusion` and its remote HEAD was verified equal to that commit; this documentation closeout update is committed on top and pushed/verified against the remote branch (local `git rev-parse HEAD` matches `git ls-remote origin refs/heads/codex/acmmm-robust-fusion`). The committed snapshot is documentation-only over base `bcc0ae0a...`; no executable code changed, so no new experiment receipt is claimed.

---

## 4. Resource Accounting and Compliance

- **GPU-hours:** `0` (cap `0`).
- **New dataset/checkpoint transfers:** `0 B` / `0`; **training:** `0`; **assessment scoring/rescoring jobs:** `0`; **sealed partitions accessed:** `0`.
- **Additional persistent storage:** public-safe docs/planning/memory only, `< 0.15 MB` approximate (cap `100 MB`); no new private artifacts.
- **CPU-core-hours:** read-only parsing/source inspection/doc generation/verification only; far below `2 CPU-core-hour` cap; no Slurm jobs.
- **Private caches:** existing `acmmm-data/` roots reused read-only; no raw/private data committed; no historical artifact deletions or modifications.
- **Skills applied:** `$source-driven-development` (official script/source citations and pragma-free doc/code claims in audit), `$verification-before-completion` (fresh checks before closeout claims), `$systematic-debugging` (no failed experimental check occurred in B0; verification issue only documentation typos were corrected during drafting; historical failures preserved in cited reports).

---

## 5. Stop State and Exact Next Action

**Stop after B0.** No jobs, servers, or tasks are running. Await researcher review of the five B0 deliverables and branch-specific handoff/decision/progress/ledger files.

**Do not initiate method development, experimental qualification, new data/checkpoint acquisition, assessment rescoring, literature review, or TIL-2 work without explicit researcher approval.** Any future approved work must begin by reviewing `B0_PROBLEM_QUALIFICATION_SPEC.md`, freezing any protocol/thresholds/references with the researcher, verifying benchmark limitations and official-baseline gaps, and using a fresh scoped audit/execution contract.
