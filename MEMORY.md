# ACM MM NeuroComplement (`codex/acmmm-mm11`) — Persistent Memory

**Last updated:** 2026-12-16 (America/Chicago)  
**Repository & Worktree:** `https://github.com/0oJimmyo0/EEG_fMRI`, `.work/acmmm-mm11`, branch `codex/acmmm-mm11`  
**Latest synchronized checkpoint:** `9179f3017ad97139cd996063865ce86e9b71335d` (updating in NC-0 Task A)

---

## 1. Current Objective & Authorization Scope
- **Active stage:** **NC-0 — Functional Complementarity Feasibility** (provisional project: *NeuroComplement — physiology-conditioned complementary modality utility*).
- **Core question:** Do EEG and fMRI provide complementary information about independently measured behavioral performance (`ds006040` continuous reaction-time variability) even when their representations fail reliable cross-modal instance retrieval?
- **Authorized scope (`NC-0` only):**
  - **Cohort:** Reuse only the existing `8` `ds006040` v1.0.2 development participants (`sub-001, sub-002, sub-004..sub-009`), `32` recordings, `269` eligible paired windows, conventional EEG features, ROI-445 representations, and frozen foundation-model caches, subject to behavioral eligibility.
  - **Ceilings:** `0` new participant/dataset acquisition, `0` B new transfer, `0` new checkpoints, `0` GPU allocation, `<= 1 GB` additional allocated storage, `<= 4` allocated CPU-core-hours.

---

## 2. Completed Tasks & Key Findings (Preserved Unchanged)
- **MM-0 through MM-3B (`NATVIEW`):** Established strict fail-closed alignment/evaluation primitives (`acmmm/qa/mm3a_alignment.py`, `acmmm/qa/mm3a_evaluation.py`). On NATVIEW, only `DEV-0` (`K=13`) and `DEV-1` (`K=8`) passed eligibility; `MM-3B` identified CBraMod `proj_out=nn.Identity()` extraction difference (`acmmm/audits/MM_3A_SCIENTIFIC_DIAGNOSTIC_REPORT.md`). Two reserved NATVIEW participants remain sealed/unacquired.
- **MM-4A through MM-4C (`ds002725`, `sub-01, sub-02, sub-04`):** Qualified `1000 Hz` EEG, `fsl/6.0.7.20` MNI registration, `450`-ROI support, and `K=44` galleries (`acmmm/audits/MM_4A_EXECUTION_REPORT.md`). Passive-music LOSO correspondence was dominated by nuisance/motor-cursor/timing shortcuts (`Motor_cursor` affect `loso_r = 0.9435/0.9503`, `N1+Motor` `P@5 = 0.2587` vs `0.2500` chance; `acmmm/audits/MM_4B_EXECUTION_REPORT.md`, `acmmm/audits/MM_4C_EXECUTION_REPORT.md`).
- **MM-5A / MM-5B / MM-5B-O:** ATR `atr-EfP-2025` recorded as `DEFERRED / ACCESS BLOCKED` (`D-069/D-070`). Implemented native unpooled token contract (`acmmm/qa/mm5a_token_contract.py`) and switched to CC0 OpenNeuro `ds006040` v1.0.2 (`GRAD` vs `IMGRAD`, `acmmm/audits/MM_5BO_EXECUTION_REPORT.md`).
- **MM-5C (`ds006040`, `N=8`, `32` runs, `269` zero-NaN windows, `445`-ROI):**
  - Within-subject `P1` complete-run-disjoint `bAcc` showed task signal (`ROI_common=0.7743`, `SwiFT_pre_bins16=0.7222`, `CB_pre_enc_global=0.6988` vs `N1_tech_25D=0.6567`), but `P2` LOSO cross-modal retrieval (`0.1136–0.1377` vs `0.1241` chance), continuous ROI prediction (`delta_r=-0.0512`), native temporal readouts (`R1..R3` `0.110–0.128`), and `C4` calibration budgets (`B=1..7`) were all null/near-chance (`acmmm/audits/MM_5C_EXECUTION_REPORT.md`).
  - **Decision `D-071`:** Original NeuroPlatonic formulation = **`NO-GO`**.
- **EV-0 through Step 4B (Synthetic Evaluation-Validity Audit):**
  - Traced `xy_both` shared-`Z` ridge inflation to a training-linked `HM^T != 0` design fingerprint in low-$N_{\text{tr}}$ regimes (`EV-2`: `+0.37097 ± 0.00617` at `n_fit=20` vs `88`; `Tranche 1` decoupled-fit drop `-0.22283 ± 0.00626` with invariant row-Gram geometry).
  - Under grouped/serial $Z$, naive post-fit shuffles (`100%` FPR), pre-transform permutations (`78.5%` FPR), and a `6`-group calibration-fitted Gaussian AR(1) resampler (`18/200 = 9.0%` on `matched_null`) failed the `<= 15/200` gate; even the exact oracle achieved only `35/200` (`17.5%`) power on `weak_planted` (`acmmm/audits/EV_SYNTHETIC_CALIBRATION_AUDIT_REPORT.md`, `acmmm/planning/ALIGNMENT_EVALUATION_VALIDITY.md`).
  - **Decision `D-072`:** EV practical calibrated correction = **`NO-GO`**; EV Step 5 (`RAVDESS`) = **`NOT RUN`**.

---

## 3. Reconciled MM-5C Limitations (Preserved Without Rescoring)
1. Continuous ROI prediction showed mixed results: adding EEG reduced MSE (`2.8210 -> 2.6844`) but reduced correlation (`0.1222 -> 0.0710`, `delta_r = -0.0512`).
2. Acquisition order predicts task identity because the first and third recording positions have fixed conditions (`RunOrder_1D` `P2` LOSO `0.7562`).
3. Gallery sizes and fitting counts vary across subjects after EEG NaN exclusions (`36/36` for 5 subjects; `34/33/22` for `sub-006/008/007`).
4. Conventional 42-second EEG supports (`[-1.035 s, +40.965 s]`) overlap slightly at 40-second (`20`-TR) spacing.
5. Retained-window ordinal position (`WithinRunPos_1D`) may differ from original acquisition position when NaN windows are dropped.
6. The 16-check `mm5c_independent_verify.py` replay did not cover every single experimental row in `mm5c_eval_results_private.json`.
7. The one-seed pure-noise + real-`N1` audit in MM-5C is a sanity check, not a calibrated null distribution.

---

## 4. Artifact Locations, Blockers, Next Action & Prohibitions
- **Public-safe repo docs & code:** `acmmm/planning/` (`HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`, `RESEARCH_DIRECTION_CHECKLIST.md`, `DATA_STORAGE_LEDGER.md`, `DATASET_REGISTRY.md`, `ALIGNMENT_EVALUATION_VALIDITY.md`), `acmmm/audits/`, `acmmm/qa/`, `acmmm/tests/` (`123/123` tests passing in `venv-nifti`).
- **Blockers:** `atr-EfP-2025` remains `DEFERRED / ACCESS BLOCKED` (no local ACCRE endpoint).
- **Exact next action:** Execute **NC-0 Task B** (inspect `ds006040` `beh/` files and `MoonBrainLab/GradCPT-Simultaneous-EEG-fMRI-DTI-Data` behavioral definitions; verify eligibility, RT variability target, and temporal mapping; freeze protocol before Task C or report `BLOCKED`).
- **Prohibited actions:** Do not resume `D-071` NeuroPlatonic or `D-072` EV calibrated correction; do not access untouched `ds006040` (`sub-010..sub-029`), reserved NATVIEW, untouched `ds002725`, or locked NeuroBOLT participants; do not modify ICME, ICML, `main`, or other worktrees; do not run new backbone inference or innovation training; do not use `GRAD` vs `IMGRAD` classification as the NC-0 primary endpoint.
