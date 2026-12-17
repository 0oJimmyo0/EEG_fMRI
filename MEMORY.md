# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **NC-0R (`Corrected NeuroComplement Feasibility Evaluation`) COMPLETE — NEGATIVE.**
- **Preserved Decisions:**
  - `D-071`: Original NeuroPlatonic formulation (`MM-5C`) is **NO-GO**.
  - `D-072`: Practical EV calibrated correction (`Step 4B`) is **NO-GO**; EV `Step 5` (`RAVDESS`) is **NOT RUN**.
  - `D-074`: Historical `NC-0` result is **NEGATIVE** (preserved untouched).
  - `D-075`: `NC-0A` implementation fidelity audit & controlled repairs.
  - `D-076`: **NC-0R** corrected 12-model evaluation is **NEGATIVE** (`Task D` NOT executed; insufficient evidence of EEG+fMRI behavioral complementarity under `N=7`/`N=8` LOSO).

## 2. Key NC-0R Results & Verification
- **Pre-Score Gate (`PASS`):** `133` tests in `acmmm/tests` passed (`49.859s`). Versioned caches `nc0r_beh_targets_v2_private.npz` (`51 KB`, `comment_320`, `literal_1120`, `fwhm9`, strictly causal `beh` 8-D) and `nc0r_roi_psc_detrended_v1_private.npz` (`445 KB`, per-run `%SC` + 6 DCT cosines + 6-DOF motion, `raw_parity_max_diff = 1.160e-04`) built and verified.
- **Primary LOSO (`vtc_c320`, `primary_7`, `111` windows):**
  - `B0=0.02226`, `B1_beh=0.02515 (-0.1301)`, `B2_nuis=0.02419 (-0.0869)`
  - `N1_eeg=0.02166 (+0.0270)`, `N2_fmri=0.02284 (-0.0263)`, `N3_fusion=0.02204 (+0.0098)` — Criterion 1 **FAIL** (`-0.0172` R² vs `N1_eeg`, `3/7` wins, diff `+0.00038 ± 0.00053` SE).
  - `F1_nuis_eeg=0.02028 (+0.0889)`, `F2_nuis_fmri=0.02497 (-0.1216)`, `F3_nuis_fusion=0.02099 (+0.0569)` — Criterion 2 **FAIL** (`-0.0320` R² vs `F1_nuis_eeg`, `4/7` wins, diff `+0.00071 ± 0.00077` SE).
- **Sensitivities & Within-Subject:** `sensitivity_8` (`F1_nuis_eeg=0.02244`, `F3_nuis_fusion=0.02242`), `vtc_c320_fwhm9` (`F1=0.01902`, `F3=0.01968`), `vtc_c1120` (`B2_nuis=0.02014`, `F3=0.02034`), and `within` (`sub-007` excluded by `min_train_obs=4`; `B0=0.02387` beat all neural models) all failed to show complementarity.
- **Replay:** Independent primal linear-solve replay across all `12` primary models matched dual predictions to `max_abs_diff = 2.005e-15`.

## 3. Artifact & Storage Locations
- **Code & Tests:** `acmmm/qa/nc0_complementarity.py`, `acmmm/qa/nc0r_preprocessing.py`, `acmmm/qa/nc0r_runner.py`, `acmmm/tests/test_nc0_complementarity.py`.
- **Audits:** `acmmm/audits/NC0R_PRE_SCORE_PROTOCOL_FREEZE.md`, `acmmm/audits/NC_0R_EXECUTION_REPORT.md`, `acmmm/audits/NC_0_IMPLEMENTATION_FIDELITY_AUDIT.md`.
- **Private Derived Store (`/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo/derived/`):**
  - Historical `nc0_*` untouched.
  - New `NC-0R` caches (`618 KB`): `nc0r_beh_targets_v2_private.npz` (`51 KB`), `nc0r_roi_psc_detrended_v1_private.npz` (`445 KB`), `nc0r_results_private.json` (`122 KB`).

## 4. Exact Next Action & Prohibited Actions
- **Next Action:** Stop after `NC-0R` closeout and await researcher direction (e.g., whether to close NeuroComplement or pivot).
- **Prohibited:** Do not start Task D, foundation training, NeuroPlatonic, EV Step 5, or open untouched `ds006040` (`sub-010..sub-029`), reserved NATVIEW, `ds002725`, or NeuroBOLT; do not modify ICME/ICML/main/other worktrees.
