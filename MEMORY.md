# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **NC-0 (`Functional Complementarity Feasibility`) COMPLETE — NEGATIVE.**
- **Preserved NO-GO Decisions:**
  - `D-071`: Original NeuroPlatonic formulation (`MM-5C`) is **NO-GO**.
  - `D-072`: Practical EV calibrated correction (`Step 4B`) is **NO-GO**; EV `Step 5` (`RAVDESS`) is **NOT RUN**.
  - `D-074`: **NC-0** (`NeuroComplement` feasibility on `ds006040` `GRADON`) is **NEGATIVE** (`Task D` skipped by frozen progression gate).

## 2. Completed NC-0 Tasks & Findings
- **NC-0 Task A:** Created `MEMORY.md`, added permanent memory-maintenance rules to `AGENTS.md`, reconciled 7 MM-5C limitations in `acmmm/audits/MM_5C_EXECUTION_REPORT.md` (§R).
- **NC-0 Task B (Behavioral Endpoint Qualification):**
  - Only `GRADON` runs (`16` runs across `8` subjects, `127` zero-NaN windows) have `_beh.tsv` logs; `IMGRADON` has no `_beh.tsv` files.
  - Exact `TR` and `S245` trigger timestamps in EEG `.set` files show `S245[0] - TR[0]` varies (`-1.314 s` to `+4.931 s`), yielding `36–50` trials per 40-s window.
  - `sub-006` (`16` windows) had `35.1%/36.6%` Go response rate (`min_go_resp=10`), so primary cohort is `7` subjects (`111` windows) with `8`-subject (`127` windows) sensitivity check.
  - Frozen in `acmmm/audits/NC0_PRE_SCORE_PROTOCOL_FREEZE.md`.
- **NC-0 Task C (Conventional Complementarity):**
  - Primary LOSO (`vtc_mean__primary_7`): `M0=0.01578`, `M1=0.01634` (`R²=-0.036`), `M2=0.01727` (`R²=-0.094`), `M3=0.01578` (`R²=+0.000`), `M4=0.01797` (`R²=-0.139`), `M5=0.01611` (`R²=-0.021`). Gate **FAIL** (`1/7` wins vs `M3`).
  - Secondary endpoints (`go_hit_rate`, `log_sd_rt`): `M1` history/timing achieved `R²=+0.556` / `+0.216` in `primary_7`, but adding `M2..M5` degraded MSE (`R² < 0` or worse than `M1`). All `6` `(endpoint, cohort)` pairs failed the progression gate.
  - Within-subject run-disjoint (`n <= 9` per run): `M2` (`30`-D nuisance) exploded (`MSE=62.02`), `M0` (`0.01455`) beat all neural models.
- **NC-0 Task D:** **SKIPPED** per frozen progression gate.
- **NC-0 Task E:** Independent primal replay (`max_abs_diff = 1.735e-17`), full test suite (`126` tests), report `acmmm/audits/NC_0_EXECUTION_REPORT.md`.

## 3. Historical Negative Results (Preserved)
- **MM-3A (NATVIEW):** `K=13`/`K=8` galleries; inconclusive; 2 reserved participants remain sealed.
- **MM-4A/4B/4C (`ds002725`, `N=3`):** Residualized LOSO MRR collapsed to chance; motor cursor/timing dominated affect; `18` subjects untouched.
- **MM-5C (`ds006040`, `N=8`, `269` windows):** Within-subject `bAcc` worked (`ROI=0.7743`), but LOSO retrieval (`0.114–0.138` vs `0.124` chance), continuous ROI prediction (`delta_r=-0.0512`), and calibration curves (`B=1..7`) were null/chance.
- **EV-1S..Step 4B:** Bilateral shared-Z ridge (`lambda=1`) induces `HM^T != 0` artifact (`+0.371`); `6`-group AR(1) resampler fails FPR (`9.0%` vs `<=7.5%`).

## 4. Artifact & Storage Locations
- **Code & Tests:** `acmmm/qa/nc0_complementarity.py`, `acmmm/qa/run_nc0_complementarity.py`, `acmmm/tests/test_nc0_complementarity.py`.
- **Audits:** `acmmm/audits/NC0_PRE_SCORE_PROTOCOL_FREEZE.md`, `acmmm/audits/NC_0_EXECUTION_REPORT.md`.
- **Private Derived Store (`/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo/derived/`):**
  - Reused read-only: `mm5c_cpu_features_private.npz`, `mm5c_gpu_native_tokens_private.npz`.
  - Created in NC-0 (`133 KB`): `nc0_beh_targets_private.npz` (`24 KB`), `nc0_results_private.json` (`109 KB`).

## 5. Exact Next Action & Prohibited Actions
- **Next Action:** Stop after NC-0 closeout and report the negative feasibility result to the researcher. Await new scientific direction.
- **Prohibited:** Do not open untouched `ds006040` (`sub-010..sub-029`), reserved NATVIEW, untouched `ds002725`, or locked NeuroBOLT participants. Do not modify ICME/ICML/main/other worktrees. Do not force-push or commit private caches.
