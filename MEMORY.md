# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **MM-5C-Q (`Task-Conditioned Correspondence Qualification`) COMPLETE — `SUPPORTED FOR FURTHER QUALIFICATION` (`GRAD`-only development cohort).**
- **Preserved Decisions:** `D-071`/`D-078` (pooled NeuroPlatonic `KEEP NO-GO`), `D-072` (`EV Step 4B` `NO-GO`), `D-074`/`D-076` (`NC-0`/`NC-0R` `NEGATIVE`), `D-079` (`MM-5C-Q` `SUPPORTED FOR FURTHER QUALIFICATION` on `GRAD`-only).

## 2. Key MM-5C-Q Results & Verification
- **Pre-Score Gate & Replay (`PASS`):** `143` tests passed (`41.652s`). Synthetic `AR(1)` (`rho=0.7`) circular-shift null: `0/40` rejections (`fpr=0.0`, conservative). Independent zero-shared-import replay (`mm5cq_independent_replay.py`) matched all `24` rows, alphas, and score matrices to `max_abs_diff = 3.600e-13`.
- **`GRAD`-Only (`127` windows, `K=[18,18,18,18,16,6,15,18]`, chance `0.2265`):**
  - `N0`: `CB_pre_enc = 0.2729` (`p=0.03`), `CB_pre_proj = 0.2711`, `EEG_bp_cov = 0.2556` (`p=0.05`), `CB_rand_enc = 0.2201`, `N1 = 0.2108`, `Timing = 0.2352`.
  - `N1_y_only`: **`CB_pre_enc = 0.2934`** (`xy=0.2815, yx=0.3054`, circular-shift null `0.2322 ± 0.0172`, `p=0.01`), `CB_pre_proj = 0.2502`, `EEG_bp_cov = 0.2417` (`p=0.17`), `CB_rand_enc = 0.2303`, `N1 = 0.1142`, `Timing = 0.2309`.
  - Paired diffs (`N1_y_only`): `CB_pre_enc - CB_rand_enc = +0.0631 ± 0.0189` (`8/8` wins); `- N1 = +0.1793` (`8/8`); `- Timing = +0.0626` (`7/8`); `- EEG = +0.0517` (`5/8`). Excluding `sub-007` (`K=6`, `0.6458`) still leaves `7/7` wins over `CB_rand_enc` and `6/7` over `Timing`.
- **`IMGRAD`-Only (`142` windows, chance `0.1963`):** `CB_pre_enc` at chance (`N0=0.1841` `p=0.77`; `N1_y_only=0.1953` `p=0.57`).

## 3. Artifact & Storage Locations
- **Code & Tests:** `acmmm/qa/mm5cq_eval.py`, `acmmm/qa/mm5cq_independent_replay.py`, `acmmm/tests/test_mm5cq.py`.
- **Audits:** `acmmm/audits/MM_5CQ_PRE_SCORE_PROTOCOL_FREEZE.md`, `acmmm/audits/MM_5CQ_EXECUTION_REPORT.md`.
- **Private Derived Store (`/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo/derived/`):**
  - New `MM-5C-Q` (`1.05 MB`): `mm5cq_results_private.json` (`59 KB`), `mm5cq_scores_private.npz` (`990 KB`).

## 4. Exact Next Action & Prohibited Actions
- **Next Action:** Stop and await researcher decision on bounded `GRAD`-only follow-up qualification (e.g., whether to test on a larger `ds006040` subset without opening sealed evaluation data prematurely).
- **Prohibited:** Do not start method development/training or open untouched `ds006040` (`sub-010..sub-029`), reserved NATVIEW, `ds002725`, or NeuroBOLT without explicit authorization.
