# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **MM-5D-P (`Prospective Task-Conditioned Qualification Preparation`) COMPLETE.** Awaiting researcher authorization to execute `MM-5D` acquisition & evaluation on `sub-010..sub-017`.
- **Preserved Decisions:** `D-071`/`D-078` (pooled NeuroPlatonic `KEEP NO-GO`), `D-072` (`EV Step 4B` `NO-GO`), `D-074`/`D-076` (`NC-0`/`NC-0R` `NEGATIVE`), `D-079` (`MM-5C-Q` `SUPPORTED FOR FURTHER QUALIFICATION`), `D-080` (`MM-5D-P` preparation & preflight complete).

## 2. Key MM-5D-P Task A Findings & Prospective Readiness
- **Circular-Shift Null (`mm5dp_dev_eval.py`):** Fixed `MM-5C-Q`'s independent `(Y, N1)` shifts to joint `(Y, N1)` circular shifts per run. Under synthetic shared `AR(1)` nuisance (`rho=0.7`) and unequal `GRAD` run lengths, joint circular shift had **`FPR = 9/40 = 22.5%`**, so it is retained strictly as a **descriptive null reference** (`0.2328 ± 0.0192` vs observed `0.2934`).
- **Physical Timing (`Timing_phys`):** Corrected `Timing_2D` from ordinal `within_run_pos` to `[run_id, STARTS * 2.0]` physical seconds (`N0 = 0.2257`, `N1 = 0.2298`, at `0.2265` chance).
- **Matched-Gallery `GRAD–IMGRAD` Interaction (`K_match = [18,18,18,18,16,6,15,18]`, `ch=0.2265`):** `GRAD` (`pre=0.2934`, `rand=0.2303`), `IMGRAD` (`pre=0.2204`, `rand=0.2088`), **`interaction = +0.0515 ± 0.0269` SE (`6/8` wins)**.
- **Prospective Protocol & Preflight:**
  - `8` dev (`sub-001..009` excl. `003`) exclusively for fitting/tuning; `8` untouched (`sub-010..017`, `352` objects verified in `70db5b19...` tree, `0` missing) for zero-shot qualification; `12` (`sub-018..029`) sealed.
  - Primary: `CB_pre_enc` vs `3`-seed `CB_rand_enc` (`20261215, 20261216, 20261217`) on `GRAD`-only `ROI_clean`.
  - Budget: `~19.5 GB` transfer (`<= 22 GB`), `~36 GB` storage (`<= 45 GB`, `/data/neurogroup` has `1.3 TiB` free), `~3.5` CPUh (`<= 8` CPUh), `~0.15` A6000 GPUh (`<= 0.5` GPUh), `0` new checkpoints.

## 3. Artifact & Storage Locations
- **Code & Tests:** `acmmm/qa/mm5dp_dev_eval.py`, `acmmm/qa/mm5d_prospective.py`, `acmmm/tests/test_mm5dp.py`.
- **Audits:** `acmmm/audits/MM_5D_PROSPECTIVE_PROTOCOL_FREEZE.md`, `acmmm/audits/MM_5D_ACQUISITION_PREFLIGHT.md`.

## 4. Exact Next Action & Prohibited Actions
- **Next Action:** Stop and await researcher approval to acquire `sub-010..sub-017` (`352` objects) and execute `MM-5D`.
- **Prohibited:** Do not download `sub-010..sub-017`, run GPU inference, start training, or open sealed `sub-018..sub-029` without explicit authorization.
