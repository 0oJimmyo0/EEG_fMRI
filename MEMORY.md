# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **GT-0 (`Granularity-Aware Cross-Modal Transfer: Implementation Qualification`) COMPLETE (`D-082`).**
- **Preserved Decisions:** `D-071`/`D-078` (pooled NeuroPlatonic `KEEP NO-GO`), `D-072` (`EV Step 4B` `NO-GO`), `D-074`/`D-076` (`NC-0`/`NC-0R` `NEGATIVE`), `D-079` (`MM-5C-Q` dev), `D-080` (`MM-5D-P`), `D-081` (`MM-5D` `NEGATIVE`), **`D-082` (`GT-0` synthetic qualification complete)**.

## 2. Key GT-0 Findings (`5` seeds, `N_train=160`, `N_test=400`, `0` GPUh)
- **Source Mapping & Verification:** Reused `MST-Distill/KD_methods/KD.py` (`053c9154...`, `0.0` diff parity) + adapted `multimodal_alignment` (`f71239e7...`) latent decomposition into disjoint `(task, event, instance)` splits (`test_gt0.py`: `4/4` pass).
- **Informative Teacher (`0.9833` val acc):**
  - `unimodal = 0.5615 ± 0.0560`, `label_smoothing = 0.5590 ± 0.0538`.
  - At `p = 0.00`: `exact_pair_kd = 0.5580` (`-0.0035`, `3/5` neg), `event_level_kd = 0.5600` (`-0.0015`, `1/5` neg), `task_level_kd = 0.5480` (`4/5` neg), `within_class_shuffled_kd = 0.5445` (`4/5` neg).
  - At `p = 1.00`: `exact_pair_kd` collapses to `0.5180` (`-0.0435`, `5/5` neg), whereas `event_level_kd` stays `0.5600` (`+0.0420` vs `exact_pair_kd`).
- **Uninformative Teacher (`0.2717` val acc):** All KD variants yield mild negative transfer (`-0.0050` to `-0.0220`).
- **Resources:** `0` GPUh, `0.0416` CPUh (`<= 4` CPUh), `~109.3 MB` (`<= 500 MB`), `0` dataset downloads.

## 3. Artifact & Storage Locations
- **Code & Tests:** `acmmm/qa/gt0_benchmark.py`, `acmmm/qa/gt0_runner.py`, `acmmm/tests/test_gt0.py`.
- **Reports:** `acmmm/audits/GT0_SOURCE_MAPPING_AND_PROTOCOL.md`, `acmmm/audits/GT0_EXECUTION_REPORT.md`.
- **External Refs & Results (`acmmm-data/`):** `gt0-refs/` (`109M`), `gt0-results/gt0_results.json` (`288K`).

## 4. Exact Next Action & Prohibited Actions
- **Next Action:** Stop after GT-0 synthetic qualification; await researcher review before any real-data experiments or architecture development.
- **Prohibited:** Do not open sealed `ds006040 sub-018..sub-029`, train foundation models, or commit third-party repos/private caches.
