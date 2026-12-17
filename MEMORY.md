# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **TIL-0 (`Transportable Interaction Learning: Benchmark and Implementation Qualification`) COMPLETE — `TIL-0 QUALIFIED FOR TIL-1` (`D-086`).**
- **Preserved Decisions:** `D-071`..`D-085` preserved (`NeuroPlatonic`, `NC-0R`, `GT-2` remain closed); **`D-086` (`TIL-0` Gates A–G pass; qualified for `TIL-1`)**.

## 2. Key TIL-0 Deliverables & Verification
- **TIL-0A/B/C:** Historical evidence & reusable asset ledger (`TIL_0A_HISTORICAL_EVIDENCE_AND_ASSET_LEDGER.md`), pinned source map (`MMDG_Benchmark` `82180e88...`, `MRO` `937c9ca6...`, `EMAP` `b14bed3d...`, `LSMI` `13e4db2e...`, `MultiBench` `49f9be22...`), 7-dataset feasibility matrix, and frozen $G_e = R_e(f_{\text{add}}) - R_e(f_{\text{int}})$ & $\Delta G$ contract.
- **TIL-0D/E/F (`test_til0.py` `3/3` pass):** Shared `TILDatasetBundle` schema, fail-closed guards, 8 baseline interfaces, 4 diagnostic interventions, and 5 deterministic synthetic fixtures (additive, XOR, stable XOR, reversal, nuisance).
- **TIL-0G (`smoke_tests.py`, `16.34s`, replay `max_diff=0.000e+00`):** Bounded 3-seed smoke tests on `MOSI` (`train`-only) and `ds006040` (`8`-dev-only).
- **TIL-0H (`TIL_0H_TIL1_EXECUTION_PLAN.md`):** Proposed 3-dataset `TIL-1` plan (`HUST Motor`, `MMSA MOSI+CH-SIMS`, `HAC`).
- **Resources:** `0.0` GPUh (`<= 2`), `0.0166` CPUh (`<= 8`), `~97.4 MB` storage (`<= 5 GB`), `0` dataset downloads.

## 3. Exact Next Action & Prohibited Actions
- **Next Action:** Stop for researcher review; await authorization before starting `TIL-1` or acquiring external datasets.
- **Prohibited:** Do not start `TIL-1`, acquire external datasets, implement TIL-specific architectures, or open sealed splits (`mosi_raw['test']`, `ds006040 sub-018..029`).
