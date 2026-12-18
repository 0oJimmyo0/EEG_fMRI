# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **TIL-1-V (`Interaction Validity and Transfer Observability Audit`) COMPLETE — `CURRENT TIL FORMULATION REQUIRES RESEARCHER REVISION` (`D-088`).**
- **Preserved Decisions:** `D-071`–`D-087` preserved; **`D-088` (`TIL-1-V` audit complete; neither `HUST` nor `MMSA` shows source interaction gain over `add_selected`, `MMSA` feature provenance unresolved)**.

## 2. Key TIL-1-V Findings & Verification
- **Task A (`TIL_1V_A_IMPLEMENTATION_FIDELITY_AUDIT.md`):** Identified `eps=1e-7` NLL clipping distortion (`16.118` cap), `add_cap` (`h=60`) weakness vs `add_indep`, HUST same-18-recording chronological blocks + `[111,135)` vs `[136,160)` target mismatch, `TIL_1B` `30/11/11` vs `32/10/10` doc discrepancy, logical-only pickle isolation, and `til1_replay.py` config-vs-family counting.
- **Task B (`til1v_runner.py`, `365.4s`, `refit_max_diff=0.00e+00`):** Against `add_selected` (`add_indep`/`add_joint`), `G_add_sel` on HUST is negative across all 4 LODO folds (`-0.0163`, `-0.0059`, `-0.0185`, `-0.0690`), while `G_uni_sel > 0` (`+0.0342`..`+0.0906`) — HUST fusion gain is additive, making HUST's `add_cap` gain **COMPARATOR-SENSITIVE**. `source_select` temperature scaling is unstable on near-ceiling splits.
- **Task C (HUST `[111,135)` vs `[136,160)`):** Time-matched target evaluation confirms `add_indep` remains best/tied-best; `cc`/`gc` re-pairing changes NLL `<0.025` with `0.0` `unimodal_a` shift.
- **Task D (`til1v_mmsa_audit.json`):** `MMSA (MOSI -> CH-SIMS)` is **`FEATURE PROVENANCE UNRESOLVED`** (English vs Mandarin text `z_ta_max=81.75`; unnormalized vs zero-centered audio with `38.64%` `|z|>10`, `z_ta_max=2522.55`; clipped vs unclipped `G_tgt`: `1.90` vs `14.12`).
- **Task E (`til1v_replay.py`, `test_til1v.py` `5/5`):** `18,400` metric checks replayed (`max_abs_diff=1.42e-14`, `max_unimodal_a_shift=0.0`); negative tests fail closed on gain, comparator, split-leakage, and donor-bijection corruptions.
- **Task F (`TIL_1H_HAC_EXECUTION_PROPOSAL.md`):** Preflight only (`0` B, `0` GPUh); requires isolated Py3.10 + `torch 2.0.1+cu118` + `mmcv-full 1.2.7` + `mmaction2 0.13.0` (`~19–26 GB` RGB+Audio, `~2–4` A6000 GPUh).
- **Resources (TIL-1-V):** `0.0` GPUh (`<= 0`), `~0.22` CPUh (`<= 8`), `0` B transfer (`<= 0`), `4.01 MiB` storage (`<= 500 MB`).

## 3. Exact Next Action & Prohibited Actions
- **Next Action:** Stop for researcher review (`TIL_1V_EXECUTION_REPORT.md`, `D-088`); await researcher revision of TIL formulation/comparators/benchmarks before `TIL-1-H` or `TIL-2`.
- **Prohibited:** Do not start `TIL-2`, download HAC videos, or open sealed splits (`mosi.pkl['valid']`/`['test']`, `mosi_raw['test']`, `sims.pkl['train']`/`['valid']`, `ds006040 sub-010..029`).
