# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **GT-2 (`Real-Data Qualification of Hierarchical Cross-Modal Transfer on CMU-MOSI`) COMPLETE — `NEGATIVE` (`D-084`).**
- **Preserved Decisions:** `D-071`/`D-078` (pooled NeuroPlatonic `KEEP NO-GO`), `D-072` (`EV Step 4B` `NO-GO`), `D-074`/`D-076` (`NC-0`/`NC-0R` `NEGATIVE`), `D-081` (`MM-5D` `NEGATIVE`), `D-082` (`GT-0`), `D-083` (`GT-1` synthetic `SUPPORTED`), **`D-084` (`GT-2` CMU-MOSI `NEGATIVE`)**.

## 2. Key GT-2 Findings (`CMU-MOSI` `mosi_raw.pkl`, `valid` qualification, `test` sealed)
- **Task C Positive Controls (`valid`, `214` segs / `9` videos):** `teacher_lr = 0.7016`, `teacher_mlp = 0.6908`, `student_inst_lr = 0.5833`, `label_shuffled = 0.5429`, `identity_len = 0.5023` (passed `>= 0.65` teacher / `>= 0.55` student gates).
- **Primary Condition (`scarce_20`, `50%` `cross_segment_mismatch`, `5` seeds `0..4`, `valid` `bAcc`):**
  - Student-only `supervised_event_agg = 0.5499 ± 0.0162` (`+0.0200`) and `student_event_pseudo = 0.5397 ± 0.0246` outperformed all teacher methods (`event_level_soft = 0.5301 ± 0.0284`, `exact_pair_soft = 0.5353 ± 0.0322`, `deterministic_pair_repair = 0.5229`, `event_level_hard = 0.5140`, `exact_pair_hard = 0.5076`).
  - **Gates:** Gate 1 (`+0.0055 ± 0.0110`, `3/5` wins) **FAIL**; Gate 2 (`-0.0052 ± 0.0039`, `1/5` wins) **FAIL**; Gate 3 (`+0.0098`, `4/5` wins) **PASS**; Gate 4 (`+0.0076` clean) **PASS**. Outcome: **`NEGATIVE`**.
- **Verification & Resources:** `independent_replay_gt2 max_diff = 0.000e+00`; `0` GPUh, `0.571` CPUh (`<= 4` CPUh), `341M` transfer (`<= 1 GB`), `428.3M` storage (`<= 2 GB`). Reconciled GT-1 report test count (`153 -> 158`) without altering results.

## 3. Artifact & Storage Locations
- **Code & Tests:** `acmmm/qa/gt2_mosi_data.py`, `acmmm/qa/gt2_runner.py`, `acmmm/tests/test_gt2.py` (`3/3` pass).
- **Reports:** `acmmm/audits/GT2_PRE_SCORE_PROTOCOL_FREEZE.md`, `acmmm/audits/GT2_EXECUTION_REPORT.md`.
- **External Data/Results (`acmmm-data/`):** `gt2-mosi/mosi_raw.pkl` (`341M`), `gt2-results/` (`2.3M`).

## 4. Exact Next Action & Prohibited Actions
- **Next Action:** Stop for researcher review.
- **Prohibited:** Do not open `mosi_raw['test']`, `ds006040 sub-018..sub-029`, or implement new architectures without researcher approval.
