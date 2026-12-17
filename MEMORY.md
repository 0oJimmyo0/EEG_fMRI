# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Current Stage:** **GT-1 (`Label-Scarce Cross-Modal Transfer Under Hierarchical Pairing Uncertainty`) COMPLETE — `SUPPORTED FOR REAL-DATA QUALIFICATION` (`D-083`).**
- **Preserved Decisions:** `D-071`/`D-078` (pooled NeuroPlatonic `KEEP NO-GO`), `D-072` (`EV Step 4B` `NO-GO`), `D-074`/`D-076` (`NC-0`/`NC-0R` `NEGATIVE`), `D-079` (`MM-5C-Q` dev), `D-080` (`MM-5D-P`), `D-081` (`MM-5D` `NEGATIVE`), `D-082` (`GT-0`), **`D-083` (`GT-1` `SUPPORTED FOR REAL-DATA QUALIFICATION`)**.

## 2. Key GT-1 Findings (`10` fresh seeds `10..19`, `32` labeled / `128` unlabeled, `0` GPUh)
- **Primary Condition (`label_scarce`, `50%` `cross_event_mismatch`, `informative` teacher `orig_val=0.9838`):**
  - `labeled_only = 0.4572 ± 0.0598`, `labeled_only_ls = 0.4482`, `self_training = 0.4660`.
  - **`event_level_soft = 0.5710 ± 0.0267`** (`f1=0.5690`, `0/10` neg): passes **Gate 1** (`+0.1083 ± 0.0150` SE vs strongest student baseline, `10/10` wins), **Gate 2** (`+0.1063 ± 0.0104` SE vs `exact_pair_soft=0.4647`, `10/10` wins), **Gate 3** (`+0.1390 ± 0.0188` SE vs `shuffled_event=0.4320`, `10/10` wins), and **Gate 4** (all informative methods `+0.0993..+0.1103` at `p=0.00`).
  - **Hard-vs-Soft:** `event_level_hard = 0.5707 ± 0.0273` matches `event_level_soft = 0.5710 ± 0.0267` (`+0.0003`), showing event-level pseudo-labeling drives the label-scarce gain.
- **Boundary & Controls:** Under `p=1.00` `corrupted_event_membership`, `event_level_soft` collapses to `0.3908` (`10/10` neg). Uninformative teacher (`orig_val=0.2992`) yields negative transfer (`-0.0053` to `-0.0203`). Under `full_labeled` (`160` labeled), `event_level_soft` gain shrinks to `+0.0115`.
- **Resources:** `0` GPUh, `0.1672` CPUh (`<= 2` CPUh), `676 KB` (`<= 200 MB`), `0` dataset downloads.

## 3. Artifact & Storage Locations
- **Code & Tests:** `acmmm/qa/gt1_benchmark.py`, `acmmm/qa/gt1_reference.py`, `acmmm/qa/gt1_runner.py`, `acmmm/tests/test_gt1.py` (`5/5` pass).
- **Reports:** `acmmm/audits/GT1_PRE_SCORE_PROTOCOL_FREEZE.md`, `acmmm/audits/GT1_EXECUTION_REPORT.md`.
- **External Results:** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/gt1-results/gt1_results.json` (`676K`).

## 4. Exact Next Action & Prohibited Actions
- **Next Action:** Stop for researcher review; await authorization before any real-data qualification.
- **Prohibited:** Do not open sealed `ds006040 sub-018..sub-029`, run real-data experiments without authorization, or commit third-party repos/private caches.
