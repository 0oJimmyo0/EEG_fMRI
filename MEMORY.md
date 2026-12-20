# MEMORY.md — ACM MM Paper A (`codex/acmmm-audit`)

## 1. Current Objective & Status
- **Branch / Worktree:** `codex/acmmm-audit` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit`.
- **Current Stage:** **A2-L L0 BLOCKED — STOPPED BEFORE NEW EXECUTION DUE TO UNRESOLVED OFFICIAL LSMI CODE LICENSE.** L0 static preflight/license audit completed; pre-score freeze withheld; L1 synthetic qualification, L2 36-fit real-data grid, and L3 independent verification/closeout **not started**. **STOP after A2-L L0 blocker.**
- **Base HEAD:** `432deae85739cdc5f1d8ba812ab110353625435a` (A2-P closeout). Historical A0/A1-P/A1-Q/A1-E0/A1-E0R/A1-E0R2/A1-E1A/A1-E1B/A1-E1C/A2-P preserved unchanged. Historical **Gate I remains `GATE_I_DESCRIPTIVE_SCREENING_NOT_MET`**; **Gate D `gate_d_scientifically_established=false`** preserved.
- **Preflight Public Receipt:** `acmmm/paper_a/receipts/A2L_L0_PREFLIGHT_BLOCKED_RECEIPT.json` SHA-256 `d8468eec6b70533f2cdfdb2e8c6e184078d4e435c366eba25feed32124500242` (`A2L_L0_BLOCKED_UNRESOLVED_OFFICIAL_CODE_LICENSE_STOP_BEFORE_NEW_EXECUTION`).
- **Final Closeout Receipt:** `acmmm/paper_a/receipts/A2L_L0_FINAL_CLOSEOUT_RECEIPT.json` SHA-256 `cdae3cdc44a7eb4d68d02af829885ce3f3906a5064ebcfdcd7a6d7442450da2e` (`A2L_L0_BLOCKED_VERIFIED_STOP_BEFORE_EXECUTION`).

## 2. A2-L L0 Blocker Evidence
- Official implementation pinned at `https://github.com/GeWu-Lab/LSMI_Estimator/tree/13e4db2e033a3721d5ea7c0e31c540b3445a5532` (local read-only clone `acmmm-data/til-refs/LSMI_Estimator`); tracked tree has 9 files only (`README.md`, `requirements.txt`, `main_lsmi.py`, `entropy_estimation.py`, `utils.py`, `gaussian_data.py`, `cfgs/train.yaml`, two figure JPGs), all source hashes verified.
- **No license-like path** (`LICENSE`/`LICENCE`/`COPYING`/`NOTICE`/`COPYRIGHT` etc.) and **0 license/copyright/use-grant/terms-of-use text matches** across all tracked text files; `README.md` has only method/getting-started/citation/acknowledgement/contact, no license section; commit metadata contains no license grant.
- Existing preserved public records independently confirm unresolved status and were hash-verified: `A1Q_REFERENCE_PROVENANCE.md` (`c9b83a8c...`), A1-Q final receipt blocker (`2c889cd5...`), `A2P_FINAL_HANDOFF.md` (`87127c77...`). A public repo without explicit license/use terms grants no use permission; no author/copyright-holder license resolution or researcher legal grant was supplied in the A2-L prompt.
- Decision: `STOPPED_AT_L0_BEFORE_NEW_EXECUTION_DUE_TO_UNRESOLVED_OFFICIAL_CODE_LICENSE`; `license_resolution_status=UNRESOLVED_NO_LICENSE_GRANT_OR_USE_TERMS_IN_PINNED_OFFICIAL_REPOSITORY_AND_NO_AUTHOR_RESEARCHER_LICENSE_RESOLUTION_SUPPLIED`.

## 3. Deliverables and Non-Execution
- **Reports:** `acmmm/paper_a/A2L_L0_PREFLIGHT_AND_LICENSE_AUDIT_REPORT.md`, `acmmm/paper_a/A2L_FINAL_HANDOFF.md`.
- **Code/receipts:** `acmmm/paper_a/a2l_license_preflight.py` (static read-only audit; does not import/execute official LSMI); `receipts/A2L_L0_PREFLIGHT_BLOCKED_RECEIPT.json`, `receipts/A2L_L0_FINAL_CLOSEOUT_RECEIPT.json`.
- **Private external namespace:** `acmmm-data/paper_a-a2l/` never committed: scope preflight SHA `23e51afb...b56a606`, private preflight SHA `55069683...6eb57c7`, attempts manifest, formal log; `<1 MB` of `2 GiB` cap.
- **Not executed:** official LSMI imports/executions `0`; pre-score freeze **not issued** (A2-P proposed grid acknowledged reference only: `D 32/128/512`, hidden `16/64`, weight decay `0/0.01`, seeds `0/1/2`, epochs `5/10/20/30`, max 36 trajectories); L1 synthetic runs `0`; L2 real-data trajectories `0/36`; L3 not started; A1-E1A private feature reads `0`; assessment-role scoring `0`; downloads `0`; packages `0`; backbone training `0`; GPU `0.0 h`; confirmation access `0 B`; no regression tests run because stopped at L0 (prior A2-P suite results preserved historically).
- **Resource preflight:** one completed static preflight attempt; CPU `0.050253 s` self + `0.038680 s` child (`2.47e-5` core-hours of `12` ceiling); wall `0.209587 s`; GPU `0.0 h`.

## 4. Exact Next Action
- Obtain and record explicit written license/use terms or permission from the LSMI Estimator authors/copyright holders (or an institutional legal determination) permitting use of pinned commit `13e4db2e033a3721d5ea7c0e31c540b3445a5532` for planned synthetic and bounded real-data research qualification; store evidence publicly safely without credentials/private data; obtain fresh explicit researcher approval; restart A2-L from a fresh L0 scope preflight and pre-score freeze.
- **Until resolved: do not import/execute official LSMI code, do not freeze/run L1 synthetic qualification, do not train/select/score L2 36-fit real-data grid, do not score previously exposed assessment roles, and do not execute P4 confirmation, P5 acquisition/additional benchmarks, or TIL-2.** Preserve historical Gate I `NOT_MET`/Gate D `false` and all prior artifacts.
