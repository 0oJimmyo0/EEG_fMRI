Lmod has detected the following error: Unable to load module because of error
when evaluating modulefile:
     /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua:
[string "add_property( "lmod", "sticky")..."]:35: attempt to call a nil value
(global 'check_vm')
     Please check the modulefile and especially if there is a line number
specified in the above message 
While processing the following module(s):
    Module fullname   Module Filename
    ---------------   ---------------
    StdEnvACCRE/2023  /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua
# F0.2 repair ledger

All fixes were limited to audit/replay infrastructure. The LaBraM model, checkpoint, Stage D preprocessing, feature pooling, P0 splits, targets and model-selection protocol were unchanged.

| Finding | Cause | Minimal correction | Verification / affected run |
|---|---|---|---|
| F0.2 receipt test raised `KeyError: LABRAM_CHECKPOINT` before testing the missing-receipt gate | Synthetic test inherited production environment lookup instead of supplying fixture paths | Pass synthetic official-root and checkpoint paths explicitly | `test_f02_contract.py`: 4 passed |
| New dataset-root guard rejected the actual authorized NeuroBOLT mount | Dataset is on the existing shared read-only release mount outside the repository directory | Permit configured existing release directory; retain pre-I/O scan allowlist and per-file release SHA-256 checks; hash `.work/env/local.sh` in the receipt | New external-mount and missing-path test; full 21-scan replay passed |
| Replay launcher could not locate the worktree under Slurm | Slurm executes a staged copy from `/var/spool`; `BASH_SOURCE` is not the submitted source location | Allow explicit `EEGFMRI_SOURCE_ROOT` from the `sbatch --export` command | Launcher regression test; smoke and full replay passed |
| Dataset path was missing from the Python environment | `local.sh` assigns the shell variable without exporting it | Export `NEUROBOLT_DATA` in the launcher | Launcher regression test; smoke and full replay passed |
| Initial preflight inherited an unrelated full-F0 import layout and P0 tests lacked `pilot/icme` | The isolated F0.2 worktree does not contain `.work/upstream/CBraMod`; the existing official clone is at project `CBraMod/`, and P0 helpers are split across `pilot/icme` and `pilot/stage_c` | Use a scoped F0.2 command list and explicit existing source paths; do not claim the unrelated full-F0 integration test passed | F0.2 receipt preflight passed 4 contract, 7 LaBraM, 12 Stage D and 27 P0 tests |
| Temporary test failure: `NameError` for a fixture context manager | Test used `tempfile.TemporaryDirectory` but imported the symbol directly | Call the imported `TemporaryDirectory` | Stage D suite passed 12 tests |
| Official LaBraM source appeared dirty before receipt creation | Import checks had generated untracked Python bytecode | Remove only generated `__pycache__`; set bytecode/cache controls for the audit | Pinned official checkout is clean; receipt verified revision and README hash |
| First Slurm smoke exited before model/data access | Incorrect source-root derivation from staged script | Pass explicit source root; preserve the failed job log | Job `15339177` failed in 1 second before data/model loading; corrected smoke job `15339582` passed |

The final hash-closed receipt is private at `.work/audit/f02-labram-feature-replay-receipt.json`; its evidence log is `.work/audit/f02-preflight.log`. Private scan-keyed outputs remain under `.work/runs/f02-labram-official-replay/`. The public aggregate replay evidence is [F0_2_LABRAM_REPLAY_EVIDENCE.json](evidence/F0_2_LABRAM_REPLAY_EVIDENCE.json).
