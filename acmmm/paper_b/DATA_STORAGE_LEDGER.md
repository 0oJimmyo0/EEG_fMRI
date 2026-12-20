# DATA_STORAGE_LEDGER.md — ACM MM Paper B CMST-0 (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified CMST-0 Start / OOG-0 Closeout HEAD:** `3d5fc51ca66af2a0c1390373bf7bc182fee2d796`
**Scope:** CMST-0 synthetic CPU-only qualification; public-safe code/tests/docs in Git; private artifacts and reference copies under designated `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/` outside Git. No raw datasets/checkpoints/credentials/hidden labels committed; historical B0/B1A/OOG-0 artifacts untouched.

---

## 1. CMST-0 Public-Safe Files (Git, In Progress)

| Path | Purpose | Status / size |
|---|---|---|
| `acmmm/paper_b/cmst/CMST_0_PROTOCOL_FREEZE.md` | Frozen CMST-0A math contract, CMST-0B fixtures, CMST-0C screen and CMST-0D gates | Committed freeze; `32,075 B` |
| `acmmm/paper_b/cmst/CMST_0_IMPLEMENTATION_AUDIT.md` | Implementation/objective/trust-region/reference provenance/tests audit | CMST-0B complete; 13,214 B |
| `acmmm/paper_b/cmst/CMST_0_SYNTHETIC_RESULTS.md` | Frozen screen results/metrics/support gaps/runtime-memory | Pending CMST-0C |
| `acmmm/paper_b/cmst/CMST_0_INDEPENDENT_REPLAY.md` | Independent replay/fixture/gate receipts | Pending CMST-0D |
| `acmmm/paper_b/cmst/CMST_0_FINAL_REPORT.md` | Exact final decision/evidence/resources/commits/limitations | Pending closeout |
| `acmmm/cmst/__init__.py`, `cmst0_core.py`, `acmmm/tests/test_cmst0.py` | Public-safe implementation + 17 tests; replay pending | CMST-0B committed; init 84 B; core 43,393 B; tests 27,689 B |
| Root `MEMORY.md`; branch `HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md` | Persistent state/decisions/progress/resources | Updated per milestone |

No raw/private/hidden labels, predictions, checkpoints, credentials, or caches committed. OOG-0 historical docs/artifacts preserved (content `1b26bcc...`, closeout `3d5fc51...`).

---

## 2. CMST-0 Private Persistent Storage (Outside Git)

Root: `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/`

| Artifact group | Contents / size | Status |
|---|---|---|
| `refs/wsbounds` | Shallow read-only clone `felipemaiapolo/wsbounds` commit `0f540b7fbd4fc6276df12dde9279d2fe64d2b094`; ~9.7 MB disk | CMST-0A provenance inspection only; not forced into contract |
| `refs/LogME` | Shallow read-only clone `thuml/LogME` commit `56551ca94a3295bcc37e6a01b1291911af985f07`; ~1.3 MB disk | CMST-0A provenance inspection only |
| `cmst0_freeze_receipt_v1.json` | Protocol file SHA/commit binding created before screen execution | Pending pre-screen |
| `cmst0_private_results_v1.json` / `cmst0_private_arrays_v1.npz` | Screen configs/seeds/observed measurements/intervals/witness summaries/gate outcomes; no full hidden label tensors persisted | Pending CMST-0C |
| `cmst0_replay_receipt_v1.json` | Independent replay status/check counts/tolerances/hash bindings | Pending CMST-0D |
| `cmst0_resource_receipt_v1.json`, logs | CPU/wall time, storage actuals, commands/test logs | Pending CMST-0C/0D/closeout |

**Caps:** GPU `0`; CPU ≤2 CPU-core-hours; additional private storage ≤500 MB; zero new dataset/checkpoint downloads. Full hidden labels remain isolated/in-memory for generator/reference verification only, never persisted or committed. Monitor private bytes; keep well below `500 MB`.
