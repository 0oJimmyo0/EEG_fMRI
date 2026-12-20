# DATA_STORAGE_LEDGER.md — ACM MM Paper B CMST-0 (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified CMST-0 Start / OOG-0 Closeout HEAD:** `3d5fc51ca66af2a0c1390373bf7bc182fee2d796`
**Scope:** CMST-0 synthetic CPU-only qualification complete; public-safe code/tests/docs in Git; private artifacts and reference copies under designated `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/` outside Git. No raw datasets/checkpoints/credentials/full hidden labels committed; historical B0/B1A/OOG-0 artifacts untouched.

---

## CMST-0V Public/Private Ledger (`codex/acmmm-robust-fusion`, separate root)

**CMST-0V start HEAD:** `679a8b51b8495d75ee88c579d20e19cad6f89d25` (remote verified); **CMST-0 decision preserved** `TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`. Historical `cmst0/` private artifacts are read-only and untouched.

| Path | Purpose | Status / size |
|---|---|---|
| `acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md` | Frozen CMST-0V Task A/B/C procedure, no-hidden-label search rule, exact conclusion precedence, caps | Committed freeze before execution; size/SHA recorded at closeout |
| `acmmm/paper_b/cmst/CMST_0_ERRATUM_KRONECKER_ORDERING.md` | Separate Kronecker-ordering erratum (`L_obs⊗I_T`), historical freeze not rewritten; production/replay behavior verified in `test_cmst0v.py` | Verified (`27/27` combined tests); historical freeze untouched |
| `acmmm/cmst/cmst0v_core.py`, `cmst0v_runner.py`, `cmst0v_replay.py`; `acmmm/tests/test_cmst0v.py` | Public-safe Task A/B/C core, runner, independent replay, tests | Implemented; combined tests `27/27` pass; execution pending |
| `acmmm/paper_b/cmstv/CMST_0V_ANALYTICAL_FINDINGS.md`, `CMST_0V_INDEPENDENT_REPLAY.md`, `CMST_0V_FINAL_REPORT.md` | Analytical findings, replay receipt, exact final conclusion/report | Pending |

**CMST-0V private root:** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0v/` (separate from historical `cmst0/`; not yet created/written).

- Caps: **≤1 CPU-core-hour**, **≤100 MB new private storage**, **0 GPU-hours**, **0 dataset/checkpoint downloads**. Task A/B use historical stored `H1_all/H2_all` and observed `c` read-only; Task B never uses hidden fine labels to initialize/guide search; private witness completions (constructed feasible binary labels, not hidden ground truth) may be stored only under `cmst0v/`; no private/raw/hidden tensors committed.
- Failure/resource receipts and replay status to be added after verification/execution.

---

## 1. CMST-0 Public-Safe Files (Git, Complete)

| Path | Purpose | Status / size |
|---|---|---|
| `acmmm/paper_b/cmst/CMST_0_PROTOCOL_FREEZE.md` | Frozen CMST-0A math contract, CMST-0B fixtures, CMST-0C screen, CMST-0D gates | Committed freeze `fcd20dfa...`; `32,075 B`; SHA-256 `7b8e8c46611adee8513d4dffd3403156e1cc53a31b68f1a4bba6d674e9fa5d75` |
| `acmmm/paper_b/cmst/CMST_0_IMPLEMENTATION_AUDIT.md` | Implementation/objective/trust-region/reference provenance/tests audit + CMST-0C/0D addendum | Complete; `15,510 B` |
| `acmmm/paper_b/cmst/CMST_0_SYNTHETIC_RESULTS.md` | Frozen screen results/metrics/support gaps/runtime-memory/resources | Complete; `16,832 B` |
| `acmmm/paper_b/cmst/CMST_0_INDEPENDENT_REPLAY.md` | Independent replay/fixture/gate receipts, preserved failed replay repairs | Complete; `12,631 B` |
| `acmmm/paper_b/cmst/CMST_0_FINAL_REPORT.md` | Exact final decision/evidence/resources/commits/limitations | Complete; `14,988 B` |
| `acmmm/cmst/__init__.py`, `cmst0_core.py`, `cmst0_runner.py`, `cmst0_replay.py` | Public-safe core, frozen screen runner, independent no-production-import replay | Committed (`6216aef9...`, `0a86eac2...`, `d14a1e28...`); `84 B`, `43,393 B`, `44,693 B`, `93,521 B` |
| `acmmm/tests/test_cmst0.py` | Public-safe analytical/fail-closed/replay-guard tests; fresh `19/19 pass` | Committed; `30,471 B` |
| Root `MEMORY.md`; branch `HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md` | Persistent state/decisions/progress/resources | Updated; final docs milestone committed/pushed with remote verified |

No raw/private/hidden labels, predictions, checkpoints, credentials, or caches committed. Visible `r_joint`/gate outcomes and synthetic aggregate results only in public-safe docs. OOG-0 historical docs/artifacts preserved (content `1b26bcc...`, closeout `3d5fc51...`).

---

## 2. CMST-0 Private Persistent Storage (Outside Git)

Root: `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/`

| Artifact | Contents / size / SHA-256 | Status |
|---|---|---|
| `refs/wsbounds` | Shallow read-only clone `felipemaiapolo/wsbounds` commit `0f540b7fbd4fc6276df12dde9279d2fe64d2b094` (~9.7 MB apparent) | Provenance inspection only (CMST-0A); not forced into contract/not modified |
| `refs/LogME` | Shallow read-only clone `thuml/LogME` commit `56551ca94a3295bcc37e6a01b1291911af985f07` (~1.3 MB apparent) | Provenance inspection only; not forced into contract/not modified |
| `cmst0_freeze_receipt_v1.json` | Protocol SHA/commit binding + pre-screen HEAD `0a86eac...`; `875 B` | Created before frozen-seed screen scoring; validated by replay |
| `cmst0_private_results_v1.json` | 720 screen seed records/intervals/witness/KKT summaries/aggregate cells/small records/hidden reference scalars; `6,780,705 B`; SHA `182b722c146828db586a4cd4f5e48297044f461181747cdb5d1562b3440baeda` | Final screen artifact; matches replay/resource receipt hashes |
| `cmst0_public_summary_v1.json` | Public-safe aggregate summary; `109,737 B`; SHA `39947bac03a66ffb9af4fe8b351449371d900dfc09ecce4309b41650cf317c22` | Final screen summary; matches receipts |
| `cmst0_private_arrays_v1.npz` | Keys only `c_values` (218,880 float64), `c_offsets`, `c_cell_indices` (540 = b≥2 cells), `H1_all`/`H2_all` (30×3×32×64), `seeds`, `scenario_names`; `4,711,586 B`; SHA `f52eed1412c95dcf8773eded6819b804aef1e3ea8485fa4e4379c7b65c2c7eea` | Final screen private arrays; raw `c` only `b≥2`, `b=1` hash-only, no full hidden label tensors |
| `cmst0_resource_receipt_v1.json` | Screen resource actuals/artifact sizes/hashes; `2,083 B`; SHA `4a28a0763290651aabc857d962e136c28e233cda49780c03a63e1fd8b0c71c13` | Final screen receipt |
| `cmst0_replay_receipt_v1.json` | Independent replay status `VERIFIED`, failure_count 0, counts/max diffs/checks/gates/decision/resources; `7,060 B`; SHA-256 `7bea9d2d81b372669e1876e07b80bcf017969d16ee016ce2133778ff1c6a151b` | Final replay verification receipt |
| `failed_runs/cmst0_replay_receipt_v1_keyerror_M_fro.json` | Preserved failed replay receipt status `BLOCKED` (key-name `M_fro` vs `M_fro_norm`); `542 B` | Preserved read-only, not accepted evidence; fixed in `d14a1e28...`; screen unchanged |
| `failed_runs/cmst0_replay_receipt_v2_aggregate_keyerror.json` | Preserved failed replay receipt status `BLOCKED` (aggregate `"b1"` parse after 720 cells with 0 failures); `895 B` | Preserved read-only, not accepted evidence; fixed in `d14a1e28...`; screen unchanged |
| `cmst0_closeout_resource_v1.json` | Final closeout resource summary (exact screen+verified replay plus conservative failed-attempt estimate and final private storage); `4,817 B`; SHA `8f31029ef6c630a44b828cbff271e71004620d4a89e732a2539f169d442757b0` | Final closeout receipt; no hidden tensors |

**Final private storage:** measured apparent total `22,663,394 B` (~`21.61 MiB`; `~33 MB` disk blocks), far below cap `500 MB` (`500,000,000 B`). Full hidden label tensors remain isolated/in-memory for generator/reference verification only; never persisted or committed. **No raw/private/restricted artifact staged or committed.**

---

## 3. Resource Ledger Summary

- GPU-hours `0` (cap `0`); new dataset/checkpoint downloads `0`; CMST-1 launched `No`.
- Screen CPU `0.06905 coreh` (`248.5897 s`), wall `250.06 s`, peak RSS `256,636 KB`.
- Verified independent replay CPU `0.15372 coreh` (`553.3910 s`), wall `557.58 s`, peak RSS `152,656 KB`.
- Exact combined screen+verified replay `0.22277 coreh` (`801.9808 s`; cap `2.0 coreh`); conservatively including preserved failed replay attempts total `<~0.4 coreh`, far below cap. No active jobs.
- Public-safe code/tests/docs only in Git; private storage under designated dir preserved; historical B0/B1A/OOG-0 untouched; final exact decision `TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`; stop for researcher review.
