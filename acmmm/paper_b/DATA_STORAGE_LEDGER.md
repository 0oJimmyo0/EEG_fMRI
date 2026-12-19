# DATA_STORAGE_LEDGER.md — ACM MM Paper B OOG-0 (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified B1A Closeout / OOG-0 Start HEAD:** `e0888ebd3b183e2124159753059134249cc3cfe4`
**Final OOG-0 Decision:** **OOG PHENOMENON QUALIFIED — METHODOLOGICAL GAP UNRESOLVED** (stopped for researcher review; OOG-1 not initiated).
**Scope:** controlled synthetic linear-algebra execution only; public-safe code/tests/docs in Git; private execution artifacts/reference copies/receipts under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0/` outside Git. No real datasets/checkpoints/raw private data/credentials committed; historical B0/B1A artifacts/caches untouched.

---

## 1. OOG-0 Public-Safe Files (Git, Final)

| Path | Purpose | Final size (bytes) |
|---|---|---:|
| `acmmm/paper_b/oog/OOG_0_PROTOCOL_FREEZE.md` | Frozen protocol incl. pre-score errata 1–2 (SHA-256 `ae15c7c8...`; no post-score edits) | 35,831 |
| `acmmm/paper_b/oog/OOG_0_IMPLEMENTATION_FIDELITY.md` | Analytical objective derivations, reference provenance, solver stability/fixes, fail-closed tests | 14,605 |
| `acmmm/paper_b/oog/OOG_0_SYNTHETIC_RESULTS.md` | Frozen design summary, main metrics, baselines, controls, gates, equivalence | 23,457 |
| `acmmm/paper_b/oog/OOG_0_INDEPENDENT_VERIFICATION.md` | Independent replay receipt, fail-closed tests, historical regression tests | 12,030 |
| `acmmm/paper_b/oog/OOG_0_FINAL_REPORT.md` | Final decision, numerical evidence, receipts, equivalence, resources, commits, limitations | 13,929 |
| `acmmm/oog/__init__.py`, `oog0_core.py`, `oog0_runner.py`, `oog0_replay.py`; `acmmm/tests/test_oog0.py` | Public-safe analytical baseline implementation, runner, independent replay, fail-closed tests (no raw/private data) | `__init__` 77; core 47,660; runner 33,927; replay 39,909; tests 17,252 |
| Root `MEMORY.md`; branch `HANDOFF.md`, `DECISION_LOG.md` (PB-D-001..021+), `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md` | Persistent state/decisions/progress/resource ledger | Updated at all milestones |

No raw recordings, private predictions, model states, checkpoints, credentials, or private numerical caches committed. OOG-0 content milestone `1b26bcc672ad14d9a6f988b066392930c3586f7b` pushed/verified remote; closeout documentation commit is HEAD on top verified after push. B1A historical docs remain in Git history/reports (content `f9460910...`, closeout `e0888eb...`).

---

## 2. OOG-0 Private Persistent Storage (Outside Git)

Root: `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0/` — **total `192,111,152 B` (~`183.2 MiB`), well below `500 MB` cap.**

| Artifact group | Contents / size (bytes) | Status |
|---|---:|---|
| `refs/` | Official reference PDFs (Aggregate Observations NeurIPS 2020 `454,932 B`; MOI NeurIPS 2022 `3,475,296 B`), extracted text, shallow read-only `MOI` clone commit `b90c219d...`; local files total `4,102,551 B` (~`5.8 MB` transfer incl. clone metadata; under `50 MB` cap) | OOG-0A; read-only; not official reproduction |
| `initial_run_v1/` | First OOG-0C run at `7986e72` preserved read-only (`65,914,319 B`) with `SHA256SUMS.txt`; failed technical/equivalence prechecks due tiny-λ numerical leakage + control-summary aggregation bug; not accepted | Preserved failed initial run |
| `run_v2_before_metric_fix/` | Second clean run before full-rank nullspace metric correction (`61,042,788 B`) with `SHA256SUMS.txt`; preserved; not accepted | Preserved pre-fix run |
| `oog0_freeze_receipt_v1.json` | Protocol SHA `ae15c7c8...` / protocol commit `7986e721...` freeze binding created before scoring (`881 B`) | Final, read-only |
| `oog0_operators_v1.npz` | Frozen operator matrices/M/probes (`5,893 B`, SHA `b014b526...`) | Final |
| `oog0_predictions_v1.npz` | Private `W_all` all methods/configs float64, primary aggregate assessment predictions float32, saved assessment x/z & oracle M predictions (`53,677,624 B`, SHA `a8582c57...`) | Final; not committed |
| `oog0_private_results_v1.json` | Full 540-config metadata/results/selected λs/metrics/oracle outputs/controls/gates/equivalence (`7,317,227 B`, SHA `66a00d1a...`) | Final; not committed |
| `oog0_public_summary_v1.json` (`28,532 B`), `oog0_resource_receipt_v1.json` (`2,310 B`), `oog0_execution_v1.log`, `oog0_replay_v1.log`, `oog0_historical_regression_tests_v1.log` | Public-safe aggregates (kept private), resource receipt (CPU `92.594 s`=`0.02572` coreh, wall `93.26 s`, 0 GPU), execution/replay/test logs | Final |
| `oog0_replay_receipt_v1.json` | Independent replay status **`VERIFIED`** (`4,930 B`, SHA `4a0f335d...`; 540 configs, 110,700 metric checks max `2.84e-14`, 3,240 param checks max rel `2.87e-15`, 13/13 gate matches) | Final; not committed |

**Caps check:** GPU `0` of `0`; CPU documented execution+replay+tests ~`0.0614` coreh (unlogged interactive dev commands short single-thread; far below `4` coreh); private storage `192,111,152 B` of `500,000,000 B`; reference transfer ~`5.8 MB` of `50 MB`; no real-dataset/checkpoint acquisition; no sealed-partition access; `TIL-2` remains blocked; no OOG-1. All historical B0/B1A artifacts and worktrees remain untouched.
