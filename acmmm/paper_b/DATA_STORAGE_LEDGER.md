# DATA_STORAGE_LEDGER.md — ACM MM Paper B OOG-0 (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified B1A Closeout / OOG-0 Start HEAD:** `e0888ebd3b183e2124159753059134249cc3cfe4`
**OOG-0 scope:** controlled synthetic linear-algebra experiments only; public-safe code/tests/docs in Git; private execution artifacts, reference copies, and receipts under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0/` outside Git. **No real datasets, checkpoints, raw private data, credentials, or historical caches may be committed.** Existing private roots/refs from B0/B1A remain read-only/untouched.

---

## 1. B1A Closeout Baseline (Preserved)

B1A content milestone `f9460910ad6ec065085d2d9da8108d272635a438` and closeout `e0888ebd3b183e2124159753059134249cc3cfe4` are committed/pushed; eight B1A reports totaled `210,889 B`; total B1A incremental public-safe storage ~`0.25 MB`. Historical B0/B1A reports, decisions, and private caches are preserved; OOG-0 does not modify them.

---

## 2. OOG-0 Public-Safe Files (Git, In Progress)

| Path | Purpose | Status / approximate size |
|---|---|---|
| `acmmm/paper_b/oog/OOG_0_PROTOCOL_FREEZE.md` | Frozen OOG-0 synthetic protocol incl. pre-score errata 1–2 (operators, noise, splits, seeds, grids, metrics, gates) | Committed OOG-0A/pre-score errata; `35,831 B` |
| `acmmm/paper_b/oog/OOG_0_IMPLEMENTATION_FIDELITY.md` | Baseline/objective derivations, solver verification, reference provenance, fail-closed tests | OOG-0B complete; `12,828 B` |
| `acmmm/paper_b/oog/OOG_0_SYNTHETIC_RESULTS.md` | Frozen synthetic results, controls, equivalence, gate outcomes | Pending OOG-0C |
| `acmmm/paper_b/oog/OOG_0_INDEPENDENT_VERIFICATION.md` | Independent replay, fail-closed tests, historical regression tests | Pending OOG-0D |
| `acmmm/paper_b/oog/OOG_0_FINAL_REPORT.md` | Final decision, numerical evidence, receipts, resources, limitations | Pending closeout |
| `acmmm/oog/__init__.py`, `oog0_core.py`, `oog0_runner.py`, `oog0_replay.py`; `acmmm/tests/test_oog0.py` | Public-safe analytical implementation, independent replay, fail-closed tests (no raw/private data) | OOG-0B committed; `core 45,865 B`; `runner 33,238 B`; `replay 39,189 B`; `test 17,252 B` |
| Root `MEMORY.md`; branch `HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md` | Persistent state/decisions/resource ledger | Updated per milestone |

No raw data, private predictions, model states, checkpoints, credentials, or private caches committed. Exact final OOG-0 public-safe sizes and commits recorded after verified pushes.

---

## 3. OOG-0 Private Persistent Storage (Outside Git)

Root: `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0/`

| Artifact group | Contents / size | Transfer / status |
|---|---|---|
| `refs/` | Official reference PDFs (Aggregate Observations NeurIPS 2020 `454,932 B`; MOI NeurIPS 2022 `3,475,296 B`), extracted text files, shallow read-only clone `MOI` at commit `b90c219d...`; total apparent references group ~`4.1 MB` on disk (transfer downloaded ~`5.8 MB` before extraction/clone overhead; under `50 MB` cap) | OOG-0A; read-only reference inspection only; not official reproduction |
| `oog0_operators_v1.npz` | Frozen operator matrices, `M`, held-out probes, design metadata/hashes | Pending OOG-0B/0C |
| `oog0_predictions_v1.npz` | Private selected weights/predictions (e.g., aggregate primary assessment predictions float32; all-method weight matrices) | Pending OOG-0C; keep under `500 MB` cap |
| `oog0_private_results_v1.json` | Full configs/seeds/selected λs/metrics/oracle outputs/control outcomes/equivalence checks | Pending OOG-0C |
| `oog0_freeze_receipt_v1.json` | Protocol file SHA-256 + current commit binding created after OOG-0A commit and before scoring | Pending OOG-0C pre-score |
| `oog0_replay_receipt_v1.json` | Independent replay status/check counts/max diffs/hash bindings | Pending OOG-0D |
| `oog0_resource_receipt_v1.json` / run logs | CPU/wall time, storage actuals, commands, test outputs | Pending OOG-0C/0D/closeout |

**Caps:** 0 GPU-hours; ≤4 CPU-core-hours; ≤500 MB additional persistent storage; ≤50 MB reference source-code transfer; no real-dataset/checkpoint acquisition; no sealed-partition access. Monitor cumulative bytes and keep private artifacts well below `500 MB`; never commit private artifacts.
