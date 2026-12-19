# DATA_STORAGE_LEDGER.md — ACM MM Paper B B0 (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified Base Commit:** `bcc0ae0ac1db98952f973b640fbc15230576ea3e`
**B0 scope:** Documentation/recovery only. No new dataset downloads, checkpoint downloads, training, assessment rescoring, sealed-partition access, or new private caches. Existing private caches reused read-only.

---

## 1. B0 New/Updated Public-Safe Files (Committed to Branch)

| Path | Purpose | Approx. size (bytes) |
|---|---|---:|
| `acmmm/paper_b/B0_FAILURE_MODE_EVIDENCE.md` | Recovered HAC/HUST results, failure-mode matrix, calibration consolidation | ~30,000 |
| `acmmm/paper_b/B0_IMPLEMENTATION_AUDIT.md` | Additive/selection/normalization/optimization/calibration/official-baseline audit | ~19,000 |
| `acmmm/paper_b/B0_REUSABLE_BASELINES.md` | Public/private reusable baseline, state, prediction, manifest, verification inventory | ~18,000 |
| `acmmm/paper_b/B0_PROBLEM_QUALIFICATION_SPEC.md` | Proposed future multi-dataset qualification protocol + evidence matrix | ~16,000 |
| `acmmm/paper_b/B0_FINAL_HANDOFF.md` | B0 closeout/handoff, verification and resource accounting | ~8,000 |
| `acmmm/paper_b/HANDOFF.md` | Branch-specific handoff | ~4,000 |
| `acmmm/paper_b/DECISION_LOG.md` | Branch-specific decisions PB-D-001..006 | ~6,000 |
| `acmmm/paper_b/PROGRESS_TRACKER.md` | Branch-specific B0 progress tracker | ~5,000 |
| `acmmm/paper_b/DATA_STORAGE_LEDGER.md` | This ledger | ~3,000 |
| `MEMORY.md` (root) | Updated persistent branch memory (~1,500–2,500 tokens) | ~10,000–14,000 |
| **Total B0 incremental storage (approx.)** | **Public-safe documentation only** | **< 0.15 MB**, well under `100 MB` cap |

No raw recordings, private manifests, sample IDs, predictions, model states, checkpoints, credentials, or private numerical caches are staged for commit. Exact actual sizes are re-checked before final commit/push in `B0_FINAL_HANDOFF.md`.

## 2. Existing Private Read-Only Caches (Not Modified by B0)

All private roots live outside Git worktree under existing project storage. Paths under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/` resolve to the same filesystem as `/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/`. B0 read only selected existing aggregate/result/metric files and inspected directory/size metadata; no private file was written, copied, deleted, or staged.

| Existing private root / artifact group | Measured/recorded size (existing; informational) | B0 access / transfer |
|---|---|---|
| `acmmm-data/til1h-hac/` (HAC payload/extracted/derived features/official ERM workdir/results/model states) | TIL-1H report: `til1h-hac` + `til1h-results` = `18,670,991,449` B apparent (~`17.39 GiB`) of historical `30 GiB` cap; components measured: `official_erm/code` `2,143,367,317` B, `results/model_states_v1` `54,508,410` B (15 files), raw zips/extracted/derived features existing | Read-only metadata/selected aggregate fields; 0 B new transfer/writes |
| `acmmm-data/til1h-hac/derived/features_v1/` (HAC R00 features/catalog/receipt) | `40,447,834` B directory (5 files) | Read-only metadata/hash verification |
| `acmmm-data/til1h-results/` (HAC public-safe aggregates/receipts/synthetic/logs) | `8,915,120` B directory (64 files) | Read-only JSON receipt/aggregate checks |
| `acmmm-data/til1p-results/` (HAC P1/P2/P3/P4 features, assessment, states, synthetic, logs) | TIL-1P report total `3,353,237,080` B (~`3.123 GiB`); `assessment_v1` `2,516,553,978` B (incl. `model_states_v1` 60 files `2,450,208,749` B; `pre_sd_fix` `18,856,672` B); features `~769 MB` | Read-only aggregate/private JSON metadata; 0 B writes/transfer |
| `acmmm-data/til1-hust/` (HUST raw TXT + receipt) | `234,426,922` B (24 raw files `234,422,288` B + receipt `4,634` B) | Read-only receipt/metadata; no raw data reads beyond prior verified extraction; 0 B writes |
| `acmmm-data/til1-results/` (HUST/MMSA TIL-1D results/preds/Gate C/replay) | `7,758,570` B (4 files) | Read-only JSON receipt/Gate C metadata; 0 B writes |
| `acmmm-data/til1v-results/` (HUST/MMSA TIL-1V results/preds/receipts/audits) | `4,251,863` B (5 files + receipts) | Read-only JSON result/receipt metadata; 0 B writes |
| `acmmm-data/til-refs/` (pinned official references MMDG/EMAP/MRO/LSMI etc.) | Existing private reference cache, unchanged | Read-only source inspection/hash verification; 0 B transfer |
| `acmmm-data/envs/hac-mmdg-py310/`, `acmmm-data/natview-mm2a2/.../venv-nifti/` | Existing isolated environments, unchanged | Not executed/modified in B0; 0 B installs |
| Other `acmmm-data/` roots (`natview-mm2a2`, `ds002725-mm4a`, `ds006040-mm5bo`, `gt*`, `ev*`, etc.) | Not accessed by B0 | Untouched; sealed/reserved partitions not accessed |

**B0 budget check:** additional storage well below `100 MB` (only public-safe Markdown docs); 0 GPU-hours of 0 cap; 0 bytes new download/transfer; 0 new checkpoints; 0 training/scoring jobs; read-only CPU parsing/source inspection/documentation only, far below `2 CPU-core-hours`. Historical private caches and all prior artifacts/failures remain untouched.
