# DATA_STORAGE_LEDGER.md — ACM MM Paper B B1A (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified Base Commit (B0 start):** `bcc0ae0ac1db98952f973b640fbc15230576ea3e`
**Verified B0 Closeout / B1A Start HEAD:** `f71792d4c15945aea1bb48150238cf63c884e189`
**B1A scope:** read-only literature/metadata/evidence audit and public-safe documentation only. **No dataset or checkpoint downloads, no source-repository clones, no training, no assessment scoring/rescoring, no sealed-partition access, no new private caches.** Existing private caches reused read-only where inspected; all B0 historical artifacts/decisions preserved.

---

## 1. B1A New/Updated Public-Safe Files (Committed to Branch)

| Path | Purpose | Size (bytes; measured at content milestone) |
|---|---|---:|
| `acmmm/paper_b/B1A_LITERATURE_REVIEW.md` | Source-integrity-classified literature/code/benchmark review and priority competitor profiles | 40,013 |
| `acmmm/paper_b/B1A_NOVELTY_MATRIX.md` | Claim-to-prior-work preemption matrix, threats, non-novel components, residual space | 24,002 |
| `acmmm/paper_b/B1A_FAILURE_MODE_AUDIT.md` | B0 HAC/HUST failure-mode/evidence audit, independent-unit/comparator/calibration limitations, claim classifications | 27,514 |
| `acmmm/paper_b/B1A_BENCHMARK_FEASIBILITY.md` | HAC/HUST/EPIC/CREMA-D/AVE/FakeAVCeleb feasibility, gates, conditional panel | 23,814 |
| `acmmm/paper_b/B1A_B1B_PROSPECTIVE_PROTOCOL.md` | Proposed not-authorized B1B protocol: target-info taxonomy, comparators, metrics, degradation, remedies, thresholds, verification | 39,467 |
| `acmmm/paper_b/B1A_CANDIDATE_RESEARCH_DIRECTIONS.md` | Three candidate directions with competitors, novelty, falsifiability, cost, ACM MM assessment, recommendations | 24,995 |
| `acmmm/paper_b/B1A_RESOURCE_PROPOSAL.md` | B1A actual accounting + inactive conditional future B1B/B2 envelopes | 12,139 |
| `acmmm/paper_b/B1A_FINAL_REPORT.md` | B1A closeout, exact final decision, blockers, resources, exact next authorized task | 18,945 |
| `acmmm/paper_b/HANDOFF.md` | Branch-specific B1A handoff (updated) | Updated public-safe Markdown (see current file) |
| `acmmm/paper_b/DECISION_LOG.md` | Branch-specific decisions PB-D-001..013 (updated; B0 decisions preserved) | Updated public-safe Markdown (see current file) |
| `acmmm/paper_b/PROGRESS_TRACKER.md` | Branch-specific B1A progress/closeout tracker | Updated public-safe Markdown (see current file) |
| `acmmm/paper_b/DATA_STORAGE_LEDGER.md` | This ledger (updated) | Updated public-safe Markdown (see current file) |
| `MEMORY.md` (root) | Persistent branch memory (~1,500–2,500 tokens; public-safe) | Public-safe Markdown |
| **Measured B1A report total (eight B1A docs)** | Public-safe literature/diagnostic/report documentation only | **210,889 B (~0.20 MiB)** |
| **Incremental branch storage including planning/memory updates** | Public-safe Markdown only | **~0.25 MB, far below 500 MB cap** |

No raw recordings, private manifests, sample IDs, predictions, model states, checkpoints, credentials, or private numerical caches are staged or committed. B1A content milestone `f9460910ad6ec065085d2d9da8108d272635a438` was committed/pushed to `origin/codex/acmmm-robust-fusion` with remote HEAD verified; closeout documentation commit is HEAD on top and verified against remote after push (details in `HANDOFF.md` / `PROGRESS_TRACKER.md` / `DECISION_LOG.md`).

---

## 2. Existing Private Read-Only Caches (Not Modified by B1A)

All historical private roots live outside the Git worktree under existing project storage (`/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/`, resolving to the same filesystem as `/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/`). B1A read only selected already-persisted public-safe/aggregate/receipt metadata for evidence binding; **no private file was written, copied, deleted, or staged.** Full B0 inventory/hashes remain in `B0_REUSABLE_BASELINES.md` and B0 ledger history at commit `f71792d4c15945aea1bb48150238cf63c884e189`.

| Existing private root / artifact group | B1A access / transfer |
|---|---|
| `acmmm-data/til1h-hac/`, `til1h-results/`, `til1p-results/`, `til1-hust/`, `til1-results/`, `til1v-results/` (B0 HAC/HUST private safe reads/results) | Read-only existing metadata/aggregate/receipts for B0 binding; **0 B new transfer/writes**; no raw media/private predictions copied into Git |
| `acmmm-data/til-refs/MMDG_Benchmark/` (pinned local commit `82180e88...`) | Existing local pinned reference; read-only source/hash binding via B0 reports; no new clone/checkout in B1A |
| `acmmm-data/envs/` and other existing roots (`natview-*`, `ds*`, `gt*`, `ev*`, etc.) | Untouched; no environments installed/modified; no sealed/reserved partitions accessed |
| Literature/source retrieval | Official publisher/proceedings/OpenReview/arXiv pages, search metadata, and `git ls-remote` ref metadata queried; **no repositories cloned, no archives/media/models downloaded, no dataset/checkpoint downloads**; exact network bytes not metered, conservatively negligible vs 500 MB B1A cap |

**B1A budget check:** additional storage ~0.25 MB (cap ≤500 MB; public-safe Markdown only); source/literature transfer metadata-only/no bulk downloads (cap ≤500 MB; conservatively negligible); GPU-hours `0` of `0`; CPU read-only interactive work far below `4 CPU-core-hours`; `0` new dataset/checkpoint bytes; `0` training; `0` assessment scoring/rescoring; `0` sealed accesses; `0` active jobs. Existing private caches and historical failures/artifacts remain untouched.

---

## 3. Conditional Future B1B/B2 Storage/Transfer Note (Inactive)

No future acquisition is authorized. For researcher planning only: `B1A_BENCHMARK_FEASIBILITY.md` and `B1A_RESOURCE_PROPOSAL.md` describe conditional panel gates and inactive envelopes—CREMA-D reported ~7.55 GB clone, AVE ~7.7 GB feature release reported, FakeAVCeleb exact size unverified/DUA-gated, EPIC ~741.2 GiB full deferred; HAC/HUST existing caches need 0 new transfer. Any future acquisition/feature generation must occur outside Git worktrees in approved project storage under a fresh scoped manifest/license/receipt and resource contract; no raw/private data or IDs may be committed. **No future cap is active and no transfer/compute is requested by B1A closeout.**
