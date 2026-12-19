# B1A Resource Accounting and Conditional B1B/B2 Resource Proposal

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Verified B1A Start HEAD:** `f71792d4c15945aea1bb48150238cf63c884e189`
**Status:** **B1A accounting complete; future B1B/B2 budgets are proposals for researcher review only and are NOT authorized.** No jobs, servers, downloads, training, scoring, or architecture implementation were launched. `TIL-2` remains blocked.

---

## 1. B1A Authorization Limits and Actual Usage

| Resource / control | B1A cap | B1A actual | Evidence / notes |
|---|---|---|---|
| GPU-hours | **0** | **0** | No GPU jobs, inference, training, or accelerator use. |
| CPU-core-hours | **≤ 4** | **Far below cap** (interactive read-only shell/metadata/document/verification commands only; no Slurm job, no training/scoring pipeline) | No job-level CPU accounting was generated because no scheduler jobs were submitted; commands were lightweight text/file/web metadata checks. Conservative estimate well below 4 CPU-core-hours. |
| Additional persistent storage | **≤ 500 MB** | **Public-safe Markdown documentation/planning only**, well below `0.5 MB`; exact file sizes recorded in `DATA_STORAGE_LEDGER.md` after closeout | Eight `acmmm/paper_b/B1A_*.md` deliverables plus updates to `MEMORY.md`, `HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md`; no new private data/features/checkpoints. |
| Source/literature transfer | **≤ 500 MB** | **No bulk transfers; no source repositories cloned; no dataset/checkpoint downloads.** Only official proceedings/journal/OpenReview/arXiv pages, web-search metadata, and `git ls-remote` ref metadata were queried; exact web bytes were not metered, but no archives/media/models were downloaded and transfer is conservatively negligible relative to 500 MB. | Existing local pinned `MMDG_Benchmark`/private caches were read-only from B0; no new caches created. |
| Dataset / checkpoint transfers | No dataset/checkpoint downloads permitted under B1A restrictions | **0 B datasets; 0 checkpoints** | New datasets evaluated only via public metadata/official repository metadata. |
| Training / fine-tuning | None permitted | **0 runs** | No model code changed or executed. |
| Assessment scoring / rescoring | None permitted | **0 jobs** | No predictions/logits rescored; B0 verified aggregates only. |
| Sealed-partition access | None permitted | **0** | No target official train or sealed partition loaded/accessed. |
| Raw/private data committed | Prohibited | **0** | Public-safe docs only; no raw/private data, IDs, manifests, predictions, checkpoints, or credentials staged. |
| Active jobs / servers | None | **0** | Stop state; no background tasks. |
| `TIL-2` | Blocked | **Remains blocked** | Historical decisions/artifacts preserved; no B1B/B2 launch. |

**B1A transfer/storage nuance:** public web pages and repository metadata were consulted for literature/code-revision verification (`git ls-remote` HEAD snapshots dated 2026-12-19), but no official reference checkout was cloned into the worktree. The `≤500 MB` source/literature transfer cap is therefore satisfied without budget pressure; exact network-byte telemetry is unavailable and is not fabricated. Existing private read-only aggregate/result files were inspected where needed for B0 evidence binding; no private file was written, copied, deleted, or staged.

---

## 2. B1A Deliverables and Public-Safe Storage

B1A deliverables under `acmmm/paper_b/`:

1. `B1A_LITERATURE_REVIEW.md` — targeted source-driven literature/code/benchmark review with integrity classifications and evidence limitations.
2. `B1A_NOVELTY_MATRIX.md` — claim-to-prior-work preemption matrix, novelty threats, non-novel components, residual candidate space.
3. `B1A_FAILURE_MODE_AUDIT.md` — B0 HAC/HUST failure-mode/evidence audit, independent-unit counts, comparator/calibration/alternative-explanation limitations, classified claim status.
4. `B1A_BENCHMARK_FEASIBILITY.md` — HAC/HUST/EPIC-KITCHENS-100/CREMA-D/AVE/FakeAVCeleb feasibility, license/split/leakage/cost gates, conditional panel recommendation.
5. `B1A_B1B_PROSPECTIVE_PROTOCOL.md` — proposed not-authorized problem-qualification protocol with target-information taxonomy, comparator/calibration/metric/uncertainty rules, natural + controlled degradation, remedies, non-retroactive thresholds, verification/stop gates.
6. `B1A_CANDIDATE_RESEARCH_DIRECTIONS.md` — three distinct candidates with competitors, novelty, assumptions, falsifiable hypotheses, failure conditions, cost/ACM MM assessment, and conditional/negative recommendations.
7. `B1A_RESOURCE_PROPOSAL.md` — this accounting and conditional future proposal.
8. `B1A_FINAL_REPORT.md` — B1A closeout, final decision, blockers, exact next authorized task.

Updates to repository-root `MEMORY.md` and branch-specific `HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md` are public-safe planning/memory only. **Exact final file sizes and total incremental storage are recorded in `DATA_STORAGE_LEDGER.md`.**

No new raw recordings, private manifests, sample IDs, predictions, model states, checkpoints, credentials, or private numerical caches are staged or committed. Existing private roots under `acmmm-data/` remain read-only/untouched except for allowed read-only inspection; no historical worktrees/main/ICME/Paper A were modified.

---

## 3. Conditional Future B1B/B2 Resource Proposal (Not Authorized, Not Launched)

**Important:** B1A's final decision is **NOVELTY OR BENCHMARK REVISION REQUIRED**. The table below is a conditional planning proposal only. It does **not** request or authorize transfers, compute, architecture code, training, or launch; every phase requires separate researcher approval, a fresh scoped contract/receipt, and—where applicable—written license/leakage/novelty clearance. No B1B/B2 jobs were started, and no future caps are active.

| Phase | Purpose / gate | Proposed resource envelope for researcher consideration (NOT approved) | Required preconditions / stop rules |
|---|---|---|---|
| **B1A** | Literature/novelty/problem/benchmark audit | **Complete:** 0 GPU; read-only CPU far below 4 core-hours; docs <<500 MB; no dataset/checkpoint transfer | Historical decisions preserved; TIL-2 blocked; stop after B1A |
| **Revision gate (researcher-led)** | Revise novelty/benchmark claim; decide whether to retire or pursue a distinct diagnostic/benchmark track; full-text competitor audit vs MMDG-Bench/ModalBed/SCEVAL/DREAM/CoRiM/HAF/CRMT etc.; select panel and approve protocol thresholds/target-information regime | 0 GPU; 0 new data transfer; CPU/document review only | **Prerequisite for any B1B.** If no defensible revised contribution/panel, stop/retire this direction. |
| **B1B-0 (proposed, not authorized)** | Freeze revised protocol/novelty rationale; verify dataset licenses/DUAs, provider manifests, split/leakage/provenance; define role/group/test plan and power; finalize resource/cost model; implement protocol/verification checks if separately approved | **0 GPU**; suggest ≤8 CPU-core-hours; ≤100 MB new public-safe docs/protocol artifacts; **0 new dataset transfer** | No acquisition/training/scoring before signed freeze; stop on unresolved license/leakage/provenance/fidelity or excessive cost |
| **B1B-1 (conditional, not authorized)** | Acquire/derive only approved new-family data/resources; reuse existing HAC/HUST read-only artifacts; create frozen feature/provenance manifests; run zero-ephemeral leakage/duplicate checks | **No GPU by default** for released-feature + CPU preprocessing; raw-media/video feature-extraction arm requires a separately costed GPU proposal first. **Illustrative conditional ceiling for CREMA-D + AVE only:** transfer ≤30 GB and additional working storage ≤50 GB, contingent on provider manifests (reported ~7.55 GB CREMA-D clone + ~7.7 GB AVE features; derived/degradation copies budgeted). **FakeAVCeleb:** no cap set until exact payload/DUA manifest is measured; require separate approval and cap before transfer. **EPIC-KITCHENS-100:** excluded (full ~741.2 GiB exceeds initial envelope); only a separately approved constrained feature-subset study could be proposed later. HAC/HUST existing caches: 0 new transfer. | Only approved licenses/DUAs/manifests; storage outside Git worktree in approved project storage; no raw/private data committed; stop if provider size/terms exceed cap or leakage unresolved; no training/scoring in this phase unless separately scoped |
| **B1B-2 (conditional, not authorized)** | Prospective problem qualification only: approved comparator baseline grid (unimodal/additive/interaction), predeclared seeds, natural-shift + controlled-degradation evaluation, calibration/alternative-explanation diagnostics, independent replay/verification; no new architecture/method | Prefer CPU-capable frozen-feature training; suggest provisional planning envelope ≤200 CPU-core-hours and **≤24 aggregate A6000 GPU-hours only if a measured pilot and separate approval justify GPU use**; additional storage ≤50 GB for features/logits/receipts; exact seed/cell budget derived from B1B-0 cost model **before** launch. These numbers are illustrative ceilings for review, not approved allocations. | Requires B1B-0/1 gates passed; protocol/thresholds frozen; resource contract/receipts; stop on any provenance/leakage/resource violation; no target-label leakage; no B2 method implementation |
| **B2 (not proposed/authorized)** | Any new method/architecture/algorithm/formal contribution | **No budget requested.** Only after B1B qualifies a revised problem, researcher revises novelty against preempting work, and a separate B2 proposal/audit is approved. | **Not authorized.** No architecture implementation, training, or new method evaluation now; `TIL-2` remains blocked. |

### 3.1 Why no GPU or new transfer is requested at B1A closeout

- The final decision is **NOVELTY OR BENCHMARK REVISION REQUIRED**; launching B1B/B2 would violate the stop gate and could waste resources on a preempted framing.
- HAC/HUST evidence can be re-read only under a future scoped protocol with no new transfer, but it is development-level only and cannot alone justify a broad claim.
- New-family feasibility is **conditional**: CREMA-D/Ave licenses/splits/leakage and FakeAVCeleb DUA/identity-disjoint split/size are unresolved; EPIC full payload is far larger than initial scope. A fixed budget for FakeAVCeleb or raw-media extraction would be speculative until manifests are verified.
- Existing strong-baseline frozen-feature evaluation is relatively CPU-light, so a CPU-first B1B-0/1 is prudent; any GPU request should follow a measured pilot and explicit scope, not precede it.
- No GPU-hours are used in B1A; all future allocations in this section are **inactive proposals**.

---

## 4. Compliance, Stop State, and Exact Next Action

- **B1A budget check:** 0 GPU-hours (cap 0); read-only CPU far below 4 core-hours; public-safe documentation well below 500 MB; no bulk source/dataset/checkpoint transfer; no new private artifacts/raw data; no training/scoring/rescoring; no sealed-partition access; no Slurm jobs; no active tasks.
- **Preserved state:** all B0 reports/decisions/artifacts and historical worktrees untouched; `TIL-2` remains blocked; MMSA remains excluded from B0 quantitative evidence due unresolved feature provenance.
- **Final B1A decision:** **NOVELTY OR BENCHMARK REVISION REQUIRED.**
- **Exact next authorized task:** **None computational.** Stop for researcher review. The researcher must revise the novelty/benchmark positioning and/or retire the current direction, then explicitly authorize a fresh scoped B1A/B1B review/protocol with approved panel/licenses/thresholds/resources. Do **not** launch B1B or B2, acquire new datasets/checkpoints, train/score, implement architecture, or reinterpret `TIL-2` until that written authorization is provided.

This resource proposal is documentation only and does not modify any cap or authorize any expenditure.
