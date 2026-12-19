# B1A Final Report: Literature, Novelty, and Problem Qualification for ACM MM Paper B

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Verified B1A Start HEAD:** `f71792d4c15945aea1bb48150238cf63c884e189` (B0 closeout)
**Stage:** **B1A COMPLETE — STOPPED FOR RESEARCHER REVIEW. `TIL-2` REMAINS BLOCKED. NO B1B/B2 LAUNCHED.**

---

## FINAL RECOMMENDATION (EXACTLY ONE)

> ## **NOVELTY OR BENCHMARK REVISION REQUIRED**

No B1B problem qualification, B2 method development, dataset acquisition, checkpoint download, training, assessment scoring/rescoring, sealed-partition access, or architecture implementation has been authorized or launched. The researcher must revise the novelty/benchmark framing (or retire the current direction) before any further computational stage.

---

## 1. B1A Scope and Deliverables Completed

B1A was executed as a source-driven, read-only literature/metadata/evidence audit within the authorized limits: **0 GPU-hours, ≤4 CPU-core-hours, ≤500 MB additional storage, ≤500 MB source/literature transfer**, no dataset/checkpoint downloads, no training, no assessment scoring/rescoring, no sealed-partition access, and no new architecture implementation. All historical decisions and artifacts were preserved; `TIL-2` remains blocked.

Eight deliverables were completed under `acmmm/paper_b/`:

1. **`B1A_LITERATURE_REVIEW.md`** — targeted review with source-integrity taxonomy, official-code revision snapshots, six thematic literature sections, priority competitor profiles, explicit search/full-text/preprint limitations, and synthesis.
2. **`B1A_NOVELTY_MATRIX.md`** — claim-by-claim preemption matrix, novelty-threat analysis by candidate positioning, explicit non-novel components, residual candidate space, and novelty verdict.
3. **`B1A_FAILURE_MODE_AUDIT.md`** — audit of verified B0 HAC/HUST evidence with `U/I/M`/absolute-degradation separation, 19-row count/counterexample verification, independent-unit audit, comparator/capacity/selection/calibration limitations, alternative explanations, and established/suggestive/confounded/unsupported classification.
4. **`B1A_BENCHMARK_FEASIBILITY.md`** — feasibility and gate audit for HAC, HUST, EPIC-KITCHENS-100, CREMA-D, AVE, and FakeAVCeleb; comparative matrix; license/split/leakage/cost risks; conditional panel recommendation.
5. **`B1A_B1B_PROSPECTIVE_PROTOCOL.md`** — proposed (not authorized) B1B protocol with target-information taxonomy, comparator pools, source-only selection/calibration, metric/uncertainty rules, natural-shift and controlled-degradation protocols, alternative-explanation matrix, existing-remedy tiers, non-retroactive decision rules, verification/persistence/stop gates.
6. **`B1A_CANDIDATE_RESEARCH_DIRECTIONS.md`** — three distinct candidate directions (diagnostic multi-family qualification; risk-constrained/certifiable complementary learning; reliability/uncertainty/calibration/DRO-conditioned fusion) with competitors, novelty risk, assumptions, falsifiable hypotheses, failure conditions, cost/ACM MM assessment, and recommendations.
7. **`B1A_RESOURCE_PROPOSAL.md`** — B1A actual resource accounting and conditional future B1B/B2 envelopes (inactive, not authorized).
8. **`B1A_FINAL_REPORT.md`** — this closeout.

Root `MEMORY.md` and branch-specific `HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`, and `DATA_STORAGE_LEDGER.md` were updated with B1A state/decisions/ledger; historical B0 reports/decisions remain preserved.

---

## 2. Evidence Summary

### 2.1 Literature and novelty findings

- **Broad problem is preempted.** MMDG is a mature area with peer-reviewed 2023–2026 methods (SimMMDG, CMRF, UR, MER-DG, ADMMDG, SSMDG, GMP, MJAT), benchmarks (MMDG-Bench, ModalBed), and surveys. MMDG-Bench (NeurIPS 2026) already reports marginal gains of many MMDG methods over ERM and vulnerability to corruption/missing modalities (literature-reported, not reproduced in B1A). A generic “multimodal robustness/shift failure” observation is not novel.
- **Adaptive/reliability/uncertainty/risk-constrained/calibration/DRO method space is strongly preempted.** Key peer-reviewed main-conference work includes QMF and CML (ICML 2023), CRMT/Modality Preference (ICLR 2024), EAU (CVPR 2024), READ (ICLR 2024), CaRot (NeurIPS 2024), SimMLM (ICCV 2025), ACR/CoRiM/CPSC/EBMC/AdaPGC (CVPR 2026), AdaPCL (ICMR 2026), HAF and GMF (ICML 2026), MWAM (ICLR 2026), plus 2025–2026 DGL/MNL/M-SAM/GMML/ARL/AdaPCL and imbalance work (Gradient Blending, OGM-GE, MMPareto, BalanceBenchmark). Additional workshop/under-review/preprint activity exists for DRO/reliability fusion (DRMM workshop; WDRO-MRO under review; MEDRO main; MRCF/TIER-MoE/Reliability-Aware PoE preprints).
- **Source-integrity distinctions matter.** Peer-reviewed main/journal, workshop, under-review, preprint, and metadata-only records were classified separately; repository HEAD SHAs queried on 2026-12-19 are snapshots, not clones/audits. The operations-research “multimodal DRO” terminology collision (multimodal probability distributions, not data modalities) was explicitly excluded from novelty/gap claims.
- **No defensible conceptual method novelty survives the targeted search.** Candidate directions B (risk-constrained/certifiable complementary learning) and C (reliability/uncertainty/calibration/DRO fusion) are strongly preempted and lack a new formal object from B0. The only narrow residual is **Direction A**, a conditional multi-family diagnostic/benchmark qualification around the B0 `U/I/M` decomposition plus paired controlled degradation; even this has low method novelty, crowded benchmark space, and requires full-text differentiation and researcher-led benchmark revision.

### 2.2 B0 failure-mode audit findings

B0's verified evidence covers **19 config/interface rows** across **two development families (HAC and HUST)**; seeds, HAC representation interfaces (`R00/R10/R01/R11`), HAC LODO configs, and HUST speed folds are not independent families. There are **zero untouched independent confirmation families** in B0.

- **Source additive benefit (SAB)** is present on means in **19/19** rows, with 4/5–5/5 positive seeds.
- **Target additive deterioration (TAD)** on means appears in **7/19** rows: HAC TIL-1H `AC_TO_HUMAN`; HAC TIL-1P `AC_TO_HUMAN` R00/R10/R01/R11 and `HC_TO_ANIMAL` R11 (marginal `-0.0019`, below provisional `0.02`); HUST `5HZ` historical. Material, seed-consistent TAD is observed in named development cells (notably HAC `AC_TO_HUMAN` interfaces and HUST `5HZ` historical/time-matched), but it is **not universal**: target additive benefit persists in HAC `HC_TO_ANIMAL` (most interfaces) and `HA_TO_CARTOON`, and HUST `10/20/30HZ`.
- **Total multimodal deterioration (TMD)** on means appears in **8/19** rows and is **not equivalent** to TAD: HAC TIL-1P `HC_TO_ANIMAL` R10 shows TMD (`M_tgt=-0.0696`) without TAD (`U_tgt=+0.0075`); positive interaction offsets additive harm in HAC `AC_TO_HUMAN` and HUST `5HZ`; HUST time-matched `5HZ` retains material TAD (`-0.6380`) but yields positive mean `M_tgt=+0.0373`.
- **Absolute marginal degradation** is common for both unimodal and fusion models and is not relative fusion harm.
- **Calibration** is an unresolved alternative/control: HAC TIL-1H source-only temperatures are bounded/in-range and target ECE worsens, but ECE was not persisted for TIL-1P/HUST; HUST temperatures are boundary-unstable (30/160 at lower bound `T≈0.049787`) and can make target NLL explode/sign-flip. Source-only temperature scaling is not a stable universal fix.
- **Representation/interface effects, missing prior diagnostics, finite-sample/group variability, historical implementation deviations, and benchmark limitations** remain serious confounds. Historical issues (clipped selector in TIL-1H, residual always extending `add_cap`, unapproved MRO training in historical fitter, capacity differences, missing training curves, HAC 24-fps/temporal mismatch, HUST same-recording source blocks/historical block mismatch/6 target groups, HUST official baseline partial/architecture-only, HAC official ERM single-seed/shims/protocol-distinct) are documented/preserved rather than silently fixed.
- **Causality/reliability claim:** modality-reliability change is **not established as the cause** of B0 harm; no controlled-degradation or alternative-explanation experiment was run. No universal negative transfer/additive-only optimality claim is supported.

### 2.3 Benchmark feasibility findings

- **Recommended conditional primary panel:** **HAC, HUST, CREMA-D, AVE, FakeAVCeleb** — with HAC/HUST as development/sensitivity anchors and **CREMA-D, AVE, FakeAVCeleb** as the three new candidate independent families. This panel is **not authorized for acquisition** in B1A.
- **HAC/HUST:** existing private read-only assets, low new transfer cost, but structural/official-fidelity limitations prevent counting them as independent confirmation; HUST exact official recipe remains unexecuted/unestablished.
- **CREMA-D:** ~7.55 GB clone reported, ODbL/DbCL/request form metadata, no single official split, actor-disjoint split/actor leakage critical; natural-shift strength weak without predeclared metadata-stratified domain definition; conditional primary candidate for controlled degradation/actor generalization.
- **AVE:** ~7.7 GB official feature release reported; official split reported as 3,339/402/402 in external tables to verify; no official domain labels; license file unconfirmed; YouTube/AudioSet overlap/leakage risk; third-party ~5.67 GB port unverified; conditional primary candidate after license/source-overlap audit.
- **FakeAVCeleb:** strong real-vs-fake/cross-method natural shift, but **exact payload size unverified**, non-commercial data terms/DUA request, 500 identities with source-target swaps requiring identity-disjoint roles; conditional primary candidate only after DUA/size/identity-leakage gates.
- **EPIC-KITCHENS-100:** ~741.2 GiB full data, noncommercial terms, official-vs-MMDG adaptation split/leakage audit needed; **secondary scale-up only**, deferred from initial B1B.

### 2.4 Candidate directions

| Direction | B1A assessment | Recommendation |
|---|---|---|
| **A — Multi-family diagnostic qualification of source-additive vs target-additive/total multimodal harm** | Only narrow residual; potential evaluation/diagnostic contribution but low method novelty and crowded benchmark space (MMDG-Bench, ModalBed, SCEVAL/DREAM, BalanceBenchmark); needs independent-family evidence and full-text differentiation | **Conditional only; not launch.** Requires researcher-led benchmark/novelty revision and new scoped B1B. |
| **B — Risk-constrained/certifiable complementary multimodal learning** | Strongly preempted by CRMT, CML/QMF, CoRiM, HAF, CPSC, SimMLM/ACR/GMF, imbalance/Pareto methods and DRO work; no distinct formal object from B0 | **Not recommended; retire or radically reformulate with new theorem/problem.** |
| **C — Reliability/uncertainty/calibration/DRO-conditioned fusion** | Strongly preempted by 2023–2026 main/workshop/under-review/preprint work; reliability cause unestablished; simple calibration controls not even fully tested | **Not recommended; retire unless radically distinct formalization after revision.** |

---

## 3. Why This Decision (and Not Readiness or Automatic Retirement)

**Decision rationale — `NOVELTY OR BENCHMARK REVISION REQUIRED`:**

1. **Not `READY FOR B1B PROBLEM QUALIFICATION`:** the method/contribution novelty space is strongly preempted, B0 evidence is limited to two development families with configuration-specific signs, and no B1B novelty/benchmark revision or resource authorization exists. Launching B1B now would spend resources on a problem framing that the targeted literature already covers in broad form and whose B0 evidence cannot yet support general claims.
2. **Not automatically `CURRENT PAPER B DIRECTION NOT JUSTIFIED`:** a narrow evaluation/diagnostic residual (Direction A: source-selected strong-baseline `U/I/M` decomposition + paired natural/controlled degradation across independent families) remains conceptually testable, and a conditional panel exists in principle. However, this residual is not ready as-is: it requires explicit researcher-led **novelty and benchmark revision**, direct full-text differentiation from existing benchmarks, resolution of license/leakage/size gates, and a fresh scoped protocol/resource authorization. If the researcher concludes after revision that the diagnostic contribution is insufficient for ACM MM, the appropriate next action is retirement/stop rather than proceeding.
3. **The preemption finding is decisive for current method framings.** Adaptive/reliability/uncertainty weighting, unimodal-relative confidence/safety, certifiable/risk-constrained multimodal training, one-way safe refinement, calibration-under-shift, imbalance/negative-transfer learning, MMDG representation learning, and DRO-for-multimodal all have recent peer-reviewed or active priority work. A rebranding of these ideas as “risk-constrained complementary learning” or “reliability-aware robust fusion” is not an acceptable novelty strategy.

---

## 4. Blockers, Limitations, and Risks

- **Novelty blocker:** no defensible conceptual method novelty identified under targeted search; search is not exhaustive/systematic and some entries are metadata-level/preprint/under-review, but the density of 2023–2026 main-conference work is high enough that current framings cannot be advanced without revision.
- **Evidence blocker:** B0 has only two development families (HAC, HUST), configuration-specific TAD/TMD signs, no untouched independent confirmation family, no controlled-degradation/alternative-explanation experiments, and no causal reliability evidence. Historical implementation/protocol issues and benchmark limitations remain explicit.
- **Calibration/diagnostic gaps:** ECE not persisted for HAC TIL-1P/HUST; HUST temperatures boundary-unstable; class-prior/reweighted risk diagnostics and group-clustered CIs not fully predeclared/available in B0; B1A does not rescore to fill gaps.
- **Benchmark/access blockers:** new families have unresolved license/DUA terms (FakeAVCeleb DUA/size; AVE license/source overlap; CREMA-D request/actor split/file issues; EPIC noncommercial/split and 741.2 GiB scale); HAC/HUST have structural/fidelity limitations; no acquisition or target data was touched.
- **Official baseline blocker:** HUST exact official `train_HUST_EMR.py` recipe is unexecuted/partial; HAC official ERM is single-seed/shims and protocol-distinct from frozen TIL/multi-trial published context.
- **Scope/stop blocker:** B1B/B2 are not authorized; `TIL-2` remains blocked; no new method/architecture work is permitted under B1A.
- **Search limitations:** B1A is a targeted review, not exhaustive systematic/dual-reviewer search; full-text verification and direct methodological comparison are required before formal related-work claims. The verdict is a strong risk/priority finding, not a mathematical proof that no novel idea exists anywhere.

---

## 5. Resource Accounting and Verification

### 5.1 B1A resource actuals

- **GPU-hours:** `0` (cap `0`).
- **CPU-core-hours:** read-only interactive shell/metadata/source-document/verification work only, far below `4 CPU-core-hour` cap; no Slurm jobs, training, or scoring pipelines.
- **Additional persistent storage:** public-safe Markdown deliverables/planning/memory only, well below `500 MB`; exact sizes are in `DATA_STORAGE_LEDGER.md`. No new private artifacts, raw recordings, private manifests/IDs, predictions, model states, checkpoints, credentials, or private numerical caches.
- **Source/literature transfer:** no source-repository clones, no archives/media/models, no dataset/checkpoint downloads; only official pages/metadata/search responses and `git ls-remote` ref metadata (not byte-metered; conservatively negligible vs `500 MB`).
- **Dataset/checkpoint transfers:** `0 B` / `0`; **training:** `0`; **assessment scoring/rescoring jobs:** `0`; **sealed partitions accessed:** `0`; **active jobs:** `0`.
- **Conditional future B1B/B2 proposal:** documented in `B1A_RESOURCE_PROPOSAL.md`; **not requested/authorized/launched**. No GPU or transfer commitment is active.

### 5.2 Verification and git closeout

- All mandatory skills/rules were applied: `$source-driven-development` (source/official metadata binding and explicit evidence classification), `$verification-before-completion` (fresh doc/content checks before completion claims), `$systematic-debugging` (no experimental check failed in B1A; verification issues would be root-caused/preserved rather than silently bypassed).
- Pre-commit verification checks: deliverables present/non-empty; local Markdown references/links and whitespace checked; no raw/private paths or restricted data staged; only public-safe docs/planning/memory changed; `git diff --check` clean; no historical worktrees/main/ICME/Paper A modified.
- Git closeout: B1A changes were committed to branch `codex/acmmm-robust-fusion` and pushed to `origin/codex/acmmm-robust-fusion`; remote HEAD was verified equal to local HEAD after push. Exact content-milestone/closeout verification state is recorded in `HANDOFF.md` / `PROGRESS_TRACKER.md`; the closeout documentation commit is verified as HEAD on top of the content milestone.
- No new executable code, datasets, model states, predictions, or tests were changed; no new experiment receipt is claimed. Historical B0 receipts/decisions remain intact.

---

## 6. Exact Next Authorized Task

**No computational work is authorized now.** The exact next action is **researcher review and revision**, not execution:

1. Review this B1A final report and the seven companion B1A deliverables, especially `B1A_LITERATURE_REVIEW.md`, `B1A_NOVELTY_MATRIX.md`, `B1A_FAILURE_MODE_AUDIT.md`, and `B1A_BENCHMARK_FEASIBILITY.md`.
2. Choose one of:
   - **Revise the Paper B novelty/benchmark framing** to a genuinely distinct diagnostic/benchmark or formal problem that survives full-text comparison with the preempting work (including MMDG-Bench/ModalBed/SCEVAL/DREAM and CRMT/CML/QMF/CoRiM/HAF/CPSC/ACR/SimMLM/GMF/DRO/imbalance methods), and provide written authorization for a fresh scoped B1A/B1B review/protocol including panel/licenses/thresholds/target-information regime/resources; or
   - **Retire/stop the current Paper B direction** if no defensible revised contribution is identified.
3. Do **not** launch B1B or B2, download datasets/checkpoints, run training/scoring/rescoring, access sealed partitions, implement architectures, acquire EPIC/CREMA-D/AVE/FakeAVCeleb data, or alter `TIL-2` status without explicit written researcher authorization and a fresh scoped contract/receipt.

**Stop here for researcher review.** `TIL-2` remains blocked; no active jobs.
