# DECISION_LOG.md — ACM MM Paper B Robust Fusion (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified Base Commit:** `bcc0ae0ac1db98952f973b640fbc15230576ea3e`
**Scope:** B0 research preparation (PB-D-001..006) and B1A literature/novelty/problem qualification audit (PB-D-007 onward). This file is branch-specific and does not modify historical `acmmm/planning/DECISION_LOG.md` decisions. Historical decisions remain preserved.

---

## PB-D-001 — B0 isolation and scope freeze

- **Decision:** Create a fresh isolated worktree `.work/acmmm-robust-fusion` on branch `codex/acmmm-robust-fusion` from verified base `bcc0ae0ac1db98952f973b640fbc15230576ea3e`. Work exclusively in the new worktree; do not modify historical `.work/acmmm-mm11`, `.work/acmmm-audit`, main, ICME, or Paper A worktrees.
- **B0 objective:** Prepare robust complementary multimodal prediction research by (1) recovering verified HAC and HUST results, (2) consolidating calibration evidence, (3) identifying source additive benefit vs target additive deterioration vs total multimodal deterioration, (4) auditing additive implementations/selection/normalization/optimization/calibration/official MMDG fidelity, (5) inventorying reusable pipelines/assets/verification infrastructure, (6) specifying a future problem-qualification protocol, and (7) documenting evidence needed to separate reliability changes from calibration/prior/representation/finite-sample explanations.
- **Explicit restrictions:** No new fusion architecture; no literature review; no new dataset downloads, checkpoint downloads, training, assessment rescoring, or sealed-partition access; maximum 2 CPU-core-hours, 0 GPU-hours, 100 MB additional storage. Preserve all historical decisions; TIL-2 remains blocked.
- **Skills:** Activated and read installed `$source-driven-development`, `$verification-before-completion`, `$systematic-debugging`; apply source-driven development for implementation/audit, verification before completion, and systematic debugging for any failed verification/deviation.

## PB-D-002 — Evidence recovery uses existing verified artifacts only

- **Decision:** Recover HAC/HUST results and calibration evidence only from existing verified result fields/receipts at base commit; no rescoring from raw predictions or new model execution.
- **Evidence basis:** TIL-1H/TIL-1P/TIL-1V/TIL-1/TIL-1R verified reports and receipts; independently replay-verified predictions/results read-only under existing private root; no private raw data, sample IDs, manifests, predictions, or checkpoints committed.
- **Historical decisions preserved:** TIL-1H `HAC INTERACTION NOT ESTABLISHED`; TIL-1P `MIXED OR INCONCLUSIVE EVIDENCE`; TIL-1V `CURRENT TIL FORMULATION REQUIRES RESEARCHER REVISION`; TIL-1 `PARTIAL SUPPORT — RESEARCHER REVIEW REQUIRED`; TIL-2 blocked.

## PB-D-003 — Separate three failure-mode quantities and absolute degradation

- **Decision:** Use source-selected fixed predictors and primary unclipped group-macro NLL; define `U_e = R_e(f_uni) - R_e(f_add)`, `I_e = R_e(f_add) - R_e(f_int)`, `M_e = R_e(f_uni) - R_e(f_int) = U_e + I_e`. Identify:
  - **source additive benefit:** mean `U_src > 0`;
  - **target additive deterioration:** mean `U_tgt < 0`;
  - **total multimodal deterioration:** mean `M_tgt < 0` (`int_erm` vs selected unimodal);
  - separately report absolute marginal degradation `R_tgt(f) - R_src(f)` and seed/group sign counts.
- **Rationale:** Additive deterioration and total multimodal deterioration are not equivalent: positive `I_tgt` can offset additive harm (HAC `AC_TO_HUMAN`, HUST `5HZ`), while negative `I_tgt` can cause total multimodal deterioration even when additive still improves (HAC `HC_TO_ANIMAL` R10). No causal/reliability claim is inferred from predictive decomposition alone.

## PB-D-004 — B0 evidence findings (no universal failure mode)

- **Decision:** Record the candidate pattern as configuration/protocol-dependent, not universal.
- **HAC:** Historical TIL-1H R00 shows full mean pattern only for `AC_TO_HUMAN` (`U_src=+0.0689`, `U_tgt=-0.0802`, `M_tgt=-0.0513`); `HC_TO_ANIMAL` and `HA_TO_CARTOON` show target additive and total multimodal benefit on means (with `HA` high variability). TIL-1P R00/R10/R01/R11 all show source additive benefit; full mean pattern appears in all four `AC_TO_HUMAN` interfaces and `HC_TO_ANIMAL` R11; `HC_TO_ANIMAL` R10 shows total multimodal deterioration without target additive deterioration; `HA_TO_CARTOON` shows target benefit across interfaces. Calibration evidence: HAC TIL-1H all 105 temps in bounds (1.073–1.603, 0 boundary/near-flat), ECE available only for selected predictors (raw/temp), target calibration worst on `HA_TO_CARTOON`; TIL-1P 480 temps in bounds (0.955–2.559, 0 boundary/near-flat), ECE not persisted.
- **HUST:** TIL-1V unclipped/calibrated results show source additive benefit in all four speed folds; full mean pattern only in `5HZ` (`U_src=+0.0505`, `U_tgt=-0.6192`, `M_tgt=-0.1462`). Time-matched target `[111,135)` preserves `5HZ` additive deterioration (`U_tgt=-0.6380`) but removes mean total multimodal deterioration (`M_tgt=+0.0373`), demonstrating sensitivity to temporal block. HUST source-select temperatures are near-ceiling unstable (30/160 saved temps hit lower bound `T≈0.049787`; target temp-scaled NLL can explode), so raw unclipped NLL is primary and temp scaling is a sensitivity/calibration control. ECE not persisted for HUST.
- **Implication:** Stop at B0; do not treat reliability weighting as necessary or novel without researcher-provided novelty/reference findings and separate approved qualification.

## PB-D-005 — Implementation and official-baseline fidelity classifications

- **Decision:** Document rather than silently fix historical implementation/method issues in B0.
- **Confirmed historical metric issue:** `metrics.py` `EPS=1e-7` clipped NLL caps extreme target loss at 16.1181; TIL-1V introduced unclipped primary and Brier. Historical clipped results preserved; B0 uses unclipped HUST TIL-1V evidence.
- **Historical TIL-1H implementation findings:** `FrozenAdditivePlusResidual` in `models_v2.py` unconditionally freezes `add_cap`, not the source-selected additive comparator (fixed only in versioned `models_v3p.py` with state-invariance tests); `fit_and_predict_til_v2` trained unapproved `mro_adapted` even when excluded (TIL-1P versioned fitter excludes MRO); historical per-epoch checkpoint selection used clipped `per_observation_nll`, while versioned `models_v3p.py` uses unclipped `_unclipped_nll` (explains small R00 differences). Historical artifacts preserved.
- **HAC official MMDG ERM:** Pinned `train_ERM.py`/`dataloader_HAC.py` executed via runtime shim, 3 configs × 20 epochs, strict checkpoint/preflight/eval parity verified; official combined target (test+train) accuracy mean `0.656081`; TIL-compatible target-test-only mean `0.629619`; single-seed default recipe not multi-trial published 68.93%. Distinct from frozen-feature TIL.
- **HUST official MMDG baseline:** `til1c_gate_c.py` used only pinned official `ERM_Model.py::CNN` class in a project 30-epoch loop/split on `HUST_LODO_30HZ`; it did not execute official `train_HUST_EMR.py` recipe/optimizer/random `.mat` split. Classified **partial/architecture-only**, not exact official reproduction. Historical HUST TIL results are project-matched adaptations; official exact HUST recipe remains unestablished.
- **Benchmark limitations preserved:** HAC rotating LODO development domains, approximate recording/group independence, 24-fps timing mismatch (`297/3357` exact 24 fps; `3,053` corrected timing differences), native temporal non-correspondence; HUST source roles same 18 physical recordings, historical target block deviation, 6 target groups, no persisted HUST model states/checkpoints.

## PB-D-006 — Reusable baseline and future qualification protocol

- **Decision:** Create `acmmm/paper_b/B0_REUSABLE_BASELINES.md` inventorying existing publicly tracked modules and read-only private artifacts with paths/sizes/hashes/status/access boundaries; create `acmmm/paper_b/B0_PROBLEM_QUALIFICATION_SPEC.md` as a proposed future protocol (natural shifts, controlled modality degradation, unimodal references, strong source-selected additive pool, calibration controls, evidence matrix for reliability vs calibration/prior/representation/finite-sample). Neither file authorizes execution or new architecture.
- **Protocol defaults:** provisional material effect threshold `0.02` NLL from existing TIL contract and proposed gates are for researcher review/freeze only; no methodology changes were made or implied for historical experiments.
- **B0 stop:** B0 deliverables complete after verification/commit/push; stop and await explicit researcher review/approval. TIL-2 remains blocked; no method development, experimental qualification, downloads, training, rescoring, or sealed access authorized.

---

## PB-D-007 — B1A scope freeze and source-integrity discipline

- **Decision:** Treat B1A as a read-only literature/metadata/evidence audit within caps **0 GPU-hours, ≤4 CPU-core-hours, ≤500 MB additional storage, ≤500 MB source/literature transfer**. No datasets/checkpoints downloaded, no training, no assessment scoring/rescoring, no sealed-partition access, no new architecture implementation, no B1B/B2 launch. Work only in `.work/acmmm-robust-fusion` from verified B0 closeout `f71792d4c15945aea1bb48150238cf63c884e189`; preserve all B0/historical artifacts, decisions, and worktrees.
- **Source discipline:** Use official proceedings/journal/OpenReview/PMLR/CVF/arXiv/journal pages and official repositories; classify every source by integrity (peer-reviewed main/journal, workshop, under review, preprint, metadata-only/uncertain) and code status (official repo SHA snapshot, located/no frozen revision, none located). Record repository HEAD SHAs as access-date snapshots, not archived clones/audits; explicitly state targeted-review non-exhaustiveness, full-text limitations, preprint instability, and OR “multimodal DRO” terminology collision.

## PB-D-008 — Literature and novelty screening outcome

- **Decision:** Record that broad MMDG problem/benchmark space and adaptive/reliability/uncertainty/risk-constrained/calibration/DRO method space are heavily preempted by 2023–2026 work (including CRMT, CML, QMF, CoRiM, HAF, CPSC, SimMLM, ACR, GMF, AdaPCL, AdaPGC, CaRot, READ, MMDG-Bench, ModalBed, imbalance methods, DRO records, etc.). **No defensible conceptual method novelty survives the targeted search**; search is not exhaustive and full-text audit remains required before formal related-work claims. Do not manufacture a gap from terminology absence. Generic “risk-constrained complementary learning” or reliability/uncertainty/DRO fusion cannot be claimed as novel.
- **Deliverables:** `B1A_LITERATURE_REVIEW.md`, `B1A_NOVELTY_MATRIX.md`.

## PB-D-009 — B0 failure-mode audit outcome (no rescoring)

- **Decision:** Audit B0 evidence read-only without rescoring; preserve all values/receipts. Verified 19 config/interface rows span **two development families (HAC, HUST)**; seeds, HAC interfaces R00/R10/R01/R11, HAC LODO configs, and HUST speed folds are not independent families (0 untouched independent confirmation families). SAB 19/19 means; TAD 7/19 means (specific development cells; HC R11 `-0.0019` marginal below provisional `0.02`); TMD 8/19 means; TAD/TMD are non-equivalent (HC R10 TMD without TAD; AC/HUST 5HZ positive interaction offset; HUST time-matched 5HZ keeps TAD `-0.6380` but removes mean TMD to `+0.0373`). Absolute degradation is common for unimodal and fusion models and not fusion-specific. Calibration (HAC TIL-1H ECE/temps; TIL-1P ECE absent; HUST 30/160 temps at lower bound `T≈0.049787`/unstable), representation/interface, missing prior diagnostics, finite-sample/group variability, historical implementation/fidelity issues, and benchmark limitations remain explicit.
- **Causal/generalization boundary:** Modality reliability change is **not established as cause**; no universal negative transfer, additive-only optimality, or method-contribution claim. Historical TIL decisions preserved. Deliverable: `B1A_FAILURE_MODE_AUDIT.md`.

## PB-D-010 — Benchmark feasibility and conditional panel

- **Decision:** Recommend for researcher consideration only a conditional five-family primary panel: **HAC, HUST, CREMA-D, AVE, FakeAVCeleb** — HAC/HUST as existing development/sensitivity anchors (not independent confirmation; HUST official baseline partial/architecture-only; HAC official ERM single-seed/shims/protocol-distinct), and **CREMA-D, AVE, FakeAVCeleb** as three new candidate independent families. **EPIC-KITCHENS-100** deferred as secondary scale-up (~741.2 GiB full, noncommercial, official-vs-MMDG adaptation split/leakage audit needed). All new-family gates (license/DUA, provider manifest size, natural-shift definition, leakage-resistant role/identity/actor/source splits, feature provenance, official fidelity, power/resource freeze) must pass before future scoring; **no new acquisition is authorized**.
- **Unresolved risks:** CREMA-D no single official split/actor leakage/natural-shift weakness; AVE license unconfirmed/YouTube-AudioSet overlap/third-party size unverified; FakeAVCeleb exact payload unverified, DUA/noncommercial terms, 500 identities require identity-disjoint roles; HAC/HUST structural/fidelity limits. Deliverable: `B1A_BENCHMARK_FEASIBILITY.md`.

## PB-D-011 — Prospective B1B protocol proposed (not authorized)

- **Decision:** Document a proposed, freeze-ready but **not authorized** B1B problem-qualification protocol refining B0 spec: target-information taxonomy (source-only DG vs UDA vs TTA vs non-deployable oracle), strong unimodal/additive pools, fixed interaction comparator, source-only selection/calibration, metric set/group-seed uncertainty, natural shifts + paired controlled modality degradation, calibration/prior/representation/finite-sample controls, existing remedy tiers (analysis-only; simple controls; published references only if separately approved; no new architecture in B1B), provisional materiality `δ_U=0.02` NLL from prior TIL contract with non-retroactive threshold/decision rules, dataset-family gates, verification/persistence/stop conditions. No execution, publication of historical ECE gaps filled, or rescoring implied.
- **Boundary:** Protocol is conditional documentation pending researcher novelty/benchmark revision; `TIL-2` remains blocked. Deliverable: `B1A_B1B_PROSPECTIVE_PROTOCOL.md`.

## PB-D-012 — Candidate directions and final B1A decision

- **Decision:** Assess three distinct candidates: **A** prospective multi-family diagnostic qualification of `U/I/M`/additive-vs-total harm (only narrow residual; conditional/not launch without researcher-led benchmark/novelty revision; low method novelty, crowded benchmark space); **B** risk-constrained/certifiable complementary learning (strongly preempted; not recommended; retire/radically reformulate only with genuinely new formal problem); **C** reliability/uncertainty/calibration/DRO-conditioned fusion (strongly preempted and empirically under-supported reliability cause; not recommended; retire unless radically distinct formalization). **Final B1A recommendation (exactly one): `NOVELTY OR BENCHMARK REVISION REQUIRED`.** No direction is justified for immediate B1B/B2.
- **Stop state:** Stop after B1A for researcher review. Exact next task is researcher-led novelty/benchmark revision or retirement decision; no computational work authorized; do not launch B1B/B2 or alter `TIL-2` without explicit written authorization and fresh scoped protocol/receipt. Deliverables: `B1A_CANDIDATE_RESEARCH_DIRECTIONS.md`, `B1A_RESOURCE_PROPOSAL.md`, `B1A_FINAL_REPORT.md`.

## PB-D-013 — B1A verification, resource accounting, and git closeout

- **Verification:** Eight B1A deliverables present/non-empty; local Markdown references/links and trailing-whitespace checks clean; `git diff --check` clean; only public-safe Markdown docs/planning/memory changed (no executable code, data, model states, predictions, tests, or official references changed); no raw/private data, private manifests, sample IDs, predictions, checkpoints, credentials, or private caches staged/committed; no new experiment receipt claimed. Mandatory skills applied: `$source-driven-development` (source/official metadata binding and integrity classification), `$verification-before-completion` (fresh pre-commit checks), `$systematic-debugging` (no experimental failure occurred; verification whitespace issue corrected before commit).
- **Resource actuals:** 0 GPU-hours (cap 0); read-only interactive CPU work far below 4 CPU-core-hours; public-safe Markdown docs/planning well below 500 MB (eight B1A reports 210,889 B ~0.20 MiB; total incremental branch storage ~0.25 MB); no source-repository clones/bulk transfers/dataset/checkpoint downloads; no training/scoring/rescoring; no sealed-partition access; no active jobs; existing private caches read-only/untouched.
- **Git sync:** B1A content milestone commit `f9460910ad6ec065085d2d9da8108d272635a438` pushed to `origin/codex/acmmm-robust-fusion`; remote HEAD verified equal to `f9460910ad6ec065085d2d9da8108d272635a438`. Closeout documentation commit is HEAD on top and verified against `git ls-remote origin refs/heads/codex/acmmm-robust-fusion` after push (local/remote HEAD equality checked). Historical B0 decisions/artifacts and isolated worktrees untouched.
