# P5-A — ds006040 External-Role, Independence and Conditional-Design Feasibility

Status: **proposal-only cross-project role feasibility audit; P4-S0 NO-GO
preserved under current authorization.** No ds006040 payloads were acquired or
opened; no ACM MM private data/cache/outcome/sealed manifest was opened; the
12 sealed ds006040 participants were not released, inspected or accessed. This
document proposes a conditional design only and does not authorize acquisition
or execution. Read-only ACM MM committed documentation at branch
`codex/acmmm-mm11` HEAD `8e389b131a54d1b996174d75cfb52b0702a81b1f` was used;
no ACM worktree file was modified.

## 1. Four distinct independence questions

| Dimension | Audit finding | Consequence for a future ds006040 external test |
|---|---|---|
| **A. Independence from NeuroBOLT discovery participants/cohort** | ds006040 is a separate SKKU/IBS cohort/release (v1.0.2, commit `70db5b19189043462a46772e814d70d252e8844d`); no participant overlap with NeuroBOLT is documented (different site/tasks/release). Exact overlap with hidden pretraining corpora is not publicly provable from model cards; residual UNKNOWN carried from P4-A | Cohort-level independence from NeuroBOLT discovery is plausible/documented; pretraining-sample overlap residual remains UNKNOWN and is not a causal pretraining claim |
| **B. Absence of prior ICME allocation outcomes** | No prior ICME experiment has used ds006040; P4-S0 was metadata/source-only and acquired no payloads. All committed ICME docs/results use NeuroBOLT training caches; P4-B1/P4-R used NATVIEW | ds006040 has no known prior ICME outcome exposure; only committed-record audit can establish this, not omniscient proof. Still does not release ACM sealed roles or remove ACM exposure |
| **C. Prior unrelated ACM MM active-task participant exposure** | Read-only committed ACM MM docs establish 16/28 released participants used on that branch: 8 active-task GRAD/IMGRAD development participants + 8 active-task prospective-qualification participants. Those participants are **previously exposed** at participant level (active-task feature/model/evaluation exposure), even though P4-S0 found no committed ACM report of rest EO/EC acquisition | Exposed participants cannot be claimed untouched/naive confirmation. If a future cross-project design explicitly uses 10 of them as **training-core only** with full disclosure and no ACM weights/outcomes reuse, that is a different role than untouched evaluation; it requires separate reviewer/ACM governance authorization and cannot be described as an untouched cohort |
| **D. Cross-project sealed-role restrictions** | Committed ACM MM docs record the remaining 12 participants as sealed/unacquired/untouched and list them under prohibited-access evaluation resources; current policy preserves sealed splits. P4-S0 audit could not inspect private/sealed manifests and records their exact rest exposure as UNKNOWN | ICME cannot unseal, inspect or use the 12 sealed participants without explicit cross-project release/authorization plus fresh exposure audit. P4-S0 NO-GO remains under current authorization |

**P4-S0 verification limitation carried forward:** `pilot/transfer/p4/alternative/p4s0_verify.py`
checks documentation consistency, hardcoded arithmetic constants, links,
privacy/signed-URL scans and stop records; it does **not** independently fetch
or verify the provider manifest, source truth or actual technical eligibility.
Any future acquisition needs independent source-level and empirical validation
(structural/technical checks listed in
[P5A_VERIFICATION_REPORT.md](P5A_VERIFICATION_REPORT.md) §5).

## 2. Does committed ACM documentation establish a continuing scientific need for the 12 sealed participants?

**Finding: no committed, active ACM MM scientific need for the 12 sealed
ds006040 participants is established in the inspected committed docs.**

- The historical ds006040 ACM MM investigations ended in **NO-GO/NEGATIVE**
  decisions: pooled NeuroPlatonic `NO-GO` (D-071), prospective task-conditioned
  qualification `NEGATIVE` (D-081; all four gates failed on the 8 previously
  untouched qualification participants), and subsequent TIL-0/TIL-1 work did
  not propose opening the remaining 12. `TIL_0A_HISTORICAL_EVIDENCE_AND_ASSET_LEDGER.md`
  lists the 12 sealed participants alongside other prohibited-access sealed
  resources; `TIL_0B_DATASET_FEASIBILITY_MATRIX.md` only proposed an
  immediate smoke test on the **8 dev-only** participants.
- The current committed ACM MM active scope is **TIL-1H** on the **HAC
  RGB+Audio** benchmark (D-086–D-093; H2.2/H2.3 work; TIL-2 blocked). No
  committed active TIL-1H protocol/decision/plan inspected uses ds006040 or
  the 12 sealed participants; D-081's mandatory stop says do not open them and
  await researcher direction. `MEMORY.md` and `TIL_1H_TASK_PLAN.md` point only
  to HAC data/caches.
- **Caveat:** absence of committed scientific need is not a release, waiver or
  statement that ACM MM may never use them in an uncommitted future plan.
  Active repository policy preserves sealed splits; any release to ICME would
  require an explicit researcher/ACM MM owner decision, an updated cross-project
  boundary, and a fresh exposure/role audit. P5-A does not touch them.

## 3. Conditional external design (proposal only; no access/execution)

If (and only if) a future explicit authorization releases the 12 sealed
participants under a bounded cross-project agreement and approves P4-S0 Q0/Q1
technical qualification resources, the following conditional design could be
considered. It preserves the central question, all frozen thresholds, and
P4-S0's technical gates; it does not lift the current NO-GO.

- **Dataset/condition:** ds006040 v1.0.2, pinned commit
  `70db5b19189043462a46772e814d70d252e8844d`, CC0; primary fixed **EOON**
  eyes-open rest Scan ON paired with `EO` BOLD (no outcome-based condition
  switching; ECON requires separate versioned amendment). Use the P4-S0
  proposed compatibility contract: native TR 2.0 s; author-processed
  `desc-anc0qrsrm` 5000-Hz derivative; fixed standard 10–20 19-channel
  canonical order; fresh frozen 19-channel band-power/CBraMod/LaBraM features;
  **matched NeuroBOLT discovery bridge mandatory before external outcome
  scoring** even with contiguous support; B_ext=360, N=3 120 frames/N=9 40
  frames contiguous support, 12-block BIBD, Arm A selected-alpha primary,
  Arm C-fixed `rho=0.01` control (absolute df 3.6 at B360 vs 14.4 at B1440),
  common-reference NMSE, unchanged P4 confirmatory criterion
  (`I<0`, `|I|≥0.01`, ≥75% negative participants, conditional evaluation
  bootstrap 95% CI upper<0).
- **Roles (fixed by prior exposure, not outcome):**
  - **Training-core:** exactly **10 eligible participants selected from the 16
    previously exposed participants**. If >10 exposed participants pass
    pre-outcome technical qualification, select 10 by a predeclared
    metadata-only deterministic rule (fixed seed/sorted keys; no performance,
    outcome or rest-target selection). If <10 exposed participants qualify,
    stop/review; do not backfill evaluation with exposed data or change values.
  - **Untouched evaluation:** **at least 10 eligible participants from the 12
    previously sealed participants** (up to all 12 if eligible). All 12 sealed
    participants are candidates; require ≥10 eligible after P4-S0 technical
    gates. If fewer than 10 sealed participants qualify, stop/review; do not
    substitute exposed participants into evaluation or lower the gate.
  - **Disjointness/isolation:** training-core and evaluation disjoint; evaluation
    targets never enter scaling, inner selection, alpha/complexity mapping,
    matched-bridge fitting, common-reference variance or feature/run/QCs
    choices. Roles frozen before any outcome access; no ACM weights/results,
    active-task features/outcomes or hyperparameters transferred; only fresh
    ds006040 rest data processed under the frozen new protocol. Qualified
    evaluation participants could be 10–12; training-core remains 10. Total
    eligible must be ≥20 under the frozen P4 gate.
- **Balanced allocation:** with 10 training-core participants, form 10
  leave-one-core-out nine-participant training universes (as in P4-R/P4-S0
  proposed design); within each universe map the 12-block AG(2,3) BIBD to the
  9 participants for N=3 and use all 9 for N=9; 12 draws; centered contiguous
  120-frame support per participant from the longest valid scan; B_ext=360,
  N=3 120 / N=9 40 frames; ROI/participant macro, training-only 9-participant
  variance reference; identical selected-alpha/fixed-complexity controls and
  secondary families as frozen in P4-S0 protocol.

## 4. Selection-bias, attrition and evaluation-isolation assessment

- **Nonrandom exposure partition:** committed ACM MM docs show the 8
  development and 8 qualification participants were chosen by deterministic
  batches/task-specific IDs (e.g. the MM-5D preflight records the 8
  qualification participants as deterministic ascending IDs; the 8 development
  cohort was expanded deterministically in MM-5B-O/5C), while the remaining 12
  were kept sealed in release ID order. This is **not randomized or stratified
  sampling** by demographics, acquisition order/quality, or rest performance.
  No quality-based participant exclusion at cohort-assignment level is
  documented in committed docs, and no outcome-based selection is documented;
  however sequential ID/order selection can correlate with acquisition order
  and unobserved characteristics. If any private/earlier quality-based
  selection occurred outside committed docs, it would add bias that cannot be
  audited here; exact participant-level private selection remains UNKNOWN.
- **Consequences:** the 16 exposed training pool and 12 sealed evaluation pool
  cannot be assumed exchangeable/representative. Training vs evaluation
  differences may reflect acquisition/quality/ID-order factors; do not claim
  randomized roles, population representativeness, or external-cohort
  generalizability without acknowledging this fixed nonrandom split. Pre-outcome
  metadata/quality comparability summaries and sensitivity analyses are
  required; a within-scaled interaction on sealed participants is still
  vulnerable to train-pool quality/selection bias and should be interpreted
  conditionally.
- **Technical attrition tolerance is tight:** for ≥10 untouched evaluation
  participants from 12 sealed candidates, **at most 2 sealed participants may
  fail/attrit** any technical gate (rest montage, triggers/volume parity,
  dummy provenance, strict edges, ≥120 contiguous frames, BOLD/DiFuMo target,
  finite/QA). P4-S0 documented unknown rest eligibility, paper/README quality
  exclusions and source discrepancies; even three failures forces stop.
  Training-core needs 10 from 16 exposed, tolerating at most 6 failures; if
  exposed attrition is worse or concentrated in nonrandom quality groups,
  stop/review. Exposed participants were also exposed via active-task ACM
  processing and may have technical flags (e.g. NaN-window/run-level
  exclusions in committed reports), though their rest eligibility is unknown;
  no rest outcome may guide core selection.
- **Evaluation isolation:** sealed evaluation candidates must remain untouched
  before qualification/role freeze; offline technical extraction on evaluation
  participants is allowed only under a separate authorized qualification plan
  with evaluation targets excluded from all fitting/selection/reference
  computations. Public results aggregate only; per-participant exposures/roles
  stay private. Any release/access of sealed participants must be audited and
  documented before use.
- **Required authorizations (not granted here):** (1) explicit researcher and
  ACM MM owner cross-project release/waiver for 12 sealed participants;
  (2) updated `CURRENT_STAGE.md` and
  `docs/CROSS_PROJECT_BOUNDARY.md` recording role split/independence limits;
  (3) fresh independent provider-manifest/source verification and bounded
  Q0/Q1 technical qualification authorization; (4) fresh role/exposure ledger
  and qualified ≥20 eligible/≥10 untouched-evaluation result; (5) matched
  19-channel NeuroBOLT discovery bridge and all P4-S0 gates before any external
  outcome scoring; (6) fresh resource caps, readiness/postverify receipts and
  stop rules. Until all exist, **P4-S0 NO-GO remains in force and no ds006040
  access is authorized**.
