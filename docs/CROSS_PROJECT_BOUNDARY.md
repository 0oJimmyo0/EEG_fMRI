# Cross-Project Boundary — ICME/ICML vs ACM MM

Status: R0 consolidation, read-only inspection of ACM MM. This document
records the distinction between the current ICME/ICML direction on
`codex/t0-transfer` and the actual current ACM MM scope on `codex/acmmm-mm11`.
Shared datasets, utilities and foundation models do **not** imply identical
scientific contributions.

## 1. Current ICME/ICML direction (this branch)

**Working title:** *More Subjects or More Samples? Representation-Dependent
Supervision Allocation for EEG-to-fMRI Prediction*.

**Primary question:** At a fixed total paired-supervision budget, how does
distributing supervision across more participants versus more observations per
participant change the relative predictive utility of conventional EEG
features and pretrained EEG foundation-model representations?

**Primary contribution / target:** representation-dependent supervision
allocation, participant diversity versus within-participant supervision,
interaction with downstream readout regularization/effective complexity, and
controlled independent-cohort validation if technically feasible. **Primary
evaluation:** common-reference NMSE and the prespecified
representation-by-allocation interaction. **Primary evidence:** P1–P3 and
P4-B0. **Excluded as primary contributions here:** Platonic representation
alignment, modality complementarity, cross-modal dependence intervention,
multimodal fusion architecture, and multimodal domain generalization.

## 2. Actual current ACM MM scope (read-only from `codex/acmmm-mm11`)

Inspected branch `codex/acmmm-mm11` worktree `.work/acmmm-mm11` at verified
committed HEAD `8e389b131a54d1b996174d75cfb52b0702a81b1f`
(`docs(til): record authorized CPU resource amendment`, D-093). Concurrent
local modifications/untracked files present in that active worktree were not
relied on or modified. Latest committed scope documents are
`acmmm/planning/TIL_1H_TASK_PLAN.md`,
`acmmm/planning/DECISION_LOG.md` (D-086–D-093),
`acmmm/til/TIL_1R_REVISED_MATHEMATICAL_CONTRACT.md`,
`acmmm/til/TIL_1H_PRE_SCORE_PROTOCOL_FREEZE.md` and
`acmmm/til/TIL_1H_BASELINE_QUALIFICATION_REPORT.md`.

**Current direction — Transportable Interaction Learning (TIL), TIL-1H active
continuation:** study whether multimodal **interaction/dependence** utilities
and their transport/generalization can be qualified across datasets/domains.
Under the v2 contract (`TIL_1R_REVISED_MATHEMATICAL_CONTRACT.md`), for
source-selected predictors the track decomposes
`U_e = R_e(f_uni) − R_e(f_add)` (additive fusion benefit),
`I_e = R_e(f_add) − R_e(f_int)` (incremental interaction benefit),
`M_e = R_e(f_uni) − R_e(f_int)` with `M_e = U_e + I_e`, and interaction
transport loss `L_I = I_source_assess − I_target_assess`; primary risk is
stable unclipped group-macro NLL, with multimodal interaction/EMAP and
dependence-intervention diagnostics (source-only selection, target risk
assessment, no target refit). The current stage is **TIL-1H** on the
Human-Animal-Cartoon (HAC) RGB+Audio benchmark (SlowFast/AVENet frozen
features; 3 leave-one-domain-out configs; seven approved model families;
five seeds; Gate H0/H1 passed; H2.1 protocol freeze and H2.2 official RGB+Audio
ERM recipe/throughput audit complete). D-093 amended cumulative TIL-1H CPU
ceiling from 8 to 48 core-hours; the recorded next ACM MM step is the faithful
single-seed official-recipe ERM baseline for the three LODO configs, then
H3–H5; **TIL-2 remains blocked**. Earlier NeuroPlatonic/task-conditioned
directions are preserved historically on that branch (e.g., D-071/D-078
`NO-GO`, D-081 negative prospective test, TIL-1-V/D-088 revision), not active
ICME claims. Do not infer ACM MM scope from this branch's older
`pilot/ACMMM_POSITIONING.md` or root README historical text.

## 3. Explicit distinction matrix

| Dimension | ICME/ICML working track (`codex/t0-transfer`) | ACM MM current track (`codex/acmmm-mm11`, TIL) |
|---|---|---|
| Core question | Supervision allocation across participant diversity vs observations per participant at fixed paired budget; representation-dependent prediction utility | Multimodal interaction/dependence benefit and its transport/generalization across domains/datasets under frozen-feature and official baselines |
| Primary outcome | Common-reference EEG-to-BOLD ROI NMSE and representation-by-allocation interaction `I` | Unclipped group-macro NLL risk decomposition `U_e`, `I_e`, `M_e`, interaction transport loss `L_I`; EMAP/dependence-intervention diagnostics |
| Modalities/task | EEG-to-fMRI continuous ROI prediction on simultaneous resting-state paired data | Multimodal interaction learning (current HAC video+audio; earlier qualified HUST/MMSA/MOSI historical), interaction observability/transport |
| Method/evidence hook | Band-power Ridge vs frozen pooled pretrained CBraMod, random CBraMod/LaBraM controls; P1–P3 and B360 bridge | Source-selected `unimodal/additive/interaction/frozen residual` predictor pools, interaction-transport gates, HAC official/frozen qualification |
| Current status | P1–P3/P4-B0 verified discovery evidence; P4-B1 blocked; P4-R complete infeasible; P4-S0 proposed not authorized | TIL-1H active, H2.3 official ERM baseline next in its own branch; H3–H5 not started; TIL-2 blocked |
| Prohibited cross-use | ACM MM must not reuse ICME primary prediction results as its contribution; no ACM MM data/results or sealed splits used for ICME selection | ICME must not use ACM MM TIL multimodal-interaction/generalization claims, data, or results as primary ICME evidence; no shared-result transfer |

## 4. Dataset exposure and evaluation-isolation requirements

- **NeuroBOLT (ICME/ICML):** P1–P3/P4-B0 use existing verified training-role
  caches only (12 participants/15 scans); five development participants and
  five locked-test participants/eight scans remain protected. No locked or
  development data access is authorized currently. ACM MM is not authorized to
  treat NeuroBOLT prediction results as its own contribution.
- **NATVIEW:** ICME P4-B1 acquired 40 rest sessions/22 participants privately
  under `.work/runs/p4-external-validation/` for closed pre-outcome
  qualification; P4-R declared NATVIEW infeasible under tested gates. ACM MM
  previously inspected/acquired separate NATVIEW development material under
  its own expired/bounded scopes on its branch; that exposure does not grant
  ICME access, and NATVIEW cannot be treated as fresh/untouched for a new
  protocol without a new exposure audit and separate authorization.
- **ds006040:** ACM MM has used separate development/qualification subsets on
  its branch (MM-5B-O/5C/5D) and records the remaining subjects sealed there;
  ACM MM private caches/results and exact per-subject exposure lists are not
  visible or reusable here. ICME P4-S0 names ds006040 only as a proposed
  candidate requiring separate authorization; any future use must perform a
  fresh cross-project exposure/overlap audit, avoid claiming previously
  exposed subjects as untouched confirmation, and never open ACM MM sealed
  splits without explicit approval.
- **ACM MM datasets (HAC/MOSI/HUST/MMSA/CineBrain etc.):** outside ICME/ICML
  authorization; do not access, transfer, process or evaluate them here.
- **Evaluation isolation:** every project must freeze its own splits/roles and
  evaluate once only under explicit authorization. Shared foundation models
  (CBraMod/LaBraM/etc.), feature utilities, audit tools and infrastructure do
  not establish independent evidence or allow cross-branch claim reuse.
- **Operational isolation:** work only in the authorized worktree/branch; never
  modify the other worktree, shared environments, active jobs or private
  caches; keep private data, IDs, predictions, manifests and credentials out
  of Git. Any publication-overlap question must be resolved by an explicit
  claim/evidence comparison before submission, not by renaming a shared method.
