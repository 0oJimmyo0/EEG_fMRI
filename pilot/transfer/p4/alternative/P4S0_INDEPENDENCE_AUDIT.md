# P4-S0 — Cross-Project Independence and Exposure Audit

Status: **read-only public-safe committed-documentation audit; no private ACM
MM data, caches, outcomes or sealed manifests opened.** This audit addresses
whether ds006040 v1.0.2 could serve as a fresh independent confirmation cohort
for the ICME/ICML supervision-allocation question. It does not determine
scientific truth or authorize access to ACM MM resources.

## 1. Audit boundary and method

- **Sources allowed:** committed git objects on branch `codex/acmmm-mm11` at
  verified HEAD `8e389b131a54d1b996174d75cfb52b0702a81b1f` (read via read-only
  `git grep`/`git show`), plus the current branch's
  [PROJECT_SCOPE.md](../../../../PROJECT_SCOPE.md) and
  [docs/CROSS_PROJECT_BOUNDARY.md](../../../../docs/CROSS_PROJECT_BOUNDARY.md).
  No file in the ACM worktree was edited, staged, deleted or executed; no
  uncommitted ACM worktree changes were relied on.
- **Explicitly excluded:** private ACM subject-level manifests, raw/derivative
  arrays, feature caches, prediction/outcome files, sealed split lists or any
  file outside committed public-safe documentation. No ACM MM data were
  acquired or processed in P4-S0.
- **Dataset-identity check:** ds006040 v1.0.2 commit
  `70db5b19189043462a46772e814d70d252e8844d` is the same release identified in
  the committed ACM MM registry. Subject labels are public dataset labels; this
  document intentionally reports aggregate counts only and does not copy
  participant identifiers.

## 2. Established exposure in committed ACM MM documentation

The committed ACM MM records inspected (see
[P4S0_SOURCE_MAP.md](P4S0_SOURCE_MAP.md) §4) establish the following:

| Exposure category | Participants (nominal count) | Tasks / runs described in committed docs | Assessment for ICME independence |
|---|---:|---|---|
| Development / qualification acquired earlier (MM-5B-O, MM-5C, NC-0 and related audits) | **8** | ds006040 v1.0.2 active-task GRAD/IMGRAD runs; author-processed `desc-anc0qrsrm` EEG and fMRIPrep MNI BOLD; derived features/behavioral checks described in committed reports | **Previously exposed.** Cannot be described as untouched or naive confirmation participants. |
| Prospective qualification acquired later (MM-5D) | **8** | Additional v1.0.2 active-task GRAD/IMGRAD runs; committed report records one GRAD run excluded for `n_tp=188 != 190`; zero-shot qualification was executed and reported `NEGATIVE` | **Previously exposed.** Pooled with the earlier 8, at least **16/28** released participants have documented cross-project exposure. |
| Sealed / unacquired remainder recorded in committed docs | **12** nominal | Committed MM-5D freeze/report records these participants as sealed/untouched and unacquired on that branch as of the recorded date | **Availability/exposure not established for ICME.** Sealed status is a cross-project reservation; opening or relying on them requires separate explicit authorization and fresh audit. Exact rest-file exposure beyond committed docs is **UNKNOWN** here. |
| Rest runs of any participant | — | Committed ds006040 reports describe active-task GRAD/IMGRAD acquisitions only; no committed ACM report inspected shows rest EO/EC acquisition, rest feature extraction or rest outcomes | **UNKNOWN whether any rest payload was accessed outside committed docs.** Even if rest runs were untouched at file level, participant-level prior exposure still bars claiming exposed participants as fresh untouched confirmation. |

**Key finding:** documented exposure covers **16 of 28** nominal ds006040
participants on a separate ACM MM branch. The remaining **12** are recorded as
sealed in ACM MM committed documentation and are not available to ICME without a
separate authorization and fresh exposure/overlap audit. No committed document
inspected shows exposure of more than 16 participants; undisclosed or private
exposure cannot be excluded and is recorded as **UNKNOWN**, not assumed absent.

## 3. Boundary with the current ACM MM scope

- Current ACM MM scope on `codex/acmmm-mm11` is the separate **Transportable
  Interaction Learning (TIL)** track (TIL-1H active continuation; HAC RGB+Audio
  work), not the ICME supervision-allocation question. Historical ds006040
  active-task investigations on that branch (MM-5B-O/5C/5D/NC-0) are separate
  research scope and their data, caches or outcomes must not be reused as ICME
  evidence or access permission.
- Conversely, ICME P4-S0 must not use ACM MM TIL claims, data or results as
  primary evidence. Shared datasets/foundation models do not transfer research
  claims or evaluation permission ([docs/CROSS_PROJECT_BOUNDARY.md](../../../../docs/CROSS_PROJECT_BOUNDARY.md)).
- NATVIEW remains separately protected: its original P4-B1 blocked verdict and
  P4-R `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY` are preserved; no NATVIEW rerun is
  authorized, and ds006040 does not inherit NATVIEW caps, roles or results.
- NeuroBOLT locked/development data were not accessed; P1–P3/P4-B0 training-role
  caches remain the only discovery evidence. No participant-level overlap
  between ds006040 and NeuroBOLT is documented by public cohort metadata
  (different site/tasks/release); exact subject-level overlap with hidden
  pretraining corpora is not publicly provable and remains **UNKNOWN**.
  CBraMod/LaBraM pretraining-corpus overlap residual documentation from P4-A
  carries forward.

## 4. Consequences for the frozen eligibility gate

The frozen protocol requires **≥20 eligible participants** and **≥10 untouched
evaluation participants** before role assignment or outcome access, with no
imputation, no fabrication and no lowering of thresholds.

1. **Exposed participants cannot be counted as untouched.** The 16 participants
   with documented ACM MM development/prospective-qualification exposure fail the
   "previously unexposed / untouched confirmation" condition if claimed as
   untouched; this audit explicitly does not claim they are untouched.
2. **Sealed participants are not available now.** The 12 nominal sealed
   participants cannot be opened, audited for rest eligibility, or counted as
   eligible under current authorization. Their exposure/eligibility is
   `UNKNOWN`, and they require separate reviewer authorization plus a fresh
   cross-project boundary/exposure approval before any use.
3. **The clean pool cannot meet the gate by nominal counts.** Even if all 28
   released participants technically passed rest eligibility (which is itself
   `UNKNOWN`), only 12 nominal participants are recorded outside established ACM
   exposure, and those 12 are sealed. There is no authorized, verified
   ≥20-eligible / ≥10-untouched-evaluation pool. Allowing exposed participants
   as training-core only would still leave ≤12 nominal untouched candidates for
   evaluation, zero margin for the documented quality attrition, and would need
   explicit reviewer agreement on the independence/estimand claim—not something
   P4-S0 can assume.
4. **Any future ds006040 use requires separate authorization** addressing
   (a) participant-level exposure reconciliation across ACM MM branches,
   (b) disposition of the 12 sealed participants or a different independently
   sourced cohort, (c) explicit statement of which participants, if any, can be
   used for training core versus untouched evaluation, and (d) a fresh
   pre-outcome exposure ledger kept outside Git. Until then ds006040 cannot
   support an independent confirmatory external test.

## 5. Other candidate/independence notes

- **ds003768 (bounded metadata only):** CC0, 33 participants, raw-only sleep/rest
  release; no processed fMRIPrep/ROI derivatives and a README-vs-sidecar
  sampling-rate conflict (5000 vs 250 Hz). It is not a drop-in alternative and
  would require its own preprocessing, protocol, resource and independence
  audit; no acquisition or qualification is authorized here. ACM MM committed
  registry notes mention it as a reserve; that is not ICME permission.
- **NATVIEW:** independently infeasible under frozen gates and previously
  audited; do not rerun. Its NO-GO remains preserved.
- **No claimed untouched participants:** P4-S0 makes no claim that any ds006040
  participant is untouched; exposure for sealed/uninspected files is `UNKNOWN`
  and requires separate authorization.

## 6. Audit conclusion

The cross-project independence gate is **FAILED under current authorization and
documented exposure**: 16/28 released participants are already exposed in
committed ACM MM documentation, and the remaining 12 are sealed/unavailable
with `UNKNOWN` rest exposure. This is independent of the unresolved technical
metadata gaps and is the primary reason for the **NO-GO** recommendation in
[P4S0_SCIENTIFIC_DECISION.md](P4S0_SCIENTIFIC_DECISION.md).
