# A1-Q Final Handoff — HAC Interaction Observability and Transport Qualification (Paper A Interaction Diagnostic Reliability)

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Expected Base HEAD:** `3ca3b50e587ee2b94593a724d6becab763a99b52`  
**Contract Freeze Commits:** `e0f00c9` (initial freeze) + `2805189` (pre-run OR/AND oracle-risk mathematical correction, before formal Q1 execution); final contract SHA-256 `0f5cb04416af2b34a1c07b4c70fd3cc958e3f984978897e85bd994c0636bf2cf` (`paper_a_a1q_qualification_v1`).  
**Status:** **A1-Q COMPLETE — ALL FROZEN QUALIFICATION GATES PASS (with recorded dependency/access blockers).** A1-P remains PASS and its files/receipts are unchanged. **Stop after A1-Q; A1-E execution, TIL-2, dataset/checkpoint acquisition, real-data fitting/scoring, and confirmation unsealing remain blocked.**

## 1. Deliverables (under `acmmm/paper_a/`)

1. `A1Q_REVISED_RESEARCH_CONTRACT.md` — frozen versioned contract covering Q0 safeguards, Q1 fixtures/acceptance, Q2 metadata/access boundaries, Q3 adapter/synthetic qualification, proposed A1-E, logging/replay, and budgets.
2. `A1Q_REFERENCE_PROVENANCE.md` — official PID/LSMI/EMAP/SynIB commits, licenses, files/hashes, setup/reproduction commands, dependencies, qualification outcomes/blockers.
3. `A1Q_ORACLE_DIAGNOSTIC_REPORT.md` — exact discrete Shannon/PID/predictive-risk oracles on OR/AND/XOR/noisy-XOR/additive-logit fixtures, positive-PID-synergy-vs-zero-oracle-advantage counterexample, LSMI bounded official execution, replay, failures.
4. `A1Q_BENCHMARK_ACQUISITION_MANIFEST.md` — CREMA-D-Irony metadata-only qualification with exact HF allowlists/LFS hashes/speaker-disjoint fold rules/donor rules/resource estimates; Hateful Memes official gated access/license route, MMF/SynIB audits, OCR `img` vs `img_clean` discrepancy, blocked manifest.
5. `A1Q_ADAPTER_VERIFICATION_REPORT.md` — Q0 seven safeguards, Q3 deterministic synthetic adapters, fail-closed negative matrix, A1-P independent replay of CREMA/HM stand-ins, complete tests and preserved failure logs.
6. `A1Q_PROPOSED_EVALUATION_FREEZE.md` — proposed (not executed) A1-E evaluation freeze: seeds 0–4, comparator pools, capacity/readouts, raw/calibrated U/I/M, explicit micro/group-macro temperature objectives, matched-support EMAP/variability, PID/LSMI estimand separation, fixed unimodal-error subset definition, group-aware uncertainty, controlled intervention diagnostics, progression/stop rules, blocked pieces.
7. `A1Q_FINAL_HANDOFF.md` — this handoff.

Additive code/tests/receipts (all preserved; A1-P files unchanged):
- Code: `q0_safeguards.py`, `q1_oracle_diagnostics.py`, `q1_independent_replay.py`, `benchmark_adapters.py`, `q3_synthetic_standins.py`, `q2_metadata_audit.py`, `a1q_q0_verification.py`, `a1q_q3_verification.py`.
- Tests: `tests/test_a1q_q0_safeguards.py`, `tests/test_a1q_oracle.py`, `tests/test_a1q_adapters.py`.
- Public receipts: `receipts/A1Q_{Q0,ORACLE,ORACLE_REPLAY,METADATA,Q3}_RECEIPT.json` plus final verification receipt (created after docs; see below).
- External private-only artifacts/logs (never committed): `acmmm-data/paper_a-a1q/{q0_v1,oracle_v1,metadata_v1,q3_v1,logs_v1}`; persistent reference clones `refs/{PID,SynIB}`.

## 2. Verification Results Summary

- **Q0 safeguards (`A1Q_Q0_RECEIPT.json`, SHA `d4b3b7db...26e2c`):** all 7 pass — pre-conversion integer labels; required per-role class coverage; actual changed-feature fraction (independent recomputation matched; effective 10/12=0.8333 on synthetic CC and duplicate-feature no-actual-change classified ineffective); explicit micro/group-macro temperature objectives (independent SciPy recomputation max temp diff `0.0`, objective diff `0.0`); physical confirmation exclusion (dev kept 48/excluded 12; mutation max diff `0.0`); multi-seed EMAP subset identity/variability (independent selector/Jaccard checks pass); versioned failed-log preservation.
- **Q1 oracle qualification (`A1Q_ORACLE_RECEIPT.json` SHA `c37f69f9...15cd`; replay `A1Q_ORACLE_REPLAY_RECEIPT.json` SHA `40c8d615...6257`):** all frozen criteria pass. Independent replay `VERIFIED`: `104` core checks max diff `2.696869e-07` (`tol 1e-6`), identity error `2.2204e-16` (`tol 1e-12`). Key results:
  - OR/AND: PID `R=0.081704`, `U=0.229574`, `S=0.270426` bits; exact oracle additive risk `~2e-12` nats (linearly separable) → `I≈0`, demonstrating positive PID synergy with no positive oracle non-additive predictive advantage.
  - XOR: PID `S=1.0`; oracle `I=0.693147` nats; noisy XOR (0.1): PID `S=0.531004`; oracle `I=0.368064` nats.
  - `ADDITIVE_LOGIT_SYNERGY_BETA4`: PID `S=0.124754` bits; oracle `R_add=R_int=0.391620974` nats, `I=-1.11e-16`; exact counterexample.
  - PID official CVXPY path `BLOCKED_DEPENDENCY` (`cvxpy`,`scs` missing; preserved logs `q1_pid_official_blocked__v0001/2.log`, no installs). LSMI official bounded CPU run `EXECUTED_PASS` with disclosed import-only `hydra` decorator stub: train `(R=0.015110529, U1=0.001351654, U2=0.0, S=0.005254294)`, val `(R=0.0, U1=-0.043992545, U2=-0.026677895, S=0.033419896)`, repeated-seed diff `0.0`, MargKernel replay max diff `2.696869e-07`.
- **Q2 metadata audit (`A1Q_METADATA_RECEIPT.json` SHA `ce25c5db...753c0`):** CREMA-D-Irony HF revision `1d449951...` ODbL, `alpha_0.1/0.5/1.0` 12-file allowlist exact `3,138,874,515 B` (`alpha_1.0` recommended first `1,044,002,283 B`), `alpha_0` splits-only `287,739 B` separate; local SynIB metadata 7,442 clips/91 speakers/7,442 rows; raw train/test share all 91 speakers (warning), 5 official folds speaker-disjoint 63/14/14 with all base classes per role; contradiction map/donor construction audited. HM official route via DrivenData registration + Dataset License Agreement (not accepted); MMF/fine-grained metadata inspected (fine-grained Apache-2.0; MMF head SHA unresolved); SynIB CLIP-ViT-B/16 + DeBERTa-v3-base/`img_clean` vs `img` OCR-leak discrepancy recorded; HM disposition `BLOCKED_ACCESS_ROUTE_METADATA_ONLY`. Zero payload bytes downloaded.
- **Q3 adapters (`A1Q_Q3_RECEIPT.json` SHA `d5201b0b...9814124`):** all synthetic/metadata-only criteria pass. Deterministic CREMA/HM stand-in conversion, group-family disjointness, donor role-closure/contradiction map, class coverage, row identity, duplicates/missingness/nonfinite/OCR/test_unseen failures, physical confirmation exclusion/mutation invariance. Unmodified A1-P independent replay of tiny synthetic adapter records: CREMA `VERIFIED`, `772` core checks max `0.0`, provenance max `2.384e-07`; HM `VERIFIED`, `832` core checks max `0.0`, provenance max `1.192e-07`.
- **Tests:** complete Paper A `29/29` PASS (`11.445s`, log `paper_a_complete_tests__v0001.log`); legacy TIL `99/99` PASS (`262.855s`, log `acmmm_til_legacy_tests__v0001.log`); legacy `acmmm/tests` system-Python run `147 tests/7 errors` solely missing `nibabel` (log `acmmm_legacy_tests__v0001.log` preserved), rerun with existing `venv-nifti/bin/python` (no installs) `164/164` PASS (`14.472s`, log `acmmm_legacy_tests_venv_nifti__v0001.log`). `py_compile` passed for all new files.
- **Preserved failures/repairs:** Q0 formal key typo `q0_formal_verification_failed__v0001.log`; Q1 formal summary bool logging error `q1_oracle_formal_run_failed__v0001.log` (failed private artifacts copied to `oracle_v1/failed_run_v0001/`); Q1 replay MargKernel broadcasting error `q1_oracle_replay_formal_run__v0001.log`; Q2 config key error `q2_metadata_formal_run_failed__v0001.log`; initial Q3 adapter unit failures test-side (coverage-violating mutation & duplicate-clip setup) and system-Python nibabel env errors preserved/recorded. All final logs versioned under external `logs_v1/`; no failures overwritten.

## 3. Resources and Scope Compliance

- **CPU:** formal scripts self CPU: Q0 `3.42s`, Q1 `2.70s`, Q2 `1.94s`, Q3 `3.48s`; tests: Paper A `11.445s`, TIL legacy `262.855s`, legacy acmmm `14.472s` + failed `18.396s`; total measured/elapsed conservative `~0.09–0.15` CPU-core-hours of `4.0` ceiling (single-thread, GPU `0`).
- **Storage/transfer:** external `acmmm-data/paper_a-a1q` apparent `20,773,467 B` (`~20.8 MB`, including ~19.8 MB new PID/SynIB reference source; private artifacts/logs `<1 MB`); reference source transfer `<100 MB`; additional storage far below `500 MB`; zero benchmark payload/checkpoint bytes; zero package installs; zero real-data fitting/scoring; zero literature review; historical `.work/acmmm-mm11`/main/Paper B/ICME untouched.
- **Public/private boundary:** only public-safe aggregate receipts/docs/code/tests committed; private arrays, states, logs, raw metadata stay under external persistent project storage outside Git.

## 4. Blockers / Unresolved Items / Next Action

1. **PID official CVXPY estimator blocked** by absent `cvxpy`/`scs`; no install authorized. Independent exact discrete oracle qualified; request separate approval only if official CVXPY PID execution is scientifically required.
2. **LSMI license status unresolved** (no GitHub license file in pinned clone; repo-attributed only); bounded official execution used disclosed import-only `hydra` stub; confirm license/use terms before any real-data application.
3. **CREMA-D-Irony acquisition not authorized/performed:** metadata/allowlist complete; requires researcher approval, ODbL/CREMA-D terms check, quota/destination, fresh private scope/resource receipt. Recommended first target `alpha_1.0` exact 4-file `1,044,002,283 B`; `alpha_0` splits-only needs separate CREMA-D media if requested.
4. **Hateful Memes access blocked:** DrivenData registration/Dataset License Agreement not accepted; exact gated file allowlist/checksums unresolved; MMF/pinned checkpoint revisions/license review still needed; freeze `img_clean` primary not `img`.
5. **A1-E not executed:** proposed evaluation freeze is ready for researcher review; no seeds/training/scoring/confirmation unsealing occurred; unimodal-error subset/PID-LSMI real-data estimands require explicit approval.
6. **Exact next action:** researcher reviews A1-Q deliverables/receipts, decides whether to approve any benchmark acquisition/access or official PID CVXPY environment, and if proceeding, approves a bounded A1-E contract/manifest before any real-data transfer or execution.

## 5. Branch / Remote

Worktree `.work/acmmm-audit`, branch `codex/acmmm-audit`; contract freeze commits `e0f00c9` and `2805189`; **implementation/qualification milestone `4d416484b9649c8caed915ee8abb6e4564cf56ca` pushed and verified on `origin/codex/acmmm-audit`**; documentation closeout commit follows and exact final remote HEAD is verified after closeout (reported in session handoff/MEMORY). **Stop after A1-Q.**
