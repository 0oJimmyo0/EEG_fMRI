# TIL-1H Execution Task Plan — HAC Interaction Observability and Transport Qualification

**Date:** 2026-12-18
**Branch / Worktree:** `codex/acmmm-mm11` / `.work/acmmm-mm11`
**Starting Commit:** `7385ef55a0d906edb81b3931fd26b443a6eafcc6`
**Authorization:** Researcher TIL-1H prompt; budgets: HAC acquisition `<=10,778,069,648` B, additional packages/checkpoints `<=500 MB`, additional persistent storage `<=30 GiB`, aggregate A6000 GPU `<=4` hours. **Amended 2026-12-18 (`D-093`): cumulative CPU-core-hour ceiling `<=48` (was `8`).**

## Task Checklist

- [x] **H0 — Targeted implementation correctness repairs (Gate H0 PASS)**
  - [x] H0.1 corrected synthetic oracles/transport semantics/calibration/executable gates + independent replay + fail-closed tests.
  - [x] H0.2 narrow historical replay closure: frozen temperature bounds, exact unimodal-A logit invariance, group identities + separate group/seed descriptive stats, historical config-count vs revised source-qualified family gates, all verifiable historical gate fields reconciled, versioned receipts (`19,480` checks `1.421e-14`).
  - [x] H0.3 HAC encoder fidelity: actual MMAction paths/diffs, strict checkpoint key/shape reconciliation, frozen eval, primary pooled `2304-D` SlowFast and `256-D` AVENet, finite/determinism assertions, A6000 batch-one Slurm smoke `15425394` PASS.
  - Evidence: `acmmm/til/TIL_1H_H0_CORRECTION_REPORT.md`.
- [x] **H1 — Bounded HAC acquisition and feature extraction (Gate H1 PASS with documented timing/independence limitations)**
  - [x] H1.1 verify pinned revision `799cccce4d335a6ff44654ee7d18220802edefb4`, object sizes/checksums/access/usage, remote archive inventory, quota; resumable download of exact 6 CSVs + 3 zips (`10,778,069,648` B cap); checksum/safe extraction/duplicate/inventory checks; exclude optical-flow members.
  - [x] H1.2 frozen 3 LODO configs; deterministic group-disjoint 70/30 source train/select from official train; official test = source_assess; target official test only = target_assess; identity/duplicate/group/class/modality audits; document recording-independence limits; report HAC as development qualification not untouched final benchmark.
  - [x] H1.3 reuse official `dataloader_HAC.py` / `train_ERM.py` / SlowFast config; verify audio/video/both preprocessing parity; bounded real-recording source_train smoke; extract each unique clip once with primary frozen `2304-D` RGB + `256-D` audio; persist manifests/checksums/failures; no silent drops/zero substitution; no temporal architecture.
  - Evidence: `acmmm/til/TIL_1H_ACQUISITION_RECEIPT.md`, `acmmm/til/TIL_1H_FEATURE_FIDELITY_REPORT.md`; Gate H1 before training.
- [x] **H2 — Baseline qualification and prospective protocol freeze (H2.1 COMPLETE; H2.2 audit COMPLETE; H2.3 faithful official single-seed 3-config ERM baseline COMPLETE — GATE H2 PASS, D-094)**
  - [x] H2.1 freeze manifests/splits/groups/revisions/checkpoint digests/model families/5 seeds `0..4`/selection/metrics/calibration/interventions/gates/ceilings; reuse TIL-v2 implementation; source_train-only normalization; source_select-only selection.
  - [x] H2.2 (audit + runtime estimate + reference performance)
  - [x] H2.3 official single-seed 20-epoch ERM baseline executed/verified all 3 LODO configs under amended CPU ceiling (`tqdm` compatibility package added) inspect/verify official pinned RGB+Audio ERM positive control recipe/initialization/optimizer/epochs/preprocessing/evaluation and reference performance; separate protocol from frozen-feature TIL; estimate full official runtime before launch; stop and report if exceeds GPU budget.
  - Evidence: `acmmm/til/TIL_1H_PRE_SCORE_PROTOCOL_FREEZE.md`, `acmmm/til/TIL_1H_BASELINE_QUALIFICATION_REPORT.md`; Gate H2 before assessment scoring.
- [ ] **H3 — HAC interaction observability qualification (IN PROGRESS — pre-score verification PASS 105 checks; H3/H4 runner and independent replay implemented; executing) — Interaction observability qualification** (primary criterion; `U/I/M`, functional non-additivity EMAP on identical subsets, dependence interventions with donor receipts, prospective HAC gates `>=0.02`, `>=4/5` seeds, `>=60%` source groups, EMAP `>=0.02`, temp-scaled positive; report all 3 LODO; group-vs-seed variation; unresolved if physical independence not established).
- [ ] **H4 (NOT STARTED — stopped at H2 resource gate) — Interaction transport assessment** (fixed source predictors on target; `U,I,M,L_I`; marginal/calibration/class error/group diff/EMAP/intervention; material loss `L_I>=0.02` only for source-qualified; stable control; no target refit; report `TIL_1H_INTERACTION_RESULTS.md`).
- [ ] **H5 (NOT STARTED — stopped at H2 resource gate) — Independent verification and final decision** (private artifacts under external root; zero-shared-import replay float64; fail-closed negative tests; run `python -m unittest discover -s acmmm/til/tests -v` and `acmmm/tests`; final reports `TIL_1H_INDEPENDENT_VERIFICATION_REPORT.md`, `TIL_1H_FINAL_REPORT.md`; return one decision; do not start TIL-2).

## Immediate Execution Order
H0 verified and committed; next H1.1 pre-transfer checks -> H1 acquisition/extraction -> Gate H1 -> H2 freeze/baseline qualification -> Gate H2 -> H3/H4 assessment -> H5 replay/negative tests/final reports. Stop on mandatory gate failure, methodological change, resource amendment need, or completion.
