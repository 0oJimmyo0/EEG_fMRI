# A1-P Final Handoff — Paper A Diagnostic Implementation Preparation

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Verified Base HEAD:** `b49317d9fe384911a5b49afcc2709d398ed4f705`  
**Frozen Contract Commit:** `46fc8e9870b732efedc121ba70085e090b0e2fde` (`A1P_DIAGNOSTIC_CONTRACT.md`, SHA-256 `0db41d36939380b22bb1e24fa319d3ba95436ab9d062873fdaa57156b9e7edc4`)  
**Status:** **A1-P COMPLETE — PASS.** Historical results/decisions preserved. **Stop after A1-P; no A1-Q, A1-E, TIL-2, acquisition, training, rescoring, or sealed access.**

## 1. Deliverables

Under `acmmm/paper_a/`:

1. `A1P_DIAGNOSTIC_CONTRACT.md` — versioned `paper_a_a1p_diagnostic_v1` frozen before execution: stable group-macro NLL, source-only selection, raw/calibrated U/I/M, matched EMAP sample support, independent EMAP projection replay, donor validity/changed-fraction/eligible-singleton/ineffective rules, development vs prospective confirmation roles, explicit model-dependent utility vs information-theoretic synergy boundary, frozen synthetic criteria S1–S10.
2. `A1P_IMPLEMENTATION_REPORT.md` — reused verified TIL components, adapter API, exact implementation and provenance.
3. `A1P_SYNTHETIC_VERIFICATION_REPORT.md` — frozen synthetic acceptance results S1–S8, replay details, fail-closed tests, initial failure record, resource accounting.
4. `A1P_BENCHMARK_ADAPTER_SPEC.md` — common adapter interface + candidate requirements for Hateful Memes, FakeAVCeleb, MUStARD backup; candidates only, no acquisition or positive-control claim.
5. `A1P_FINAL_HANDOFF.md` — this handoff.

Reusable code/tests/receipts:

- `acmmm/paper_a/adapter.py` (SHA `125dcfd5...`, thin orchestration over verified `models_v3p`, official EMAP/subset helpers, interventions/donor verification; no new architecture).
- `acmmm/paper_a/independent_replay.py` (SHA `18d3cf47...`; zero production imports; independent metrics, selection, calibration, decompositions, donor interventions, all-fold forward provenance, and independent EMAP projection).
- `acmmm/paper_a/synthetic_verification.py` (SHA `e966f7ec...`; reuses corrected TIL-1H/TIL-1P fixtures unchanged).
- `acmmm/paper_a/tests/test_a1p_diagnostic.py` (SHA `501e2952...`; 16 passing tests).
- Public-safe aggregate receipts:
  - `acmmm/paper_a/receipts/A1P_SYNTHETIC_RECEIPT.json` (SHA `dc5dcd77...`, S1–S8 all pass).
  - `acmmm/paper_a/receipts/A1P_REPLAY_RECEIPT.json` (SHA `2f548691...`, `VERIFIED`).
  - `acmmm/paper_a/receipts/A1P_FINAL_VERIFICATION_RECEIPT.json` (SHA `fef07635...`, combined PASS summary).
- Private synthetic artifacts only outside Git: `acmmm-data/paper_a-a1p/synthetic_v1/` (`15.774 MiB`, 11 model state files, predictions NPZ, results JSON, logs/receipts). No private data/predictions/states committed.

## 2. Verification Summary

- **Frozen synthetic verification:** all `S1–S8` pass. Key results:
  - additive-only `U_dev=+0.081537`, `U_conf=+0.076835`, mean `|I_dev|=0.014030`, `|I_conf|=0.008404`;
  - TIL-1H additive seed 0: `U_dev=+0.258481`, `|I_dev|=0.005109`;
  - interaction-positive: mean `I_dev=+0.288415`, `I_conf=+0.246584`, all seeds positive;
  - interaction-destroying compression: oracle max `|I|=1.110e-16`, oracle U equal full `1.147e-12`; learned mean `|I_dev|=0.010444`, `|I_conf|=0.010519`, U preserved (`+0.058220/+0.053165`);
  - readout-underfit: oracle full `I_dev=0.119328`, underfit mean `|I_dev|=0.011621`, `|I_conf|=0.018194`, standard full mean `I_dev=+0.151354`, standard−underfit `+0.147491`;
  - calibration: TIL-1H pure-label-shift fixture all 7 gates true; `32/32` adapter calibration gates true;
  - ineffective control: all strata singleton, `changed_pair_count=0`, `changed_pair_fraction=0.0`, `effective=False`, `status="ineffective_control"`, all prediction diffs `0.0`.
- **Independent replay (`ACMMM` no production imports):** `VERIFIED`, `11` records; `14,398` core checks `max_abs_diff_core=0.0` (`tol 1e-6`); `693` provenance checks `max_abs_diff_provenance=9.5367e-07` (`tol 1e-4`), including all-fold/seed model forward provenance and `33` independent EMAP projections from saved weights/features; `208` gate checks; `all_gates_passed=True`.
- **Tests:** `acmmm/paper_a/tests` `16/16` pass (`9.734s`, exit `0`), covering all required fail-closed categories (incorrect NLL, role/group leakage, assessment-informed fitting/selection, invalid donor permutations, identity-only interventions, nonfinite logits, incorrect EMAP subset identity, incorrect comparator selection, corrupted replay receipts), clean replay, and AST no-production-import check.
- **Initial test failures documented:** first test run had 4 failures + 1 error (test-side only: wrong inline NLL target assignment; infeasible tiny hidden width for 5% capacity target; test mutations hitting earlier state/hash checks). Tests fixed to isolate intended branches; no production adapter/replay/threshold change after frozen contract or passing synthetic run. Initial failed raw log overwritten by passing rerun; exact summaries recorded in implementation/synthetic reports.

## 3. Resources and Scope

- **CPU:** measured `56.42 CPU-s = 0.01567 CPU-core-hours` (synthetic 26.31 + replay 7.31 + passing tests 11.87 + failed test run 10.93), conservative upper `<=0.03` of `2.0` CPU-core-hour ceiling.
- **GPU:** `0` hours (0 GPU sessions).
- **Storage:** private synthetic namespace `16,540,432` B (`15.774 MiB`, 17 files) + public `acmmm/paper_a` additions well below `200 MB` ceiling (final bytes recorded in ledger/verification receipt; no historical deletions).
- **Transfers/downloads:** `0` dataset bytes, `0` checkpoints, `0` package installs; `0` real-data training/rescoring/sealed access/literature review; historical `.work/acmmm-mm11` untouched.

## 4. Unresolved Issues / Next Steps (Require Researcher Approval)

- No real benchmark adapter is implemented; `A1P_BENCHMARK_ADAPTER_SPEC.md` defines requirements only. Hateful Memes, FakeAVCeleb, and MUStARD remain candidates, not approved acquisitions or established positive controls.
- Official EMAP file remains an external hash-pinned reference under `acmmm-data/til-refs`; preserve exact SHA or revise contract if packaging changes.
- Residual predictor total capacity remains intentionally non-parity (inherited verified readout design); report trainable/total counts in future real evaluations.
- Next stage requires researcher-supplied official repositories, exact versions/task definitions, license/access terms, and explicit approval for A1-Q/A1-E. **Do not start A1-Q or A1-E, acquire datasets/checkpoints, or score real data without approval. Stop after A1-P.**

## 5. Branch / Remote

- Worktree `.work/acmmm-audit`, branch `codex/acmmm-audit`, base `b49317d9fe384911a5b49afcc2709d398ed4f705`; contract freeze commit `46fc8e9870b732efedc121ba70085e090b0e2fde` pushed to `origin/codex/acmmm-audit`.
- A1-P implementation/verification milestone commit: `f9b1471f257d5fbe9e05e80ce9ed1d525e08bb69` pushed and verified on `origin/codex/acmmm-audit`; documentation closeout commit follows and exact final remote HEAD is reported in `MEMORY.md`/session handoff (verify `git rev-parse HEAD`/`origin/codex/acmmm-audit`).
