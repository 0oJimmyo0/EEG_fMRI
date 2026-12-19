# A1-E0 Independent Verification and Replay Report

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Status:** **VERIFIED.** Independent replay (`a1e0_independent_replay.py`, zero production `acmmm` imports) passed all five E0 stages with `341` value/provenance checks and maximum absolute difference `1.1102230246251565e-16` (tolerance `1e-4`); complete Paper A tests `35/35`, legacy `acmmm/tests` `164/164`, legacy TIL tests `99/99` passed. Preserved failed replay logs document replay-script issues only; no production artifact was altered to force replay agreement.

## 1. Independent Replay Scope and Evidence

- **Replay script:** `acmmm/paper_a/a1e0_independent_replay.py` SHA-256 `0b32601c13d585effffb245f2cd8d83c5e250943de44d73f311a0c1544b022ad`; AST test enforces no `acmmm` imports. Uses independent implementations of MI/PID component formulas, graph connected components, metadata/donor checks, file hashing, and official model forward re-execution.
- **Public receipt:** `acmmm/paper_a/receipts/A1E0_INDEPENDENT_REPLAY_RECEIPT.json` SHA-256 `366de7c7698104a5ce3beeea6c617960fcf60281d3e345c6f266646ddfba13e2` (`schema_version=paper_a_a1e0_independent_replay_receipt_v1`, `status=VERIFIED`, `n_value_checks=341`, `max_abs_diff=1.1102230246251565e-16`, `all_stages_passed=true`). Formal log `a1e0_independent_replay_formal_run__v0002.log` (v0001 superseded after donor receipt regeneration; preserved).
- **Source receipt hashes verified inside replay:** acquisition `aab91181...`, PID `cf0a14ed...`, LSMI `2d88ec1d...`, donor `012faf47...`, backbone `6c4bc80c...`; contract SHA `0f5cb044...bf2cf`. Elapsed replay `5.89 s` (`v0002` log), GPU `0`.

### Stage results

1. **Acquisition:** preflight and private acquisition receipt SHA-256 match public hashes; provider revision `1d449951...`; ODbL public non-gated license basis recorded; exactly 3 allowlisted files present with exact provider byte sizes/LFS SHA-256 summing `883,918,196 B` (cap `883,918,196`); destination contains no test parquet or other alpha config; test/confirmation/HM exclusions true; preflight bound clean `7d40dd40...` HEAD.
2. **PID qualification:** independently reconstructed fixtures and probabilities; recomputed official implemented objective `sum_y rel_entr(Q_y, mean_y Q_y)` from public Q arrays matched stored objectives within `5.55e-17`; constraints residual max `7.25e-10`; components recomputed from Q by independent MI formulas matched stored bits within `1.11e-16`; explicit ECOS/CLARABEL optimal and objective diffs verified; independent SciPy check verified; A1-Q oracle discrepancy verified against preserved `A1Q_ORACLE_RECEIPT.json` (max diff `0.229573961458` bits on OR/AND; `0.13547994` on ADDITIVE; XOR/noisy within `1e-9`). Confirms discrepancy is reported, not repaired.
3. **LSMI qualification:** all 30 runs' saved pointwise official arrays (`I_X1Y`, `I_X2Y`, `I_X12Y`, `H_X1`, `H_X2`) finite; independent pointwise RUS/component recomputation matched every stored estimate within `0.0`; sum identity error `0.0`; negative component count `17` matched; determinism `0.0`; convergence conditions verified for all runs. Representative official re-execution (`OR`, `n=64`, seed 0) using real installed Hydra reproduced train/val estimates and initial/final CE within `1e-5` against the stored protocol.
4. **Donor graph audit:** private metadata CSV SHA-256 matched receipt; 4,921 unique clips; splits `4,043`/`878`; zero label/audio-relation/donor-contradiction/cross-split errors; sample-rate set `{16000}` vs declared `22050`; empty-frames rows `1`; independent speaker-graph traversal confirmed train `63` speakers/`1` component and validation `14`/`1`; partition feasibility false, single-component obstruction confirmed, role-local reconstruction executed false; mandatory nuisance-specification sections present.
5. **Backbone qualification:** pinned SynIB source/config hashes match; smoke gates pass; checkpoint blocker present with no found weights and untrained labeling true; smoke row-0 state hashes and independent preprocessing+official model forward reproduced saved output tensor SHA-256 hashes exactly for all audio/video outputs; actual sample rate `[16000]` vs target `22050` and PARTIAL source parity verified.

## 2. Preserved Replay Failures and Resolution

- `a1e0_independent_replay_failed__v0001.log`: replay helper compared string hashes with `np.isfinite`, raising `TypeError`; fixed helper to compare strings/bools exactly and numbers with tolerance (replay-code bug only).
- `a1e0_independent_replay_failed__v0002.log` and `__v0003.log`: representative LSMI re-execution initially differed (`R` train `0.22902669` vs stored `0.22736659`, diff `0.0016601`) because the production protocol evaluated final discriminator classification on **both** train and validation loaders after training and before entropy-estimator initialization; DataLoader iteration consumes deterministic torch RNG, so replay must reproduce that exact call order. Updating replay to match the production call order (no production protocol change) reproduced `0.2273665862157941` exactly. Root cause is documented; production stored results were never overwritten or adjusted.
- `e0c_donor_graph_formal_run__v0001.log` superseded by `v0002` after post-run public-receipt speaker-ID scrub; independent replay rerun confirmed updated receipt hash. All failed/diagnostic logs remain under external `paper_a-a1e0/logs_v1/`.

## 3. Complete Test Results

- **Paper A complete suite:** `35/35` PASS, final log `paper_a_complete_tests_e0__v0002.log` (`41.335s` test time; includes new `test_a1e0_qualification.py` with 6 tests asserting acquisition allowlist/exclusions, PID official gates + preserved discrepancy, LSMI real-Hydra/determinism/negative components, donor single-component obstruction/no speaker-ID field, backbone checkpoint block/untrained labeling/sample-rate caveat, replay receipt + no production imports). Earlier `v0001` pass log (`13.733s`, 35 tests) preserved.
- **Legacy `acmmm/tests`:** `164/164` PASS using existing `venv-nifti/bin/python` (no package installs), log `acmmm_legacy_tests_venv_nifti_e0__v0001.log` (`147.351s` test time).
- **Legacy TIL tests:** `99/99` PASS using system Python 3.11, log `acmmm_til_legacy_tests_e0__v0001.log` (`252.259s` test time).
- `py_compile` passed for all new E0 scripts and tests.

## 4. Resource Verification

Independent replay elapsed `5.89 s` CPU single core, GPU `0`. Formal E0 script/test CPU totals remain far below `8` CPU-core-hours (`<0.2` conservative including installs/downloads/failed runs), GPU `0/2` h, external E0 storage `1,639,973,545 B` (`1.527 GiB < 20 GiB`), acquired payload `883,918,196 B` exact cap, dependency wheels `263,027,005 B < 500 MB`, zero new checkpoints/HM/confirmation bytes. No historical worktree/main/Paper B/ICME files modified.

## 5. Conclusion

All E0 public receipts, numerical values, component identities, converged protocol results, provenance hashes, acquisitions/exclusions, donor-graph obstruction, backbone smoke/blocker, and the preserved PID discrepancy are independently verified. Independent replay evidence is public-safe (aggregate values/hashes only; raw arrays, metadata rows, speaker IDs, and logs remain external).
