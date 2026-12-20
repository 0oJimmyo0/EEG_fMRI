# A1-E1C C0 Implementation Audit — A1-E1B Methodological Integrity and Frozen Reuse

**Date:** 2026-12-20  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Starting / Verified Base HEAD:** `acaf116df11f904b7211ff14ed2ae184316fc9c6` (A1-E1B closeout; branch clean at start)  
**Audit Public Receipt:** `acmmm/paper_a/receipts/A1E1C_IMPLEMENTATION_AUDIT_RECEIPT.json` SHA-256 `3ab7d40e6cda68f0ed08b807b04f2d1999b1c69eb34b528055b21fb31b405d0d`  
**Final Pre-Score Freeze Receipt:** `acmmm/paper_a/receipts/A1E1C_PRE_SCORE_FREEZE_RECEIPT.json` SHA-256 `be73ff22deb09ade11197739426a08aa031ddf6c1d9823820aee1a49307bbd47`  
**Audit Conclusion:** **`NO_MATERIAL_METHODOLOGICAL_DEFECT_FOUND_IN_E1B_SCRIPTS_OR_RECEIPTS`.** No prior E1B artifact was modified; historical Gate I outcome `GATE_I_DESCRIPTIVE_SCREENING_NOT_MET` and all prior receipts remain unchanged.

## 1. Scope and Audit Inputs

A fresh private scope preflight receipt (`acmmm-data/paper_a-a1e1c/receipts/e1c_scope_preflight_v4.json`, SHA-256 `c4e0730d0be25ea2e0f78a1b7ec642b87bf17292c4cd17946da3c943fabf30f1`) was created before dependent frozen-input verification. The audit verified the following unchanged frozen identities:

- Protocol R manifest SHA-256 `27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55`, roles `source_train 2,753`, `source_select 628`, `source_assess 661`, `development_assess 878`; no confirmation role present/accessed.
- A1-E1A feature receipt SHA-256 `a32bd87631e7b95ae3bd16a68741e07497f786fcc4a6c8173eda66b5fd2cbfb2`; all 8 frozen 512-D feature arrays verified by file SHA-256, shape, dtype, finiteness, and frozen row-order hash.
- A1-E1B public receipts: freeze `7d5f8e1a…`, predictive `24ba4c0e…`, nuisance/interventions `1939018c…`, independent replay `3524545a…`, resource accounting `cc837c91…`, final verification `e5e5859d…`; E1B private diagnostics SHA-256 matched the predictive receipt private hash.
- A1-E1B production code hashes unchanged from final closeout (`a1e1b_core.py`, `a1e1b_pre_score_freeze.py`, `a1e1b_predictive_diagnostics.py`, `a1e1b_resource_accounting.py`, and `tests/test_a1e1b_qualification.py`); `a1e1b_independent_replay.py` matches its documented post-freeze verifier-only current hash.
- Official pinned PID (`pliang279/PID synthetic/rus.py` and related source hashes), official LSMI (`GeWu-Lab/LSMI_Estimator` source hashes), and existing isolated environments verified by import-only probes (`native_preproc`, `pid_cvxpy`, `lsmi_hydra`); no package installation.
- Pinned A1-Q/E0/E0R receipts (`A1Q_ORACLE_RECEIPT.json`, `A1E0_PID_QUALIFICATION_RECEIPT.json`, `A1E0_LSMI_QUALIFICATION_RECEIPT.json`, `A1E0R_PID_RESOLUTION_RECEIPT.json`) unchanged.

## 2. Material Methodological Audit of Actual E1B Code and Receipts

The audit inspected the actual E1B production code, public receipts, private diagnostics JSON, and saved per-seed prediction/donor/EMAP arrays. All material-domain checks passed with zero recorded defects:

| Audit area | Recomputed/checked evidence | Outcome |
|---|---|---|
| **Comparator selection** | For all 5 seeds, `selected_uni` and `selected_add` recomputed from `source_select` raw `group_macro` unclipped NLL matched the stored receipt exactly; selected models always within frozen `UNI_POOL`/`ADD_POOL`; interaction models never selected by outcome; selection code audit confirms `source_select` rule. | **PASS — no defect** |
| **Calibration** | All 5 seeds × 8 models × 2 objective records (`80` objective records) verified `source_role == source_select`, positive finite temperatures, `T == exp(logT)`, `logT in [-3,3]`, optimum no worse than `T=1`, public/private agreement within `1e-12`; raw/calibrated decomposition identities all `0.0 <= 1e-12`. Calibration source-code audit located `compute_temperature_and_calibrated_metrics` in `a1e1b_core.py` and `fit_temperature_source_only` in `adapter.py`. | **PASS — no defect** |
| **Matched-support EMAP** | For all 5 seeds × 2 outcome roles (`10` matched subsets, `max_n=300`): deterministic group-stratified subset selector recomputed exactly; stored subset hash and private array identity matched; original interactive logits equal saved `int_erm` subset rows; projection/original arrays finite and same shape; raw and calibrated group-macro NLL gaps recomputed with max abs diff `0.0`; pairwise Jaccard summary consistent (`source_assess` `0.2632–0.2959`, `development_assess` `0.1788–0.2371`); support limitation disclosed in receipt. | **PASS — no defect** |
| **Nuisance residualization** | Exactly the 9 observable nuisance columns and no privileged columns in nuisance sets; source_train-only OLS-with-intercept code present; separate privileged oracle controls verified not seed-fitted; residualized public/private per-seed raw `I` max abs diff `0.0`, negative seed preserved (`4/5` positive; mean `0.015250` nats); residualized decomposition identities all `0.0`. | **PASS — no defect** |
| **Donor interventions** | For all 5 seeds × 2 outcome roles × 2 modes (`20` records): donor arrays are global permutations, role-closed, identity outside the target role; recomputed changed-pair counts match receipts; E1B reports positive changed pairs and actual changed feature counts/fractions; donor verified/effective flags all true; recomputed video-only `unimodal_a` logit difference exactly `0.0 <= 1e-12`. | **PASS — no defect** |
| **Independent replay** | E1B public replay receipt `VERIFIED`, zero production `acmmm` imports recorded and AST-verified on the E1B replay script; `75,413` core numeric checks, `551` provenance checks, `17` gate checks; all max abs diffs within frozen tolerances; replay Gate I outcome matches `NOT_MET`; all fail-closed negative checks pass. | **PASS — no defect** |

**Historical Gate I outcome:** `GATE_I_DESCRIPTIVE_SCREENING_NOT_MET` is preserved and acknowledged as the starting evidence; E1C does not re-label it, re-fit the E1B readouts, or alter its thresholds.

## 3. Non-Material Observations (Preserved, Not Silently Repaired)

1. E1B replay verifier implementation hash differs from its freeze-time code hash due to documented verifier-only fixes after freeze; production code hashes match freeze and failed verifier logs are preserved. No production method/results changed.
2. E1B EMAP matched-support evaluation uses <=300-row deterministic group-stratified subsets rather than full-role support; this is a disclosed support limitation. E1C C1 reuses those same subsets and labels them separately from full-role predictive diagnostics.
3. Privileged oracle controls in E1B are explicitly separate from ordinary features and never enter comparator selection/calibration.
4. E1B residualized sensitivity preserves its negative seed result; E1B calibration uses `source_select` only; historical E1B failures/revisions remain externally versioned.

## 4. E1C Implementation and Freeze Revision Transparency

All implementation failures and superseded pre-score freeze revisions occurred before successful E1C production results and are preserved externally under `acmmm-data/paper_a-a1e1c/`:

- **Pre-freeze PID synthetic self-test failure v1:** synthetic check wrongly required `|Y|=7` for the 2-class controls; fixed to accept general cardinality; preserved log `logs_v1/e1c_pid_information_failed__v0001.log`; synthetic self-test then passed with max abs diff `5.55e-17` vs stored official E0R values.
- **C0 audit attempt v1:** static code audit looked for the wrong function name and omitted the adapter intervention source; failed log preserved; audit fixed to inspect actual E1B core/adapter scripts and passed.
- **Superseded freeze v1:** first valid freeze receipt (`959ecaa1…`) and C1 success (`c2898b67…`) were superseded after C2 failed (`e1c_construction_oracle_failed__v0001.log`) serializing a Python callable stored in diagnostic grid records. Fix removed non-serializable model objects from serialized grids while preserving all estimands/hyperparameters; all superseded receipts/private outputs/partial construction counts are preserved under `preserved_superseded_freeze_v1/` with `SHA256SUMS.txt`.
- **Superseded freeze v2:** second valid freeze receipt (`455631d1…`), C1, and C2 success were superseded after C3 discretization failed (`e1c_discretization_failed__v0001.log`) on a NumPy mean keyword (`ddof=0`) and the same pre-emptive correction was applied to LSMI standardization and replay standardization before any successful C3 output. All superseded receipts/private outputs are preserved under `preserved_superseded_freeze_v2/` with `SHA256SUMS.txt`.
- **Final valid freeze v3 (this audit):** no E1C scoring/fitting/PID/LSMI executed before this final audit/freeze; C1/C2/discretization/PID production code all match the final freeze code hashes. Superseded attempts are counted in resource accounting.
- **Verifier-only post-freeze revisions:** only the independent replay verifier required post-freeze fixes, each explicitly preserved with failed logs and no production script/config/result change: (i) pre-formal saturated helper `NameError` (`preserved_replay_verifier_v1/`, `e1c_replay_verifier_preformal_failed__v0001.log`); (ii) pre-formal LSMI near-zero signed-zero count tolerance (~`1e-16` only; `preserved_replay_verifier_v2/`, `e1c_replay_verifier_lsmi_sign_preformal_failed__v0001.log`); (iii) formally attempted replay v1 failed only a verifier local E1B freeze hash constant typo while all 11,780 numerical checks passed (`preserved_failed_replay_formal_v1/`, pre-fix verifier v3 preserved, `e1c_replay_verifier_hash_constant_preformal_failed__v0001.log`); corrected verifier rerun produced `VERIFIED`. The final receipt records the replay verifier hash difference explicitly (analogous to the E1B verifier-only fix). Production E1C scripts match the final check freeze code hashes; the test file has one documented test-only assertion fix (frozen contract says "no SCS invocation", not "never SCS"; pre-fix test and failed 66/67 log preserved under `preserved_tests_postfreeze_assertion_fix_v1/` / logs_v1, no production change).
- **Execution timeout failure:** the first detached LSMI formal invocation was killed by the shell tool's 600-second background timeout while 5 workers were still training; no worker result/state/pointwise artifacts or LSMI receipt existed. Partial standardized-features directory is preserved under `preserved_failed_lsmi_formal_v1_timeout/` with `SHA256SUMS.txt` and failure log `e1c_lsmi_information_killed_timeout__v0001.log`; killed attempt is counted conservatively in resource accounting; no partial output was used.

**Audit boundary:** C0 audited E1B artifacts and froze E1C methodology before new scoring; it did not run E1C assessment scoring, categorical prediction, oracle fitting, discretization, or PID/LSMI execution. Historical E1B receipts, Gate I outcome, and all prior artifacts remain unchanged.
