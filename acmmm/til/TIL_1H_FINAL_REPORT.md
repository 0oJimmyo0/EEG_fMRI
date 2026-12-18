# TIL-1H Final Report — HAC Interaction Observability and Transport Qualification

**Date:** 2026-12-18
**Branch / Worktree:** `codex/acmmm-mm11` / `.work/acmmm-mm11`
**Scope:** TIL-1H only; **TIL-2 was not started and remains blocked.**
**Final HAC decision:** **`HAC INTERACTION NOT ESTABLISHED`**

## 1. Executive Decision

Under the frozen TIL-1H HAC protocol (3 LODO configurations, seeds `0..4`, 7 approved model families, source_train-only normalization, source_select-only comparator selection, primary stable unclipped group-macro NLL, predeclared gates), the implementation and independent replay are verified, but the empirical interaction qualification criteria are not met:

- **Gate H0:** PASS (implementation correctness repairs and historical replay closure).
- **Gate H1:** PASS with documented HAC limitations (bounded acquisition/feature fidelity; physical recording independence unresolved; 24 fps timing limitation).
- **Gate H2:** PASS (faithful single-seed official-recipe RGB+Audio ERM reference baseline completed and verified for all 3 LODO configs under amended `D-093` CPU authorization).
- **H3:** **NOT ESTABLISHED** — no configuration passes the frozen source-interaction gates (mean `I_src`, positive seeds, source group fraction, source EMAP non-additivity, temperature-scaled positive `I_src`), and physical group independence remains unresolved.
- **H4:** **NOT INTERPRETABLE AS USEFUL-INTERACTION TRANSPORT** — no source-qualified configuration, no material-loss claim, no stable interaction control; all target metrics are descriptive on fixed source-selected predictors.
- **H5:** **VERIFIED** — zero-production-import float64 independent replay, all-15 saved-state forward provenance, 21/21 fail-closed H5 tests, complete `acmmm/til/tests` (`54/54`) and `acmmm/tests` (`164/164`) suites passed; versioned receipts persisted.

**Selected decision from the four allowed outcomes:** **`HAC INTERACTION NOT ESTABLISHED`**. This is not `HAC INTERACTION QUALIFIED` (interaction gates fail), not `HAC ADDITIVE-PREFERENCE CONTROL` (the additive-preference alternative is not established as the sole/selected mechanism; source additive comparator selection varies and the protocol's interaction gates fail rather than demonstrating a clean additive control), not `IMPLEMENTATION OR BENCHMARK BLOCKED` for execution/implementation (H0/H1/H2/H5 execution and verification completed; unresolved physical group independence is an explicit benchmark limitation), and TIL-2 is not authorized.

## 2. Frozen Protocol and Baseline Summary

### 2.1 Frozen data/model contract

- Dataset: HAC development qualification family (`dataset_family_count=1`, `dataset_families=["HAC"]`; human/animal/cartoon are domains, not independent dataset families).
- LODO configurations: `HAC_LODO_AC_TO_HUMAN`, `HAC_LODO_HC_TO_ANIMAL`, `HAC_LODO_HA_TO_CARTOON`. Definite roles: `source_train` fit only; `source_select` comparator/temperature selection only; `source_assess` and target `target_assess` evaluation only; no target labels in training/selection/calibration. Target official test only is `target_assess`.
- Approved model families (7): `unimodal_a`, `unimodal_b`, `add_indep`, `add_joint`, `add_cap`, `int_erm`, `frozen_add_plus_res`.
- Hyperparameters: `hidden_dim=64`, `epochs=80`, `lr=1e-3`, `weight_decay=1e-3`, `capacity_tol=0.05`; seeds `0..4`; primary metric stable unclipped group-macro NLL.
- Thresholds (never weakened): mean source `I_src >= 0.02`; positive `I_src` in `>= 4/5` seeds; positive source groups `>= 60%` (physical group independence unresolved); mean source EMAP gap `>= 0.02`; temperature-scaled mean source `I_src > 0`; H4 material loss `L_I >= 0.02` only for source-qualified configs; stable control `I_src >= 0.02` and `I_tgt >= 0.02`.

### 2.2 H0–H2 evidence (prerequisite milestones)

- **H0:** corrected synthetic oracles, transport semantics, calibration, executable gates, independent replay, fail-closed tests; historical replay closure `19,480` checks `1.421e-14`; A6000 SlowFast `1254/1254`/AVENet `122/122` determinism checks. Report: `TIL_1H_H0_CORRECTION_REPORT.md`.
- **H1:** exact HAC payload `10,778,069,648` B (`9/9` objects, checksum verified); extracted `7,796` non-flow files `6,010,044,053` B (embedded flow excluded); extracted features for `3,357` unique clips (RGB `[3357,2304]` SHA `61f334ef...`, audio `[3357,256]` SHA `51c3a4d6...`); partitioned group-disjoint LODO configs with target train unused; report `TIL_1H_ACQUISITION_RECEIPT.md`, `TIL_1H_FEATURE_FIDELITY_REPORT.md`. Limitations: only `297/3357` (`8.85%`) videos at 24 fps (`95` end>duration), approximate recording independence/exact duplicate clusters, mixed-label animal groups.
- **H2.3 official ERM baseline:** pinned official `train_ERM.py`/`dataloader_HAC.py` executed byte-identically from pinned `MMDG_Benchmark` revision `82180e88...` (`script SHA dd0fdb99...`, `dataloader SHA dd844436...`) via private runtime compatibility adapter (`acmmm/til/adapters/hac_official_erm_compat.py`, working copy unmodified; added `tqdm==4.70.2` `+386,807` B; `num_workers=16` runtime-only wall setting). Preflight job `15436502` PASS: `31,302,677` unique optimizer params; SlowFast pretrained exact before replacing 7-class fc; AVENet exact frozen; `AudioAttGenModule` has `27` missing learned/BN entries + `5` default counters + `122` unexpected `audnet.*` keys (zero checkpoint tensors loaded into module; downstream layer4/fc newly initialized); layer4/MLP gradients nonzero; unused `cls_head.fc_cls`/`AudioAttGen.fc` receive zero gradients; non-layer4 BN buffers update under official `model.train(True)`. Training jobs `15436569`/`15437983`/`15438005` each completed `20/20` epochs (~40 min, 16 CPUs/1 A6000); eval jobs `15437877`/`15438006`/`15438007` verified exact checkpoint/log parity (`abs_diff=0.0`).

| Config | Official-protocol best source-val epoch / val acc | Official target combined (test+train) top-1 acc at best val epoch | TIL-compatible final-epoch target-test-only top-1 acc / balanced acc / CE loss | Final-epoch combined acc (matches log) | Published Table 1 V+A reference (%) |
|---|---|---|---|---:|---:|
| `HAC_LODO_AC_TO_HUMAN` | `17` / `0.913706` | `0.702235` | `0.677536` / `0.677535` / `1.381434` (`N=276`) | `0.705840` | `75.91` |
| `HAC_LODO_HC_TO_ANIMAL` | `13` / `0.904858` | `0.771523` | `0.715909` / `0.696981` / `1.274752` (`N=176`) | `0.708609` | `77.48` |
| `HAC_LODO_HA_TO_CARTOON` | `16` / `0.929204` | `0.494485` | `0.495413` / `0.464878` / `1.931183` (`N=218`) | `0.465993` | `53.40` |
| **Mean** | — | **`0.656081`** | **`0.629619`** | — | **`68.93`** |

The official metric is overall top-1 accuracy, not balanced accuracy; published values are multi-trial/3-seed context, not a reproduction target; the official target protocol includes target train while the TIL-compatible diagnostic uses final-epoch target test only. Report: `TIL_1H_BASELINE_QUALIFICATION_REPORT.md`; completion receipt `hac_official_erm_baseline_completion_v1.json` (`gate_h2_passed=true`, `sha256 c674f669...`).

## 3. H3/H4 Results (Execution Job `15439438`, 4 CPUs, `00:04:28`)

Pre-score verification PASS `105/105` checks (`15.03s`), receipt SHA `1608b545...`. Full results: `TIL_1H_INTERACTION_RESULTS.md`; public aggregate `hac_interaction_results_v1.json` (`sha256 033d951e...`); private predictions/results/model states under external `acmmm-data/til1h-hac/results/` (never committed).

### 3.1 H3 source interaction summary

| Config | `U_src` | `I_src` | `M_src` | `I_src_temp` | EMAP gap src | Positive seeds | Positive source groups | H3 result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `AC_TO_HUMAN` | `+0.068868` | **`-0.005877`** | `+0.062991` | `-0.019242` | `+0.006165` | `1/5` | `124/376 = 32.98%` | **FAIL / not qualified** |
| `HC_TO_ANIMAL` | `+0.060444` | **`-0.007659`** | `+0.052785` | `-0.022873` | `+0.018953` | `2/5` | `149/494 = 30.16%` | **FAIL / not qualified** |
| `HA_TO_CARTOON` | `+0.018141` | **`+0.014599`** | `+0.032740` | `+0.004012` | `+0.016120` | `4/5` | `100/434 = 23.04%` | **FAIL / not qualified** |

- All 3 configurations fail mean source `I_src >= 0.02`; 2/3 fail positive-seed count (HA passes 4/5); all 3 fail source group positivity `>=60%` and EMAP gap `>=0.02`; 2/3 fail temperature-scaled positive `I_src`. Gate 1 technical fidelity/baseline observability passes all 3; Gate 4 physical group independence remains `UNRESOLVED_PHYSICAL_GROUP_INDEPENDENCE` (`passed=null`) and numeric group consistency also fails everywhere.
- Selected unimodal comparator is `unimodal_a` in all 15 fits; selected additive comparators vary by source_select NLL only: `AC_TO_HUMAN` `4 add_indep + 1 add_cap`; `HC_TO_ANIMAL` `4 add_indep + 1 add_cap`; `HA_TO_CARTOON` `3 add_joint + 1 add_cap + 1 add_indep`.
- All `105` source_select temperatures finite/positive inside frozen `(-3,3)` log bounds (`min 1.072752`, `max 1.603390`, `0` boundary hits/near-flat); `unimodal_a` logits exact invariant `0.0` under every intervention; donor permutation/stratum/marginal-preservation receipts verified all folds; GC interventions are degenerate/zero-change where groups are singletons.

### 3.2 H4 target transport summary (fixed source-selected predictors; no target refit)

| Config | `U_tgt` | `I_tgt` | `M_tgt` | `L_I = I_src - I_tgt` | Source-qualified? | Material loss `L_I>=0.02`? | Stable control? |
|---|---:|---:|---:|---:|---|---|---|
| `AC_TO_HUMAN` | `-0.080193` | `+0.028883` | `-0.051309` | `-0.034761` | **FALSE** | **FALSE** | **FALSE** |
| `HC_TO_ANIMAL` | `+0.038793` | `+0.019105` | `+0.057898` | `-0.026764` | **FALSE** | **FALSE** | **FALSE** |
| `HA_TO_CARTOON` | `+0.317275` | `+0.044768` | `+0.362043` | `-0.030168` | **FALSE** | **FALSE** | **FALSE** |

- Because no configuration is source-qualified, `L_I` is descriptive only and is **not** interpreted as loss of useful interaction; no causal interaction-mechanism claim is made.
- Target marginal degradation (unclipped group-macro NLL) is positive for every approved model family in every config; calibration is poorest on cartoon (target `int_erm` ECE raw `0.4533`, temp-scaled `0.3917`); target per-class recall heterogeneity and group-level paired distributions are documented in `TIL_1H_INTERACTION_RESULTS.md`. Target EMAP gaps are `-0.012099`, `-0.007040`, `+0.004269` (descriptive only). Target CC shifts are negative for NLL (`-0.0162`, `-0.0723`, `-0.0323`), GC shifts negligible (`~0`). All target predictors remained fixed from source-only fitting/selection.

## 4. H5 Independent Verification Summary

- Independent replay module `acmmm/til/verification/til1h_hac_replay.py` imports no production metric/selection/model code; computes metrics in float64; rejects non-finite values before tolerance checks; validates frozen input hashes, artifact hashes, identities, donors, EMAP subsets, paired vectors, decompositions, gates, and dataset-family count.
- **Metric/gate receipt** (`hac_h5_replay_receipt_metric_gate_v1.json`, SHA `e2b1440b...`): exit `0`, `status=VERIFIED`, `31,563` checks, `max_abs_diff=6.986e-07`.
- **Provenance receipt** (`hac_h5_replay_receipt_provenance_v1.json`, SHA `0b6a656e...`; Slurm `15439684`, 33s): exit `0`, `status=VERIFIED`, `32,307` checks, `max_abs_diff=3.815e-06`, all `15/15` model-state files forward-replayed for all stored role/intervention predictions, plus bounded deterministic seed-0 EMAP forward replay across all configs (max diff `3.815e-06`). Receipts include `schema_version`, replay mode/tag, and binding input SHA-256 values.
- **H5 negative tests:** `acmmm/til/tests/test_til1h_hac_replay.py` **21/21 passed**, covering corrupted prediction/paired/SHA, missing config/seed/prediction key, duplicate seed/wrong comparator/group identity/label mismatch, non-finite logits/metrics, out-of-bound label, EMAP subset, donor permutation, gate tampering, dataset-family count, temperature positivity/bounds, plus clean replay and zero-production-import audit.
- **Complete suites:** `PYTHONPATH=. ... python -m unittest discover -s acmmm/til/tests -v` → **exit 0, 54 tests, `66.863s`, OK**; `... venv-nifti/bin/python -m unittest discover -s acmmm/tests -v` (documented NIfTI env) → **exit 0, 164 tests, `17.696s`, OK**. Report: `TIL_1H_INDEPENDENT_VERIFICATION_REPORT.md`.

## 5. Resource Accounting and Constraints

- **Amended ceilings (`D-093`):** CPU `48` core-hours cumulative, GPU `4` A6000 aggregate hours, persistent storage `30 GiB`, HAC payload `10,778,069,648` B, additional packages/checkpoints `500 MB`.
- **GPU hours:** cumulative `2.3128` of `4` A6000 h (`~1.6872` h remaining); H3/H4/H5 used `0` GPU hours (CPU only).
- **CPU core-hours:** Slurm-allocated cumulative `~33.490` core-hours (H2 close `~33.098` + H3/H4 job `15439438` `4 CPUs × 4.47 min = 0.2978` + H5 jobs `0.0944` coreh including debug failures); plus approximately `~1.0` coreh interactive analysis/verification, total roughly `34.5` of `48` (`~13.5` remaining).
- **Storage:** measured TIL-1H roots `acmmm-data/til1h-hac` + `acmmm-data/til1h-results` = `18,670,991,449` B apparent (`~17.39 GiB`) of `30 GiB` additional persistent cap (includes exact HAC payload, extracted files, official ERM working checkpoints, features, H3/H4 model states/predictions/receipts); no historical artifacts deleted.
- **Packages:** cumulative newly installed packages `20,312,331` B of `500 MB` (`av 11.0.0` + `tqdm 4.70.2`; no new H3/H4/H5 packages).
- **Preserved constraints:** work restricted to `.work/acmmm-mm11` on `codex/acmmm-mm11`; no branch switching/merging/resetting/force-pushing; raw data, private manifests, predictions, checkpoints, and credentials not committed; historical artifacts and decisions `D-071`–`D-096` preserved; no TIL-2 work started.

## 6. Final Scientific Position and Limitations

1. **Negative empirical result:** Under the predeclared frozen protocol, HAC does not establish source interaction observability or useful source-to-target interaction transport. There is no basis for a positive interaction-mechanism claim, no source-qualified transport-loss interpretation, and no stable interaction control.
2. **Benchmark limitations remain explicit:** HAC is a development qualification dataset with approximate recording independence and unresolved physical group independence; its source/target grouping includes duplicate/source-video clusters and mixed-label animal groups. Gate 4 (`passed=null`) cannot be promoted without independent grouping.
3. **Timing limitation:** official preprocessing hardcodes 24 fps timing assumptions even though only `297/3357` (`8.85%`) HAC videos are 24 fps (`95` end>duration); code was not silently changed.
4. **Official ERM vs frozen-feature TIL distinction:** H2.3 official baseline executed the pinned end-to-end RGB+Audio ERM recipe (single-seed default recipe, official combined target protocol, top-1 accuracy, runtime compat shims, `num_workers=16`, AudioAttGen downstream random init); H3/H4 use frozen extracted features and source-only selection with target-test-only evaluation. Published reference numbers are context, not reproduction claims.
5. **Stop state:** **TIL-1H complete.** **Final decision: `HAC INTERACTION NOT ESTABLISHED`.** **TIL-2 remains blocked.**
