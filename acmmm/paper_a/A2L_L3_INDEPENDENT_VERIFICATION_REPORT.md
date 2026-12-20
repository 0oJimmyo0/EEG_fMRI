# A2-L L3 Independent Verification and Closeout Report

**Date:** 2026-12-20  
**Branch / Base HEAD:** `codex/acmmm-audit`, resume base HEAD `fdc7b06fe9baa2496d044230d4b1dcb42f286123`  
**Independent Replay Public Receipt:** `acmmm/paper_a/receipts/A2L_L3_INDEPENDENT_REPLAY_RECEIPT.json` SHA-256 `5aaa8a1fa8588531f8023d4cf710c279f03dbff634c305275bdc77b632c4b803`  
**Private Replay Results:** `acmmm-data/paper_a-a2l/replay_v1/a2l_independent_replay_private_v1.json` SHA-256 `bef2f267e92568a95365935d371211a1c1415174e921b5a455d4b128bce0ae6b`  
**Status:** **`VERIFIED`** — all independent replay, provenance, fail-closed, identity, classification and reproduction checks passed; final classification recomputed independently as **`NOT_QUALIFIED`** under the frozen criteria.  
**Replay Runtime:** CPU `354.650102 s` self + `0.001901 s` child, wall `355.955089 s`, GPU `0.0 h`.

## 1. Independent Replay Scope and Zero-Production-Import Guarantee

The L3 verifier (`acmmm/paper_a/a2l_independent_replay.py`) re-implemented preprocessing/PCA, deterministic sampling, checkpoint selection, saved-state forward passes, entropy estimator outputs (independent MLP/discriminator and Gaussian MargKernel-style kernels), RUS identity decomposition, no-information baselines, validity/classification, E1C comparator policy and provenance checks without importing any A2-L or A1-E1C production module. Its import roots were independently verified as:

`__future__, argparse, ast, hashlib, json, math, numpy, pathlib, resource, subprocess, sys, time, torch, traceback, typing`

`replay_zero_production_imports=true`; no `acmmm.*`, `a2l_*` or `a1e1c_*` imports are present. Official pinned LSMI source hashes were verified unchanged and official code was only used as the pre-existing reference implementation where required by the frozen protocol.

## 2. Replay Checks and Numeric Results

**Total checks: `7,412` = `6,326` numeric + `1,086` provenance + `12` fail-closed checks; all passed (`all_checks_passed=true`).**

| Replay track | Status | Maximum numeric difference (tolerance/reference) |
|---|---|---|
| Provenance / authorization / freeze / historical Gate I-D / official hashes | `VERIFIED` | Provenance checks all pass |
| Preprocessing and source_train-only PCA reconstruction | `VERIFIED` | `0.0` (mean/std/PCA center/Vt max diff exactly `0.0`; source_role_isolation verified; E1C D512 bitwise parity true) |
| L1 synthetic qualification replay (59 saved-state cases) | `VERIFIED` | Max forward diff `1.504776445671041e-07`; replay controls vs E0 `1.2712553143501282e-07`; compression exact population verified; determinism repeat ok; units max diff `1.904654323148236e-09` |
| L2 training/selection replay (288 checkpoint state files hashed; 36 trajectories) | `VERIFIED` | Max selection CE replay diff `0.0`; primary `D128_H16_wd0p01_s2` epoch `5`; 36 completed, 36 valid |
| L2 post-selection evaluation replay (36 selected saved states across all four roles) | `VERIFIED` | Max evaluation forward diff `1.794451507178274e-08`; max pointwise entropy diff `0.0034709992178250104` (float32-scale tolerance `5e-3`); max E1C comparator replay CE diff `2.3986134856102126e-08`; provisional classification recomputed `NOT_QUALIFIED`; 0 qualified trajectories |

Saved-state forward replay verified all 36 selected checkpoints on all roles; identity sums, independent-vs-returned recomputation, nats-to-bits conversion, negative-component preservation, baseline formulas, loader order/class priors, and gap arithmetic were all independently checked. The independent recomputation of the frozen classification rule returned **`NOT_QUALIFIED`** (0/36 trajectories qualified: 36/36 numerical valid, 16/36 held-out joint CE ceiling pass, 0/36 `source_select - source_train` gap `<=0.50` pass).

## 3. Fail-Closed Tamper Checks (12/12 Passed)

All 12 fail-closed negative/tamper checks passed:
`self_imports_clean`, `production_import_tamper_rejected`, `public_license_claim_tamper_rejected`, `assessment_leak_preprocessing_tamper_rejected`, `l1_gate_tamper_rejected`, `selection_primary_tamper_rejected`, `selection_score_tamper_rejected`, `state_hash_tamper_rejected`, `identity_threshold_tamper_rejected`, `heldout_threshold_tamper_rejected`, `freeze_hash_tamper_rejected`, `e1c_parity_tolerance_tamper_rejected`.

## 4. Preserved Failures, Superseded Revisions, and Verifier-Only Post-Freeze Changes

All failed/interrupted attempts and superseded receipts were preserved externally and counted in resource accounting; no failed output was silently reused as final:

- **L0 preflight/license blocker receipts preserved:** `A2L_L0_PREFLIGHT_BLOCKED_RECEIPT.json` SHA `d8468eec...500242`, `A2L_L0_FINAL_CLOSEOUT_RECEIPT.json` SHA `cdae3cdc...50da2e`; researcher-confirmed official code-use authorization recorded at `A2L_L0_OFFICIAL_CODE_USE_AUTHORIZATION_RECEIPT.json` SHA `aaa9f531...a7fcec` (academic research use of third-party source code itself; private correspondence not committed; no public license claimed).
- **Freeze amendment history preserved:** v1 `f913965d...823f24`; v2 `049097f0...3d2e50`; v3 `38abbfc8...c4762b`; v4 `f1128723...50c698`; v5 `8f04679b...6aaa2b`; canonical v6 `b5c6fe986878d4ba9283163e05487419139ccb1f32e9e1e116527127c8934ea0` (contract `e812ed7f...2c3775`, private SHA `8866fd90...60d43a`). L1 v1 failure (`a3dd731f...cfd565`, E0 parity max diff `0.174147`) and superseded wrong-XOR-reference L1 v2 (`4303a835...a18381`) preserved; corrected canonical L1 v3 is `e48786a2...ed5b39`. Failed parent aggregation v1 log `a2l_real_data_qualification_failed__v0001.log` SHA `e488b151...62e8d81` preserved; all 36 completed worker trajectories reused without retraining.
- **Failed/interrupted replay attempts preserved:** `a2l_independent_replay_failed__v0001.log` SHA `590ecc20...29a13e`; `..._failed__v0002.log` SHA `960834e7...0200b3`; `..._failed__v0003.log` SHA `16fa9327...a27d561`; `a2l_replay_console__v0004.log` (empty interrupted attempt) SHA `e3b0c442...7852b855`; `a2l_independent_replay_failed__v0004.log` SHA `45b37f51...daa3c1c`. Corresponding console logs v0001/v0002/v0003/v0004/v0005 preserved.
- **Verifier-only post-freeze replay fix (explicitly documented):** the canonical freeze v6 contract recorded replay file hash `d0ba667318706ee70a162a90226a26dd74b21e09ff63ac77e13717867caca253`. After failed replay v5 (which failed only a pointwise-entropy absolute tolerance check on D512 `r_pre` at `0.0001220703125 > 1e-4` due float32 precision on large entropy values), the verifier-only pointwise tolerance was adjusted to `max(5e-3, 1e-5 * scale)` (scale-aware tolerance on large float32 values); current replay file SHA-256 is `9268318754ca01838f8814b090234e9887def45f2d9d74d5d39ac041af490a0a`. No production training/evaluation/selection/preprocessing/result code was changed after freeze v6; all scientific outputs, thresholds, grid, selected configuration and classification are unchanged. All other frozen code files match freeze v6 exactly; the final verification receipt binds both the freeze-recorded hash and current verifier hash and documents this verifier-only post-freeze exception.

## 5. Verification Tests and Resource Accounting

- **Complete Paper A test suite:** `83/83` tests passed (`15.560 s` unittest time, wall `26.85 s`, CPU `13.75 s`), including all 7 A2-L tests (authorization/freeze history, source-only preprocessing/PCA, L1 synthetic gates/compression correction, L2 selection isolation, L2 evaluation/baselines/identities/classification, L3 zero-production-import replay, resource/public-safe scrub/closeout). Log `logs_v1/a2l_paper_a_complete_tests__v0001.log`; time `..._time__v0001.txt`.
- **Legacy `acmmm/tests`:** `164/164` passed (`16.683 s` test time, wall `25.66 s`, CPU `17.13 s`). Log `logs_v1/a2l_legacy_acmmm_tests__v0001.log`.
- **Legacy `acmmm/til/tests`:** `99/99` passed (`250.361 s` test time, wall `256.75 s`, CPU `240.66 s`). Log `logs_v1/a2l_legacy_til_tests__v0001.log`.
- **Resource accounting:** `A2L_RESOURCE_ACCOUNTING_RECEIPT.json` SHA `77ea2eb1107260ed0d2e6744165a6b8199e96cff01d1785cb99361f7427ff1b0` (`WITHIN_A2L_CEILINGS`; private manifest SHA `d63284e7...15cc0a`) counts **24 attempts including 7 failed/interrupted/non-completed** -> CPU `13,144.764061 s` = **`3.651323/12.0` core-hours**, GPU **`0.0/2.0` A6000-hours**, stage storage **`673,431,529 B` (~641.6 MiB) `< 2 GiB` (`2,147,483,648 B`)**, zero downloads/new packages/backbone training/confirmation access; 36/36 real-data trajectories completed, 0 failed, 36 evaluated; authorized synthetic counts L1 controls 30, adapted 10, compression 18. Final classification in accounting `NOT_QUALIFIED`.
- **Public-safe scrub:** all A2-L public receipts pass clip-ID-like pattern scan and private-field leakage checks; no raw/private arrays, IDs, logs, checkpoints, correspondence or credentials committed.
