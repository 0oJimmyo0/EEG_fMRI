# P4 — P3 Closeout Audit (Read-Only, Bounded)

Status: **complete**. Base commit audited: `64ac489568fe40ee58287077c9ac0e78bfb64454`.
No P3 source, protocol, config, receipt, results, docs or private artifacts were
modified. P3 was **not rerun**. No material implementation defect was found;
several documentation-only numerical/wording inconsistencies are recorded
separately below and do not change any P3 outcome or artifact.

## 1. Audit scope and evidence

Read-only inspection of final P3 fitting, sampling, aggregation, receipt
enforcement and independent post-verification code plus final public receipts
and private artifact counts:

- `pilot/transfer/p3/p3_sampling.py`, `p3_fitting.py`, `p3_runner.py`,
  `p3_aggregate.py`, `p3_verify.py`, `test_p3.py`.
- `P3_CONFIG.json`, `P3_FROZEN_PROTOCOL.md`, `P3_READINESS_RECEIPT.json`,
  `P3_POSTVERIFY.json`, `P3_RESULTS.json`.
- Private P3 result/archive directory existence/counts only (960
  `results_private/*.json`, 960 `predictions/*.npz`), no signal arrays
  read into public artifacts.
- P1/P2 files untouched (`git status` clean before P4 edits).

## 2. Code and artifact verification

| Check | Audit result |
|---|---|
| Repaired inner-partition seed contract | `p3_fitting.inner_fold_partitions` now calls `deterministic_seed("p3-inner3", SEED, *ordered)`; independent verifier uses `"|".join(["p3-inner3", str(SEED)] + ordered)`; `P3_CONFIG.json` documents `p3-inner3|20261219|` + pipe-joined sorted allocated participants; `test_p3.py` contains explicit SHA-256 regression test. **PASS** |
| Synthetic test suite | `test_p3.py`: 12/12 pass recorded in readiness receipt and earlier direct run. **PASS** |
| Four readout arms | A_selected_alpha, B_fixed_alpha_10, C_selected_complexity, C_fixed_complexity present in every one of 960 private units (0 missing-arm units); four arms in `P3_RESULTS.json` for all cells. **PASS** |
| Unique units / labels | 960 private results, 960 archives, 1,536 labels across units; label multiplicity histogram `{1: 384, 2: 576}`; 240 unique units per outer fold. **PASS** |
| Sampling design | 12 distinct seeded random triples and 12-block affine-plane BIBD per fold; BIBD each participant 4×, every unordered pair exactly 1×; N=9 all 9 participants; full-support common-quantile nesting checks passed in receipt. **PASS** |
| Aggregation | 32 cells (2 budgets × 2 placements × 2 allocation policies × 4 arms); 32 screen records; all screen pass flags computed; decomposition keys present; values recomputed from private aggregate match public anonymized values; 960 unit count. **PASS** |
| Receipt enforcement | `p3_runner.require_readiness_receipt` enforces schema, PASS verdict, `scientific_outcomes_examined_for_gate=false`, SHA-256 bindings for all 9 P3 code files, 3 config/protocol/source files, `P3_AUDIT.json`, reused T1/P1/P2 files, dataset revision, P0 manifest and dependency versions; refuses missing/stale receipt. Current `require_readiness_receipt()` re-check: **verified PASS**; receipt hashes currently match all bound files. **PASS** |
| Independent post-verification | Final `P3_POSTVERIFY.json`: **PASS 960/960**, 0 failures; selection replay 960/960 with alpha/rho matches; max abs prediction diff `2.38e-07`, rel `5.90e-08`, metric diff `0.0`, curve diff `0.0`, DF diff `0.0`, alpha-map diff `0.0`, target rel err `4.93e-16`. Independent verifier reimplements standardization/SVD/DF bisection/selection replay. **PASS** |
| Execution receipt binding | `execution_receipt.json` readiness-receipt SHA-256 equals current `P3_READINESS_RECEIPT.json` (`3067be41…`); 960 units run, 0 resumed, 1,703,605,782 archive bytes, 332.4 s wall. **PASS** |
| P3 outcome preservation | `I` negative in 32/32 cells; range `-0.0728316` to `-0.0266403`; 9–12/12 negative participants; all 128 cell-folds negative; 98.96% of 384 cell-draws negative; absolute N benefit positive for both representations in all B1440 cells. **PASS** |

## 3. Numerical reconciliation (reporting corrections only; outcomes unchanged)

The following statements in the original P3 Markdown reports do not match
the final `P3_RESULTS.json` values after the R5 refit. They are **reporting
corrections recorded separately**; original P3 files remain preserved.

| ID | Original location / statement | Corrected value from `P3_RESULTS.json` |
|---|---|---|
| C1 | `P3_RESULTS.md` table and `P3_SCIENTIFIC_DECISION.md` §2 imply placement effect `-0.01150 (A, C-selected)` and `+0.00324 (B, C-fixed)` | B1440 per-arm placement effects: A `-0.0114959`, B `+0.0032421`, C-selected `-0.0074629`, C-fixed `+0.0019481` (BIBD/random identical at B1440). Correct range endpoints are A and B; C-selected is not `-0.01150` and C-fixed is not `+0.00324`. |
| C2 | `P3_RESULTS.md` §2: allocation effect at B1440 is `only ≤0.0001 for selected-alpha and selected-complexity arms` | B1440 allocation `I_bibd − I_random`: A `+0.0004524`, B `+0.0026983`, C-selected `-0.0000962`, C-fixed `+0.0037632`. For A/C combined the bound is `≤0.00045`, not `≤0.0001`. |
| C3 | `P3_RESULTS.md` §2: arm C-selected `B1440 −0.0381 to −0.0516; B720 −0.0294 to −0.0429` | Final C-selected B1440 cell range `-0.04388` to `-0.05144`; B720 `-0.03805` to `-0.05155`. |
| C4 | `P3_SCIENTIFIC_DECISION.md` §2: B720 C-selected `-0.03805 to -0.04389` | Final B720 C-selected range is `-0.03805` to `-0.05155` (the full-sup random cell is `-0.05155`). |
| C5 | `P3_RESULTS.md` §2: fixed alpha=10 is `more negative than selected alpha at B1440`; selected-vs-fixed difference `up to ~0.021 at B720` | At B1440 `I_A − I_B` is `+0.01299`/`+0.01074` in the two anchor cells (A less negative than B) but `-0.00175`/`-0.00400` in the two full-support cells (A more negative than B). At B720 the difference range is `+0.00947` to `+0.02562` (max ≈0.026). |
| C6 | `P3_RESULTS.md` §7 and `P3_SCIENTIFIC_DECISION.md` §2: P2-C screen failure is `tied to` / attributable to its repeated-triple sampling design | **Not causal.** P3 changed several design elements at once relative to P2-C (new seed, 12 draws, new participant-sampling policies/12-block BIBD and 12 random triples, new full-support quantile boundary rule, changed arm/readout grid). P3 is consistent with the P2-C sampling-design limitation and demonstrates robustness under the new sampling designs, but cannot isolate repeated triples alone as the cause of attenuation. |

No other numerical table in `P3_RESULTS.md` was found inconsistent: all 32
screen-table rows, both 16-row condition NMSE tables, decomposition endpoint
ranges (except the wording in C1/C2/C5), selected-alpha/complexity counts,
effective-DF values, metric ranges and historical anchors reproduce JSON
rounding. Corrected C-selected/C-fixed statements do not change the scientific
decision: every arm remains negative in every cell.

## 4. Required clarifications for P4 interpretation

1. **Causality:** P3 does not causally establish that repeated triples alone
   caused P2-C attenuation. It shows the effect persists under distinct-triple
   and pair-balanced sampling designs, different temporal placement and
   effective-DF-controlled readouts.
2. **Selected vs fixed complexity:** Arm C (selected complexity) provides a
   **matched selection grid** of effective-DF targets fitted per training
   partition; selected rho differs across units/families, so achieved
   effective complexity is not necessarily identical across families or units
   (achieved df mean 17.00, range 0.72–72.00 across 960 units). Arm C-fixed
   (`rho=0.01`) provides direct DF matching to a fixed target fraction (target
   df 14.40 at B1440, 7.20 at B720) on the same fitting partition. Both arms
   still show negative interactions; neither is identical to the other.
3. **Representation scope:** the P3 finding concerns **band power vs
   pretrained pooled CBraMod**. P3 did not run random-CBraMod or LaBraM
   controls, so it does not establish a pretraining-specific causal effect or
   cross-backbone generality. P4 proposes those as secondary controls.
4. **Independence:** the 12 participants, 15 scans, 4 outer folds, 12 draws,
   64 ROIs and 32 cells are not independent replications. Folds partition the
   same 12 held participants; draws/cells reuse the same participants/scans;
   ROI-wise metrics are averaged across correlated ROIs. Participant/fold/draw
   counts and leave-one-out ranges are descriptive, not independent-subject
   confidence intervals.
5. **Preserved decision:** the supported claim remains a positive
   same-cohort explanatory result of representation-dependent allocation
   robust to sampling policy and readout complexity within the original
   scope. Nothing in this audit changes P3 decisions or requires a P3 rerun.
