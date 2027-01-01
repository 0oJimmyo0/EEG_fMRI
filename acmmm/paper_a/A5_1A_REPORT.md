# A5-1A — GQA Controlled Composition-Coverage Construction Feasibility

- **Status:** `A5_1A_CONSTRUCT_COMPLETE` / `A5_1A_VERIFY_PASS` (**partial feasibility under strict zero-relaxation rules**)
- **Date:** 2027-01-01
- **Branch:** `codex/acmmm-audit` (starting HEAD `8976f9dcdd8b2faa469f1b5b5d128d707949efc3`)
- **Pre-construction freeze commit:** `831cbd9` ([A5_1A_FROZEN_PROTOCOL.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_1A_FROZEN_PROTOCOL.json), [A5_1A_ERRATA_A5_0B_R.md](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_1A_ERRATA_A5_0B_R.md)).
- **Scope:** Metadata only (`train_balanced_questions.json` + `train_sceneGraphs.json`), CPU-only (`batch/neurogroup`). Zero downloads, images, training, feature extraction, or sealed access. Historical A5-0B-R artifacts preserved unchanged.

## 1. Additive A5-0B-R Errata

Recorded in [A5_1A_ERRATA_A5_0B_R.md](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_1A_ERRATA_A5_0B_R.md): `15/16` fitting cells feasible; `PB=128` feasible `11/12` attempted; `N=128` probes untested; historical `UI` did not enforce seen composition; historical composition/instance grids were marginal counts.

## 2. Strict Single-Relation Parsing & Exclusions ([A5_1A_CONSTRUCT_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A5_1A_CONSTRUCT_RECEIPT.json))

- Total `yes/no` records: `331,898` (`non_yn` retention support: **`611,102`**).
- **Strict single-relation OK:** **`99,820 / 331,898`** (`30.1%`).
- **Exclusions:** `rel_count_ne_1 = 203,312`, `unresolved_rel_role_or_dep = 28,766`.
- **Missing-object marker `(-)` polarity skew:** **`41 yes / 30,420 no`** (`99.87%` `no`).
- **Pairable distinct `(pred, role)` pools:**
  - **Tier A** (exact `norm_q` + complete canonical program): `59` pairable predicates, `2,847` pairable groups.
  - **Tier B** (different `norm_q` + complete canonical program): `62` pairable predicates, `4,323` pairable groups.

## 3. Controlled Factorial Feasibility (`R in [4,8] × K in [2,4,8] × N in [128,256] × 3 draws`, Zero Relaxation)

Full 72-row table: [A5_1A_FEASIBILITY_GRID.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_1A_FEASIBILITY_GRID.csv).

- **Tier A (`0 / 36` cells feasible):** Zero cells met the equal per-composition quota `N / (R * K)` under strict exact-wording + complete canonical-program equality and distinct base predicates. (Note: `d0` probe pools reached `UI=117–128`, `UC=128`, `WP=128`.)
- **Tier B (`4 / 36` cells feasible — ALL `4` also satisfy simultaneous `PB=128` common `UI/UC/WP` probes):**
  - `TB, R=4, K=8, N=128, d=0` (`q=4/comp`): **`FEASIBLE_FIT_AND_PB128`** (`UI=128, UC=128, WP=128`).
  - `TB, R=4, K=8, N=256, d=0` (`q=8/comp`): **`FEASIBLE_FIT_AND_PB128`** (`UI=128, UC=128, WP=128`).
  - `TB, R=8, K=8, N=128, d=0` (`q=2/comp`): **`FEASIBLE_FIT_AND_PB128`** (`UI=128, UC=128, WP=128`).
  - `TB, R=8, K=8, N=256, d=0` (`q=4/comp`): **`FEASIBLE_FIT_AND_PB128`** (`UI=128, UC=128, WP=128`).
- **Primary bottleneck:** Under strict complete canonical-program equality and equal per-composition quota, **small `K` (`K=2, 4`) requires too many distinct-image opposite-polarity pairs per single grounded composition** (`q = 16–32` pairs/comp at `R=4, N=256`). Complete matched `K2 ⊂ K4 ⊂ K8` grids are **not** feasible at `N in [128, 256]` without changing `K`, `N`, or relaxing strict complete-program matching.

## 4. Independent Verification & Resources

- **Standalone zero-import verifier (`a5_1a_verify.py`, SLURM `15602916`, `60.55s`):** Re-read raw `train_balanced_questions.json` and `train_sceneGraphs.json`; reconstructed **`2,014` unique `qid`s** and verified **`2 / 2` feasible bundles (`4 / 4` feasible cells)** (`wit_sha = ecd9f0ec4bbc8105f8b9d15de6827acc8ab6dfe88bdb4b0d2eb7454073d190ad`).
- **Single-entrypoint `validate_bundle` mutations:** **`12 / 12` exact intended rejections** (`SEMANTIC_MISMATCH`, `INCORRECT_POLARITY`, `IMAGE_SUBSTITUTION`, `ROLE_REVERSAL`, `QUOTA_VIOLATION`, `NESTING_VIOLATION`, `PROBE_SUBSTITUTION`, `UI_UNSEEN_COMPOSITION`, `UC_SEEN_COMPOSITION`, `WP_SEEN_PREDICATE`, `FIT_PROBE_LEAKAGE`, `FABRICATED_CAPACITY`; [A5_1A_VERIFY_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A5_1A_VERIFY_RECEIPT.json)).
- **Resources:** `54.73s` construct + `60.55s` verify (**`<0.2 / 40.0` CPU-core-h**, zero GPU); **`424 KiB / 15 GiB`** additional private storage (`$ACMMM_DATA/paper_a-a5_1a`).
- **Discrepancies / Blockers:** Initial construct (`15602899`) only wrote bundles when all 6 `(K, N)` cells succeeded; updated to save every individually feasible cell without relaxing any constraint (`15602907`). Updated `SEMANTIC_MISMATCH` mutation to mutate the reconstructed semantic mapping directly (`15602916`). No silent relaxation performed.

**STOP after A5-1A.**
