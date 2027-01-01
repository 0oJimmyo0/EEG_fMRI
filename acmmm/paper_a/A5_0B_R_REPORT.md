# A5-0B-R — Corrected GQA Semantic Pairing & Globally Disjoint Coverage Feasibility

- **Status:** `A5_0B_R_AUDIT_COMPLETE` / `A5_0B_R_VERIFY_PASS`
- **Date:** 2026-12-31
- **Branch:** `codex/acmmm-audit` (starting HEAD `d2d224dba05adc287ba9643a52aa75a9c3dee617`)
- **Pre-recompute freeze commit:** `376c37c` ([A5_0B_R_FROZEN_PROTOCOL.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_0B_R_FROZEN_PROTOCOL.json)).
- **Scope:** Metadata only (`train_balanced_questions.json`, `943,000` records), CPU-only (`batch/neurogroup`). Zero downloads, images, training, feature extraction, or val/test/sealed access. Historical A5-0B artifacts preserved unchanged.

## 1. Errata to Historical A5-0B

1. **Polarity propagation bug:** A5-0B propagated `Key A` polarity across multiple `Key D` groups via `ka_to_kd`, producing the mathematically impossible `grounded_kd_diff_wording_keys (13,592) > grounded_kd_pairable_keys (8,737)`.
2. **Wording-inequality omission:** A5-0B `Key D` greedy pairing did not enforce `ka1 != ka2`.
3. **Non-joint capacity summation:** A5-0B summed independent per-`Key C` greedy lower bounds rather than constructing globally image-disjoint joint witnesses across predicates.
4. **Incomplete relational parser:** A5-0B did not parse `verify rel` operations or record `(-)` missing-object markers (which occur `0` times in `yes` and `ALL` times in `no` for `|o` role predicates such as `wearing|o`, `on|o`, `to the left of|o`, `to the right of|o`, `behind|o`, and `holding|o`).

## 2. Corrected Record-Level Pairing & Parser Audit ([A5_0B_R_AUDIT_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A5_0B_R_AUDIT_RECEIPT.json))

- **Exact wording (`Key A`) AND compatible grounded program (`Key D`):** **`13,658` groups**, **`greedy_lb = trivial_ub = 28,457`** distinct-image opposite-polarity pairs (`1,728` groups from ambiguous `Key A` mapping to `>1` `Key D`; `13,006` total ambiguous `Key A`).
- **Same grounded program (`Key D`), all pairable:** **`16,684` groups**, **`greedy_lb = 55,390`**, `trivial_ub = 55,812`.
- **Same grounded program (`Key D`) AND different wording (`ka1 != ka2`):** **`15,413` groups**, **`greedy_lb = 52,840`** — invariant `15,413 <= 16,684` and `52,840 <= 55,390` holds strictly.
- **Parser audit (`relate` + `verify rel`):** `543,613` total ops, **`2,630` unresolved (`0.48%`)**, `99,820` single-relation `yes/no` records. Missing-object marker `(-)`: `30,163` `yes` / `91,377` `no` globally.
- **Pairable directed predicates `(pred, role)`:** **`77`** distinct two-polarity predicates ([A5_0B_R_PREDICATES_TOP50.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_0B_R_PREDICATES_TOP50.csv)); concentration `Gini = 0.8519`, `top5_share = 0.623` (`to the right of|s` `3,131`, `to the left of|s` `3,109`, `on|s` `2,384`, `wearing|o` `1,663`, `on|o` `1,082`).

## 3. Globally Image-Disjoint Joint Witnesses ([A5_0B_R_JOINT_GRID.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_0B_R_JOINT_GRID.csv))

- **`15 / 16` cells** in `R in [4, 8, 16, 32] × N in [128, 256, 512, 1024]` are **`CONSTRUCTIVE_LB_FEASIBLE`** with equal per-predicate quota `N/R`, globally unique images across ALL predicates, **AND** simultaneous globally disjoint **`128`-pair probes in all 3 regimes** (`unseen_image`, `unseen_composition`, `withheld_predicate`).
- **Only `R=32, N=1024` (`q=32/pred`)** is **`UNRESOLVED_SEARCH_FAILED`** (MRV greedy fell short under global image disjointness; not a proof of infeasibility).
- **Alternative counterbalanced predicate set** (ranks `8–15`, `R=8, N=512, PB=128`): **`CONSTRUCTIVE_LB_FEASIBLE`**.
- **Varying compositions at fixed `R=8`:** `2, 4, 8, 16` compositions/predicate all feasible (`min_comps_avail = 16`).
- **Varying instances at fixed `K=16` compositions:** `2, 4, 8` instances/composition all feasible (`rank16_avail_inst = 40`).

## 4. Independent Verification & Resources

- **Zero-import verifier (`a5_0b_r_verify.py`, SLURM `15602880`, `39.74s`):** Re-read raw `train_balanced_questions.json` and verified **ALL `26 / 26` stored joint witnesses** (`wit_sha = aab84068ef11a9dfcddb666a4654137ef8c63e351f443cb884a0ecf01cdda994`) and `10 / 10` different-wording witnesses for polarity, grounding, predicate role, exact quota, and global fit+probe image disjointness.
- **Single-entrypoint `validate_bundle` mutations:** **`8 / 8` exact intended rejections** (`WRONG_GROUNDING`, `SAME_WORDING`, `SAME_POLARITY`, `REPEATED_IMAGE_ACROSS_PREDICATES`, `INVALID_QUOTA`, `PREDICATE_SUBSTITUTION`, `FIT_PROBE_LEAKAGE`, `FABRICATED_CAPACITY`; [A5_0B_R_VERIFY_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A5_0B_R_VERIFY_RECEIPT.json)).
- **Operational debugging notes preserved:** First run (`15602845`) was caught by the independent verifier because `c_stats` was keyed by `c_key` alone instead of `(p_key, c_key)` (mixing `|s` and `|o` roles); fixed in 2 lines and rerun (`15602873`, `68.53s`). In that rerun all `26/26` witnesses passed, and the `REPEATED_IMAGE_ACROSS_PREDICATES` mutation was updated to mutate `rec_map` image ID directly so it isolates image collision without tripping `PREDICATE_SUBSTITUTION` first. Login-node verifier run exited `137` (RAM limit); ran cleanly on `batch/neurogroup` (`15602880`, `39.74s`).
- **Resources:** **`<0.2 / 30.0` CPU-core-h**, zero GPU, **`2.0 MiB / 10 GiB`** additional private storage (`$ACMMM_DATA/paper_a-a5_0b_r`).

**STOP after A5-0B-R.**
