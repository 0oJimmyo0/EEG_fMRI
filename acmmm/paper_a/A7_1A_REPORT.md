# A7-1A — Matched Within-Target Corrective Transfer Benchmark Construction

- **Stage:** `A7-1A` (branch `codex/acmmm-audit`, starting HEAD `d3cd233ca8a3a4ebba77a2b7b71104ee3f598b38`)
- **Pre-construction protocol freeze commit:** `253558be243b5332e834c79e9731a184e22b9f93` ([A7_1A_FROZEN_PROTOCOL.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_1A_FROZEN_PROTOCOL.json), SHA-256 `beac50a4702f4a90811d43fd6f7141a6eda838fc155e6fa06b7a45e1164c3a04`)
- **Status:** `A7_1A_BUILD_COMPLETE` / `A7_1A_VERIFY_PASS`
- **Scope:** Benchmark construction only (CPU-only, GPU `0`, zero training, zero new inference, zero feature extraction, zero downloads, zero development/sealed/val/test access). Reuses verified A5-1B GQA Tier-B `d0/d1/d2` banks (`256` pairs/draw), A5-1C1 role/probe manifests, A5-1C2 authorized frozen `u0` predictions (`CONTROLLED__MUL__s{seed}__e10.npz`), and A5-2A `bg_sched_idx` / `REPLAY128` checkpoints. **STOP after A7-1A. No A7-1B training.**

## 1. Constructed Manifest Families (Separately Identified, Never Pooled)

### Family A — Controlled Exposure (`FAMILY_A_CONTROLLED_N64_B60P4`)
- **Design:** Exact globally optimal symmetric perfect matching of the 8 compositions per `(draw, predicate)` (all 105 matchings) paired with optimal 2-way half-pairing (`H0/H1` rotations) minimizing the frozen lexicographic nuisance cost tuple.
- **Shared core & balance:** `B60` (2 pairs from each of the 6 remaining compositions of focal predicate `p` = `12`, plus 2 pairs from each of the 8 compositions of the 3 other predicates = `48`; excludes focal `c*` and alt `a*`) + `4` focal (`Local`) vs `4` alternative (`Distant`). Exact `16` pairs/predicate in both arms, identical slot positions (`0..59` = `B60`, `60..63` = substituted block), identical index-space 160-update × 8-pair schedule (20 complete cycles), identical `bg_sched_idx[seed]`, identical `u0` init.
- **Coverage & deduplication:** **`960` interventions** (`3 draws × 5 seeds × 32 comps × 2 rotations`), **`100%` target coverage** (`256/256` unique target pairs per draw = `768/768` draw-pairs), exact `1:1` focal/alternative role counterbalancing (each composition serves twice as focal and twice as alternative per draw/seed). Exact symmetry between matched pairs `(u, r)` and `(v, r')` deduplicates **`1,920` raw arm instances → `960` unique arms** (50% savings).

### Family B — Failure-Conditioned Correction (`u0 orig_full` Failures Only, Per Seed)
Partition of all **`480` `(seed, draw, focal_comp)` triples** (`5 × 3 × 32`), using ONLY authorized frozen `u0` `orig_full` failures for substituted blocks (zero mastered-for-failure substitution, zero pooling across substitution sizes):

| Subset | Total Triples | `B60+4` Feasible | `B62+2` Feasible (Reduced) | `INFEASIBLE` (`focal < 2` / `no alt >= 2`) |
|---|---|---|---|---|
| **All (`5 seeds × 3 draws × 32 comps`)** | **`480`** | **`303` (`63.1%`)** | **`115` (`24.0%`)** | **`62` (`12.9%`: `62 / 0`)** |
| Predicate `in\|s` | `120` | `30` | `52` | `38` (`38 / 0`) |
| Predicate `of\|s` | `120` | `114` | `6` | `0` (`0 / 0`) |
| Predicate `on\|s` | `120` | `77` | `27` | `16` (`16 / 0`) |
| Predicate `wearing\|o` | `120` | `82` | `30` | `8` (`8 / 0`) |
| Seed `42 / 1027 / 3407 / 67 / 666` | `96` ea | `58 / 51 / 64 / 68 / 62` | `26 / 37 / 20 / 16 / 16` | `12 / 8 / 12 / 12 / 18` |

Every single `INFEASIBLE` triple (`62/62`) is caused by `FOCAL_LT_2_FAILURES` (`0` cases of `NO_ALT_WITH_2_FAILURES`). Per-predicate/seed detail is in [A7_1A_FAMILY_B_COVERAGE.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_1A_FAMILY_B_COVERAGE.csv).

## 2. Nuisance Balance Residuals ([A7_1A_NUISANCE_BALANCE.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_1A_NUISANCE_BALANCE.csv))

| Subset (`n`) | `yes_frac_diff` | `word_len_diff` mean (max) | `prog_depth_diff` mean (max) | `lead_tv` mean (max) | `caution_diff` mean (max) | `swap_diff_rate` mean (max) | `char_len_diff` mean (max) |
|---|---|---|---|---|---|---|---|
| `FAMILY_A_B60P4` (`960`) | `0.0000` | `0.2721` (`1.500`) | `0.2370` (`2.000`) | `0.2539` (`1.000`) | `0.1146` (`0.500`) | `0.2031` (`0.750`) | `3.0768` (`11.125`) |
| `FAMILY_B_B60P4` (`303`) | `0.0000` | `0.0961` (`1.375`) | `0.0924` (`1.000`) | `0.1638` (`1.000`) | `0.0817` (`1.000`) | `0.1568` (`1.000`) | `2.1151` (`11.000`) |
| `FAMILY_B_B62P2` (`115`) | `0.0000` | `0.0696` (`2.500`) | `0.0348` (`0.500`) | `0.1457` (`1.000`) | `0.1478` (`1.000`) | `0.1522` (`1.000`) | `1.9261` (`12.750`) |

Answer balance is exact (`0.0000`) across all `1,378` interventions. Non-zero residual differences in question length, program depth, leading interrogative word, and caution-token rate are expected given fixed 8-pair compositions and are preserved transparently without silent relaxation.

## 3. Reference Mappings, Cohorts & Proposed Scoring Schema

- **`REPLAY128`:** `AVAILABLE_EXACT_MATCHED_BG_AND_INIT` — existing A5-2A checkpoints `REPLAY128__s{seed}__u{80,160}.pt` share identical `bg_sched_idx[seed]` and `u0` init across all `1,378` interventions.
- **`direct`:** Explicitly flagged as `PARTIAL_OVERLAP_ONLY_MISSING_MATCHED_DIRECT_ARM` (no existing A5-2B `K4_N64` arm matches any Family A target 4-tuple identically; exact overlap counts per `K4_N64`/`K8_N128`/`K8_N256` arm are stored in the private manifest). Any matched `direct` reference requires dedicated A7-1B runs.
- **Target cohorts & wording metadata:** Fixed `INIT_FAIL`, `INIT_MAST`, and `ALL` cohorts (from authorized `u0 orig_full` predictions) plus per-pair `swap_eligibility`, `caution_present`, `caution_tokens`, `ops_eq`, and `lead_eq` are stored on every intervention. No new swapped-input inference was run (prohibited in A7-1A).
- **Proposed downstream scoring schema:** [A7_1A_DOWNSTREAM_SCORING_SCHEMA.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_1A_DOWNSTREAM_SCORING_SCHEMA.json) (covers paired `local − distant`, replay-adjusted utility, transitions, `orig/swap` wording & DiD, `V/Q/I`, seed-level stats, and composition-clustered bootstrap with matched weighting; **no new downstream outcomes computed**).

## 4. A7-1B Resource Estimate (Deduplicated, [A7_1A_RESOURCE_ESTIMATE.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_1A_RESOURCE_ESTIMATE.csv))

Estimated using measured A5-2B checkpoint size (`9,257,187` bytes/ckpt, retaining `u80` & `u160` = `2` ckpts/run) and A5-2B A6000 throughput (`153s / 225 runs = 0.68 s/run`):

| Subset | Interventions | Raw Arm Instances | Unique Arms (Dedup) | Est. Ckpt Storage (`u80+u160`) | Est. A6000 GPU Time |
|---|---|---|---|---|---|
| `FAMILY_A_CONTROLLED_B60P4` | `960` | `1,920` | **`960`** | `16.55 GiB` | `10.88 min` |
| `FAMILY_B_FAILURE_B60P4` | `303` | `606` | **`606`** | `10.45 GiB` | `6.87 min` |
| `FAMILY_B_FAILURE_B62P2` | `115` | `230` | **`230`** | `3.97 GiB` | `2.61 min` |
| **Total Deduplicated (`A + B`)** | **`1,378`** | **`2,756`** | **`1,796`** | **`30.97 GiB`** | **`20.35 min`** |

Note: If A7-1B retains only compact predictions (or `u80` checkpoints only), storage drops to `<1 GiB` (or `15.48 GiB`). Cross-family deduplication found `0` exact arm collisions between Family A and Family B due to distinct schedule tags and failure-conditioned substitutions.

## 5. Independent Verification, Attempts & Resources

- **Validation CLI (`a7_1a_validate.py`):** `VALIDATION PASS: sha256=7f4e2bc8a6c854c5... FA=960 FB4=303 FB2=115 INF=62 UNIQ_ARMS=1796`.
- **Standalone zero-production-import verifier (`a7_1a_verify.py`, SLURM `15606945`, `57.81s`):** **`A7_1A_VERIFY_PASS`** ([A7_1A_VERIFY_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A7_1A_VERIFY_RECEIPT.json)). Zero clean violations across all `8` invariant classes; Family A `100%` target coverage (`768/768`) and `1:1` role counterbalancing; Family B complete `480/480` triple partition and genuine infeasibility proofs; **`8/8` exact mutation rejections** (`SHARED_CORE_MISMATCH`, `FOCAL_ALT_IN_SHARED_CORE`, `PREDICATE_IMBALANCE`, `TARGET_LEAKAGE`, `IMAGE_DISJOINTNESS_VIOLATION`, `SCHEDULE_PARITY_VIOLATION`, `MASTERED_IN_FAILURE_BLOCK`, `SUBSTITUTION_SIZE_POOLING`).
- **Preserved failed attempts:**
  - `15606916` (`FAILED`, `00:00:57`): caught cross-draw `ui_bank_per_comp` overlap check (`d0/d1/d2` each have draw-specific `ui_bank_per_comp`; `uc_bal`, `wp_bal`, `retention`, and same-draw `ui_bank_per_comp` are all `0` overlap). Fixed to enforce per-draw `ui_bank_per_comp` + global `uc_bal`/`wp_bal`/`retention`.
  - `15606941` (`FAILED` on verify only, `00:01:50`; build & validation CLI passed): `m_img_disjoint` mutation helper modified only `local_arm_id`, firing `SHARED_CORE_MISMATCH` before `IMAGE_DISJOINTNESS_VIOLATION`. Fixed in `a7_1a_verify.py` (and isolated `m_mastered_in_fb` to an unused mastered pair from `alt_comp`), then verified cleanly in `15606945`.
- **A7-1A resources used:** CPU `15606916` (`00:00:57` × 4) + `15606941` (`00:01:50` × 4) + `15606945` (`00:01:03` × 2) ≈ **`0.22 / 40.0` core-h**, GPU **`0`**, new private storage **`22 MiB / 10.0 GiB`** (`$ACMMM_DATA/paper_a-a7_1a/a7_1a_manifests_and_schedules_private.json`, `18,261,252` bytes, SHA-256 `7f4e2bc8a6c854c53bdd529afa55eb0f85d788b3f1861b923f23a14716c54c15`).
- **Limitations / Blockers:** No implementation blockers. Residual nuisance differences remain across fixed 8-pair compositions (reported in full); Family B has `62/480` infeasible triples concentrated in `in|s` (`38`); matched `direct` arms are absent from existing A5-2B runs; swapped-input `u0` failure flags are deferred to A7-1B because new inference is prohibited in A7-1A.

**STOP after A7-1A. No A7-1B training.**
