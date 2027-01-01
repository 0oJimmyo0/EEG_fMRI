# A5-1A-R — Repaired Feasibility Gating & Compact Matched GQA Coverage Designs

- **Status:** `A5_1A_R_CONSTRUCT_COMPLETE` / `A5_1A_R_VERIFY_PASS`
- **Date:** 2027-01-01
- **Branch:** `codex/acmmm-audit` (starting HEAD `7233aa1f612c49bba9f1ac885297f27de8cb4204`)
- **Pre-recompute freeze commit:** `4ddbdc8` ([A5_1A_R_FROZEN_PROTOCOL.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_1A_R_FROZEN_PROTOCOL.json), [A5_1A_R_ERRATA.md](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_1A_R_ERRATA.md)).
- **Scope:** Metadata only (`train_balanced_questions.json` + `train_sceneGraphs.json`), CPU-only (`batch/neurogroup`, SLURM `15602933`, `00:01:56`, empty stderr). Zero downloads, images, features, training, or sealed access. Historical A5-1A preserved unchanged.

## 1. Repaired Original A5-1A 72-Row Grid ([A5_1A_R_ORIGINAL_GRID_RECOMPUTED.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_1A_R_ORIGINAL_GRID_RECOMPUTED.csv))

- Fixing the shared `ok_k` bug (where `N=128` erroneously inherited `N=256` greedy shortfalls) changed **`17` classifications (`False → True`, all `N=128`)**.
- Independently feasible cells jumped from **`4 / 72` → `21 / 72`**:
  - Newly recovered `Tier A`: `R4/K2/N128 d0`, `R4/K8/N128 d0`, `R8/K4/N128 d0`, `R8/K8/N128 d0`.
  - Newly recovered `Tier B`: `13` cells across `R4/R8`, `K2/K4/K8`, `N128`, `d0/d1/d2` (including **all `3/3` draws of `TB/R4/K2/K4/K8/N128`**!).

## 2. Compact Matched Grid (`K2_N64, K4_N64, K8_N64, K4_N128, K8_N128, K8_N256`) + Common `UI/UC/WP` Probes

Full table: [A5_1A_R_COMPACT_GRID.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_1A_R_COMPACT_GRID.csv). Every saved bundle uses distinct `K8` composition assignments (no duplicate draws), strict `K2 ⊂ K4 ⊂ K8` and `N64 ⊂ N128 ⊂ N256` nesting, zero semantic relaxation, and common probes disjoint from the **union of all fitting images**.

| Tier | `R` | Draw | Distinct | Feasible Arms | Common Probes `(UI, UC, WP)` | `PB=32 / 64 / 128` |
|---|---:|---:|---|---|---:|---:|
| **`B`** | **`4`** | **`0`** | `True` | **`6 / 6` (all, reused A5-1A `K8`)** | `(128, 128, 128)` | **`6 / 6 / 6`** |
| **`B`** | **`4`** | **`1`** | `True` | **`6 / 6` (all)** | `(128, 128, 128)` | **`6 / 6 / 6`** |
| **`B`** | **`4`** | **`2`** | `True` | **`6 / 6` (all)** | `(128, 128, 128)` | **`6 / 6 / 6`** |
| `B` | `8` | `0` | `True` | **`6 / 6`** (all, reused A5-1A `K8`) | `(128, 128, 128)` | `6 / 6 / 6` |
| `B` | `8` | `1` | `True` | `5 / 6` (all except `K8_N256`) | `(128, 128, 128)` | `5 / 5 / 5` |
| `B` | `8` | `2` | `True` | `5 / 6` (all except `K8_N256`) | `(128, 128, 128)` | `5 / 5 / 5` |
| `A` | `4` | `0` | `True` | `4 / 6` (`K2N64, K4N64, K8N64, K8N128`) | `(128, 128, 128)` | `4 / 4 / 4` |
| `A` | `8` | `0` | `True` | `5 / 6` (all except `K8_N256`) | `(128, 128, 128)` | `5 / 5 / 5` |
| `A` | `8` | `1` | `True` | `2 / 6` (`K4N64, K8N64`) | `(128, 128, 128)` | `2 / 2 / 2` |
| `A` | `8` | `2` | `True` | `1 / 6` (`K8N64`) | `(128, 128, 128)` | `1 / 1 / 1` |

- **Primary design (`TB, R=4`) achieves `3 / 3` distinct complete 6-arm bundles with `PB=128` common `UI/UC/WP` probes** (pairwise `K8` Jaccard overlap: `0.2800`, `0.3061`, `0.3333`).
- **`TA, R=4, d=0`** achieves all 3 primary `N=64` arms (`K2_N64, K4_N64, K8_N64`) plus `K8_N128` with `PB=128` probes.

## 3. Scene-Graph Grounding & Independent Verification

- **Positive-endpoint scene-graph grounding check:** **`619 / 640` (`96.7%`)** have both parsed `subj` and `obj` literally present in `train_sceneGraphs.json` (`20` `subj` absent, `1` `obj` absent — e.g. singular/plural or hypernym mismatch vs exact string; does not affect pair validity or imply negative answers).
- **Standalone zero-import verifier (`a5_1a_r_verify.py`, `47.11s`):** Reconstructed **`4,237` unique `qid`s** (BOTH endpoints of every fit AND probe pair) from raw metadata; verified **`10 / 10` bundles**; passed **`N128-valid / N256-invalid` independent gating regression fixture**; **`8 / 8` exact `validate_bundle` rejections** (`INCORRECT_PROBE_SEMANTICS`, `WRONG_WORDING`, `WRONG_POLARITY`, `IMAGE_LEAKAGE`, `GROUNDING_SUBSTITUTION`, `QUOTA_VIOLATION`, `NESTING_VIOLATION`, `FABRICATED_CAPACITY`; [A5_1A_R_VERIFY_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A5_1A_R_VERIFY_RECEIPT.json)).
- **Resources:** `63.74s` construct + `47.11s` verify (**`<0.2 / 30.0` CPU-core-h**, zero GPU); **`1.2 MiB / 5 GiB`** additional private storage (`$ACMMM_DATA/paper_a-a5_1a_r`).
- **Discrepancies / Blockers:** None.

**STOP after A5-1A-R.**
