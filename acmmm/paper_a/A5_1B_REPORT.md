# A5-1B — Definitive GQA Counterbalanced Composition-Coverage Design & Baseline Prep

- **Status:** `A5_1B_BUILD_COMPLETE` / `A5_1B_VERIFY_PASS`
- **Date:** 2027-01-01
- **Branch:** `codex/acmmm-audit` (starting HEAD `95e26cb9d2c467d56ed92e00d9d9c107dfbde1a9`)
- **Pre-construction freeze commit:** `7e93c3a` ([A5_1B_FROZEN_PROTOCOL.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_1B_FROZEN_PROTOCOL.json)).
- **Scope:** Metadata only (`train_balanced_questions.json` + `train_sceneGraphs.json` + A5-1A-R `TB_R4` witnesses), CPU-only (`batch/neurogroup`). Zero downloads, images, training, feature extraction, model scoring, or sealed access. Historical artifacts preserved unchanged.

## 1. Counterbalanced Fixed-`N=64` Design (Reused `Tier B, R=4, d0/d1/d2`)

- For each predicate and draw, the `8` compositions were deterministically permuted independently of support frequency into `4` disjoint pairs (`G0, G1, G2, G3`):
  - **`K2` (`4` arms):** `K2_g0..K2_g3`, `2` comps/pred × `8` pairs/comp = `64` pairs/arm (composition sum across 4 arms = `8`, mean = **`2.0`**).
  - **`K4` (`2` arms):** `K4_g01, K4_g23`, `4` comps/pred × `4` pairs/comp (nested prefix) = `64` pairs/arm (sum across 2 arms = `4`, mean = **`2.0`**).
  - **`K8` (`1` arm):** `K8_all`, `8` comps/pred × `2` pairs/comp (nested prefix) = `64` pairs/arm (sum = `2`, mean = **`2.0`**).
  - **Controls retained verbatim:** `K8_N128` (`4`/comp) and `K8_N256` (`8`/comp).
- **Cross-draw `K8` overlap:** `d0–d1`: `14` (`Jaccard 0.2800`), `d0–d2`: `15` (`0.3061`), `d1–d2`: `16` (`0.3333`).
- **Tier A counterpart:** `TA_R4_d0` has `K2_N64, K4_N64, K8_N64, K8_N128` (no `K8_N256`); it cannot form 4 disjoint `K2_N64` arms without relaxing exact wording.

## 2. Common Probes & Fixed Per-Composition `UI` Bank ([A5_1B_UI_BANK_SUMMARY.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_1B_UI_BANK_SUMMARY.csv))

All probes are strictly disjoint from the union of fitting images and from each other:
- **`UC` (primary, unseen composition):** `128` pairs per draw across all rotations.
- **`WP` (secondary, withheld base predicates):** `128` pairs per draw across all rotations.
- **`UI` per-composition probe bank (new images across all `32` `K8` compositions, zero relaxation):**
  - `d0`: **`116` pairs** (`31/32` comps `>=1`, `29/32` `>=2`, `27/32` `>=4`).
  - `d1`: **`88` pairs** (`29/32` comps `>=1`, `24/32` `>=2`, `15/32` `>=4`).
  - `d2`: **`96` pairs** (`28/32` comps `>=1`, `25/32` `>=2`, `20/32` `>=4`).

## 3. Grounding, Nuisance & Background/Retention Prep ([A5_1B_BUILD_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A5_1B_BUILD_RECEIPT.json))

- **Scene-graph grounding (`939` unique positive endpoints):** `both_obj_in_sg = 865 (92.1%)`, **`directed_edge_in_sg = 783 (83.4%)`**, `subj_absent = 57`, `obj_absent = 17`. Program depth: `{2: 307, 3: 546, 4: 86}`; mean question length: `7.11` words.
- **Image-disjoint background / retention inventory (excluding all `1,841` fit+probe images across `d0/d1/d2`):**
  - **`70,299` images**, **`912,380` questions** (`320,192` `yes/no`, **`592,188` non-`yes/no`**).
  - Strict single-rel overlap: `17,753` with design predicates, `3,015` with design compositions.
- **Local GQA image availability:** **`False`** (no images cached locally; no download performed). Official `images.zip` is `~52.9 GB`; cached ViT-B/16 FP16 image embeddings (`72k × 512`) would take `~75 MiB` plus `~1–2 GiB` for question embeddings once authorized.

## 4. Independent Verification & Resources

- **Standalone zero-import verifier (`a5_1b_verify.py`, SLURM `15603051`, `39.76s`):** Reconstructed **`1,878` unique `qid`s** from raw metadata; verified **`3 / 3` designs** (`designs_sha = 1a794059...`, `manifest_sha = 47f84200...`); **`8 / 8` exact `validate_bundle` mutation rejections** (`QUOTA_VIOLATION`, `NESTING_VIOLATION`, `WRONG_POLARITY`, `SAME_WORDING`, `GROUNDING_MISMATCH`, `FIT_PROBE_LEAKAGE`, `PROBE_REGIME_VIOLATION`, `BG_OVERLAP`; [A5_1B_VERIFY_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A5_1B_VERIFY_RECEIPT.json)).
- **Resources:** `72.94s` build + `39.76s` verify (**`<0.2 / 20.0` CPU-core-h**, zero GPU); **`676 KiB / 5 GiB`** additional private storage (`$ACMMM_DATA/paper_a-a5_1b`).
- **Discrepancies / Blockers:** Fixed the counterbalance sum assertion (`2 * len(arm_names)` in `15603042`/`15603046`) and reordered the nesting check after record-level validation in `a5_1b_verify.py` (`15603047` → `15603051`). No remaining discrepancies or blockers.

**STOP after A5-1B.**
