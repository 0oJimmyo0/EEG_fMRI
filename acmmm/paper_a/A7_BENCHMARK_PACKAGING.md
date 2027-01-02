# A7 Matched Transfer Benchmark — Packaging & Future VLM Replication Guide

- **CLI Version:** `1.0.0` ([a7_benchmark_cli.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/a7_benchmark_cli.py))
- **Unit Tests (synthetic schema fixtures only):** [test_a7_benchmark_cli.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/test_a7_benchmark_cli.py)
- **Frozen A7-2 Protocol:** [A7_2_FROZEN_PROTOCOL.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A7_2_FROZEN_PROTOCOL.json)

## 1. CLI Commands

Pure stdlib + NumPy (zero PyTorch, zero model-specific dependencies):

```bash
# 1. Validate a manifest (either A7-1A private bundle or a7_benchmark_manifest_v1 JSON)
python3 acmmm/paper_a/a7_benchmark_cli.py validate-manifest --manifest <path>

# 2. Validate imported predictions (either a7_predictions_import_v1 JSON or a7_predictions_cache_v1 index)
python3 acmmm/paper_a/a7_benchmark_cli.py validate-predictions --predictions <path>

# 3. Score a single family strictly separately (never pools families)
python3 acmmm/paper_a/a7_benchmark_cli.py score \
  --manifest <manifest_path> \
  --predictions <predictions_path> \
  --family FAMILY_A_B60P4 \
  --update 80 \
  --cohort INIT_FAIL \
  --wording orig_full \
  --n-boot 5000 \
  --boot-seed 20270101 \
  --output <result.json>
```

## 2. Prediction Import Schema (`a7_predictions_import_v1`)

Any future VLM can be evaluated without touching scoring code by exporting a JSON file with arbitrary `model_id`:

```json
{
  "schema_version": "a7_predictions_import_v1",
  "model_id": "qwen2_5_vl_7b_lora_r8",
  "baseline_predictions": [
    {"seed": 42, "pair_key": "q1__q2", "orig_full": 0, "orig_yn": 0, "swap_full": 0, "swap_yn": 0}
  ],
  "arm_predictions": [
    {"arm_id": "FA__...", "update": 80, "pair_key": "q1__q2", "orig_full": 1, "orig_yn": 1, "swap_full": 0, "swap_yn": 0}
  ],
  "replay_predictions": [
    {"seed": 42, "update": 80, "pair_key": "q1__q2", "orig_full": 0, "orig_yn": 0, "swap_full": 0, "swap_yn": 0}
  ]
}
```

Required fields ensure strict alignment:
- Every `baseline_predictions` record is keyed by `(seed, pair_key)`.
- Every `arm_predictions` record is keyed by `(arm_id, update, pair_key)`.
- Missing baseline or arm predictions raise a hard `KeyError` (never silently dropped or imputed as 0).
- Empty cohorts (`INIT_FAIL` or `INIT_MAST` with 0 eligible targets in an intervention) return `NA` / `null` (never 0).
- The three families (`FAMILY_A_B60P4`, `FAMILY_B_B60P4`, `FAMILY_B_B62P2`) are strictly separated; pooling is rejected.

## 3. Model-Specific Failure-Conditioned Construction Requirements (Future VLMs)

When replicating on modern VLMs (e.g., LLaVA, Qwen-VL, InternVL, PaliGemma):
1. **Family A (`FAMILY_A_B60P4`) is model-agnostic:** Its 960 interventions (`3 draws × 5 seeds × 32 comps × 2 rotations`) depend only on GQA train-only pair banks and are directly reusable as-is.
2. **Family B (`FAMILY_B_B60P4`, `FAMILY_B_B62P2`) is model-specific:** Because Family B substitutes *only* `u0 orig_full` failures into the focal/alternative blocks, a new VLM **must** regenerate its own `u0` baseline failure flags on the fixed Tier-B pair bank before constructing its own Family B partitions (`B60+4`, `B62+2`, `INFEASIBLE`). Never reuse CLIP-ViT-B/16 Family B manifests for a different VLM.
3. **Answer-head vs open-ended decoding:** For generative VLMs, record both strict full-vocabulary exact-match pair accuracy (`orig_full`/`swap_full`) and binary yes/no forced-choice or log-probability margin accuracy (`orig_yn`/`swap_yn`), plus optional log-odds margins `(d11, d22, d12, d21)` for `V/Q/I` decomposition.
4. **Update-budget alignment:** Maintain identical background replay schedules, identical core slot ordering, and explicit `u80`/`u160` (or equivalent matched step budgets) with a matched `REPLAY128` control arm.
5. **No test/val/sealed contamination:** Construct strictly from authorized GQA `train_balanced_questions.json` and `train_sceneGraphs.json`.

## 4. Checkpoint, Storage & Reusable Artifact Map

| Artifact | Location | Scope |
|---|---|---|
| A7-1A private manifests & schedules | `$ACMMM_DATA/paper_a-a7_1a/a7_1a_manifests_and_schedules_private.json` (`22 MiB`, SHA `7f4e2bc8...`) | Private |
| A7-1B retained checkpoints (`3,592` files) | `$ACMMM_DATA/paper_a-a7_1b/checkpoints/` (`~40 GiB` du / `30.97 GiB` apparent) | Private |
| A7-2 compact prediction cache (`NPZ + JSON`) | `$ACMMM_DATA/paper_a-a7_2/a7_1b_predictions_{cache,index}_private.{npz,json}` | Private |
| A7-2 pair semantic audit table | `$ACMMM_DATA/paper_a-a7_2/a7_2_pair_semantic_audit_private.json` | Private |
| A7-2 offline human annotation package | `$ACMMM_DATA/paper_a-a7_2/annotation_package/annotate_offline.html` + `images/` symlinks | Private |
| GQA train-only metadata | `$ACMMM_DATA/paper_a-a5_0b/train_only/{train_balanced_questions,train_sceneGraphs}.json` | Private |
| GQA train images | `$ACMMM_DATA/paper_a-a5_1c0/train_images/` | Private |
| A7-1B disclosed numerical tolerance | `2.066e-05 <= 1e-4` (CPU-vs-A6000 FP32 AdamW replay, `A7_1B_VERIFY_RECEIPT.json`) | Public |
| A7-2 public tables & receipts | `acmmm/paper_a/A7_2_*.csv`, `acmmm/paper_a/receipts/A7_2_*.json` | Public |

## 5. Preserved Numerical Tolerance Amendment

A7-2 explicitly preserves the disclosed A7-1B CPU-vs-A6000 FP32 AdamW replay difference (`2.066e-05 <= 1e-4`, recorded in [A7_1B_VERIFY_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A7_1B_VERIFY_RECEIPT.json)). No further numerical thresholds are relaxed in A7-2.
