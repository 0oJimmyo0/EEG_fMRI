# A8-1A — Modern VLM Integration and Baseline Pipeline

- **Stage:** `A8-1A` (branch `codex/acmmm-audit`, starting HEAD `76ecbd6b73dd6a7cb271977855059c7a014af238`)
- **Pre-execution protocol freeze commit:** `e991f6e` ([A8_1A_FROZEN_PROTOCOL.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A8_1A_FROZEN_PROTOCOL.json), SHA-256 `eff72c6ec949779fa6071116b329f543685ba6f748bf2d494ed14d1f1435b853`)
- **Status:** `A8_1A_ADAPTER_READY` / `A8_1A_RECONCILE_COMPLETE` / `A8_1A_VERIFY_PASS` / **`NO_ELIGIBLE_LOCAL_VLM_CHECKPOINT`**
- **Scope:** Local VLM inventory, reusable model-independent VLM adapter, synthetic software tests, exact acquisition requirements, analytical resource estimates, and A7-2 technical limitation resolutions (`of|s` diagnosis & hierarchical-vs-pooled utility reconciliation). **Zero unapproved downloads, zero remote code, zero environment modifications, zero synthetic results substituted for real-model evaluation, zero corrective training, zero GPU used.** **STOP after A8-1A.**

## 1. Local Model & Environment Inventory (Definitive Blockers)

Checked `$ACMMM_DATA/hf_cache/hub`, `~/.cache/huggingface/hub`, `$ACMMM_DATA` (maxdepth 4), and `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/{data,venvs}`:

- **Eligible local VLMs found:** **`0` (`eligible_local_vlm_found = false`)**.
  - `$ACMMM_DATA/hf_cache/hub/` and `~/.cache/huggingface/hub/` are empty (`version.txt` only).
  - Only local `.safetensors` encoder: `$ACMMM_DATA/paper_a-a3_11b0/encoders/wav2vec2-base-960h` (audio-only, not a VLM).
  - Only local vision-language backbone: frozen CLIP ViT-B/16 (`$ACMMM_DATA/paper_a-a4_1b/refs/CLIP` + cached embeddings in `paper_a-a5_1c1/`).
- **Python environment inventory:**
  - `a3-11b0-py310` (`Python 3.10.13`): `torch 2.0.1+cu118`, **`transformers 4.44.2`** (below Qwen2.5-VL's `>= 4.49.0` requirement), `safetensors 0.8.0`, `huggingface_hub 0.36.2`, `PIL 11.1.0`; **missing** `peft`, `accelerate`, `qwen_vl_utils`, `bitsandbytes`.
  - System `python3` (`3.11.4`): `torch 2.12.1`, `PIL 12.1.0`; missing `transformers`, `peft`, `accelerate`, `qwen_vl_utils`, `safetensors`, `huggingface_hub`.
  - `hac-mmdg-py310` (`Python 3.10.13`): `torch 2.0.1+cu118`, `PIL 11.1.0`; missing `transformers`, `peft`, `accelerate`.
- **Exact acquisition requirements (for future approved stage, NOT executed in A8-1A):**
  1. Create a separate approved environment (preserving `a3-11b0-py310` untouched for historical replay) with `transformers>=4.49.0`, `accelerate`, `peft`, `qwen-vl-utils`, and `safetensors`.
  2. Download and pin SHA-256 of prioritized checkpoint: **`Qwen/Qwen2.5-VL-3B-Instruct`** (Apache-2.0, `~7.5 GiB` BF16; fallback `OpenGVLab/InternVL2_5-2B`, MIT, `~4.4 GiB`; or `llava-hf/llava-1.5-7b-hf`, `~14.1 GiB`).

## 2. Reusable VLM Adapter & Unit Tests

- **Adapter:** [a8_1a_vlm_adapter.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/a8_1a_vlm_adapter.py) (`v1.0.0`, `local_files_only=True`, `trust_remote_code=False`).
  - Deterministic chat prompt builder (`gqa_yn_strict_v1`) and image preprocessor specs.
  - Strict 4-way answer normalization (`valid_yes`, `valid_no`, `invalid_other`, `abstain`) — never collapses invalid/abstaining answers to `no`.
  - Tokenizer-aware multi-token sequence log-likelihood comparison (`score_multitoken_sequence_logprob`).
  - Original/swapped 2×2 scoring (`orig_full`, `orig_yn`, `swap_full`, `swap_yn`, `V/Q/I/R`), model-specific `u0` cohort partitioning, model-specific Family B feasibility builder (never reuses CLIP failures), `RepresentationSpec` metadata contract, LoRA config builder, and direct export to `a7_predictions_import_v1` for `a7_benchmark_cli.py`.
- **Unit tests (synthetic software verification ONLY, never real-model outcomes):** [test_a8_1a_vlm_adapter.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/test_a8_1a_vlm_adapter.py) — **`7/7 OK`** (`0.080s` inside SLURM `15609141`).
- **Executable LoRA-ready training config (no training run):** [A8_1A_QWEN25_VL_3B_LORA_CONFIG.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A8_1A_QWEN25_VL_3B_LORA_CONFIG.json) (`bf16`, `r=16`, `lora_alpha=32`, `AdamW lr=1e-4 wd=1e-4`, `alpha_corr=0.10`, `local_files_only=true`, `trust_remote_code=false`).

## 3. A7-2 Technical Limitation Resolutions

### 3a. Independent Semantic Reconstruction (Historical A7-2 Classifications Preserved)

Decomposed all `115` historically `CONTRADICTED` pairs in [A8_1A_SEMANTIC_DIAGNOSIS_SUMMARY.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A8_1A_SEMANTIC_DIAGNOSIS_SUMMARY.csv) and all `81` `of|s` pairs in [A8_1A_OFS_DIAGNOSIS.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A8_1A_OFS_DIAGNOSIS.csv) ([A8_1A_RECONCILE_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A8_1A_RECONCILE_RECEIPT.json)):

| Scope | `n` | `METADATA_SUPPORTED` | `UNCERTAIN` | `ABSENT_GROUNDING_EVIDENCE` | `PARSER_DISAGREEMENT` | `EXPLICIT_CONTRADICTION` |
|---|---|---|---|---|---|---|
| **ALL** | **`483`** | `205` (`42.44%`) | `163` (`33.75%`) | **`34` (`7.04%`)** | **`5` (`1.04%`)** | **`76` (`15.73%`)** |
| `in\|s` | `131` | `39` (`29.77%`) | `76` (`58.02%`) | `16` (`12.21%`) | `0` | `0` |
| `of\|s` | `81` | `0` (`0.00%`) | `0` (`0.00%`) | `0` | **`5` (`6.17%`)** | **`76` (`93.83%`)** |
| `on\|s` | `137` | `38` (`27.74%`) | `87` (`63.50%`) | `12` (`8.76%`) | `0` | `0` |
| `wearing\|o` | `134` | `128` (`95.52%`) | `0` | `6` (`4.48%`) | `0` | `0` |

- Historical transition mapping: `METADATA_SUPPORTED -> METADATA_SUPPORTED` (`205`), `UNCERTAIN -> UNCERTAIN` (`163`), `CONTRADICTED -> ABSENT_GROUNDING_EVIDENCE` (`34`), `CONTRADICTED -> PARSER_DISAGREEMENT` (`5`), `CONTRADICTED -> EXPLICIT_CONTRADICTION` (`76`).
- Every single `in|s`, `on|s`, and `wearing|o` historical contradiction is **absent grounding evidence** (`0` explicit contradictions); all `76` explicit contradictions are `of|s` positive endpoints where both IDs exist in SG yet the directed `of` edge is absent.

### 3b. Hierarchical (Primary) vs Pooled Replay-Adjusted Utility Reconciliation

Across all `72` rows (`3 families × 2 updates × 3 cohorts × 4 wordings`) in [A8_1A_UTILITY_RECONCILIATION.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A8_1A_UTILITY_RECONCILIATION.csv):
- **Primary weighting:** hierarchical (`target → non-empty intervention → draw → seed`).
- **Secondary reported alongside:** pooled (prevalence/target-count weighted).
- **`max |hier − pooled|`:** `0.040887` (`local − replay`), `0.011446` (`distant − replay`); exact arithmetic check error `8.67e-18`.

## 4. Analytical Resource Estimates (No Local Checkpoint — Unmeasured)

Reported in [A8_1A_VLM_RESOURCE_ESTIMATES.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A8_1A_VLM_RESOURCE_ESTIMATES.csv) (explicitly marked `analytical_unmeasured_no_local_ckpt`):

| Model | BF16 Wt | Infer / LoRA VRAM | Baseline `483` pairs | Frozen repr | `1,796`-arm head (time / ckpt) | LoRA `r=16` `160`-arm subset |
|---|---|---|---|---|---|---|
| `Qwen/Qwen2.5-VL-3B-Instruct` | `7.5 GiB` | `10 / 18 GiB` | `~0.047 GPU-h` | `7.55 MiB` | `~0.55 GPU-h` / `112.1 GiB` | `~6.04 GPU-h` / `13.1 GiB` |
| `OpenGVLab/InternVL2_5-2B` | `4.4 GiB` | `8 / 14 GiB` | `~0.028 GPU-h` | `7.55 MiB` | `~0.55 GPU-h` / `112.1 GiB` | `~3.55 GPU-h` / `7.7 GiB` |
| `llava-hf/llava-1.5-7b-hf` | `14.1 GiB` | `16 / 28 GiB` | `~0.088 GPU-h` | `15.09 MiB` | `~0.55 GPU-h` / `112.1 GiB` | `~11.38 GPU-h` / `24.7 GiB` |

Note: For `1,796`-arm frozen-representation replication, storing compact predictions instead of full `u80+u160` checkpoints drops storage from `112.1 GiB` to `<1 GiB`.

## 5. Independent Verification & Resources

- **Standalone zero-production-import verifier ([a8_1a_verify.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/a8_1a_verify.py)):** **`A8_1A_VERIFY_PASS`** (`0.01s` in SLURM `15609141`, [A8_1A_VERIFY_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A8_1A_VERIFY_RECEIPT.json)). `semantic_sum_mismatch = 0`, `ofs_count_mismatch = 0`, `utility_diff_err = 8.67e-18`, `unapproved_download_flag = 0`, `remote_code_enabled = 0`, **`7/7` exact mutation rejections**.
- **A8-1A resources used:** CPU `15609141` (`00:01:04` × 2 ≈ **`0.036 / 30.0` core-h**), GPU **`0.0`**, new private storage **`<1 MiB / 30.0 GiB`**.

## 6. Exact Blockers & Stop Boundary

- No eligible local VLM checkpoint (`Qwen2.5-VL`, `InternVL`, `LLaVA`).
- No approved environment containing `transformers>=4.49.0`, `peft`, `accelerate`, and `qwen-vl-utils`.
- Real-model baseline inference and VLM-specific Family B reconstruction are deferred until an approved checkpoint and environment are provisioned.

**STOP after A8-1A.**
