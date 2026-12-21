# A2-H H3 — Official Pipeline Fidelity Audit and Synthetic Adapter Qualification

**Date:** 2026-12-20  
**Base HEAD:** `d2525577713c2daaa6600d3db9af402ba18765d2`  
**Public Receipt:** `acmmm/paper_a/receipts/A2H_PIPELINE_FIDELITY_RECEIPT.json` SHA-256 `56ef7006f2b6cb57e754fd87a404bb44927c6ac9ce169632a306b0fe57336f5a`  
**Status:** **`A2H_OFFICIAL_PIPELINE_FIDELITY_AND_SYNTHETIC_ADAPTER_QUALIFIED_AUDIT_ONLY`**  
**Overall classification hint:** `PARTIALLY_READY`

## 1. Pinned Sources and Static Audit Scope

Audited pinned SynIB source commit `3f3d3b86b7487a51175fe362e3b911ddd4c06e16` (29 HM source/config/script/doc files hashed and verified) plus official public MMF `8dbafaeadd60d66867d682752e005eb3daf3bf61` and fine-grained `845c5f8628209ae6f8d2f391aeb6eea2bb007a07` metadata/docs. **38/38 static source checks passed.** No real HM rows/images were read; no encoders/weights were loaded; no cache/feature extraction, real-data fitting/scoring or confirmation access occurred.

## 2. Official SynIB Hateful Memes Extraction / Cache

- **Encoder stack:** `CLIPVisionModel`/`CLIPImageProcessor` from `openai/clip-vit-base-patch16` (vision) and `AutoModel`/`AutoTokenizer` from `microsoft/deberta-v3-base` (`text_kind=encoder`).
- **Codebook defaults:** `image_subdir="img_clean"`, `image_size=224`, `batch_size=16`, `shard_size=2000`, `max_text_length=64`, `fp_dtype="float16"`. Cache record schema: `{id, label, text, img_tokens, img_pool, txt_tokens, txt_pool, txt_mask}`; sharded `.pt` files plus `manifest.jsonl`/`meta.json`.
- **Preprocessing:** RGB PIL image → `Resize((224,224))` → `CLIPImageProcessor(images=...)` pixel values → frozen `CLIPVisionModel`; vision tokens `last_hidden_state`, pooled `pooler_output` with `hidden[:,0,:]` fallback. Text tokenized with padding/truncation max length 64 → frozen text model; `encoder` kind pools CLS token `hidden[:,0,:]`; valid token positions retained. Cached tensors stored in fp16.
- **Documented provenance/reproducibility gaps:** `from_pretrained` calls lack pinned `revision`/`local_files_only`; cache `meta.json` records encoder names but no revision, download hash, license/use-terms or timestamp fields; missing image files are silently skipped with only a warning (can shrink cache); fp16 cache lacks full-precision parity reference; raw `HMDataset` loader uses `Resize((image_size,image_size)) + ToTensor` **without CLIP normalization**, differing from the cached `CLIPImageProcessor` path.

## 3. Official Fusion / Objective / Config and Discrepancies

- **Small-TF DeBERTa tier (`small_tf_deberta.json`):** `FusionIBModel_Mask`, `d_model=512`, `num_classes=2`, `fc_inner=128`, `dropout=0.1`, `cls_type="tf"`, `fusion_layers=2`, `clip_grad=false`; `HFTextEncoder` modality key `0`, native dim `768`, d_model `512`, `live_encode=false`, ckpt `microsoft/deberta-v3-base`, text_kind `encoder`; `CLIPVisionEncoder` modality key `1`, native `768`, d_model `512`, `live_encode=false`, ckpt `openai/clip-vit-base-patch16`.
- **Objective:** `FusionIBModel_Mask`/`SynIB` combines intact classification CE with KL synergy penalties under random/learnable Gaussian feature masking; perturb config `type=rand,p=0.5,p_min=0.3,p_max=0.7,fill=ema,noise_std=1.0,num_samples=1,steps=5,lr=0.1,tau=1.0,lsparse=1.0`; `multi_loss.multi_supervised_w={combined:1,c:0,g:0}`; bias infusion disabled; trainer weights multi-supervised losses by `w_loss`. `default_config_hm.json` uses seed `109`, train batch `32`, test batch `64`, cosine anneal `max_lr=0.001`, `warm_up_steps=100`, optimizer literal `Adaw` mapping to `optim.AdamW` (`lr=1e-4`, `weight_decay=1e-4`), early stopping max epoch 50 / validate every 50 / `validate_with="accuracy"`, `n_steps_stop=20`.
- **Methods audited:** `vanilla`, `synib`, `synib_u`, `masking_only_learned`, `masking_only_random`, `dnr`, `mmpareto`, `reconboost`, `mcr`, `uni_text`, `uni_image`, with hashes recorded.
- **Loaders/splits:** five splits `train/dev_seen/dev_unseen/test_seen/test_unseen`; four labelled. Cached `HM_MemmapDataloader` defaults train/`dev_unseen`/`test_seen`; train `shuffle=True, drop_last=True` **without local `torch.Generator` seed** (unlike raw loader); collate maps text modality `0`, image `1`; `img_mask` all True; text padded. `test_unseen` label `-1` passthrough cannot enter Paper A target roles.
- **Documentation/configuration conflicts (must resolve before exact reproduction claims):**
  1. `HM_CodeBook`/`hm_utils`/`build_cache.sh` default `img_clean` and warn `img` leaks OCR; `default_config_hm.json` sets `image_subdir="img"`; `phase_a_small_tf_deberta.sh` passes `--image_subdir img` and builds only train/`dev_unseen`/`test_seen` with batch 32/shard 4000, overriding epochs (`max_epoch=20`, `save_every_valstep=5`, `n_steps_stop=10`).
  2. `docs/REPRODUCE.md` documents HM seeds `109/27/3407` folds `0/1/2`, while `entrypoints/train.py` fold seed list begins `[109, 19, 337, ...]`.
  3. Method configs reference CEU artifacts `artifacts/ceus/hatefulmemes/*.pkl` **absent** from the pinned repository.
  4. `build_cache.sh` builds all five splits using default `clip_b16_deberta_base` stack; official scripts/configs are not internally consistent about image variant and split corpus.
- **MMF / fine-grained distinctions:** MMF uses Glove/word vocab max length 14, image Resize256/CenterCrop224/ToTensor/Normalize or Detectron features, original `img`; manual DrivenData registration+DLA required; converter supports `img.tar.gz`/`img` and password zip with four whole-zip checksum candidates plus `--bypass_checksum` (must not use). Fine-grained repo provides protected-category/attack annotations (`pc/gold_pc/attacks/gold_attack/gold_hate`) and ROC-AUC/F1 scorer, lacks template/phrase/source/group IDs and does not host `img_clean`; it is not a drop-in SynIB/MMF pipeline. Its public annotation payloads were not downloaded.

## 4. Synthetic Adapter / Leakage Guard Qualification

`HatefulMemesAdapter` (`acmmm/paper_a/benchmark_adapters.py`) requires `id, text, label, role, split, group_id, template_group_id, phrase_group_id, source_group_id, image_sha256, image_subdir` and non-empty manifest `provenance.source_version`; accepts only `image_subdir="img_clean"`; rejects unlabelled `test_unseen` from target roles; enforces role-disjointness across all six families (`group_id`, `template_group_id`, `phrase_group_id`, `source_group_id`, `image_sha256`, normalized text); removes confirmation rows from development bundle.

- **12/12 positive synthetic checks pass:** deterministic conversion; 20 synthetic rows; dataset id/classes 2; manifest determinism; `img_clean` metadata preserved; both classes in every role; array determinism; development excludes confirmation and keeps 16 rows; confirmation label/feature mutation leaves development bundle bits unchanged; 64-hex manifest/feature hashes.
- **25/25 negative fail-closed checks pass:** duplicate id / normalized text / image hash; cross-role leakage via each of `group_id`, `template_group_id`, `phrase_group_id`, `source_group_id`; OCR-leaking `img` variant rejected; unlabelled `test_unseen` rejected; empty text; missing/empty group families; label out of binary/bool/string; invalid role/split; missing provenance/source_version; feature row identity drift/row-count mismatch/missing modality/non-finite; missing class in confirmation role. Synthetic-only: real HM rows used `0`, confirmation modeling access `0`, fit/score calls `0`.
