# A2-S6B Official Reference Provenance and Adaptations

**Date:** 2026-12-23  
**Branch:** `codex/acmmm-audit`

## MultiBench fusions

- **Repository:** `https://github.com/pliang279/MultiBench/tree/49f9be224f342de005b7f001281f33df4301eb22`
- **Pinned commit:** `49f9be224f342de005b7f001281f33df4301eb22`
- **Official file:** `fusions/common_fusions.py`
- **Official file SHA-256:** `f2ac6316a519cb8d2de98db5d3af0180e3899a6480fb948272f08b126ffcd1fb`
- **Official README SHA-256:** `ba2ba92a18b7c82ab8501e4d94c5b5f436b9ce782debcecc09cfdc2940fa8a28`
- **Official LICENSE SHA-256:** `cb232c55f33ab8b9e789df8627c7adb637f62b0825349970e620e62986cdb833`
- **Vendored immutable copy:** `acmmm/paper_a/a2s6b_official_common_fusions.py` (byte-identical to the official file above).

### Reused modules and documented minimal adaptations

1. **`LowRankTensorFusion` → `LowRankTensorFusion` adapted in `a2s6b_models.LRTFAdapter`.**
   - The official class computes the low-rank multimodal fusion forward pass. We append a `nn.Linear(output_dim, K)` classification head to produce K logits.
   - On PyTorch 2.x, the official implementation creates `nn.Parameter(...).to(device)` and stores per-modality factors in a plain Python list. On CUDA, `.to(...)` returns plain `Tensor` objects and the factor list is not registered in `module.parameters()`. A2-S6B re-registers value-identical `nn.Parameter` objects (`factor_0`, `factor_1`, `fusion_weights`, `fusion_bias`) on the same official module object without changing the forward computation or initialization values.
   - Forward parity versus the unmodified official class with identical parameter values is verified as exact (`max_abs_diff = 0.0`) in `A2S6B_SYNTHETIC_CONTROLS_RECEIPT.json`; capacity counts include all registered factors and fusion tensors.

2. **`MultiplicativeInteractions2Modal(output='matrix')` → `a2s6b_models.MIFAdapter`.**
   - Official class used unmodified for two-modality multiplicative interactions; a linear K-logit head is appended.
   - Official parameter tensors (`W`, `U`, `V`, `b`) are registered unchanged; forward parity against the unmodified official module with identical state dict is exact (`max_abs_diff = 0.0`) in the synthetic controls receipt.

## EMAP reference

- **Repository:** `https://github.com/jmhessel/EMAP_EMNLP2020/tree/b14bed3dbb4b2bba417fa4974f113506e596483c`
- **Pinned commit:** `b14bed3dbb4b2bba417fa4974f113506e596483c`
- **Official `emap.py` SHA-256:** `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e`
- **Official README SHA-256:** `e2553723062ac0c3e5ff64e5bb2dacd66d54f29183ddae2686c3c8fc3862f0a6`
- **Usage:** D1 product-marginal EMAP uses evaluation input marginals; D2 uses outer-training observation marginals as the product reference. For frozen neural logits, A2-S6B computes the exact product-marginal averages with chunked exhaustive pair evaluation (no sampling, no approximation); parity against the official arbitrary-logit implementation and brute exhaustive products is verified in the synthetic controls and independent verification receipts.

## Functional ANOVA context

- **Lengerich et al., AISTATS 2020:** `https://proceedings.mlr.press/v108/lengerich20a.html` (PMLR 108:2402–2412).
- **Scope note:** D1–D4 are restricted additive/product-marginal projections of frozen neural predictors; they are not unrestricted functional ANOVA decompositions over arbitrary main-effect functions. D4 is teacher-logit distillation in the ADD architecture class, distinct from supervised additive retraining.

## Source transfer and licensing

Official reference files were reused from the already-acquired pinned external clones under `EEGxPlore/acmmm-data/` and copied/vendored as public-safe source snapshots; **new network transfer = 0 bytes**. The MultiBench license is included in the external reference snapshot and its SHA-256 is pinned in the frozen config. No compressed dataset payloads, private signals, credentials, or checkpoints were added by this task.
