# P6-C — Initialization and Source Audit (Architecture-Matched Fully Random Encoders)

Status: **PASS — Task-1 synthetic qualification only; no real EEG/targets were opened.** Created `2026-12-20T21:07:47Z`. Config SHA-256 `8b756135af0822361abe73dd50dd14c26ed57bc33cdfa0da1755c4820c8e77b8`. Checks: 90; failures: 0.

## Official sources and initialization semantics

- **F1 CBraMod:** official source revision `b9e961003214326972c567eff390e75b0287e32a` (`models/cbramod.py` SHA-256 `caa7c5a0…74a14`); random arm constructs official `CBraMod()` after the frozen seed protocol, replaces `proj_out` with `Identity` identically to the pretrained arm, and never loads the checkpoint or calls `torch.load`/`load_state_dict`. Every learned parameter (208 state tensors, 4,883,800 parameter elements after Identity head treatment) is initialized by official constructor/default plus official `_weights_init` under seed; the sole fixed non-learned parameter `patch_embedding.mask_encoding` is a zero vector with `requires_grad=False` and remains byte-identical to the pretrained arm and across all seeds. No tokenizer/quantizer exists in its forward path.

- **F2 LaBraM Base:** official source snapshot contract `c431221e6cfd23dbfa9950e0180682fb322b0548` (`modeling_finetune.py` SHA-256 `7b3514c9…c29d88`, README `e5f410f3…7ba40`); random arm constructs official `labram_base_patch200_200(num_classes=0, use_mean_pooling=False, init_values=0.1)` after the frozen seed protocol without loading `labram-base.pth`. All 221 state tensors (5,819,936 parameter elements) including TemporalConv patch embedding, `cls_token`, `pos_embed` (129×200), `time_embed` (16×200), 12 transformer blocks/layer-scale gammas/norms are official-constructor initialized under seed; head is `Identity`; no fixed non-learned parameters or buffers. **Tokenizer audit:** LaBraM pretraining used a separate VQ-NSP neural tokenizer (`vqnsp.pth`) to generate discrete pretraining targets; released downstream `modeling_finetune` forward uses `TemporalConv` patch embedding and **does not instantiate, import, load or invoke the VQ-NSP quantizer/codebook**. `vqnsp.pth` is not loaded in either arm. Therefore P6-C primary control is **fully random downstream encoding**, not tokenizer-only/partially pretrained; a hypothetical tokenizer-only control is deferred/not proposed.

- **Frozen seed protocol:** `random.seed(seed)` → `numpy.random.seed(seed)` → `torch.manual_seed(seed)` → `torch.cuda.manual_seed_all(seed)` if CUDA available; construct official model on CPU, then freeze `requires_grad_(False)`, `eval()`, move to device. No checkpoint path is passed to the random builder and guarded `torch.load`/`load_state_dict` calls were zero for all ten constructions.

- **Matched inference contract:** identical P6-A1 Track A preprocessing/channels/support/patching/µV/100 scaling, F1 CUDA autocast fp16 batch 16 / F2 batch 8, pooled ordered19ch 800-d float32, eval/no-grad/inference mode, same pooling as P6-B1 pretrained arms.

## Architecture/provenance and synthetic parity results

| Encoder | State fingerprint (SHA-256, public model identity) | State tensors / parameter numel | Learned / fixed / buffers | Key-layout equal pretrained | Fixed tensor equal pretrained | Learned tensors equal pretrained | Checkpoint loaded |
|---|---|---|---|---|---|---|---|
| F1_random_seed11 | `c565ab583dacf5d99206d46994935f6a502af1196e143cdef33ebe9da38e0ae3` | 209 / 4,883,800 | 208 / 1 / 0 | True | True | 0 | False |
| F1_random_seed23 | `bc349fd0aac91574c2aec7dc7e19f3a9b9e5f6330c2f5f3c25c4687e82f31782` | 209 / 4,883,800 | 208 / 1 / 0 | True | True | 0 | False |
| F1_random_seed47 | `6be5425b829c172000fa242be61a7f01bed0ed0d5c1585b7c543ad3503f9520c` | 209 / 4,883,800 | 208 / 1 / 0 | True | True | 0 | False |
| F1_random_seed89 | `459bbaf617976749612cd8fc6760f13aa78798ba3ee54b4b523b3ccf23a90833` | 209 / 4,883,800 | 208 / 1 / 0 | True | True | 0 | False |
| F1_random_seed137 | `475e5c43de260bfb2fdb665c07694a7eac1d8a55a218843588ecdc4b4a18c62d` | 209 / 4,883,800 | 208 / 1 / 0 | True | True | 0 | False |
| F2_random_seed11 | `c5355b04cbc998e2f7664e497eb37c92a4f127868d1b4d625cc0dac6c0f73cd9` | 221 / 5,819,936 | 221 / 0 / 0 | True | True | 0 | False |
| F2_random_seed23 | `5eff0ccc2c4f0da65812a25f4cbf2d09a8f07f6bcff0803cc371f1c447fd6b65` | 221 / 5,819,936 | 221 / 0 / 0 | True | True | 0 | False |
| F2_random_seed47 | `4732f948e80fea8a1af2d332efc1c0fa4826c15fadc9db9ad1b2260fe4c3fdf1` | 221 / 5,819,936 | 221 / 0 / 0 | True | True | 0 | False |
| F2_random_seed89 | `03e2854b82b993d05a79e5f4b5eb5f75135199634bf33c153b7802a0f6c6d97a` | 221 / 5,819,936 | 221 / 0 / 0 | True | True | 0 | False |
| F2_random_seed137 | `98a1e9e7509785fbae39ad98ed562fd021e11e0a885e3b9d4c098e5da5802dc3` | 221 / 5,819,936 | 221 / 0 / 0 | True | True | 0 | False |

- Same-seed construction deterministic (two independent constructions per encoder identical state fingerprint) and all 10 cross-seed/architecture state fingerprints are distinct; pretrained and random state fingerprints differ.

- Synthetic forward parity (state/weights from random arm; direct official-source forward vs P6-A1 pooling adapter, CUDA autocast): worst F1 abs/rel `0.000e+00`/`0.000e+00`, F2 `0.000e+00`/`0.000e+00` within tolerances (atol `1e-4`, rtol `1e-3`).
- Repeat determinism worst abs/rel: F1 `0.000e+00`/`0.000e+00`, F2 `0.000e+00`/`0.000e+00`; batch-1 vs batch-4 consistency worst abs/rel F1 `1.981e-03`/`1.656e-04`, F2 `1.462e-06`/`1.269e-06`. Channel permutation changes every encoder output; state fingerprints unchanged after synthetic inference.

- **P0 dispatch defect addressed:** P6-C stores each encoder cache/metadata/index/record under explicit deterministic `encoder_id` (architecture+seed) and state fingerprint bound to this audit; random extraction never reads checkpoint paths and dispatch rejects pretrained/random or cross-seed overlap.

- Detailed per-key provenance (key, shape, dtype, numel, requires_grad at construction, role, tensor digest) is preserved in the private qualification receipt; public receipt `P6C_TASK1_QUALIFICATION_RECEIPT.json` records aggregate identities and synthetic checks. Resource usage is recorded in the P6-C private resource ledger. **No real data access occurred in Task 1; independent Task-1 verification is required before pre-access freeze/extraction.**

