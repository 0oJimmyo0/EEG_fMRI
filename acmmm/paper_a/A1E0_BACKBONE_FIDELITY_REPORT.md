# A1-E0 Official SynIB CREMA-D Backbone, Preprocessing, and Checkpoint Fidelity Report

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Status:** **PARTIAL — official source/preprocessing/model smoke PASS with documented caveats; pretrained CREMA-D backbone qualification BLOCKED by missing required checkpoints and native `torchaudio` resampling unavailability.** All smoke backbones are explicitly random/untrained official classes, **not** pretrained representations. Zero checkpoint downloads, zero training, zero GPU-hours.

## 1. Pinned SynIB Source and Config Provenance

Official MIT reference `kkontras/SynIB` commit `3f3d3b86b7487a51175fe362e3b911ddd4c06e16` in external `acmmm-data/paper_a-a1q/refs/SynIB`. Formal script verified SHA-256 hashes of:

- `src/synib/models/crema_d/crema_backbone_fusion_models.py` `077bad63289011118c8e937bf24eea3d65d131316ae67e1e0c4be3a0b89aea99`
- `src/synib/models/model_utils/backbone.py` `27416fffc1e0a9bca8e1e9b5ea2c8fd3ffe0919980d4d386816a1555ab4eb322`
- `src/synib/models/model_utils/fusion_gates.py` `a39f8942e240fce7869cc1b8fe11310d85bdbc29c8c31cc0751d213e9fb955e1`
- `src/synib/models/vlm/synib_mask_model.py` `5d40c11f8440ba0426440a77c7792b24cb2d70440f8c82e426f40821a6efee49`
- `src/synib/training/pipeline/helpers/Loader.py` `afb09a9298390f3b7e8289936ae7f7bfadc55db2c33a93ef5d83135ea8344758`
- `src/synib/mydatasets/Irony_Cremad/dataloader.py` `1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16`
- `run/configs/cremad/{default,synib,synib_u,uni_audio,uni_video,ensemble,mcr}.json` and `docs/REPRODUCE.md` (hashes in public receipt).

Public receipt: `acmmm/paper_a/receipts/A1E0_BACKBONE_FIDELITY_RECEIPT.json` SHA-256 `6c4bc80ce4ac61fa621b2c80e770718633872af9dc89b21b44d2e000a3dabf20`; private results `reference_v1/backbone_qualification_private_v1.json` SHA-256 `cc8138b2f79f48f82cbe643ac6444093b20fd3ccf17790138c62fd72eec144b0`. Script `a1e0_backbone_qualification.py` SHA-256 `0f52870431cabbb08ac6be5d14c91e89124cbe30bd44575ffcc51676168ed7c3`. Formal logs `e0d_backbone_qualification_formal_run__v0001.log` (pre-output-hash smoke) and `v0002.log` (final); dependency probes preserved.

## 2. Model/Feature/Pooling Semantics Verified from Official Classes

Official classes loaded from pinned file paths (not copied/reimplemented): `Audio_ResNet` and `Video_ResNet` from `synib.models.crema_d.crema_backbone_fusion_models`, with `synib_mask_model`, `fusion_gates`, and `backbone` modules loaded from their pinned files. Import-only optional dependency stubs were used for absent non-algorithmic packages `wandb` and `peft` (no-op logging/LoRA import shims; not used in linear ResNet forward). No model source code was modified.

| Property | Audio_ResNet | Video_ResNet |
|---|---:|---:|
| Total parameters | 11,173,831 | 11,180,103 |
| Trainable parameters (untrained) | 11,173,831 | 11,180,103 |
| State-dict key count | 122 | 122 |
| `pretrained_weights_loaded` | false | false |
| Weight source | official constructor random Kaiming/normal initialization | official constructor random Kaiming/normal initialization |
| Output `preds["combined"]` | `[4, 7]` | `[4, 7]` |
| Output `features["combined"]` | `[4, 512]` | `[4, 512]` |
| Output `nonaggr_features["combined"]` | `[4, 54, 512]` | `[4, 147, 512]` |

Initialization determinism: seed-0 state SHA-256 matched reinitialization exactly (`audio c280b745...e1ba`, `video cf33ed60...15ab3`).

## 3. Official Preprocessing Semantics and Bounded Development Smoke

Official `Irony_Cremad/dataloader.py` was inspected and its transform semantics reproduced for 4 bounded official-validation rows (`development_assess`; no test/confirmation rows):

- Audio: decode 16-bit mono WAV to float32 (`/32768`), tile three times and truncate to `sampling_rate*3`, clip to `[-1,1]`, `librosa.stft(n_fft=512, hop_length=353)` magnitude, `log(|STFT|+1e-7)`; target spectrogram shape `(257, 188)`; no clipping of estimates is applied.
- Video: torchvision `Resize((224,224), antialias=True)` + `ToTensor` (official validation transform), take first `num_frame=3` frames and zero-pad to `[3,3,224,224]`; official batch collation produces `[B,3,3,224,224]`.
- **Executed checks:** official STFT executed via external `librosa_probe` (`librosa 0.10.2.post1`); official video transform and model forward executed on CPU; all outputs finite/nonconstant; determinism repeat max abs diff `0.0`; row-permutation output max abs diff `0.0` for both audio and video (row identity preserved); output tensor SHA-256 hashes recorded in public receipt and replayed by independent forward.

**Source-parity classification: `PARTIAL`.** Exact official STFT/video-transform/model/pooling source was executed, but two deviations remain:
1. **Audio resampling substitute:** actual WAVs are 16,000 Hz while official config expects 22,050 Hz. Official loader uses `torchaudio.functional.resample`; `torchaudio` is absent on the host, and external probe `torchaudio==2.6.0` import failed with `OSError` loading `libtorchaudio.so` against existing PyTorch 2.12.1 (preserved logs). The smoke used a clearly labeled project substitute `scipy.signal.resample_poly(16k→22.05k)`; it is **not native parity**.
2. **Media layout:** official loader reads filesystem WAV/JPEG paths; acquired parquet embeds WAV/frame bytes in-memory. Parsing PCM16 and JPEG bytes was verified without changing signal semantics, but the official filesystem loader was not materialized.

## 4. Missing Pretrained Checkpoints and Source-Only Training Protocol (Not Executed)

Official configs require supervised unimodal encoder checkpoints loaded via `Loader.load_encoder` (`pretrainedEncoder.use=true`):

| Config | Encoder | Expected fold-0 checkpoint template |
|---|---|---|
| `synib.json` | `Audio_ResNet` | `unimodal_audio_fold0_lr0.001_wd0.0001_clsmlp_bs64.pth.tar` |
| `synib.json` | `Video_ResNet` | `unimodal_video_fold0_lr0.0001_wd0.0001_clsmlp_bs64.pth.tar` |
| `synib_u.json` | `Audio_ResNet` | `unimodal_audio_fold0_ir1.0_lr0.001_wd0.0001_clsmlp_bs64.pth.tar` |
| `synib_u.json` | `Video_ResNet` | `unimodal_video_fold0_ir1.0_lr0.0001_wd0.0001_clsmlp_bs64.pth.tar` |
| `ensemble.json` | both | same non-`ir` templates as `synib.json` |

- **Existing compatible weights found:** none (`existing_compatible_weights_found=[]`) in the pinned source/worktree or authorized external E0 storage. **Status: `BLOCKED_MISSING_PRETRAINED_CHECKPOINTS`.**
- Expected payload contract: `{'encoder_state_dict': ...}` or `{'best_model_state_dict': ...}`; `Loader._safe_torch_load` uses strict=False and logs missing/unexpected keys. Required state-dict key count is `122` for both instantiated official classes; exact key/shape list is in private results (keys include classifier heads; encoder/backbone weights must satisfy actual strict load checks before any claim).
- **Official source-only training commands (quoted, not executed):** `PYTHONPATH=src python -m synib.entrypoints.train --config run/configs/cremad/uni_audio.json --default_config run/configs/cremad/default.json --fold 0 --ironic_rate 1.0` and similarly `uni_video.json`; then `synib_u.json`/`synib.json` fusion commands with `--rmask random --l 1.0 --perturb_pmin 0.20 --perturb_fill ema` per `REPRODUCE.md`.
- **Source-only constraint for E1:** official configs train on the whole fold-train split; any approved source-only training must first freeze speaker-disjoint role manifests (currently blocked by E0c donor-graph obstruction unless role-local reconstruction is approved) and change only the data manifest/selection to fit on `source_train` and select on `source_select`; architecture/optimizer/feature definitions must stay official unless separately documented.
- **Provisional resource estimate (not measured; zero training done):** order-of-magnitude `1–5` A6000 GPU-hours per supervised unimodal backbone training run (ResNet18 over `3×224×224` frames or `257×188` spectrogram, batch 32, official early-stopping `validate_every=185`/`n_steps_stop=100`) plus fusion training; requires separate profiling/approval. No checkpoint download, training, or inference beyond the 4-row untrained smoke occurred; `do_not_call_untrained_pretrained=true`.

## 5. Conclusion and Required Next Decisions

The official model/preprocessing code path is pinned and executable on CPU for an untrained bounded smoke, with deterministic initialization/forward, correct output shapes, and row identity verified. **Pretrained CREMA-D backbone fidelity remains BLOCKED** by absent official encoder checkpoints; **exact native preprocessing parity remains BLOCKED** by missing/incompatible `torchaudio`. E1 must not treat untrained weights as learned representations or silently replace official resampling.
