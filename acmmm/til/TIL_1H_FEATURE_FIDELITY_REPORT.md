# TIL-1H H1.3 — HAC Feature Fidelity Report

**Date:** 2026-12-18
**Official Reference Revision:** `MMDG_Benchmark` `82180e88b18004c8a21de79c02d7044424b0cbb9` (`Action recognition/`)
**Isolated Environment:** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/envs/hac-mmdg-py310` (`Py3.10.13`, `torch==2.0.1+cu118`, `mmaction==0.13.0`, `mmcv==1.2.7`, `numpy==1.24.4`, `soundfile==0.14.0`, `imageio==2.38.0`, added `av==11.0.0+computecanada` local wheel `+19,925,524` B)
**Checkpoint Digests:** SlowFast R101 RGB `0dd540259c38edd49879c2d1995417a708212bd86c460022e836ab01330dda34`; VGGSound `AVENet` `6d89897c2e9be11ff296799137eedc7bbfbedae0cce2d7e70a7aab83f379535f`

---

## 1. Official Source Functions and Minimal Adapter

Pinned official paths inspected/reused:
- `Action recognition/dataloaders/dataloader_HAC.py`: `get_spectrogram_piece`, `HACDOMAIN.__getitem__` timing/video-loading semantics.
- `Action recognition/train_ERM.py`: official RGB+Audio feature path (`model.backbone.get_feature/get_predict`, `cls_head`, `AVENet(spectrogram)`).
- `Action recognition/configs/recognition/slowfast/slowfast_r101_8x8x1_256e_kinetics400_rgb.py`: `SlowFast R101` construction and evaluation `val_pipeline`.
- `Action recognition/VGGSound/model.py`, `tests` not used; `VGGSound/test.py::get_arguments` reused for `AVENet` architecture.
- `Action recognition/mmaction/` vendored tree audited in H0.3; actual imports resolve installed `mmaction==0.13.0` from isolated site-packages.

### 1.1 Confirmed Official-Code/Runtime Incompatibilities and Documented Adapter

Under the pinned official reference and installed `mmaction==0.13.0` / NumPy `1.24.4`, official `dataloader_HAC.py` cannot execute unmodified due to confirmed code/runtime mismatches:
1. `mmaction` `SampleFrames` uses removed `np.int` alias under NumPy `1.24` -> adapter applies minimal compatibility alias `np.int = int` in isolated process only.
2. Official `dataloader_HAC.py` decodes video with `imageio.v3.imread(..., plugin="pyav")` and passes in-memory `video=vid` into the pipeline, but installed `mmaction==0.13.0` `RawFrameDecode` ignores `video` and reads per-frame JPG files from disk. Adapter replaces only `RawFrameDecode` with `PreloadedVideoFrameDecode` selecting `results["video"][frame_inds]`; all other official transforms (`SampleFrames`, `Resize`, `CenterCrop`, `Flip`, `Normalize`, `FormatShape`, `Collect`, `ToTensor`) are reused directly from the official config.
3. Official `HACDOMAIN.__getitem__` unpacks `data, frame_inds = self.pipeline(data)` but installed `Compose` returns only the results dict. Adapter captures `frame_inds` immediately after official `SampleFrames` before `Collect` removes meta keys.
4. Official `HACDOMAIN` appends official train rows to target test when `source=False`; frozen protocol forbids target train use. Adapter drives rows explicitly from the frozen manifest, using target official test only.
5. Official `train_ERM.py` expects vendored `backbone.get_feature/get_predict` methods and a two-output `SlowFastHead`, absent in installed `mmaction==0.13.0`. Approved primary representation uses installed standard `model.backbone(clip)` + `cls_head.avg_pool` concat (`2304-D`), verified numerically equal to vendored `get_feature/get_predict` semantics in the smoke. `AudioAttGenModule` 512-D remains excluded (partially initialized `strict=False`, `27` missing keys).
6. Official dataloader dependency `imageio` `pyav` plugin required `av` package, absent in isolated environment; installed local `av==11.0.0+computecanada` wheel (`+19,925,524` B, under 500 MB package cap).

Adapter implementation: `acmmm/til/adapters/hac_adapter.py` (`PreloadedVideoFrameDecode`, official transform builder, official `get_spectrogram_piece` call, strict checkpoint loaders/verifiers, primary pooled encoders). Smoke script: `acmmm/til/diagnostics/til1h_hac_smoke.py`. Extraction script: `acmmm/til/diagnostics/til1h_hac_extract.py`.

---

## 2. Bounded Real-Recording Smoke (H1.3 Required Pre-Extraction Gate)

Ran on Slurm Job `15425819` (`1× NVIDIA RTX A6000`, `2` CPUs, `32G`, elapsed `00:00:47`, `COMPLETED`, exit `0:0`) on `6` deterministic `source_train` clips (`2` each from human, animal, cartoon; selected from frozen manifest only). Private smoke receipt: `acmmm-data/til1h-hac/derived/preprocessing_smoke_v1.json` (`status=PASS`).

| Fidelity check | Method / reference | Result |
|---|---|---|
| Video preprocessing parity | Adapted in-memory decoder + official config val pipeline vs official config val pipeline with real disk `RawFrameDecode` on identical lossless PNG frames | All 6 clips `max_abs_diff = 0.0` (`<=1e-6` tolerance; observed exact) |
| Audio spectrogram parity | Adapted official `get_spectrogram_piece` call vs independent re-invocation with identical samples/timing/samplerate/`training=False` | All 6 clips `max_abs_diff = 0.0` (`<=1e-6`) |
| Audio timing / samplerate | `start_time=frame_inds[0]/24.0`, `end_time=frame_inds[-1]/24.0`, `duration=len(samples)/samplerate`; samplerates recorded | Matched exactly; samplerate `16000` for all smoke clips; shape `[257,1004]` |
| SlowFast encoder parity | Approved primary pooled `backbone` + `cls_head.avg_pool` vs reference implementation of pinned vendored `get_feature`+`get_predict` on identical preprocessed clip tensors | `x_slow/x_fast/pooled` all `max_abs_diff = 0.0` (`<=1e-5`); pooled shape `[1,2304]`; finite |
| Audio encoder parity | Approved `AVENet` layer3 feature map mean-pool `256-D` vs official `aud_model(spec)[1]` reference | `max_abs_diff = 0.0` (`<=1e-5`); feature map `[1,256,17,63]`, pooled `[1,256]`; finite |
| Deterministic repeated forward | Same clip/spec forward twice, frozen eval, deterministic algorithms | All clips pooled `max_abs_diff = 0.0` (`<=1e-6`), both encoders |
| Frozen eval / checkpoint | Both models `eval()`, all modules training false, `requires_grad=False`, strict key reconciliation exact | SlowFast `1254/1254` keys, Audio `122/122` keys; SHA-256 matched |

---

## 3. Full Extraction (Authorized HAC Recordings)

Launched only after smoke passed. Slurm Job `15425871` (`1× NVIDIA RTX A6000`, `4` CPUs, `48G`, elapsed `00:06:53`, `COMPLETED`, exit `0:0`). Public-safe summary: `acmmm-data/til1h-results/hac_feature_extraction_summary_v1.json`; private receipt/catalog/features: `acmmm-data/til1h-hac/derived/features_v1/`.

| Item | Verified result |
|---|---|
| Clips extracted | `3,357` unique official CSV clip files (`human 1,363`, `animal 906`, `cartoon 1,088`); each extracted once; reusable across all LODO configs; includes `24` extra official-train overlap clips beyond manifest union for completeness (unused in roles) |
| Extraction failures | `0` failed (`3,357/3,357` ok); failure list empty; failure rows would have remained NaN (no zero substitution policy); no rows excluded silently |
| RGB features | `[3357, 2304]` `float32`; finite all; `0` all-zero rows; file SHA-256 `61f334ef99e07a21b24c25b2a8ab332b76a38fe3abede9e50290e810df487edf`; `30,938,240` B |
| Audio features | `[3357, 256]` `float32`; finite all; `0` all-zero rows; file SHA-256 `51c3a4d6b03cf7965cbd875c41bdfbbfb16f89024a77b413fd262e6b685d2d78`; `3,437,696` B |
| Feature-to-label / manifest identity | All manifest records map to catalog rows with matching domain/filename/label/group-hash; `0` link errors; all 7 classes in every role; catalog SHA-256 `db8f7852550bd65226901196efd2f0c0540376593347597670869893e26505c8` |
| Compute observed | Preprocess worker sum `1,327.04s` CPU (`4` workers; wall job `413s`), `420` encode batches of `8`; mean batch encode `0.2173s`, total `91.27s`; GPU peak allocated `1.267 GB`; deterministic flags enabled (`torch.are_deterministic_algorithms_enabled=True`, `cudnn.deterministic=True`, `cudnn.benchmark=False`) |
| Feature configuration | Official eval pipeline types: `SampleFrames(clip_len=32, frame_interval=2, num_clips=1, test_mode=True)`, `RawFrameDecode->PreloadedVideoFrameDecode`, `Resize(-1,256)`, `CenterCrop(224)`, `Flip(0)`, `Normalize(mean=[123.675,116.28,103.53], std=[58.395,57.12,57.375], to_bgr=False)`, `FormatShape(NCTHW)`, `Collect`, `ToTensor`; audio `get_spectrogram_piece` (`160000` samples, `signal.spectrogram(nperseg=512, noverlap=353)`, `log(spectrogram+1e-7)`, per-window mean/std with `std+1e-9`, `training=False`, no noise) |
| Output preprocessing shapes/dtypes | Video tensor `[1,3,32,224,224]` float32 for all clips; spectrogram `[257,1004]` float32 for all clips; `frame_inds` length `32` all clips |
| Audio samplerate / waveform | All `3,357` files `16000 Hz`; raw waveform global min `-1.0`, max `0.999969482421875` (`soundfile` float64, no extra rescaling; official function clips `[-1,1]` before spectrogram); training noise true count `0` |
| Clip duration / frames | Video frames `25–912`; audio durations `0.3413–30.3787 s` |
| Checkpoint/provenance | Strict exact load verification repeated in extraction: SlowFast `1254/1254` exact, Audio `122/122` exact; checkpoint SHA-256 match; official dataset revision `799cccce...`, official reference revision `82180e88...`; isolated env `/.../envs/hac-mmdg-py310/bin/python` |

### 3.1 Audio/Video Synchronization Limitation (Verified, Must Be Reported)

Official `dataloader_HAC.py` derives audio slice times as `start_time = frame_inds[0]/24.0`, `end_time = frame_inds[-1]/24.0`, hardcoding `24.0 fps`. Header-only inspection of all `3,357` official clip videos found native average frame rates:
- Only `297 / 3,357` clips (`8.85%`) are exactly `24.0 fps`; `217` distinct rounded rates observed; top rates: `30.0` (`1,035`), `25.0` (`726`), `29.97` (`637`), `24.0` (`297`), `23.976` (`246`), `15.0` (`69`), others.
- `95` clips have computed `end_time > audio duration` under official formula; official `get_spectrogram_piece` slices available samples and tiles if shorter than `160,000`.
- **Conclusion:** Following the pinned official preprocessing exactly preserves official code semantics but does **not** establish physical 24-fps-consistent audio/video synchronization for most clips. This is a dataset/official-code design limitation; no silent timing rewrite was performed. Temporal alignment conclusions for HAC must be treated as development-qualification limited; no temporal architecture is trained.

---

## 4. Resource Accounting (H1)

- **HAC recording payload downloaded:** `10,778,069,648` B exact (`<=` cap); extra pre-transfer HTTP Range central-directory metadata `1,884,829` B (required remote archive inventory, separate from authorized payload).
- **Package addition:** `av==11.0.0+computecanada` local wheel `+19,925,524` B (`<=500 MB` additional packages/checkpoints; `0` new checkpoints).
- **Persistent storage added:** `acmmm-data/til1h-hac/` `16,838,901,430` B apparent (`~15.68 GiB`; zips `10.78 GB` + extracted `6.01 GB` + features/receipts; projected peak within `30 GiB` cap) plus `til1h-results/` updates; no historical data deleted.
- **GPU-hours:** H1 smoke failed debug job `15425813` `12s` + successful smoke `15425819` `47s` + full extraction `15425871` `413s` = `472s` ×1 A6000 = `0.1311` GPUh; with H0 `0.0092` GPUh, `~0.1403` GPUh used of `4` GPUh total cap.
- **CPU-core-hours:** smoke/extraction Slurm allocated `2×47s + 4×413s = 1746s` = `0.485` core-hours; plus H0/tests/CPU analysis ~`0.6` core-hours; total `~1.1` core-hours of `8` cap.
- **Slurm job IDs:** `15425394` (H0 smoke, completed), `15425813` (H1 smoke debug failed path bug), `15425819` (H1 smoke completed), `15425871` (H1 extraction completed).
