# TIL-1R Task D: HAC Executable Preflight Report

**Date:** 2026-12-18  
**Official Implementation:** `MMDG_Benchmark/Action recognition` (`82180e88b18004c8a21de79c02d7044424b0cbb9`)  
**Status:** **TECHNICALLY READY** (isolated Python `3.10.13` environment + both official checkpoints verified; `0` B HAC video/audio payload downloaded, `0.0` GPUh used).

---

## 1. Isolated Environment & Package Compatibility

- **Isolated Environment:** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/envs/hac-mmdg-py310` (`4,824,117,233` B = `4.49 GiB`; `venv-nifti` left completely untouched).
- **Package Compatibility Findings:**
  1. `mmcv-full==1.2.7` has **no prebuilt wheel** for `torch==2.0.1+cu118` at `https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.1/index.html` (source build fails with `ModuleNotFoundError: No module named 'pkg_resources'`).
  2. Pure-Python `mmcv==1.2.7` + `mmaction2==0.13.0` + `opencv-python-headless==4.10.0.84` + `torch==2.0.1+cu118` + `torchvision==0.15.2+cu118` + `numpy==1.24.4` + `pandas==2.2.3` + `scipy==1.15.1` + `soundfile==0.14.0` + `imageio==2.38.0` + `addict` + `pyyaml` + `yapf` install and import cleanly.
  3. **Vendored `mmaction/` Note:** `MMDG_Benchmark/Action recognition/mmaction/` lacks `__init__.py` and `datasets/`, so `mmaction2==0.13.0` from `site-packages` handles `init_recognizer` and `ResNet3dSlowFast.forward(clip)` (`backbone(clip)`).

---

## 2. Official Checkpoints & Deterministic Batch-One Smoke

Verified via `acmmm/til/diagnostics/til1r_hac_encoder_smoke.py` (`hac_encoder_smoke.json`, `device="cpu"`):

| Encoder | Official URL & Size | Verified SHA-256 | Strict Load & Forward | Output Shapes & Determinism |
|---|---|---|---|---|
| **SlowFast R101 RGB** | `https://download.openmmlab.com/mmaction/recognition/slowfast/slowfast_r101_8x8x1_256e_kinetics400_rgb/slowfast_r101_8x8x1_256e_kinetics400_rgb_20210218-0dd54025.pth` (`252,351,138` B) | `0dd540259c38edd49879c2d1995417a708212bd86c460022e836ab01330dda34` | `init_recognizer(..., use_frames=True)` PASS (`eval()`, `requires_grad=False`) | `x_slow`: `[1, 2048, 8, 7, 7]`, `x_fast`: `[1, 256, 32, 7, 7]`, `v_emd`: `[1, 2304]`; `finite=True`, `max_diff=0.0` |
| **VGGSound Audio (`AVENet`)** | `https://www.robots.ox.ac.uk/~vgg/data/vggsound/models/H.pth.tar` (`136,026,579` B) | `6d89897c2e9be11ff296799137eedc7bbfbedae0cce2d7e70a7aab83f379535f` | `AVENet.load_state_dict(strict=True)` PASS; `AudioAttGenModule` (`strict=False`) leaves `layer4.*` randomly initialized | `audio_feat`: `[1, 256, 17, 63]`, `a_emd`: `[1, 512]`; `finite=True`, `max_diff=0.0` |

---

## 3. Implications of Pooling & `AudioAttGenModule` Findings for Interaction Observability

1. **Temporal Token Exposure:** Both encoders expose intermediate spatiotemporal (`x_slow`: `T=8`, `x_fast`: `T=32`) and spectrotemporal (`audio_feat`: `F'=17, T'=63`) maps before global average pooling.
2. **Frozen Feature Extraction Contract:** For frozen feature extraction without fine-tuning, extracting globally pooled `AVENet` `audio_feat.mean(dim=(2, 3))` (`256-D`) uses **100% pretrained weights**, whereas `AudioAttGenModule` (`512-D`) routes through `layer4.*` weights that are **randomly initialized** under `train_ERM.py:341` (`strict=False`, `27` missing keys) unless fine-tuned in the official ERM positive control.
3. **Pooling Trade-off:** Global spatiotemporal/spectrotemporal pooling (`2304-D` RGB + `256-D` `AVENet`) tests action-level semantic complementarity, whereas retaining the `T=8` / `T'=63` temporal axis enables fine-grained temporal-alignment diagnostics.
