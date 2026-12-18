# TIL-1-H: HAC Technical Preflight & Execution Proposal (RGB + Audio Only)

**Date:** 2026-12-18  
**Status:** Technical preflight only (`0` B HAC downloaded, `0` GPUh spent during TIL-1-V).  
**Official Dataset:** `https://huggingface.co/datasets/hdong51/Human-Animal-Cartoon`  
**Official Implementation:** `MMDG_Benchmark/Action recognition` (`82180e88b18004c8a21de79c02d7044424b0cbb9`)

---

## 1. Official Environment Specification & ACCRE Compatibility

From `MMDG_Benchmark/README.md` (L107–121) and `Action recognition/dataloaders/dataloader_HAC.py` (L1–100):
- **Pinned upstream stack:** `Python 3.10.19`, `torch 2.0.1+cu118`, `torchvision 0.15.2+cu118`, `mmaction2 0.13.0`, `mmcv-full 1.2.7`, `numpy 1.23.5`, `pandas 1.4.2`, `scipy 1.10.1`, `soundfile 0.11.0`, `imageio` (`imageio.v3`).
- **Incompatibility with `venv-nifti`:** `venv-nifti` runs Python `3.11.4` + PyTorch `2.12.1` and lacks `mmcv-full`, `soundfile`, and `imageio`. `mmcv-full==1.2.7` requires CUDA `11.8` + `torch 2.0.1` ABI and will not build cleanly against Python `3.11` / PyTorch `2.12`.
- **Isolated Environment Strategy (preserving `venv-nifti` untouched):**
  1. Create a dedicated isolated Conda/venv environment outside the Git worktree under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/envs/hac-mmdg-py310` (or an Apptainer/Singularity container built from `pytorch/pytorch:2.0.1-cuda11.8-cudnn8-devel` on ACCRE).
  2. Install pinned `mmcv-full==1.2.7` (`-f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.1/index.html` or source build with `CUDA_HOME` matching CUDA `11.8`), `mmaction2==0.13.0`, `soundfile==0.11.0`, `imageio`.
  3. **Potential Blockers:** Prebuilt `mmcv-full==1.2.7` wheels on OpenMMLab exist primarily for `torch 1.7–1.10` + `cu110/cu111`; `torch 2.0.1+cu118` may require building `mmcv-full==1.2.7` from source on an ACCRE GPU/build node (`gcc`, `nvcc` 11.8) or verifying `MMDG_Benchmark`'s `Action recognition/mmaction/` local tree compatibility.

---

## 2. Proposed Acquisition & Extraction Manifest (RGB + Audio Only)

Optical flow (`--use_flow`, `slowonly_r50_8x8x1_256e_kinetics400_flow`) is **strictly excluded** (`0` B).

| Asset | Source | Expected Size / Count | Destination |
|---|---|---|---|
| **HAC Splits & Metadata** | `hdong51/Human-Animal-Cartoon` (`HAC_Splits/HAC_{train,test}_only_{human,animal,cartoon}.csv`) | `< 1 MB` (`6` CSVs, `7` classes) | `acmmm-data/til1h-hac/HAC_Splits/` |
| **HAC RGB Videos + Audio** | `hdong51/Human-Animal-Cartoon` (`{human,animal,cartoon}/{videos,audio}/`) | `~18–25 GB` (RGB + WAV only, excluding `flow/`) | `acmmm-data/til1h-hac/HAC/` |
| **RGB Encoder Checkpoint** | OpenMMLab `slowfast_r101_8x8x1_256e_kinetics400_rgb_20210218-0dd54025.pth` | `~250 MB` (`2048-D` or `2304-D` SlowFast penultimate) | `acmmm-data/til1h-hac/checkpoints/` |
| **Audio Encoder Checkpoint** | VGGSound `http://www.robots.ox.ac.uk/~vgg/data/vggsound/models/H.pth.tar` -> `vggsound_avgpool.pth.tar` | `~95 MB` (`AVENet` `512-D` audio embedding) | `acmmm-data/til1h-hac/checkpoints/` |

- **Estimated Transfer:** `~19–26 GB` (within `50 GB` cap if optical flow is excluded).
- **Estimated Peak Storage:** `~32–40 GB` including isolated `hac-mmdg-py310` env (`~6 GB`), extracted RGB+Audio features (`~0.2 GB`), and raw clips.
- **Estimated Compute:** `~2.0–4.0` A6000 GPU-hours for single-pass frozen SlowFast + VGGSound feature extraction across `human`, `animal`, `cartoon`, plus `< 0.5` CPU-core-hours for 5-seed TIL-1-V readout & replay evaluation.

---

## 3. Execution Gate Before Acquisition
1. Verify isolated `hac-mmdg-py310` environment imports `mmcv`, `mmaction`, `soundfile`, `imageio.v3`, and loads both official checkpoints cleanly on an ACCRE A6000 node **before** downloading the `~19–26 GB` video/audio payload.
2. Enforce exact 4-way `group_id`-disjointness (clip/video-level disjointness across `source_train`, `source_select`, `source_assess`, `target_assess`) and `0` test-time adaptation.
