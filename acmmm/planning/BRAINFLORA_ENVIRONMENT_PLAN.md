# BrainFLORA retrieval environment plan

**Planning only; no package installation was performed.**

## Source requirements

The pinned repository's `environment.yml` specifies Python 3.10 and a broad research environment; `requirements.txt` and `setup.py` include reconstruction, caption, preprocessing, logging and training packages not necessarily needed for fMRI retrieval. The public retrieval script nevertheless imports all three modality dataset modules, the unified model module, and the single-modality encoders even for an fMRI-only run. Those imports pull in `torch`, `torchvision`, `numpy`, Pillow, `requests`, OmegaConf, `transformers`, `diffusers`, `open_clip_torch`, `einops`, and `reformer_pytorch`. `diffusers`/`transformers` and `open_clip` are imported by dataset modules even if the precomputed feature cache means their model weights are not instantiated. The model import path requires `einops` and `reformer_pytorch` through `layers/SelfAttention_Family.py`.

The repository's stated low-level pins are `torch==2.0.1`, `torchvision==0.15.2`, `transformers==4.36.0`, `diffusers==0.25.0`, `accelerate==0.26.0`, and `einops==0.7.0`; its `requirements.txt` also declares unpinned `open_clip_torch`, `omegaconf`, `reformer_pytorch`, and other packages. Exact mutually compatible versions for a minimal eval-only lock are not supplied by the official project. Do not represent an inferred minimal requirements list as an officially supported environment.

## Read-only current environment check

In the current shell, Python is 3.11.4, Torch 2.12.1+cu132, torchvision 0.27.1, and CUDA reports unavailable. `transformers`, `diffusers`, `open_clip`, `omegaconf`, and `reformer_pytorch` are absent. This environment cannot execute the pinned evaluator as-is and does not match the repository's Torch/Torchvision pins. No GPU was available to this check. The official evaluator silently selects CPU when `--device cuda:0` is requested but `torch.cuda.is_available()` is false; an external preflight must fail closed before launch rather than accept that fallback.

## Isolated environment proposal for a later approved run

Create a new disposable environment separate from ICME and the shared shell, pinned to the BrainFLORA code revision. Begin with Python 3.10, the repository-matched Torch/Torchvision pair and a cluster-compatible CUDA runtime; add only the imported runtime dependencies listed above plus any transitive imports demonstrated by a static import trace. Do not `pip install -e .` or install the full broad `environment.yml` unless the import audit shows a required package. Do not remove an imported dependency simply to make the environment smaller. Freeze a full lockfile and record `pip check`, Python/Torch versions, CUDA build/driver and package hashes before running.

Keep the process credential-free, network-disabled after staged assets are verified, and unable to read private ICME/locked-test mounts. The official code's `torch.load(weights_only=False)` and pickle loader mean file hashes and process isolation are prerequisites. Since cached features exist, do not trigger the loader's fallback OpenCLIP model/weight download. Fail closed if the required feature cache is missing.

## Environment acceptance before F2

1. Match the pinned source's declared runtime family, with any justified deviations documented.
2. Import only through an isolated environment; no global or ICME packages changed.
3. Confirm the exact official cache path resolves before dataset construction.
4. Verify preloaded asset hashes before deserialization.
5. Confirm CUDA device/driver availability before launch and verify actual execution device; the evaluator itself falls back to CPU if CUDA is unavailable.
6. Record installed package versions and environment lock hash.
