# P6-A1 — Isolated Environment and Runtime Report

Status: **evidence recorded from the actual qualification environments and receipts; shared project environments were not modified.** Frozen qualification config v4 SHA-256 `983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b`; protocol v4 SHA-256 `cb92ebf6aa3573ea35dbcbf01f14b9f7c05187f795313ce79dd4ab57da460bcd`. Only the three private-allowlist training-role scans were read for bounded EEG inputs; no BOLD target pickle was opened/decoded; development/exposed-test partitions were not accessed.

## 1. Existing verified project-local environment (reused unmodified)

Used for conventional C1/C2 qualification and essential-model F1/F2 qualification. No package was installed, upgraded, or removed in this environment.

| Component | Recorded version |
|---|---|
| Python | 3.11.5 |
| PyTorch | 2.12.1+computecanada |
| CUDA runtime compiled with PyTorch | 13.2 |
| NumPy | 2.4.2+computecanada |
| SciPy | 1.17.0 |
| scikit-learn | 1.8.0 |
| MNE | 1.12.1 |
| timm | 0.4.12+computecanada |
| einops | 0.8.2 |

- F1 CBraMod / F2 LaBraM GPU runs executed on one allocated `NVIDIA RTX A6000`; PyTorch GPU runtime reported `torch.version.cuda = 13.2`; default CUDA autocast dtype `torch.float16`, matching the historical autocast fp16 precision contract for F1/F2. The exact CUDA runtime minor version differs from config planning notes only where noted below.
- This environment is the existing verified project-local environment; it was not modified during P6-A1 verification, closeout, or independent verification.

## 2. Task-local isolated environment for M1 Universal Brain Model Base (UBM)

Created privately under the P6-A1 qualification root; shared environments untouched. One isolated venv was created for the downloaded official checkpoint and pinned official source checkout. The official `universal_brain` package was imported directly from the pinned official source tree (not installed from an unverified mirror).

| Component | Recorded version / state |
|---|---|
| Python | 3.12.4 |
| PyTorch | 2.10.0+computecanada |
| CUDA runtime compiled with PyTorch | 12.9 (official README/planning expected CUDA 13.0; discrepancy recorded, not hidden) |
| NumPy | 2.5.3+computecanada |
| SciPy | 1.18.1+computecanada |
| scikit-learn | 1.8.0+computecanada |
| MNE | 1.13.2 |
| neuralset | 0.5.0 |
| neuraltrain | 0.5.0 |
| exca | 0.6.2 |
| safetensors | 0.8.0+computecanada |
| tokenizers | 0.23.2+computecanada |
| datasets | 5.2.0 |
| pyarrow | 26.0.1 (explicit manylinux_2_28 x86_64 wheel installed after platform-tag preflight issue) |
| torchdata | 0.11.0+computecanada |
| torchtitan | 0.2.2 |
| tensorboard | 2.22.0 |
| protobuf | 7.37.1 |
| einops | 0.8.2+computecanada |
| pydantic | 2.14.4 |
| transformers | not installed (not required by the qualified official import path; minimal subset) |

- **Dependency troubleshooting/attempts (all recorded in `P6A1_RESOURCE_LEDGER.md`):** initial dependency attempts hit CVMFS dummy `pyarrow` wheels and a scipy source build that was killed after ~25 minutes wall time; the minimal dependency path was resolved with a pinned manylinux pyarrow wheel installed with `--platform` because the host packaging tags did not advertise `manylinux_2_28`, followed by official-model import checks. `neuraltrain.models.transformer` and `universal_brain.load_encoder` / `load_processor` succeeded after the minimal dependency subset was complete.
- Runtime precision: weights/activations float32; no autocast enabled. Source inspection of installed official `neuraltrain 0.5.0` (`models/_titan.py::Attention.forward`) and root-cause debug jobs established that the official CUDA Ampere varlen-flash-attention path internally casts query/key/value to `torch.bfloat16` even when weights/activations are float32. This is recorded in config v4 `M1.precision.mode` and amendment v4; same-batch repeat determinism is exact `0.0`.
- Official processor runtime verified: `EegExtractor`, 200 Hz target, notch filter list `[50.0, 60.0]` (neuralset internally expands harmonics `[50,60,100,120]`), FIR band-pass `(0.1, 75.0)`, `RobustScaler`, `clamp=20.0`, `store_dtype=float16` in config, `ChannelPositions` MNI305 (`colin27_1020`). Whole-16-s vs two-8-s boundary alignment was exact `0.0`; Processor positions matched direct montage coordinates to `7.45e-9`.
- Official checkpoint load verified: 194 total checkpoint keys, 132 wrapped-model keys mapped/exact tensor equality, 62 excluded keys all belonging to other-modality tokenizers (`tokenizers.fmri`, `tokenizers.fnirs`, `tokenizers.ieeg`, `tokenizers.meg`); wrapped encoder parameters `85,371,520` (loaded state numel including fixed buffers `85,372,032`); `encoder_dim=768`; output `(batch, 304, 768)`.
- Preflight status: pinned source revision and checkpoint/config hashes verified; no checkpoint or source was fetched from an unverified mirror; overlap classification remains `UNKNOWN_INSUFFICIENT_DISCLOSURE`.

## 3. Task-local isolated environment for M2 Brain-OF Base

Created privately under the P6-A1 qualification root; shared environments untouched. The official Brain-OF code was imported directly from the pinned official source checkout.

| Component | Recorded version / state |
|---|---|
| Python | 3.14.2 |
| PyTorch | 2.10.0+computecanada (official README expects CUDA 13.0; runtime CUDA 12.9 recorded as discrepancy) |
| CUDA runtime compiled with PyTorch | 12.9 |
| timm | 1.0.12 |
| einops | 0.8.2+computecanada |
| NumPy | 2.5.3+computecanada (pinned requirements list 2.4.3) |
| SciPy | 1.18.1+computecanada (pinned requirements list 1.17.1) |
| lmdb | 2.2.0 |
| yacs | 0.1.8+computecanada |
| MNE | 1.13.2 (official requirement; installed in this isolated env before the successful M2 rerun) |
| matplotlib | 3.11.1+computecanada (transitive MNE requirement) |
| omitted training extras | scikit-learn, pandas, h5py, transformers, accelerate, torchmetrics, tensorboard and other official requirements.txt training/preprocessing packages are not installed in this minimal inference venv (recorded as a documented minimal-subset limitation, not a claim of full official training environment) |

- **Runtime troubleshooting/attempts:** first M2 qualification job `15454034` failed the synthetic immutable-state check because official Brain-OF MoE router `*.router.counts` diagnostic buffers mutate during `forward` even in eval mode; the checkpoint load itself was exact. The adapter's frozen `state_fingerprint` was corrected to fingerprint all named fixed parameters (47,539,000 elements) while checkpoint-to-model equality remains verified over the full state dict before the first forward. A subsequent attempt `15454045` failed immediately on missing `mne` in the Brain-OF venv; MNE 1.13.2 (official `requirements.txt`) was installed in the isolated venv, and the successful qualification was rerun. These are code/dependency defects, not tolerance relaxations; config v4 was unchanged.
- Runtime precision: deterministic float32 weights and forward under `torch.inference_mode()`, no autocast; official engine normally uses bfloat16 autocast during training/eval, so the frozen qualification uses a documented deterministic float32 contract (recorded in config). Batch1-vs-batch2 max abs difference on synthetic waves matched reference within the predeclared `atol=1e-4, rtol=1e-3` tolerance; same-batch repeat exact.
- Official checkpoint load verified: 551 full checkpoint keys, 515 `encoder.` keys mapped exactly to model state (`strict=True`), 0 missing/unexpected/mismatched keys; 47,539,000 total parameters; `num_classes=0` head is `nn.Identity`; official `DataTransform` verified per-window channel z-score (`mean max abs 1.79e-8`, `std-from-one max 1.19e-7`), `(2048,64)` signal, 950 valid tokens, zero padding after valid tokens, padding metadata `(19,0,0)`; native output `(B,256)`.
- Pretraining dataset-count discrepancy remains documented unresolved as in the P6-A0 audit (README/model card 37 datasets, project/arXiv ~40, pretraining YAML enumerates 51 entries; exact released manifest not public; no target cohort named in inspected disclosures). Overlap is not claimed to be zero or fully proven absent.

## 4. Not-created environments for blocked conditional models

- **F3 EEGPT:** no isolated environment created; no checkpoint downloaded. Official Figshare share link preflight returned an AWS WAF challenge/empty response; Figshare API search returned only downstream article `29206745` with `license: null` and did not identify `eegpt_mcae_58chs_4s_large4E.ckpt` bytes/SHA-256/license; unverified Hugging Face mirrors rejected. See `P6A1_MODEL_FIDELITY_REPORT.md` and `P6A1_QUALIFICATION_MATRIX.json`.
- **F4 REVE Base:** no isolated environment created and no checkpoint downloaded. Official HF model repository weights use the custom responsible-use license requiring explicit acceptance before downloading/operating; automatic acceptance is prohibited, so the candidate is blocked pending explicit researcher license/terms acceptance. Code checkout preflight only.

## 5. Isolation, privacy and reproducibility boundaries

- All new environments, checkpoints, official source checkouts, logs, temporary files, and qualification arrays live only under the task-private P6-A1 qualification root (private; not committed); no environment was created in project-shared locations and no shared environment was altered.
- No new neural dataset payload was acquired. Only the three authorized training-role EEG scans were read through the frozen private allowlist; no development scan, exposed locked-test scan, BOLD target, or ACM MM artifact was opened.
- The qualification code pins config/protocol hashes and rejects changed config/allowlist; public artifacts contain no scan/participant identifiers, raw signals, individual predictions, private manifests/hashes, credentials, checkpoints, or private absolute storage paths.
- Recorded environment mismatch/limitation summary: UBM and Brain-OF private isolates use PyTorch CUDA runtime 12.9 rather than the official README's CUDA 13.0; Brain-OF minimal inference subset omits training/preprocessing extras and uses slightly newer NumPy/SciPy than its pinned requirements list; UBM minimal dependency subset omits non-qualified optional packages. These are documented for any future P6-B0 scope decision and do not change P6-A1's technical qualification results.
