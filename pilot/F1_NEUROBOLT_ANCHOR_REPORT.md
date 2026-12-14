# F1a NeuroBOLT anchor — blocked at environment gate

**Status: blocked before model execution.** The requested README-compatible environment could not be fully resolved, so no NeuroBOLT patch was authorized, no EEG/BOLD arrays were loaded, no GPU job was submitted, and no training or evaluation result exists. The accepted F0.2 registry and all prior artifacts remain unchanged. The five locked test participants were not accessed.

## Scope and provenance

- Project revision reviewed: `1023ebc5d2b58084c743725fa345293e25d35bcf`.
- Official NeuroBOLT repository: [soupeeli/NeuroBOLT](https://github.com/soupeeli/NeuroBOLT), pinned commit `b51b966516a9b0c0a87e6ee6a7b997101a443394`; the local pristine checkout is clean at that revision.
- Upstream `README.md` SHA-256: `7f6a82e54091cec3d79caaf8aa1f61fd06c59cce0b6efcf52175ee43e4b7795b`.
- Upstream `requirements.txt` SHA-256: `1b8e3b1f1a24b7fccc6997bd38c8158c8ab7cd5689d83c899dbebada947ec755`.
- Paper: [NeuroBOLT, arXiv:2410.05341v2](https://arxiv.org/html/2410.05341v2). The official repository README describes the executable recipe; the paper’s implementation details are recorded separately below.
- Generic LaBraM-base checkpoint: present; SHA-256 `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c`, matching the expected checkpoint fingerprint.
- Prespecified scan: `sub01-scan01`, verified as the first entry in the existing training manifest and absent from its development and locked-test roles. Its expected `.set`, `.fdt`, and DiFuMo-64 ROI files exist (5,516,104; 38,640,000; and 154,284 bytes, respectively). These were metadata-only availability checks; their content and checksums were not read.

## README recipe and paper/code differences

The README setup specifies Python 3.9, PyTorch 2.0.0, torchvision 0.15.0, torchaudio 2.0.0, and `pytorch-cuda=11.8`, followed by `tensorboardX` and the repository `requirements.txt`. Its example intra-scan command is:

```bash
python main.py --batch_size 16 --finetune ./checkpoints/labram-base.pth \
  --labels_roi Thalamus --dataset VU --train_test_mode intrascan \
  --dataname sub11-scan01
```

The authorized scan differs from that README example, so the prespecified scan would be substituted without changing the other arguments. Released `main.py` defaults to 20 epochs, learning rate `3e-4`, minimum learning rate `1e-6`, cosine scheduling with five warmup epochs, AdamW, epsilon `1e-8`, weight decay `0.05`, layer decay `0.65`, drop path `0.1`, batch size 16, and seed `12345`. With `opt_betas=None`, the released code uses PyTorch AdamW’s default betas `(0.9, 0.999)`. The paper reports Python 3.9.12, PyTorch 2.0.1, CUDA 11.7, AdamW/MSE, paper betas `(0.9, 0.99)`, and a 30-epoch schedule. F1a was to follow the README/released-code defaults, while reporting these paper differences; no schedule was run. The paper’s single-scan Thalamus correlation reference is 0.480, a descriptive mean across scans rather than a threshold for this one-scan diagnostic.

The paper describes chronological 80/10/10 intra-scan partitions and 20-second gaps between train/validation and validation/test. The pinned loader computes `traincrop=int(0.8*N)`, `valcrop=traincrop+int(0.1*N)`, and removes `ceil(20/TR)` events at each boundary. At `TR=2.1s`, that is 10 event frames per boundary. It constructs all three datasets during loading. Its intrascan path resamples EEG to 200 Hz, removes non-EEG channels to retain the 26 named channels, epochs the `R149` scanner events from -16 to 0 seconds, obtains EEG in µV, applies MNE baseline correction, and crops to 3,200 samples. The loader low-pass filters the selected BOLD ROI at 0.15 Hz with a fifth-order Butterworth `filtfilt` and normalizes each complete scan by subtracting its mean and dividing by its 95th-percentile absolute centered amplitude. These whole-scan target operations are retrospective and must be described as such; they do not support a causal forecasting claim.

The unmodified training engine evaluates the holdout every epoch, includes holdout metrics in logs, and gates checkpoint saving on both validation MSE and positive holdout correlation. That behavior conflicts with the approved rule that validation alone selects the checkpoint and the internal diagnostic holdout is scored once after selection. A minimal guarded working-copy patch and regression tests were planned but not made because the environment gate failed first.

## Environment verification and blocker

The two existing project environments are Python 3.11.5 / PyTorch 2.12.1 / CUDA runtime 13.2, lack torchaudio, and are not compatible with the requested README environment. They were not modified. A new prefix was created at `.work/env/neurobolt-f1a` with the shared miniconda module and project-local package cache. The requested core versions import successfully: Python 3.9.23, PyTorch 2.0.0, torchvision 0.15.0, torchaudio 2.0.0, CUDA runtime 11.8. The login node exposes no GPU (`torch.cuda.is_available() == False`), so A6000 compatibility has not yet been tested in a Slurm allocation.

The remaining official requirements are not yet a verified compatible set:

1. The upstream requirement line `linear-attention-transformer==0.19.1 --no-deps` is rejected by pip 25.2 as an invalid requirement. Splitting it into an ordinary pinned install with `--no-deps` preserved the line’s apparent intent but did not resolve the other dependencies.
2. The cluster pip configuration points to a restricted wheelhouse that lacks the required NumPy 1.24.3. An isolated PyPI attempt selected the NumPy source archive; its compiled extension required `GLIBC_2.35`, unavailable on this host. This broken pip-installed NumPy was replaced with the conda-forge NumPy 1.24.3 binary, which imports successfully.
3. The cluster wheelhouse also lacks pandas. The isolated PyPI install selected pandas 2.3.3 source; Meson metadata generation failed while importing the broken NumPy build. Compiled dependencies were therefore installed from conda-forge binaries, including NumPy 1.24.3, pandas 2.2.3, SciPy 1.13.1, h5py 3.14.0, scikit-learn 1.6.1, and Nilearn 0.12.0.
4. MNE 1.4.2 is still absent. It is listed in the official requirements, and its [release metadata](https://pypi.org/project/mne/1.4.2/) declares matplotlib >=3.4. The isolated conda environment currently resolves matplotlib 3.3.2. Both libmamba solves (reduced and full repodata) rejected the MNE 1.4.2 / matplotlib-compatible transaction with a generic conflict involving the pinned Python 3.9 runtime. The classic solver did not produce a plan within a bounded five-minute attempt. No alternate MNE or matplotlib version was substituted.
5. `timm==0.4.12` and `linear-attention-transformer==0.19.1` have not been installed. `pip check` currently reports missing `cmake` and `lit` dependencies for `torchtriton 2.0.0`; complete dependency verification therefore fails.

This is an unresolved dependency-compatibility blocker, not a successful environment audit. The report does not authorize bypassing it with an unverified dependency set.

## Storage and compute

PanFS reports 1.9 PB globally available; `quota -s` did not return a per-user quota report. The new project-local environment occupies approximately 8.9 GB, its isolated conda package cache approximately 15 GB, and its pip cache approximately 65 MB. Existing environments, datasets, caches, and experiment artifacts were preserved. No A6000 allocation was used; F1a GPU use is 0.0 hours of the proposed 0.5-hour cap.

## Verification not performed

Because the environment did not pass, there is no production-path checkpoint loading evidence, architecture parity, channel/input scaling verification, gradient or optimizer-update check, schedule check, checkpoint save/reload check, overlap test on actual event timestamps, small-subset overfit, training/validation curve, or held-out metric. No experimental result should be inferred from this attempt.

## Decision needed

Please review the environment blocker and choose one next step:

- authorize a narrowly scoped compatibility exception for the scientific dependency set while keeping Python 3.9 / PyTorch 2.0.0 / CUDA 11.8 and requiring an explicit import/runtime parity audit; or
- provide/identify a site-supported Python 3.9 environment or package channel that satisfies the README requirements exactly.

Until that dependency gate passes, F1a stops here. No other participant, model, dataset, or experiment was started.
