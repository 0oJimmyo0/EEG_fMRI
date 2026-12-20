# CMJ-0A Environment Qualification Report

**Stage:** CMJ-0A Task 1 (preferred existing Python 3.11.4 environment)  
**Scope:** environment qualification only; no packages installed, no shared environment modified, no dataset/model training.  
**Receipts:** private `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/receipts/env/` (`env_probe_cpu.json`, `env_probe_gpu.json`, `sacct_env_jobs.txt`).

## 1. Activation / module loading / Slurm commands

- **Preferred environment activation:** no `module load` is required for the verified stack. Direct executable is `/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/bin/python3` (Python `3.11.4`; `sys.executable` resolves to `/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/lib/python-exec/python3.11/python3`), with packages from the user site (`/home/jiangm5/.local/lib/python3.11/site-packages` for torch/scipy/sklearn/mne/h5py/einops/pandas/numpy per probe).
- **CPU compute node command used:**
  ```bash
  srun --partition=batch --nodes=1 --ntasks=1 --cpus-per-task=1 --time=00:05:00 \
    --job-name=cmj0a-cpu-env python3 acmmm/paper_b/cmj0a/env_probe.py --mode cpu --output <private>/receipts/env/env_probe_cpu.json
  ```
- **GPU compute node command used (successful account/GRES combination):**
  ```bash
  srun --account=neurogroup_acc --partition=batch_gpu --gres=gpu:nvidia_rtx_a6000:1 \
    --nodes=1 --ntasks=1 --cpus-per-task=1 --time=00:05:00 \
    --job-name=cmj0a-gpu-env python3 acmmm/paper_b/cmj0a/env_probe.py --mode gpu --output <private>/receipts/env/env_probe_gpu.json
  ```
  `--partition=batch_gpu --gres=gpu:nvidia_rtx_a6000:1` without `--account=neurogroup_acc` fails with `Invalid account or account/partition combination specified`; generic `--gres=gpu:1` is rejected by this cluster's Slurm (`Invalid number of GPUs`). The successful commands above are the reproducible activation route. `bash -lc` emits an Lmod `StdEnvACCRE/2023` `check_vm` nil error on the node profile, but non-login `srun ... python3` works and all jobs completed with exit 0; no shared env changes were made.
- **Slurm compatibility:** jobs ran and completed under `batch` (account `neurogroup`, CPU only) and `batch_gpu` (account `neurogroup_acc`, 1× `nvidia_rtx_a6000`); no unrelated job was touched.

## 2. Verified package versions (actual compute nodes)

Probe output on CPU node `cn1331.hw.accre.vu` (job `15456077`) and GPU node `gpu0081.hw.accre.vu` (job `15456100`) agree:

| Component | Version / observation |
|---|---|
| Python | `3.11.4` (`/cvmfs/.../python3.11`) |
| PyTorch | `2.12.1` (CUDA build `13.2`) |
| NumPy | `2.4.2` |
| SciPy | `1.17.0` |
| scikit-learn | `1.8.0` |
| MNE | `1.12.1` |
| h5py | `3.16.0` |
| pandas | `3.0.0` |
| einops | `0.8.2` |
| torchvision | `0.27.1` |
| torchaudio / timm / edfio / pyedflib | **missing** (`ModuleNotFoundError`) — not required for EDF parsing/QA (MNE available); no unnecessary legacy installs made |

## 3. Functional checks

- **EDF parsing (`env_probe.py` synthetic 2-channel EDF fixture):** MNE `read_raw_edf(..., preload=True)` passed on both CPU and GPU nodes (`mne_parse_ok=True`): 2 channels (`EEG Fp1`, `EEG Fp2`), `sfreq=256.0`, `n_times=256`, finite data. This verifies EDF parser availability/synthetic header/field-major signal-header handling without touching any HMC recording.
- **Deterministic CPU operations:** `torch.set_num_threads(1)` + fixed seed `2027` gave bitwise-identical forward checksum `9.781949996948242` and backward gradient checksum `0.07031308114528656`; NumPy `Generator(PCG64(2027))` gave identical permutations on repeated construction, first 10 indices `[50,123,113,133,144,21,110,20,34,8]`; h5py round-trip passed. (Default torch threads before forcing was 16; probes force 1 thread for reproducibility.)
- **CUDA availability:** CPU node `torch.cuda.is_available() == False` as expected; GPU node `True`, 1 visible device `NVIDIA RTX A6000`, compute capability `8.6`, total memory `50,897,289,216 B`, `nvidia-smi` driver **`580.196.11`**, `49140 MiB`; `torch.cuda` build `13.2`.
- **GPU forward/backward smoke (job `15456100`):** small Conv2d/ReLU/AdaptiveAvgPool2d/Linear network on GPU passed; loss `0.010649180971086025`, input grad norm `0.0009823053842410445`, elapsed `0.6558458805084229 s` after initialization, peak allocated `17,057,280 B`; deterministic repeat with fixed CPU+CUDA seeds achieved **exact `0.0` absolute difference** in loss and grad norm. (An earlier GPU probe run `15456094` showed nonzero repeat diff due a probe seeding-order bug; the probe was fixed and the earlier JSON preserved privately as `env_probe_gpu_pre_seed_fix.json`; final run `15456100` passed exactly.)
- **Slurm accounting (`sacct_env_jobs.txt`):** CPU env jobs `15456062` (13 s) + `15456077` (39 s) = 52 CPU-seconds `= 0.0144 CPU-coreh`; GPU smoke jobs `15456092` (11 s) + `15456094` (35 s) + `15456100` (13 s) = 59 GPU-wall-seconds `= 0.0164 GPU-hours`. All exit `0:0`, completed. Caps: CPU 8 core-hours, GPU 0.25 GPU-hours.
- **Additional environment caveat:** the previously identified `cbramod*` conda env torch import failure (`libze_loader.so.1`) was not used/repaired in CMJ-0A; the preferred system Python 3.11.4 environment suffices for HMC acquisition/QA and is the qualified route. No package installation or shared-environment modification was performed.

**Environment qualification status:** verified on actual ACCRE CPU and GPU compute nodes; 0 imports missing for required HMC QA/system stack; missing optional legacy/reference-only deps (`torchaudio`, `timm`, `edfio`, `pyedflib`) remain documented and are not needed for current QA scope.
