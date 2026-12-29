# P6-A1 — Resource Allocation, Failed Attempts and Storage Ledger

Status: reconciled under the original P6-A1 authorization (no additional resource authorization granted); all SLURM allocated usage including failed/cancelled/debug/independent-verification jobs is counted. Frozen config v4 SHA-256 `983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b`, protocol v4 SHA-256 `cb92ebf6aa3573ea35dbcbf01f14b9f7c05187f795313ce79dd4ab57da460bcd`. No scientific fitting/scoring, neural training, BOLD target decoding, full-cohort extraction, five-seed execution, development/exposed-test access, new neural dataset payload, ACM MM modification or shared-environment modification occurred.

## 1. Hard caps and final resource reconciliation

| Resource | Original P6-A1 cap | Actual / accounting | Status |
|---|---|---|---|
| New checkpoint/source-package transfer | ≤ 2.0 GB (`2,000,000,000 B`) | **730,585,865 B** (`0.731 GB`): new checkpoints `726,075,175 B` (M1 `model.safetensors` 521,567,528 B + UBM `config.json` 56,728 B + M2 checkpoint 204,450,919 B) + new official source trees `4,510,690 B` (435 files); F1/F2 reused existing verified local checkpoints (no new transfer); F3/F4 none downloaded | **PASS** |
| Allocated CPU-core-hours (SLURM measured, including failed/cancelled attempts and independent GPU-job CPU allocation) | ≤ 12.0 core-h | **0.301389 core-h** (25 `p6a1*` SLURM jobs, 1 allocated CPU each; includes all failed/debug/qualification/independent jobs) | **PASS** |
| Conservative interactive CPU estimate (not scheduler-allocated; separate from measured) | part of ≤12 core-h total cap | **1.00 core-h** single-core-equivalent conservative estimate: M1 UBM env install/troubleshoot `0.55 h`, M2 Brain-OF env install/troubleshoot `0.20 h`, pre-closeout debug/compile/read/check `0.15 h`, final independent verification/closeout additional `0.10 h`; cumulative with measured SLURM CPU **1.301389 core-h** | **PASS** (estimate; clearly distinguished from measured) |
| Allocated A6000 GPU-hours (SLURM measured, including failed/debug/final verification attempts) | ≤ 6.0 GPU-h | **0.150833 GPU-h** across 16 GPU job records (including failures, debug probes, qualification passes and targeted independent precision job `15454683`) | **PASS** |
| Maximum concurrent A6000 GPUs | ≤ 1 A6000 at a time | **1**; SLURM `Start/End` allocated intervals for all GPU jobs verified non-overlapping; every GPU sbatch requested `gres=gpu:nvidia_rtx_a6000:1` and 1 CPU core; no login-node GPU | **PASS** |
| New private storage | ≤ 30 GB (`30,000,000,000 B`) | **Current measured at ledger generation:** apparent file-byte sum `5,030,768,949 B` (~`5.03 GB`); independent verifier closeout measurement `5,030,785,444 B` (~`5.03 GB`); `du -sh` block usage ~`8.8 GB` (private task root includes envs ~7.5 GiB, checkpoints ~866 MiB, upstream ~22 MiB, qualification receipts ~27 MiB); **historical peak storage was not monitored and exact historical peak is not claimed** | **PASS** (current measured; no historical peak claim) |
| New neural dataset payload acquisition | 0 B | **0 B**; only existing read-only release source objects for 3 authorized training-role scans; no external neural dataset acquired | **PASS** |
| CPU reserve: essential/shared | ≤3.0 core-h reserve planning | measured essential/shared SLURM CPU `0.196667 core-h` (C1/C2 + F1/F2 + failed preflight attempts); within reserve | **PASS** |
| CPU reserve: cumulative conditional models | ≤7.5 core-h | measured conditional SLURM CPU `0.088056 core-h` (M1 `0.062222 h` + M2 `0.025833 h`) + conservative install/troubleshoot estimates M1 `0.55 h`/M2 `0.20 h` = **0.838056 core-h** | **PASS** |
| CPU per conditional model | ≤2.5 core-h each | M1 UBM measured `0.062222 h` + `0.55 h` conservative estimate = **0.612222 h**; M2 Brain-OF measured `0.025833 h` + `0.20 h` conservative estimate = **0.225833 h**; each ≤2.5 cap | **PASS** |
| CPU reserve: final independent verification/closeout | ≤1.5 core-h (not for model troubleshooting) | measured independent GPU-job CPU `0.016667 h` + conservative additional estimate `0.25 h` (includes `0.10 h` final verifier/closeout plus `0.15 h` pre-closeout checks) = **0.266667 h**; no conditional troubleshooting charged to this reserve | **PASS** |

Measured resource usage is distinguished from conservative interactive CPU estimates and from current storage measurements. Historical peak storage was not instrumented; only current apparent/disk usage is reported. Dependency downloads are accounted separately from checkpoint/source transfers: unique pip-log download estimate **125,719,863 B** across 83 unique artifacts (includes CVMFS-local wheelhouse entries and no-cache-dir installs), private downloads tree **59,226,331 B** at ledger time; dependency downloads are not counted toward the checkpoint/source transfer cap but are disclosed and counted in storage.

## 2. Complete SLURM job ledger (all `p6a1*` jobs; including failures, cancellations, debug and independent verification)

| Job ID | Name | State | Elapsed | Alloc CPUs | Alloc A6000 GPUs | Purpose / result |
|---|---|---|---|---|---|---|
| `15453934` | p6a1-conv | FAILED | 21 s | 1 | 0 | conventional qualification failed early: metadata LFS size parser (pre-decode) |
| `15453942` | p6a1-conv | CANCELLED by 948159 | 0 s | 0 | 0 | conventional qualification cancelled with 0 elapsed during pre-scan config cleanup |
| `15453944` | p6a1-conv | FAILED | 31 s | 1 | 0 | conventional qualification failed: wrong EEGLAB reader positional arg |
| `15453958` | p6a1-conv | FAILED | 28 s | 1 | 0 | conventional qualification failed: support frame-label check bug |
| `15453961` | p6a1-conv | FAILED | 11 s | 1 | 0 | conventional qualification failed: support sum constant bug |
| `15453964` | p6a1-conv | COMPLETED | 114 s | 1 | 0 | conventional qualification under config v2 (superseded by final v4 rerun) |
| `15453977` | p6a1-f1f2 | FAILED | 48 s | 1 | 1 | F1/F2 essential GPU qualification failed at F2 synthetic batch-consistency gate (config v2 tolerances) |
| `15453983` | p6a1-conv | COMPLETED | 110 s | 1 | 0 | conventional qualification under config v2/v3 transition (superseded by final v4 rerun) |
| `15453987` | p6a1-dbg | COMPLETED | 6 s | 1 | 1 | F2 LaBraM GPU fp16 synthetic debug/preflight (root-cause evidence) |
| `15453991` | p6a1-f1f2 | FAILED | 21 s | 1 | 1 | F1/F2 essential GPU qualification failed at F2 real repeated-consistency subset check (config v2/v3) |
| `15453993` | p6a1-conv | COMPLETED | 118 s | 1 | 0 | conventional qualification receipt run before config v4 (superseded by final v4 rerun) |
| `15453998` | p6a1-f1f2 | COMPLETED | 49 s | 1 | 1 | F1/F2 essential GPU qualification under config v3 (superseded by final v4 rerun) |
| `15454004` | p6a1-m1 | FAILED | 51 s | 1 | 1 | M1 UBM GPU qualification failed synthetic batch1-vs-batch2 gate (config v3 tolerance) |
| `15454012` | p6a1-dbgubm | COMPLETED | 22 s | 1 | 1 | M1 UBM synthetic GPU debug/preflight (root-cause evidence) |
| `15454013` | p6a1-dbgubm2 | COMPLETED | 24 s | 1 | 1 | M1 UBM synthetic GPU debug/preflight SDPA/CPU comparison |
| `15454018` | p6a1-dbgubm3 | COMPLETED | 25 s | 1 | 1 | M1 UBM synthetic GPU debug/preflight cuDNN TF32 check |
| `15454024` | p6a1-dbgubm4 | COMPLETED | 22 s | 1 | 1 | M1 UBM synthetic GPU debug/preflight fp32 precision/linear check |
| `15454027` | p6a1-dbgubm5 | COMPLETED | 22 s | 1 | 1 | M1 UBM synthetic GPU debug/preflight pooling/permutation/half-swap metrics |
| `15454031` | p6a1-conv | COMPLETED | 109 s | 1 | 0 | conventional qualification CONFIG v4 FINAL (PASS) |
| `15454032` | p6a1-f1f2 | COMPLETED | 42 s | 1 | 1 | F1/F2 essential GPU qualification CONFIG v4 FINAL (PASS) |
| `15454033` | p6a1-m1 | COMPLETED | 58 s | 1 | 1 | M1 UBM GPU qualification CONFIG v4 FINAL (PASS) |
| `15454034` | p6a1-m2 | FAILED | 41 s | 1 | 1 | M2 Brain-OF GPU qualification failed synthetic state-fingerprint check (router.counts mutable buffers) |
| `15454045` | p6a1-m2 | FAILED | 11 s | 1 | 1 | M2 Brain-OF GPU qualification failed import: mne missing from isolated env |
| `15454122` | p6a1-m2 | COMPLETED | 41 s | 1 | 1 | M2 Brain-OF GPU qualification FINAL (PASS) |
| `15454683` | p6a1-indgpu | COMPLETED | 60 s | 1 | 1 | independent targeted A6000 UBM precision verification: official neuraltrain 0.5.0 Ampere varlen attention q/k/v dtype capture (torch.bfloat16 across 24 calls) and forced non-varlen fp32 SDPA control; final independent verification reserve |

- All allocated CPU/GPU time includes failed/cancelled attempts; the cancelled job `15453942` allocated 0 elapsed and 0 CPU. No active or pending P6-A1 jobs remain after job `15454683` completed.
- **Conventional failed-attempt chain:** `15453934` (21 s metadata LFS size parser pre-decode), `15453942` (0 s cancelled pre-scan config cleanup), `15453944` (31 s wrong EEGLAB reader arg), `15453958` (28 s frame-label support check bug), `15453961` (11 s support-sum constant bug); older receipt jobs `15453964/15453983/15453993` superseded by final config-v4 receipt job `15454031`.
- **Essential GPU failed-attempt chain:** `15453977` (48 s F2 fp16 synthetic gate failure), `15453987` (6 s F2 fp16 debug/preflight), `15453991` (21 s F2 repeated-consistency subset failure), `15453998` (49 s v3 rerun superseded by v4); final v4 `15454032` passed.
- **M1 UBM failed/debug chain:** `15454004` (51 s synthetic batch gate failure under v3 tolerance), `15454012` (22 s synthetic debug), `15454013` (24 s SDPA/CPU comparison), `15454018` (25 s cuDNN TF32 check), `15454024` (22 s fp32 precision/linear check), `15454027` (22 s pooling/permutation/half-swap metrics), final v4 `15454033` (58 s) passed; targeted independent A6000 precision job `15454683` (60 s) passed final verification reserve.
- **M2 Brain-OF failed/debug chain:** `15454034` (41 s synthetic router-counts immutable-state check failure), `15454045` (11 s missing `mne` import in isolated env), final `15454122` (41 s) passed after isolated `mne==1.13.2` repair; no tolerance/config change for these repairs.
- **Per-model GPU peak memory / runtime from receipt measurements:** F1 `81,419,264 B` allocated / `113,246,208 B` reserved, receipt elapsed `18.06 s`; F2 `144,073,728 B` / `192,937,984 B`, receipt cumulative elapsed `37.76 s` (combined F1/F2 job wall `42 s`); M1 `603,342,336 B` / `738,197,504 B`, wall `53.64 s`, process CPU `51.21 s`, max RSS `2,593,356 kB`; M2 `383,721,984 B` / `444,596,672 B`, wall `37.28 s`, process CPU `32.86 s`, max RSS `2,527,924 kB`. These are qualification job measurements, not optimized production extraction throughput.

## 3. Environment/dependency provenance and failure accounting

- UBM task-local isolated venv under private P6-A1 root (Python 3.12.4, torch 2.10.0+computecanada CUDA runtime 12.9; minimal dependency subset; no shared env modification). Troubleshooting included CVMFS dummy `pyarrow` wheels, killed scipy sdist build (~25 minutes wall time), then explicit manylinux `pyarrow 26.0.1` wheel installed with platform args; all logs/attempts preserved privately.
- Brain-OF task-local isolated venv under private P6-A1 root (Python 3.14.2, torch 2.10.0+computecanada CUDA runtime 12.9; minimal inference subset plus official-requirement `mne==1.13.2` and transitive minimal dependencies installed after failed job `15454045`; shared env untouched).
- No checkpoints, source checkouts, logs, envs or private qualification arrays are committed; public artifacts contain no participant/scan identifiers, raw signals, private absolute paths, private feature/cache hashes, credentials or checkpoints.
- Independent verifier closeout measurement: first-pass verifier execution (`--first-pass`) measured ~82.2 process CPU-seconds (user+sys; wall `1:20.54` h:mm:ss) with 795 checks / 0 failures; current independent verifier storage measurement `~5.03 GB` apparent (`5,030,785,444 B`); historical peak storage not monitored/not claimed; the final receipt-writing invocation runs under the same environment and is covered by the conservative closeout CPU accounting above (independent GPU job measured 0.016667 core-h + conservative closeout estimate). Resource authorization remains satisfied; no additional authorization is granted; P6-A1b/P6-B0/P6-B1/P6-C/P6-D/P7 are not authorized and must not execute automatically.
