# P5-B0-Q — Resource Ledger

Status: **all P5-B0-Q resource caps satisfied.** Scope: bounded training-role
qualification; zero locked-test/development access, zero scientific outcome
scoring, zero dataset transfer, zero new checkpoints, zero neural training and
zero training refits. Starting commit:
`e52686d8b0469f519d9de9591957ea0d7d777f35`.

## 1. Cap compliance summary

| Resource | Authorized cap | Actual / conservative accounting | Pass |
|---|---|---|---:|
| Fresh existing training scans for EEG features | ≤ 3 | **3 distinct training scans** (3 distinct participants; both available recording lengths) | PASS |
| A6000 GPU model/backend | 1 GPU ≤ 0.25 allocated GPU-hours | Successful isolated SLURM job `15449326`: **1 NVIDIA RTX A6000**, 1 requested CPU, elapsed `00:01:06` (`66 s`) = **0.01833 actual GPU-hours**; requested job walltime limit `00:10:00` = **0.16667 GPU-hours upper bound**. Includes CPU-path failed launcher attempt `15449321` (`1 s`, no Python executed) => total actual GPU-hours **0.01861** / conservative requested upper bound **0.16694**, both **≤ 0.25**. No CPU substitution. | PASS |
| Additional allocated CPU-core-hours | ≤ 2.0 | Known process CPU time across parser/reference + feature parity + prediction parity + tests + GPU job process ≈ **0.032 core-hours** (`~115.4 s`); conservative local/audit/build overhead + GPU-job requested 1-CPU/600-s limit upper bound **≤ 0.25 core-hours**, far below **2.0**. All local work ran single-threaded with `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`. | PASS |
| Peak private storage | ≤ 5,000,000,000 B | Final private tree (`.work/runs/p5b0-confirmatory/`, including all preserved historical attempts/artifacts and new P5-B0-Q files) **839,722,454 B** (`~0.84 GB` / 5 GB). | PASS |
| New dataset transfer | 0 B | **0 B**; no network dataset acquisition; only existing authorized training-role source files read in place. | PASS |
| New checkpoints | 0 | **0**; official CBraMod checkpoint was already existing and hash-verified only. | PASS |
| Neural training/fine-tuning | false | **false**; no optimizer/training step/refit; only frozen encoder inference (`eval`/`inference_mode`/`requires_grad=False`) and frozen `run_04` artifacts were used. | PASS |
| Training refits / scientific scoring | none | **0 refits; 0 scientific outcome scores**; predictions parity numerical only; no targets scored. | PASS |
| Locked-test/development access | prohibited | **false/false**; no locked-test or development signal/feature/target/prediction/outcome/private test manifest opened; production P5-B1 authorization/readiness/allowlist files absent. | PASS |

## 2. Executed jobs and measured time

### 2.1 CPU qualification tasks (single-threaded isolated shell invocations)

| Task | Measured result | Notes |
|---|---|---|
| Pre-execution historical audit/source-hash/environment probes | small read-only metadata/source hashing | no feature/target decode before freeze |
| Real parser + historical reference + 15-target parser/QA + 192-allocation archive | `/usr/bin/time`: elapsed `59.83 s`, user `18.63 s`, sys `27.33 s`; in-process receipt wall `52.63 s`, CPU `44.08 s` | CPU-only; real EEGLAB parse for 3 training scans; no GPU |
| Feature parity (historical caches + training-role standardization + per-dimension metrics) | elapsed `2.39 s`, user `2.07 s`, sys `0.25 s`; receipt wall `2.10 s`, CPU `2.08 s` | CPU-only |
| All-768-config prediction parity | elapsed `29.05 s`, user `26.64 s`, sys `2.16 s`; receipt wall `28.76 s`, CPU `28.55 s` | CPU-only; no targets loaded |
| P5-B0-Q new unit tests (`test_p5b0q.py`) | elapsed `2.93 s`, 4/4 tests OK | temp synthetic fixture dirs cleaned |
| Final complete synthetic/adversarial suite (`test_p5b0.py` + `test_p5b0r.py` + `test_p5b0q.py`) | unittest `Ran 27 tests in 61.829s, OK`; `/usr/bin/time` wall `61.69 s`, user `22.76 s`, sys `2.44 s` | 8 preserved P5-B0 training + 15 P5-B0-R adversarial + 4 new P5-B0-Q tests; 0 failures |

### 2.2 Scheduler-compliant GPU jobs

1. **Failed launcher attempt `15449321` (transparently recorded):**
   - SLURM job name `p5b0q-gpu-extract`, account `neurogroup_acc`, partition
     `batch_gpu`, `--gres=gpu:nvidia_rtx_a6000:1`, `--cpus-per-task=1`,
     `--mem=16G`, `--time=00:10:00`; state `FAILED`, exit `127:0`, elapsed
     `00:00:01`, node `gpu0300`; `AllocTRES` 1 CPU + 1 GPU.
   - Root cause: sbatch was invoked from the worktree submit directory while
     the script used a relative `.work/env/...` interpreter path; shell failed
     with `No such file or directory` before Python started. **No source file,
     feature, target or dataset was opened; no Python extraction ran.** The
     exact failed log was in an accidental ignored worktree path and was
     removed after capturing the error text; this ledger and private resource
     ledger preserve the accounting record and failure reason. The launcher
     was corrected to locate the verified interpreter/task from the project
     submission root and submitted once more as `15449326`.
2. **Successful isolated extraction job `15449326`:**
   - Same resource envelope (`gpu0300`, 1× NVIDIA RTX A6000, 1 CPU, 16 GB mem,
     walltime limit `00:10:00`); state `COMPLETED`, exit `0:0`, elapsed
     `00:01:06` = `66 s`; `AllocTRES` 1 CPU + 1 GPU; peak batch MaxRSS
     `3,361,020 KB`; process receipt CPU `10.24 s`, in-process wall `40.10 s`;
     `torch.cuda.max_memory_allocated = 81,406,464 B`.
   - User code enforced exactly one CUDA A6000 device and historical package
     versions, verified the device name `NVIDIA RTX A6000`,
     `torch.cuda.is_available=true`, `torch.version.cuda=13.2`,
     `torch.get_autocast_dtype("cuda")=torch.float16`, package versions and
     official CBraMod checkpoint/source state; executed the historical
     CUDA-autocast fp16 batch-16 pretrained encoder on the 3 frozen training
     scans and wrote private fresh features SHA-256
     `43d6bc9a49dd173a4f4f6344109a03313e979f5b65d38ec953fa41f74e946140`
     (`9,013,176` B). No production P5-B1 authorization/allowlist or
     `PredictionFreezeToken` was created.

## 3. Storage, isolation and public/private boundary

- Private final storage after all P5-B0-Q files:
  **839,722,454 bytes** (`≤5,000,000,000 B`). Historical private attempts
  (`run_01`/`run_02`/`run_03`/`run_04`, readiness receipts, original caches)
  were preserved untouched; accepted `run_04` artifacts remain byte-identical.
- New private P5-B0-Q files under `.work/runs/p5b0-confirmatory/p5b0q/`
  (owner-only; not committed): pre-execution freeze receipt, selection record,
  training-only filtered metadata bindings, parser/target/reference receipt,
  fresh features, immutable budget-local archive + metadata, GPU extraction
  receipt, feature/prediction parity receipts, resource ledger and logs.
- No real participant/scan identifiers, raw signals, targets, individual
  predictions, coefficients, private manifests or checkpoints appear in
  committed public files; public reports/receipts contain aggregate counts,
  hashes and anonymized index hashes only.
