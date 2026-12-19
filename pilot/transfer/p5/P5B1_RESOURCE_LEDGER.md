# P5-B1 — Resource Ledger

Status: **all P5-B1 resource caps satisfied; failed attempts included
conservatively.** Exactly 5 locked-test participants/8 scans were authorized
and executed; no development-role payload/outcome, external dataset transfer,
new checkpoints, neural training or Ridge refit occurred. Starting base commit:
`90dcb833b2994491475ef156a80fc87e8d169219`; authorization record commit
`88fc683c7e2fb99465034731421334e1ee0f8d41`.

## 1. Cap compliance summary

| Resource | Authorized cap | Actual / conservative accounting | Pass |
|---|---|---|---:|
| Locked-test participants / scans | exactly 5 participants / 8 scans | **5 participants / 8 scans** from immutable allowlist; development payloads/outcomes untouched | PASS |
| New dataset transfer | ≤1,000,000,000 B, only exact authorized release objects if not local | All 24 authorized locked-test release objects (`.set`/`.fdt`/target `.pkl` per 8 scans) were already present locally; expected/local bytes **374,440,632 B**; **new transfer 0 B** | PASS |
| Peak private storage | ≤5,000,000,000 B including historical attempts, predictions, temporary and verification artifacts | Pre-P5-B1 existing tree `839,734,173` B; planned upper bound `2,528,034,781` B; **final private tree `2,452,556,252` B** (`~2.45 GB`): Stage C output `33,478,749` B; Stage D predictions+manifest `1,578,639,434` B; Stage E output `191,233` B; remaining is preserved P5-B0/P5-B0-R/P5-B0-Q/history/failed attempts/drivers/logs/verification. All prior failed attempts preserved. | PASS |
| Allocated CPU-core-hours | ≤8.0 | Known measured process CPU (user+sys) across two full 27-test regression runs (`25.07` + `25.89` s), Stage D `29.95` s, independent prediction verify `27.92` s, Stage E `22.15` s, independent final verify `15.91` s, Stage C job process `25.86` s plus conservative failed-attempt/audit overhead: **known process CPU ~0.053 core-hours**; conservative single-core allocated upper bound **≤0.25 core-hours**, far below `8.0`. GPU jobs used 1 requested CPU each: elapsed 76 s total = `0.0211` CPU-core-hours included above. | PASS |
| A6000 GPU | one A6000, ≤0.5 allocated GPU-hours | Scheduler-compliant isolated `batch_gpu`/`neurogroup_acc` jobs on node `gpu0300` with `--gres=gpu:nvidia_rtx_a6000:1`, `--cpus-per-task=1`, `--mem=16G`, `--time=00:20:00`, actual device `NVIDIA RTX A6000` verified inside successful job. **Actual Slurm-allocated GPU-hours = `76 s` elapsed × 1 GPU = `0.02111`**: successful job `15452693` `58 s` (`0.01611` GPU-h) + preserved failed pre-payload attempts `15452683` `12 s` (`0.00333` GPU-h) and `15452690` `6 s` (`0.00167` GPU-h). Actual total `0.02111 ≤ 0.5`; no additional GPU job launched. | PASS |
| New checkpoints / neural training / Ridge refits | 0 / false / 0 | **0 / false / 0**; all 768 accepted `run_04` artifacts reused without refit/modification; only frozen CBraMod inference under historical CUDA-autocast eval/inference mode. | PASS |
| Scientific scoring runs | one-shot Stage E exactly once | **1** Stage E invocation, state consumed `SCORING_COMPLETE`; no retry/alternate output dir/second scoring summary; independent verification read-only separate. | PASS |

## 2. Scheduler-compliant GPU attempts (including failures)

| Job ID | Phase | State | Elapsed | Allocated GPU/CPU | Device/node | Payload exposure | Notes |
|---|---|---|---:|---|---|---|---|
| `15452683` | Stage C attempt 1 | FAILED exit `1:0` | `00:00:12` | 1 GPU, 1 CPU (`AllocTRES` 1 CPU+A6000) | `gpu0300` | **none** | Failed in release metadata validation before source loop/model load because original publisher metadata contains 2 non-LFS non-source doc rows; failure receipt `048d919e…3d7` preserved; candidate/profile-before-any-payload-read. |
| `15452690` | Stage C attempt 2 | FAILED exit `1:0` | `00:00:06` | 1 GPU, 1 CPU | `gpu0300` | **none** | Private driver passed original metadata path instead of bound derived metadata path; failed in metadata SHA binding before source loop/model load; failure receipt `cdb1cdcb…c72` preserved. |
| `15452693` | Stage C attempt 3 | COMPLETED exit `0:0` | `00:00:58` | 1 GPU, 1 CPU | `gpu0300` | 8 locked-test EEG `.set/.fdt` objects only; **no target** | Wrapper wall `54.98` s, process CPU `25.86` s, MaxRSS `2,697,088` KB, torch CUDA max allocated `81,406,464` B; feature archive `33,469,982` B; receipt `172987d4…c8c8a`. |

Failed attempts 1/2 were pre-payload implementation/metadata-binding failures
preserved with output directories and private wrappers; evaluation
code/configuration hashes were unchanged, metadata scope repair bound a private
authorized subset copied verbatim from original metadata, and complete 27-test
regression was rerun before successful Stage C. No participant/scan
replacement, exclusion, CPU fallback or methodological change occurred.

## 3. CPU tasks (isolated single-threaded invocations, `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`)

| Task | Timing / result | Notes |
|---|---|---|
| Pre-access readiness, target-precision training-role check, split/allowlist derivation, guard chain | read-only/small CPU; included in conservative bound | no locked-test payload read before allowlist/preaccess PASS |
| Regression suite before production execution | `Ran 27 tests in 63.411s, OK`; `/usr/bin/time` wall `66.24 s`, user `22.63 s`, sys `2.44 s` | active P5-B1 auth files temporarily held aside so historical auth-absent fail-closed tests execute; restored byte-identical |
| Regression suite after metadata-scope conformance | `Ran 27 tests in 64.732s, OK`; `/usr/bin/time` wall `66.85 s`, user `23.28 s`, sys `2.61 s` | same isolation/restoration; 8 P5-B0 + 15 P5-B0-R adversarial + 4 P5-B0-Q tests |
| Stage D frozen predictions | wrapper wall `61.34 s`, CPU `29.71 s`; `/usr/bin/time` wall `61.62 s`, user `26.40 s`, sys `3.55 s`; MaxRSS `114,580` KB | 768 prediction files, `1,578,146,304` B; target-free |
| Independent pre-Stage-E prediction verification | wrapper wall `27.17 s`, CPU `26.98 s`; `/usr/bin/time` wall `28.18 s`, user `23.15 s`, sys `4.77 s`; MaxRSS `161,300` KB | 6,144 arrays recomputed, max abs/rel diff `0.0`; memory-bounded streaming; no target access |
| Stage E one-shot target QA/scoring | wrapper wall `21.43 s`, CPU `21.17 s`; `/usr/bin/time` wall `22.50 s`, user `20.21 s`, sys `1.94 s`; MaxRSS `197,012` KB | exactly once; state consumed `SCORING_COMPLETE`; summary `191,233` B |
| Independent final read-only verification | wrapper wall `15.70 s`, CPU `15.59 s`; `/usr/bin/time` wall `16.05 s`, user `15.02 s`, sys `0.89 s`; MaxRSS `90,040` KB | no Stage E call/state change/second scoring run; 0 errors within frozen 1e-12 tolerance |

## 4. Storage and isolation notes

- Private root `.work/runs/p5b0-confirmatory/` is owner-only/outside Git and
  preserves all historical P5-B0/P5-B0-R/P5-B0-Q artifacts/receipts/attempts
  in addition to P5-B1 outputs; total final `2,452,556,252` B ≤
  `5,000,000,000` B. Planned upper bound `2,528,034,781` B was not exceeded;
  no automatic expansion occurred.
- New dataset transfer `0 B` because all 24 authorized locked-test source
  objects were already local (`374,440,632` B total); no development source
  objects or external datasets were transferred/opened.
- No credentials, private storage artifacts, participant IDs, raw data,
  targets, individual predictions, coefficients or checkpoints are committed;
  public deliverables contain aggregate/anonymized results, counts, hashes and
  public-safe code/config/receipt evidence.
- One-shot state and all private receipts, failed attempts and verification
  logs remain preserved; do not reset/delete/relaunch automatically.
