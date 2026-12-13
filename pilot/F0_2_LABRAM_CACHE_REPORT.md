Lmod has detected the following error: Unable to load module because of error
when evaluating modulefile:
     /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua:
[string "add_property( "lmod", "sticky")..."]:35: attempt to call a nil value
(global 'check_vm')
     Please check the modulefile and especially if there is a line number
specified in the above message 
While processing the following module(s):
    Module fullname   Module Filename
    ---------------   ---------------
    StdEnvACCRE/2023  /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua
# F0.2 — Official LaBraM verification of P0 features

**Status: verified.** The exact LaBraM temporal features consumed by the corrected P0 baseline match a replay from the pinned official LaBraM implementation and generic checkpoint on all permitted training and development scans. P0 results are retained; no feature family or baseline was regenerated.

## Scope and access

F0.2 inspected the 15 training scans and six development scans in the authorized 12/5 participant split. It read release-checked EEG, public release metadata, split/cache manifests, and the P0-consumed Stage D feature archives. It did not load BOLD values for feature replay, access any locked test signals, or construct test features. The existing participant/scan allowlist is checked before EEG file loading. For every scan, the replay compared the full 567-frame trigger and frame arrays to the cached rows before comparing features.

The original Stage D pooled temporal cache was kept intact. New parity replay arrays and scan-keyed logs remain private under `.work/runs/f02-labram-official-replay/`; only aggregate evidence is public.

## Official source, weights, and preprocessing

| Item | Verified value |
|---|---|
| Official repository | [935963004/LaBraM](https://github.com/935963004/LaBraM) |
| Commit | `c431221e6cfd23dbfa9950e0180682fb322b0548` |
| README SHA-256 | `e5f410f36a9f97601dfef910958ed7a605f35b4ad1cae3d1d93793e61a17ba40` |
| Generic checkpoint SHA-256 | `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c` |
| Encoder state fingerprint | `f4c39e984c0df024fce3d77ca148f5611a8ea4a8e19c731d3a3e43cd59af0173` |
| Loaded checkpoint coverage | 221 tensors; 5,819,936 / 5,819,936 model values; 0 missing model keys |
| Device/runtime | one NVIDIA RTX A6000; PyTorch 2.12.1; CUDA runtime 13.2 |
| Predeclared feature tolerance | `atol=1e-3`, `rtol=1e-3` |

The three unexpected checkpoint entries are the pretraining-only mask token and language-model head (`mask_token`, `lm_head.weight`, `lm_head.bias`); every parameter in the official feature encoder loaded and matched its checkpoint tensor exactly. The replay used the existing Stage D path: event-preserving resampling to 200 Hz, 0.5 Hz high-pass, inclusive trigger endpoint centering, the same locked channel order and 16-second windows, eight-window CUDA autocast batches, and the authors' LaBraM forward path followed by the existing temporal pooling order.

## Results

| Phase | Scans | Outcome | Maximum absolute feature error |
|---|---:|---|---:|
| Training-scan smoke | 1 | PASS | 0.0 |
| Full authorized train + development replay | 21 (15 train, 6 development) | PASS | 0.0 |

Every feature element in the cached P0 temporal representation matched the official replay exactly, stricter than the predeclared tolerance. Every scan retained the expected `(567, 800)` feature shape. Frame and trigger arrays matched exactly. The official encoder's state and per-block fingerprints, source revision, checkpoint hash, and package/runtime versions are recorded in the private run record. Aggregate evidence is in [F0.2 replay evidence](audit/evidence/F0_2_LABRAM_REPLAY_EVIDENCE.json).

The independent CPU P0 verifier then recomputed the corrected development metrics from saved complete-scan predictions and targets. Maximum absolute metric difference from the stored independent result was `1.67e-16`. A separate scikit-learn `StandardScaler` + `Ridge(solver="svd")` grouped reference selected the same random-CBraMod alpha (`10`) and reproduced its saved development predictions with maximum absolute difference `3.55e-15`. The corrected P0 aggregate JSON was byte-for-byte unchanged by this verification (SHA-256 `a455913e46af1d5e897e5cff0f7d0e75cfd539485fb07cb9fa67b7e2e4b90af3`); the saved prediction artifact SHA-256 is `971884e9610000794a85bbb78430beee88dd64447701a4b30722f4d0a6f42bc2`.

The frozen LaBraM P0 result remains participant-average ROI Pearson `0.2763` and scan-average `0.2906`; its other full-scan metrics and all unaffected P0 rows reproduce within numerical precision. The complete result table and protocol are in the [P0 report](PRIMARY_COHORT_BASELINE_REPORT.md) and [verified registry](p0/results/verified-baseline-registry.json). No ridge model was refit and no development outcome was used for selection in F0.2.

## Compute and implementation repairs

Successful GPU allocations were one A6000 for the smoke (60 seconds) and one A6000 for the full replay (135 seconds). A one-second startup attempt failed before reading data or loading a model. Aggregate allocation was 196 seconds, or `0.0544` A6000 GPU-hours. The independent result verification used CPU only. The hash-closed audit receipt covered 72 input files, including all 21 Stage D feature archives, the official source files/README, checkpoint, manifests, environment and F0.2 code; hashes were identical before and after checks. The receipt and full logs remain private under `.work/audit/`.

The following implementation issues were corrected with focused regression tests before the successful replay:

1. The launcher initially derived the source path from Slurm's staged `/var/spool` script. It now accepts the explicit `EEGFMRI_SOURCE_ROOT`; the submission command pins it to the isolated worktree.
2. The approved NeuroBOLT release is on its existing external data mount. The feature replay now accepts that configured directory while verifying each authorized EEG file against the release checksum manifest; it still rejects unavailable paths and unauthorized participant/scan roles.
3. The launcher now exports the configured dataset variable and uses the checkpoint inside the pinned LaBraM checkout so the checkpoint is included in the input receipt.
4. Synthetic tests initially exposed a missing `TemporaryDirectory` import and a receipt test's dependence on an unset environment variable. The tests were corrected to use the imported helper and explicit synthetic paths.
5. The scoped preflight originally inherited a broader F0 test import path that assumed an upstream CBraMod clone under `.work/upstream/`; this isolated worktree uses the existing official `CBraMod/` checkout. The F0.2 runner now supplies the actual checkout plus the Stage C, ICME and P0 import roots. All 27 P0 tests pass.
6. Initial import checks created untracked Python bytecode under the official LaBraM checkout. Only those generated `__pycache__` directories were removed; the official checkout was then confirmed clean at the pinned revision.

The successful receipt preflight passed 4 F0.2 contract tests, 7 LaBraM provenance/preprocessing tests, 12 Stage D tests, 27 P0 tests, Python compilation and Slurm shell syntax checks. A broader legacy F0 audit discovery also surfaced one unrelated integration test that requires a separate `.work/upstream/CBraMod` path; that test is outside the F0.2 scoped receipt and is not represented as passed.

## Final verified P0 baseline registry

| Baseline | Development participant-average ROI r | Status |
|---|---:|---|
| Training mean | 0.0000 | Independently verified |
| Band power + ridge | 0.2816 | Independently verified |
| Frozen official LaBraM + ridge | 0.2763 | Official features replayed exactly on all 21 scans; independently verified |
| Frozen pretrained CBraMod + ridge | 0.2991 | Existing F0-verified result; independently verified |
| Frozen random CBraMod + ridge | 0.2599 | Corrected model-specific cache; independent sklearn replay passed |

These are release-direct 64-ROI, 12-training / five-development participant results under the P0 grouped-selection protocol. They are project-matched frozen-feature/readout baselines, not exact reproductions of the original papers' downstream experiments. The five test participants remain locked.

## Remaining fidelity blockers

- The official LaBraM README specifies PyTorch 2.0.1/CUDA 11.8, while this replay used the existing project-local PyTorch 2.12.1/CUDA 13.2 environment. Exact features on the current stack establish cache parity, but do not establish that the environment matches the README.
- NeuroBOLT paper-native split reproduction still conflicts with the locked test cohort. The paper's reported seven-signal task and paper-native target preprocessing also differ from this release-direct 64-ROI P0 readout.
- The NeuroBOLT executable training environment remains blocked by its README dependency mismatch recorded in the [baseline fidelity report](BASELINE_FIDELITY_AUDIT_REPORT.md). Historical NeuroBOLT/UnEBOLT production checkpoints do not have complete retroactive state fingerprints.
- F0.2 certifies the Stage D LaBraM temporal features used by P0. It does not certify unused historical caches or alter the status of prior experimental runs.

**Decision:** retain the corrected P0 baselines without rerunning feature extraction or ridge fits. F0.2 is complete. Stop for review; do not start another model, new training, or test evaluation.
