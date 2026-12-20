# A1-E1A Backbone Training Report — Official Source-Only Six-Class Audio/Video Training, Technical Verification, and Retrospective Learning-Curve Audit

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Starting HEAD:** `f82644e0990902bd3e93c7714d6403946d67b2bd` (clean; remote matched)  
**Status:** **FULL AUDIO AND VIDEO BACKBONE TRAINING COMPLETED UNDER FROZEN OFFICIAL SYNIB RECIPE; TECHNICAL VERIFICATION PASS FOR BOTH SELECTED CHECKPOINTS.** No proposed compute-efficient training amendment was applied to these runs. No additional backbone training, hyperparameter search, seven-class readout fitting/scoring, assessment scoring, calibration, PID/LSMI, E1B/E1C, or confirmation access was performed.

## 1. Frozen Recipe, Launcher, and Execution

Prerequisite freeze passed and is documented in `A1E1A_PRE_TRAINING_FREEZE.md` / external frozen spec SHA-256 `25aa729de787bb5acb2d6ef5c119c7051cce62ea4f273b9b82c9d29cc6b068f6` (`A1E1A_PRE_TRAINING_FREEZE_RECEIPT.json` SHA `e2662d5c...7f9f`). Pinned official SynIB commit `3f3d3b86b7487a51175fe362e3b911ddd4c06e16`; official entrypoint `synib.entrypoints.train`, official config merging/CLI, official `Agent`/`Loader`/`Trainer`/`Validator_Tester`/`Monitor_n_Save`/`Evaluator`, official `Audio_ResNet`/`Video_ResNet` and `IronyCremadDataset` transforms/preprocessing, official Adam (`betas=(0.9,0.999)`, `eps=1e-7`, `wd=1e-4`, audio lr `0.001`/video `0.0001`), official `WarmupScheduler(n_warmup_steps=780)` + `CosineAnnealingWarmRestarts(T_0=4,T_mult=2)`, batch size `64`, seed `0`, max epochs `1500`, per-epoch validation (`end_of_epoch_check=true`), `validate_with=accuracy`, patience/n_steps_stop `100`, source_train `2,753` rows / source_select `628` rows only, test split empty. Only documented launcher adaptations: import-only runtime shims for optional packages absent from verified native env (no network/package installs), seed-0 config/omitted fold CLI override (official fold0 maps to seed109), path redirection, observational snapshot subclass; official source unmodified.

- **Audio Slurm `15455150`** (`paper-a-e1a-audio`, node `gpu0081`, 1 A6000, 8 CPUs, 32 GiB, elapsed `00:36:29` / 2,189 s Slurm allocation; launcher wall 2,184.81 s; official main wall 2,183.16 s).
- **Video Slurm `15455151`** (`paper-a-e1a-video`, node `gpu0300`, 1 A6000, 8 CPUs, 32 GiB, elapsed `02:39:24` / 9,564 s Slurm allocation; launcher wall 9,545.66 s; official main wall 9,540.63 s).
- Both ran concurrently on separate A6000 GPUs (max 2 concurrent), both exit 0; official checkpoints and auxiliary artifacts persisted externally under `acmmm-data/paper_a-a1e1a/training/runs/{audio,video}_seed0/`. No additional training was launched.

## 2. Full Training Outcomes and Technical Verification

Public verification receipt: `acmmm/paper_a/receipts/A1E1A_BACKBONE_TRAINING_VERIFICATION_RECEIPT.json` (SHA-256 `0002ffd1c58b74ea98758297229a2740bc0fb6ffe42283f5c9a66bc0b24ca395`); private results hash linked; script `a1e1a_backbone_verification.py`. Both selected checkpoints pass strict official 6-class load (`122` keys; head `[6,512]`; params `11,173,318` audio / `11,179,590` video), exact reloaded tensor equality, 7-class cross-head strict-load failure, fresh seed-0 deterministic initialization hash equality (`8e041708...0320ad` audio / `f322c8d7...fa1a` video), source-only role isolation, probe-checkpoint non-reuse, optimizer defaults (`initial_lr` equals base, betas/eps/wd exact), and independent LR-history replay.

| Item | Audio | Video |
|---|---|---|
| Official checkpoint file (bytes, SHA-256) | `unimodal_audio_e1a_source_only6_seed0.pth.tar`, `268,750,763` B, `1a56cd92...e0e81c` | `unimodal_video_e1a_source_only6_seed0.pth.tar`, `269,189,698` B, `ab46c2d6...1552e2` |
| Standalone selected state file SHA-256 | `92ced4cd7d24b30a938352a88ea252f40ad9251fff8ca8dfc0102a5fc7dc93da` | `8ca89d0c3e98c90362e6790e5c327d1a9f0bd5f943330ea4d68db4a62f814657` |
| Selected state tensor SHA-256 | `3aa1c9b0e29aa76039f15873aedd4879d447d68402a0cc387a6c96be59ab3854` | `d5da0a675d3c1b312c9900cd650159a5fb71b586a8d062d2512bf334d573aaac` |
| Initial -> final model-state SHA-256 | `8e041708...0320ad` -> `27af65a8...eb3113` | `f322c8d7...fa1a` -> `2498e5c3...c32f8c` |
| Stopping reason / flag | `early_stopping_patience_100_validation_epochs` / `True` | `early_stopping_patience_100_validation_epochs` / `True` |
| Observed validation epochs / final logged step | `120` / `5,280` | `302` / `13,288` |
| Optimizer state steps (official early-stop extra batch) | `5281` (=`5280+1`) | `13289` (=`13288+1`) |
| Best `source_select` logged accuracy (step) | `0.5684713125` at step `924` (epoch 21) | `0.5732483864` at step `8932` (epoch 203) |
| Scheduler LR history independently replayed | `5,280` steps; max abs diff `0.0` | `13,288` steps; max abs diff `0.0` |
| Official `WarmupScheduler.state_dict()` | empty `OrderedDict` (official by construction) | empty `OrderedDict` |
| Peak GPU allocated / reserved bytes | `1,680,187,392` / `2,231,369,728` | `4,613,265,920` / `6,379,536,384` |
| Process CPU seconds self / children | `1,045.93` / `9,056.27` | `6,730.66` / `21,159.60` |

- **Checkpoint selection verified:** for both modalities selected standalone tensor values exactly equal official checkpoint `best_model_accuracy_state_dict` and are distinct from the initial state; logged best accuracy equals the maximum over all validation epochs and first strict-improvement max step; independent recomputation from selected state over all 628 source_select rows with official deterministic val transforms matches logged best accuracy within `1e-7` and matches sklearn metrics exactly. Official `scheduler_state_dict` is empty because official WarmupScheduler stores optimizer/after_scheduler as plain attributes; LR history is persisted in official logs and independently replayed with `torch.optim.lr_scheduler.CosineAnnealingWarmRestarts` + warmup semantics to max abs diff `0.0`. Official early stopping counts any strict improvement in `ce_loss_combined` OR accuracy via `is_best`, and performs one extra optimizer batch on the first batch of the next epoch before returning; selected best-accuracy state is unaffected. Preflight exact reproducibility (two runs per modality identical initial/selected/final hashes and accuracies) is recorded in the freeze receipt.
- **Representation-quality diagnostics (source_select only; diagnostics, no post-hoc acceptance thresholds, no assessment metrics):**

| Metric | Audio | Video |
|---|---:|---:|
| Rows | `628` | `628` |
| Accuracy | `0.568471` | `0.573248` |
| Macro-F1 | `0.565252` | `0.560216` |
| Balanced accuracy | `0.567194` | `0.563518` |
| Per-class support (`NEU,HAP,SAD,FEA,DIS,ANG` -> `0..5`) | `108/128/89/103/94/106` | `108/128/89/103/94/106` |
| Per-class recall (`0..5`) | `0.6019/0.6094/0.7079/0.3592/0.4362/0.6887` | `0.6389/0.7344/0.3371/0.3883/0.7447/0.5377` |
| Per-class F1 (`0..5`) | `0.5882/0.5632/0.5339/0.4458/0.5000/0.7604` | `0.5702/0.7315/0.3390/0.5128/0.6965/0.5112` |

- All training curves/validation histories, optimizer/scheduler states/copies, initial/selected states, official checkpoints, summaries, logs, failed preflight attempts and preserved prior-preflight namespaces are stored externally; no private checkpoints/arrays/IDs were committed. Historical A1-E0R2 report prose had stale abbreviated 7-class seed109 hash text; the frozen E0R2 receipt itself holds the correct values (`audio a71331a2...`, `video 484baa4d...`) and is unchanged.

## 3. Retrospective Alternative-Patience Learning-Curve Audit (Descriptive Only)

Public receipt `acmmm/paper_a/receipts/A1E1A_LEARNING_CURVE_AUDIT_RECEIPT.json` (SHA-256 `0a05ade62ce60ead99e822178de7963f5420923c668c7ad0be6fd655cc20e2af`), script `a1e1a_learning_curve_audit.py`, private full curves external. **No checkpoint was changed and no retraining was performed.** Retrospective stopping uses the exact official Monitor_n_Save/Trainer condition: early stop when `steps_no_improve >= n_steps_stop - 1` (`n_steps_stop_after=0`, per-epoch validation), with `steps_no_improve` reset on ANY strict improvement in validation `ce_loss_combined` OR validation accuracy (`is_best` semantics; syn_accuracy absent). For patience values exceeding the observed early-stop horizon (`>=150`), the actual training stopped early so later trajectory is unobserved and `triggered=false`; linear wall-hour estimates are descriptive scaling only, not measurements.

| Patience setting | Audio stop epoch | Audio retrospective best epoch / accuracy | Video stop epoch | Video retrospective best epoch / accuracy |
|---:|---:|---|---:|---|---|
| 1 | 1 | 1 / 0.2611 | 1 | 1 / 0.2038 |
| 5 | 7 | 2 / 0.4076 | 12 | 7 / 0.3662 |
| 10 | 30 | 21 / 0.5685 | 30 | 21 / 0.4490 |
| 20 | 40 | 21 / 0.5685 | 53 | 34 / 0.5048 |
| 30 | 50 | 21 / 0.5685 | 63 | 34 / 0.5048 |
| 50 | 70 | 21 / 0.5685 | 161 | 95 / 0.5573 |
| 75 | 95 | 21 / 0.5685 | 186 | 95 / 0.5573 |
| **100 (actual)** | **120** | **21 / 0.5685** | **302** | **203 / 0.5732** |
| 150 / 200 / 300 | not triggered within observed trajectory | 21 / 0.5685 | not triggered within observed trajectory | 203 / 0.5732 |

- **Audio actual:** first val acc `0.2611`, min `0.2182`, max `0.5685`, final `0.5111`; best validation loss `1.40346` at epoch 9; best accuracy epoch 21; 6 strict improvements; 99 non-improving validations after last improvement; 1 extra optimizer step beyond last logged step.
- **Video actual:** first val acc `0.2038`, min `0.1704`, max `0.5732`, final `0.4650`; best validation loss `1.52864` at epoch 112; best accuracy epoch 203; 13 strict improvements; 99 non-improving validations after last improvement; 1 extra optimizer step.
- Observed behavior shows validation accuracy/loss fluctuating substantially after the 780-step warmup; for audio, retrospective patience `10–50` would have stopped at epochs `30–70` with the same observed best-accuracy epoch/accuracy as the actual patience-100 run (descriptive only). For video, smaller patience values would have stopped earlier with lower retrospective accuracy (`0.4490` at p10, `0.5573` at p50/p75, versus `0.5732` at p100), so the accuracy/lineage trade-off is not uniform across modalities.

## 4. Training-Efficiency Recommendations for Future Backbone Seeds (Not Executed)

These are documentation-only recommendations; no additional optimization experiments, retraining, or protocol changes were executed in A1-E1A, and the completed audio/video checkpoints are preserved unchanged:
1. **Patience/reporting trade-off:** Because official `is_best` resets patience on either validation loss or accuracy improvement, the official patience-100 setting can spend many epochs after the accuracy plateau (audio 99 non-improving validations; video 96 epochs between best loss and best accuracy at epoch 203 and stop at 302). Future seeds should predeclare any revised patience in a new versioned protocol/freeze with explicit accuracy-vs-compute rationale; retrospective curves support evaluating a shorter patience (e.g. 50–75) for future seeds only if the expected representation-quality trade-off is acceptable, but current runs must not be amended retroactively.
2. **Budget/wall planning:** Measured full-run allocations are audio `0.6081` A6000 GPU-hours (`36.5 min`) and video `2.6567` A6000 GPU-hours (`159.4 min`) for seed 0; future multi-seed planning should use measured plateau behavior and predeclared patience/wall budgets rather than the earlier worst-case max-epoch projection (`~16.2` GPUh pair max-epoch wall bound).
3. **Data pipeline efficiency (future only):** Full training includes repeated CPU decoding/transform work for both modalities in the official loader (recorded child CPU `9,056 s` audio / `21,160 s` video). Future approved runs may consider stage-private precomputed/cached official inputs or improved worker settings only after a versioned protocol amendment, parity check, and fresh audit receipt; do not silently substitute preprocessing or alter the current frozen recipe.
4. **Scheduler/early-stop transparency:** Preserve official `WarmupScheduler`/cosine behavior and official logs; because official scheduler state_dict is empty, persist/cross-check LR history logs and optionally record epoch wall times in future launcher observability (observation-only) to make plateau/restart analysis easier.
5. **No methodology change:** Keep strict checkpoint loading, seed/init/provenance checks, source-only role isolation, and independent replay for every future seed; evaluate any efficiency proposal prospectively, not by retrospective checkpoint replacement.

**Stop after A1-E1A.** No additional backbone training, hyperparameter search, seven-class readout fitting/scoring, assessment scoring, calibration, real-data PID/LSMI, E1B/E1C or confirmation access.
