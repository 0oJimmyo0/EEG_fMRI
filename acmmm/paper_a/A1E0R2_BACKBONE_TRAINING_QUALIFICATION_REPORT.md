# A1-E0R2 R3 Report — Source-Only Six-Class Backbone Qualification and Bounded GPU Throughput Probes

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Status:** **QUALIFICATION PASS; BOUNDED PROBES COMPLETED (100 audio + 100 video optimizer steps, seed 0, source_train only).** Six-original-emotion source-only head adaptation, preserved separate 7-class irony interface, deterministic official initialization, strict checkpoint loading and 512-D `features["combined"]` extraction were verified. Probes measured A6000 memory, data-loading overhead, process CPU and step throughput and produced explicit max-epoch projections; **no full training or assessment scoring was performed**, probe checkpoints are quarantined and **not qualified representations**, and full training must restart from approved initialization.

## 1. R3 Probe Materialization and Data Isolation

- Frozen Protocol-R manifest SHA-256 `27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55`; only `source_train` (2,753 rows, 43 speakers) and `source_select` (628 rows, 10 speakers) were materialized into official-compatible filesystem layout. `source_assess` (661 rows) and `development_assess` (878 rows) were **not** materialized; test split is empty.
- Selected `3,381` clip identities materialized: `24,011` files, `608,294,235` B (`media_files_manifest_sha256` `1a896910f0bfd364e160f47a7551efd74b75446742f68da50ddd63e112422136`), including original audio (recovered from parquet + selectively acquired provider WAVs), all original video frames, empty face-path placeholders never read by the official loader, and role-only split metadata (`split_metadata_sha256` `276803e5638665d613f364e9662c1ce2882aa7d2f30d554c40830357e9383fbb`). Source_train frame counts min/max 3/10; source_select 1/124; placeholder count 3,381. Original audio kinds: source_train 2,363 parquet-recovered / 390 provider-selected; source_select 533/95. Probe-data receipt SHA-256 `5fe86f62edecc6c8bcc74dc32133b52a951b828e89fd6ee018417c6bf70db43b`.
- **Source_train-only normalization:** official loader `_compute_wav_norm` computed on the `2,753` source_train audio files only using `torchaudio.load` 16k -> 22,050 Hz; artifact `role_dataset/probe_assets_v1/norms/wav_norm_22050_source_train_only.pkl` (`sha256` `622c0f62aa79f10b20922671fd809de06eccbbc7fe2c5c2649ba736240b12d42`, rows `2,753`, mean `-2.7470271e-05`, std `0.06245224`, max duration `4.87156463`). It differs from official fold0 full-fold norm (`|Δmean|=4.798272e-07`, `|Δstd|=0.001164219`, `|Δmaxdur|=0.0`) and was not substituted. The frozen official `audio=false` librosa spectrogram path bypasses `wav_norm`; no source_select/assess/development data entered fitting.
- **Checkpoint selection role:** official `valid_loader` is wired only to `source_select` (628 rows; test empty). No validation accuracy, selection metric, or assessment score was computed in E0R2.

## 2. Six-Class Head Adaptation, Preserved 7-Class Interface, Strict Loading, Initialization, and 512-D Extraction

Pinned SynIB source hashes verified against E0R readiness receipt (CREMA model, backbone, fusion gates, mask model, Loader, Trainer, Monitor_n_Save, train.py, warmup scheduler, deterministic, Irony_Cremad dataloader, default/uni_audio/uni_video configs). Official `train.py` supports `--num_classes` via `config.model.args.num_classes = int(args.num_classes)`; official configs remain 7-class.

| Check | Audio (`Audio_ResNet`) | Video (`Video_ResNet`) |
|---|---|---|
| State keys (6-class / 7-class) | `122 / 122` (120 backbone keys identical; 2 head keys) | `122 / 122` (120 backbone keys identical; 2 head keys) |
| Head keys & shapes | `aclassifier.weight [6,512]`, `aclassifier.bias [6]` (`7-class`: `[7,512]/[7]`) | `vclassifier.0.weight [6,512]`, `vclassifier.0.bias [6]` (`7-class`: `[7,512]/[7]`) |
| Parameters (6 / 7; delta) | `11,173,318 / 11,173,831` (`+513` for 7-class head) | `11,179,590 / 11,180,103` (`+513`) |
| Strict self-load missing/unexpected | `0 / 0`; restored tensor values exact equal | `0 / 0`; restored tensor values exact equal |
| Cross-head strict load 6->7 and 7->6 | both fail closed (no silent partial load) | both fail closed |
| Official `Loader.load_encoder` best-accuracy branch strict | verified | verified |
| Deterministic official init seed0 repeat equal | `True`; state SHA-256 `8e041708...0320ad` | `True`; state SHA-256 `f322c8d7...fa1a` |
| Seed109 differs from seed0 | `True` (`8815adc9...af9d`); 7-class seed109 `3176ea62...6b7c` | `True` (`e5277e70...2619`); 7-class seed109 `25bbd1d7...1b0e` |
| First-batch 512-D extraction (source_train) | shape `[4,512]`, finite, repeat diff `0.0`, classifier-input diff `0.0`; SHA `8d670a3a...07a0` | shape `[4,512]`, finite, repeat diff `0.0`, classifier-input diff `0.0`; SHA `9d3c713e...ef2b` |
| First-batch 512-D extraction (source_select) | shape `[4,512]`, finite, repeat diff `0.0`, classifier-input diff `0.0`; SHA `d057bf0d...e6a` | shape `[4,512]`, finite, repeat diff `0.0`, classifier-input diff `0.0`; SHA `0025a9e1...bb9e` |

- Six-class source-only state uses the official head with 6 outputs; the 7-class irony interface (`SAR` id 6) is preserved separately in official configs/head shape and strict-incompatible with the 6-class state. No name/kwargs ambiguity; no partial load allowed. Official classes were initialized with official Kaiming/BN initialization and `deterministic(seed)` (no torchvision/ImageNet pretrained weights).
- **Corrected qualification defect (found by independent replay):** the first qualification script version kept an uncloned `state_dict()` reference; a cross-head strict-load failure attempt partially copied backbone tensors into the reference model before hashing the saved temp checkpoint, producing stale initialization/checkpoint hashes. Feature extraction was unaffected; the script was fixed to clone captured states and use fresh cross-load target models, rerun (`logs_v1/e0r2_r3_backbone_qualification_formal_run__v0002.log` PASS; v0001 preserved), and the pre-fix receipt/private result preserved under external `reference_v1/preserved_pre_fix_qualification_v1/`. Corrected seed0 initialization hashes now match probe initial hashes exactly. Qualification receipt SHA-256 `5139f78f2ed1573f11d10e96da258633254dc5edb20d6fcfb62cc5f62bb97a26`.

## 3. Bounded GPU Throughput Probes (Official Recipe, 100 Steps/Backbone)

- Official classes/dataloader/transforms/scheduler source unchanged; bounded probe loop replicates official Trainer step semantics with source_train-only 2,753 rows, official batch `64`, seed `0`, official Adam (`betas=(0.9,0.999)`, `eps=1e-7`, `wd=1e-4`, audio lr `0.001`, video lr `0.0001`), official `WarmupScheduler(base_lr, n_warmup=780, CosineAnnealingWarmRestarts(T_0=4,T_mult=2))`, official return_data (`video=true`, `spectrogram=true`, `audio=false`, `face=false`), `num_workers=8`, `pin_memory=false`, official `deterministic(0)` initialization. No full training or assessment scoring; probe checkpoints quarantined.
- Exactly `100` optimizer steps/modality (`epoch_boundaries [0,44,88]`; 44 batches/epoch because `ceil(2753/64)=44`, last batch size `1`; observed batch sizes `[1,64]`). All losses finite; optimizer state step count = `{100}`; all `122` parameter tensors changed with positive L1 delta; final parameters finite. Scheduler `n_steps=100`, unique LR `[0.001]` audio / `[0.0001]` video; after probe LR equals base LR.
- **Successful job:** Slurm `15454808`, node `gpu0081`, NVIDIA RTX A6000 (50,897,289,216 B), 8 CPUs, 32 GiB, elapsed `00:01:51` (111 s), script wall `107.593` s; completed exit 0. Final probe receipt SHA-256 `e4f711bc84524900cc6f2a6e9d6cd1594870093aa65e5094d80ccc3f57c0143f`.

| Measured item | Audio (`Audio_ResNet`) | Video (`Video_ResNet`) |
|---|---:|---:|
| Optimizer steps / seed / effective batch | `100` / `0` / `64` (last batch 1) | `100` / `0` / `64` (last batch 1) |
| Step wall s: mean / median / p95 / min / max | `0.316349` / `0.155418` / `0.192010` / `0.009524` / `6.250564` | `0.565352` / `0.445763` / `0.458932` / `0.011701` / `4.840887` |
| Data fetch wait s: mean / median / p95 | `0.138630` / `0.001205` / `0.010304` | `0.128264` / `0.001286` / `0.007691` |
| Host->device prep/sync s: mean / median | `0.013064` / `0.013164` | `0.013107` / `0.012860` |
| Synced fwd+bwd+opt s: mean / median / p95 | `0.164655` / `0.141322` / `0.143534` | `0.423981` / `0.431755` / `0.433583` |
| Loader-only (10 batches, CPU) s/batch: mean / median | `0.502096` / `0.002270` | `0.515650` / `0.000198` |
| Training samples/s (effective) | `186.015` | `106.540` |
| GPU peak allocated / reserved bytes | `1,726,391,296` / `2,233,466,880` | `4,660,334,592` / `6,484,393,984` |
| Process CPU seconds during 100 steps (self+children) | `114.424` | `175.911` |
| Parameter change: tensors / L1 delta | `122` / `112,773.0255` | `122` / `14,459.5880` |
| Final state SHA-256 | `aff7189f...94e1c` | `9b4f7e2e...f3f8fc` |
| Quarantined probe checkpoint size / SHA-256 | `44,778,251` B / `a9f6cbac...39f67` | `44,803,467` B / `21e81697...7ba3c` |

- Note: step means include first-step/epoch worker startup maxima (`audio 6.25 s`, `video 4.84 s`); medians/p95 describe steady steps. Loader-only means also reflect worker startup; medians are sub-millisecond per already-buffered batch. Effective timing includes official dual output loading (video frames + spectrogram both computed by official `__getitem__`).
- **Projected full-training resources (explicit projection from 100-step probe, NOT full training):** formula `max_steps = ceil(2753/64) * 1500 = 66,000`; projected hours = measured mean step wall × 66,000 / 3600, assuming no early stop and **excluding per-epoch source_select validation/test forward cost**; actual early stopping patience is 100 validation epochs.

| Projection item | Audio | Video |
|---|---:|---:|
| Per-epoch wall hours (44 steps) | `0.003866` h | `0.006910` h |
| Max-epoch wall hours per run (upper bound, no early stop) | `5.7997` h | `10.3648` h |
| Max-epoch GPU compute-only hours per run | `3.0187` h | `7.7730` h |
| Max-epoch process CPU core-hours per run | `20.98` | `32.25` |
| Pair totals audio+video, max-epoch wall (1 seed / 3 seeds / 5 seeds) | `16.1645` h / `48.4936` h / `80.8227` h | same pair totals |
| Pair totals audio+video, max-epoch GPU compute-only (1 seed) | `10.7917` h | same |

These are source-derived projections from the 100-step probes, not completed full-training measurements; they replace the earlier unmeasured provisional range as planning evidence but do not authorize full training. The large projected CPU core-hours (`20.98`/`32.25` per max-epoch run) indicate CPU data loading is a material future resource constraint. Seed0 only; no seed variance measured.

## 4. Quarantined Probe Checkpoints and Resource Accounting

- Probe checkpoints saved only under external private `acmmm-data/paper_a-a1e0r2/training/probe_quarantine_v1/`: `audio_probe_seed0_steps100_QUARANTINED_NOT_QUALIFIED.pth.tar`, `video_probe_seed0_steps100_QUARANTINED_NOT_QUALIFIED.pth.tar`; both explicitly flagged `probe_only_quarantined_not_qualified=true`, `do_not_use_for_feature_extraction=true`, `full_training_must_restart_from_approved_initialization=true`. Strict `load_state_dict` reload verified `0` missing/unexpected keys and exact tensor equality to final state hash. They are **never** qualified pretrained encoders or E1 feature sources.
- **Failed/cancelled GPU allocations preserved and counted:** Slurm `15454778` (FAILED 27 s; official warmup scheduler import missing `matplotlib`), `15454781` (FAILED 3 s; torchvision circular-import order), `15454785` (FAILED 11 s; librosa lazy_loader hit over-broad matplotlib import stub), `15454790` (CANCELLED+ 50 s; DataLoader AF_UNIX socket path too long because TMPDIR pointed to deep stage path; partial worker traceback preserved, no optimizer steps). Fixes were environment/harness-only (explicit top-level torchvision import, explicit-path matplotlib import stub without module `__getattr__`, short approved TMPDIR); official source/model/data untouched. Failure logs `e0r2_r3_backbone_probe_failed__v0001..v0004.log` preserved.
- **Resources (accounting receipt SHA-256 `4373da243d6e4ac79939892a0f4366647d54cd192d485336e8a36442c0590544`):** 5 Slurm jobs (1 completed, 3 failed, 1 cancelled) total `111+91 = 202 s` job elapsed = `0.056111 / 2` A6000 GPU-hours (`0.030833` successful job) and `0.448889` allocated CPU-core-hours incl. failures; local formal-script CPU floor `0.029415` core-hours; total `0.478304 / 12` CPU-core-hours. Storage root `764,303,528` B (`~0.712 GiB / 20 GiB`); new dataset payload `57,263,126` B (`<500 MB`), confirmation `0` B, checkpoint downloads `0` B, new packages `0` B. All ceilings pass. Full training, E1 feature extraction/scoring, confirmation access, and TIL-2 were not executed.
