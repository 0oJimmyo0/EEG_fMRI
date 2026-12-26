# D0 — Training-recipe and supervised-baseline audit

**Scope:** read-only recovery of the actual historical supervised training setups from `.work/t0-transfer/pilot/`, historical run artifacts under `.work/runs/`, pinned upstream checkouts under `.work/upstream/` and `.work/f0-1/.work/upstream/LaBraM`, and the recorded reports. No training was run; no dataset/checkpoint was modified; no development or locked-test signal array was opened. Public-safe recovery evidence is summarized here; private paths, checkpoints and scan-keyed artifacts remain local.

**Bottom line:**
- The intended **full-12-participant joint-64 supervised reference gate was never executed** (`ABSENT`). The only full-12 supervised run is a **scalar-Thalamus** NeuroBOLT diagnostic; the proposed full-12 joint-64 UnEBOLT/CBraMod/LaBraM supervised references do not exist.
- The ICME NeuroBOLT and LaBraM supervised runs were explicit **4-epoch / 568-update smoke tests** with custom wrappers, not adequately trained scientific comparisons.
- The four-person supervised bridges (NeuroBOLT 30 epochs, UnEBOLT 20 epochs, CBraMod 50 epochs) are **scientifically trained but partial reproductions** with documented split, target, environment, checkpoint and adaptation deviations. They are not evidence that the full official models or the underlying hypotheses are incapable of learning.
- All frozen-feature work (P0 / S1 / T1) is CPU Ridge/Himalaya readout, not neural training (`gpu_hours: 0`, no checkpoint load in T1/S1).

---

## 1. Recovered supervised recipes

### 1.1 NeuroBOLT

| Field | ICME smoke (4 epochs) | Official-code bridge native (4-person) | Official-code bridge release-direct (4-person) | Scaling-12 scalar native diagnostic |
|---|---|---|---|---|
| Input / preprocessing | 26-ch, 200 Hz, 16 s, µV, 0.5 Hz HP, inclusive trigger-endpoint centering, `/100` once | Official loader: EEGLAB 250 Hz → MNE resample 200 Hz, drop non-EEG channels, 0.5 Hz HP, Epochs −16…0 s, baseline none, crop 3,200, µV/100 in engine | Same EEG path | Same released-code EEG path |
| Channel order / sampling / history | 26 VU channels, 200 Hz, 16 s history, TR 2.1 s, 567 frames/scan | Same 26 channels verified on 10 scans | Same | Same; verified for 21 permitted scans |
| Target / normalization | Release-direct 64-ROI cache sliced to scalar Thalamus; raw release-direct scale | Release BOLD Thalamus; native: 5th-order Butterworth 0.15 Hz `filtfilt`, run-centered q95 abs scaling (uses evaluation-run statistics → retrospective) | Thalamus; no additional filter/normalization (raw release-direct scale) | Native transform (same as native arm); retrospective |
| Architecture flags | Official `neurobolt_default` + `MSSEncoder`; 26 ch, 1 output, depth 12, embed 200, heads 10, `use_mean_pooling=True`, `init_values=0.1`, `init_scale=.001`, drop/drop_path .1 | Same released architecture (model code unmodified) | Same | Same |
| Checkpoint / initialization | Generic LaBraM checkpoint SHA `7c505838…57c37c`; matching `shared` keys loaded from historical fork state dict; `head`, `fc_norm`, `mss_module` fresh | Same generic checkpoint; production loader verified 219 tensors equal to checkpoint values; missing task keys `head`, `fc_norm`, `mss_module`; unexpected unused `mask_token`, `lm_head.*`, `norm.*` | Same | Same |
| Trainable masks / head init | All model params trainable except non-grad integer `mss_module.index`; 7,906,985 trainable; official head `Linear(200,1)` trunc-normal × `init_scale=.001` | Same 7,906,985 trainable; official head init | Same | Same |
| Optimizer / groups | Custom wrapper: single AdamW group lr 3e-4, wd .05, default betas (.9,.999); no layer decay; custom 10% linear warmup → cosine 1e-6 | Official: AdamW `--opt_betas 0.9 0.99`, lr 3e-4, min 1e-6, wd .05, `layer_decay .65` (parameter groups via `LayerDecayValueAssigner`; no-decay for bias/LN/pos/cls/time embeddings), warmup 5 epochs, cosine | Same | Same |
| Batch / accumulation | Batch 16, update_freq 1 | Batch 64, update_freq 1 | Batch 64 | Batch 64 |
| Epochs / actual updates | 4 epochs; 142 batches/epoch × 4 = **568 updates** | 30 epochs; 26 updates/epoch × 30 = **780/fold** (3,120 for 4 folds); refit epoch 10 → **350 updates** | 30 epochs; **780/fold** (3,120); refit epoch 7 → **245 updates** | 30 epochs; 3×97 + 106 steps/epoch = **11,910** across folds; refit epoch 7 → **924 updates** |
| Gradient clipping | `clip_grad_norm_(..., 5, error_if_nonfinite=True)` | Upstream `clip_grad=None` (no clipping; grad norm only logged) | Same | Same |
| Loss | MSE on scalar Thalamus | `torch.nn.MSELoss()` on scalar Thalamus | Same MSE on release scale | Same MSE on native scale |
| Checkpoint selection / validation / early stopping | None; final 4-epoch model; dev scored once | Per-epoch held-out calibration scan complete-scan validation MSE; 4-fold mean selects epoch 10/30; refit truncated to epoch 10; no early stopping | Same; selected epoch 7/30 | Same; selected epoch 7/30 over 12 participants/15 scans (3–4 scans per fold) |
| Convergence evidence | Calibration MSE 0.9915→0.8014; train epoch means 0.9929→0.8055; finite gradients/backbone update verified; 69.9 s | All folds train loss fell (e.g. fold0 0.2557→0.1281); finite grad norms 0.33–3.01 native / 0.78–9.98 release; mean val MSE min epoch10 0.22247; preflight overfit 0.17049→0.001249 | Fold losses 1.0025→0.5393 etc.; finite grad norms; mean val MSE min epoch7 0.89611 | Fold train loss 0.2625→0.1833 etc.; finite grad norms 0.71–1.60; mean val MSE min epoch7 0.23262 |
| Final dev metric (not independent test) | Single Thalamus r 0.2801, R² 0.0553, RMSE 0.9699 | Participant r 0.2768, R² 0.0308, RMSE 0.5026; author scan r 0.2992, MSE 0.2458 | Participant r 0.2414, R² 0.0187, RMSE 0.9885; author scan r 0.2601, MSE 0.9645 | Participant r 0.3337, R² 0.1060, RMSE 0.4825; author scan r 0.3580, MSE 0.2263 |
| Status | **SMOKE** (custom wrapper, 4 epochs, 1 draw) | **Scientifically trained partial bridge** (4-person draw; full 30-epoch recipe) | Same, different target protocol | **Scientifically trained scalar diagnostic**, not joint 64-ROI; one seed/subset; partial |

### 1.2 UnEBOLT (four-person native and release-direct bridges)

| Field | Native-target arm | Release-direct arm |
|---|---|---|
| Input / preprocessing | 26 ch, 200 Hz, 16 s, µV, 0.5 Hz HP, Epochs −16…0 s, baseline none, crop 3,200, `/100` once | Same EEG path |
| Target / normalization | Joint 64 DiFuMo ROIs (drop 2 trailing confound columns, first 64 ROIs); released native transform: 5th-order Butterworth 0.15 Hz `filtfilt` then run-centered q95 abs scaling (evaluation-run statistics → retrospective) | Same 64 ROIs; raw release-direct values (no filter/q95), different target scale |
| Architecture flags | Official `UnEBOLT` unmodified: temporal encoder + multi-scale spectral encoder + GatedFusion + shared `Adapter_Layer` (bottleneck 128) with 64 per-ROI linear output layers and learnable ROI embeddings | Same |
| Checkpoint / initialization | Generic LaBraM checkpoint SHA `7c505838…57c37c`; production loader verified 219 backbone weights; new `mss_module`, fusion, builder, output layers, ROI embeddings fresh init | Same |
| Trainable masks / head init | All params trainable except non-grad integer `mss_module.index`; 8,076,217 trainable; ROI embeddings `randn(64,64)`, new linear heads truncated normal std .02, biases 0 | Same |
| Optimizer / groups | AdamW lr 3e-4, wd .05, default betas (.9,.999); `LayerDecayValueAssigner` 0.65 decay on backbone; `no_decay` for bias/1-D/pos/cls/time; new modules at layer scale 1.0 | Same |
| LR schedule / warmup / clipping | Cosine 3e-4→1e-6 over 20 epochs; linear warmup from 0 over 5 epochs (130 updates); layer decay .65; no gradient clipping | Same |
| Batch / accumulation | Batch 64, update_freq 1; sampler yields 27 batches/epoch but engine skips batch `step >= len(dataset)//64 = 26`, so **26 effective updates/epoch** | Same; refit 35 effective updates/epoch |
| Epochs / actual updates | 20 epochs → **520 updates/fold** (2,080 for 4 folds); selected epoch 6 → refit **210 updates** | 20 epochs → **2,080**; selected epoch 8 → refit **280 updates** |
| Loss | Released `CustomMSECorrLoss` 0.8 MSE + 0.1 batch-axis temporal correlation + 0.1 within-sample ROI correlation; verified numerical guard clamps correlation denominators and handles constant vectors | Same composite loss |
| Checkpoint selection / validation | Every epoch complete-scan validation on held-out calibration scan (4-fold LOPO); participant-macro mean composite validation loss selects epoch 6 native / 8 release; refit stops at selected epoch; no early stopping | Same; selected epoch 8 |
| Convergence evidence | Fold train loss fell ~0.43→0.26–0.29; finite grad norms ~0.55–1.31; mean val composite min epoch6 0.37383; preflights reduced synthetic/8-window loss to ~1e-3 with finite grads | Fold train loss 1.02→0.72–0.79; finite grad norms 0.68–3.03; mean val composite min epoch8 0.91773 |
| Final dev metrics | Participant-macro 64-ROI r 0.2348, R² 0.0300, MSE 0.2497; scan Tcorr 0.2374, Pixcorr 0.3366, ConnMSE 0.2127 | Participant r 0.2708, R² 0.0557, MSE 0.9391; scan Tcorr 0.2801, Pixcorr 0.2829, ConnMSE 0.2037 |
| Status | **Scientifically trained partial 4-person bridge** (full released 20-epoch schedule; not paper split; environment mismatch) | Same; project-matched target adaptation |

### 1.3 CBraMod supervised arms (four-person bridge)

| Field | C2 frozen pretrained + trained linear head | C3 pretrained full fine-tune | C4 random full training |
|---|---|---|---|
| Input / preprocessing | 26 ch, 200 Hz, 16 s, µV, 0.5 Hz HP, endpoint centering, `(-1,26,16,200)/100`; C2 consumes cached 800-d upstream CBraMod features (documented parity against official model on an authorized scan) | Re-reads raw EEG, official CBraMod encoder with `proj_out=Identity`; channel mean + four ordered 4-s bins → 800-d; fresh `Linear(800,64)` head | Same as C3, random backbone seed 12345 |
| Target / normalization | Release-direct 64-ROI DiFuMo raw scale, aligned by frames/triggers, no extra filtering/normalization | Same | Same |
| Architecture flags | Official `CBraMod()` b9e9610 with `proj_out=nn.Identity()`; frozen backbone; wrapper adds `Linear(800,64)` | Same, all backbone params trainable; `Regressor` adds `Linear(800,64)` | Same architecture, random init |
| Checkpoint / head init | Official checkpoint SHA `0792cb80…57178` loaded `strict=True`; head `Linear(800,64)` seeded 12345 inside fork_rng | Same strict checkpoint; same seeded head | No checkpoint; `torch.manual_seed(12345)`; head same seeded init |
| Trainable masks | Backbone frozen; head only: **51,264** / 4,935,064 params | Full model: 4,934,864 pre-trainer / 4,935,064 after trainer marks 200 unused mask-encoding params trainable; unmasked forward does not use them | Same |
| Optimizer / groups | Official `finetune_trainer` AdamW `multi_lr`: backbone lr 1e-4, other/head lr `0.001*(64/256)^0.5 = 5e-4`, wd .05, betas (.9,.999) | Same | Same |
| LR schedule / warmup / clipping | Per-update cosine (`CosineAnnealingLR`, T_max = epochs×len(train_loader), eta_min 1e-6), **no warmup**, no layer decay; grad-norm clip 1.0 | Same | Same |
| Batch / accumulation | Batch 64, update_freq 1; 27 batches/epoch folds (1,701 examples), 36/epoch refit (2,268) | Same | Same |
| Epochs / actual updates | 50 epochs → **1,350 updates/fold** (5,400 over four folds); selected epoch 49 → refit **1,764 updates** | 50 epochs → 1,350/fold; selected epoch 5 → refit **180 updates** | 50 epochs → 1,350/fold; selected epoch 3 → refit **108 updates** |
| Loss | MSE on 64-ROI output | Same | Same |
| Checkpoint selection / validation | Four leave-one-participant-out calibration folds; complete-scan validation MSE every epoch; earliest minimum of mean participant-macro validation MSE selects epoch 49; refit with original schedule; no early stopping | Same; selected epoch 5 (mean train/val .8389/.9461; epoch 50 val 1.1678) | Same; selected epoch 3 (mean train/val .9712/1.2474; epoch 50 val 1.6710) |
| Convergence evidence | Curves preserved; mean train MSE 0.9981→0.8953; val 0.9976→0.94788; preflight finite grads/frozen state/head-init match; per-step grad norms not logged | Curves preserved; train 0.9871→0.5236, val min 0.9461 at epoch 5 then overfits; finite grads/backbone updates verified; per-step grad norms not logged | Curves preserved; train 1.4965→0.2591, val min 1.2474 at epoch 3 then overfits; per-step grad norms not logged |
| Final dev metrics | Participant r 0.2650, R² 0.0691, MSE 0.9255, edge r 0.3929 | Participant r 0.2686, R² 0.0682, MSE 0.9261, edge r 0.3087 | Participant r 0.2027, R² **−0.1506**, MSE 1.1433, edge r 0.3860, edge MSE 0.0542 |
| Status | **Scientifically trained 4-person bridge** (frozen-backbone linear probe; cached-feature fork lineage caveat, parity verified) | **Scientifically trained 4-person bridge** (official source/checkpoint strict; task is project adaptation) | **Scientifically trained 4-person bridge** (random init; severe overfitting; poor temporal prediction) |

### 1.4 LaBraM supervised/fine-tune (ICME smoke)

| Field | Value |
|---|---|
| Input / preprocessing | 26 ch, 200 Hz, 16 s, µV, 0.5 Hz HP, endpoint centering, `/100` once; same audited windows as NeuroBOLT smoke |
| Target | Single Thalamus column from release-direct 64-ROI cache, raw scale |
| Architecture flags | Historical fork `72023b7…` (`0oJimmyo0/labram_rep`), not official `c431221…`; `labram_base_patch200_200(num_classes=0, use_mean_pooling=False, init_values=.1)`; fresh `Linear(200,1)` head; 5,820,137 trainable |
| Checkpoint / head init | Generic LaBraM checkpoint SHA `7c505838…57c37c`; fresh default head after `manual_seed(17)` (not official head init) |
| Optimizer / groups | Single AdamW group lr 3e-4, wd .05, default betas; custom 10% linear warmup → cosine to 1e-6; no layer decay |
| Batch / epochs / updates | Batch 16; **4 epochs × 142 = 568 updates**; clip grad norm 5; MSE |
| Selection / validation | None (final 4-epoch model; dev scored once) |
| Convergence | Calibration MSE 1.3000→0.3083; epoch train MSE 1.3467→0.4127; finite gradients/backbone update verified; 39.0 s |
| Final dev | Single Thalamus r 0.2533, R² **−0.0175**, RMSE 1.0066, SD ratio 0.5252 |
| Status | **SMOKE/feasibility only**, not a scientific LaBraM fine-tuning comparison |

---

## 2. Official-vs-actual deviations

| Model / pilot | Official reference | Actual recorded setup | Classification |
|---|---|---|---|
| NeuroBOLT environment | README: Python 3.9, PyTorch 2.0.0/CUDA 11.8, MNE 1.4.2, NumPy 1.24.3, timm 0.4.12 | Python 3.11.5, PyTorch 2.12.1/CUDA 13.2, NumPy 2.4.2, MNE 1.12.1, timm 0.4.12 | **Environment / comparison-limiting** for exact README reproduction; F0.1 launcher gate rejects this mismatch for new training; F1a README-compatible environment blocked by ACCRE manylinux policy |
| NeuroBOLT split | Paper 18/5/6 scan split; released split file intersects locked participants | Authorized 12 train/15 scans, 5 dev/6 scans, 5 locked/8; four-person bridge and 12-person scalar diagnostic use authorized subsets | Necessary access restriction + comparison-limiting (different split, selection/refit) |
| NeuroBOLT EEG filtering | Paper Appendix D says no additional high-pass for main experiment (0.5 Hz sensitivity avg abs .006 difference in fidelity report) | Released loader applies 0.5 Hz high-pass; executed bridge follows released code | Matches released code; differs from paper-described main protocol |
| NeuroBOLT target | Paper: 0.15 Hz low-pass + run-centered q95 scaling; scalar Thalamus / seven signals | Native arm matches per-run transform (retrospective use of evaluation-run statistics); release arm raw release-direct Thalamus; only scalar Thalamus, not joint64 | Adaptation + comparison-limiting; native and release targets not comparable |
| NeuroBOLT checkpoint | Official can use generic LaBraM init or author task-trained checkpoints | Generic LaBraM checkpoint only; task-trained checkpoint provenance/split membership unverified and not used; head/fc_norm/mss newly initialized | Necessary provenance deviation |
| NeuroBOLT optimizer | Paper Table 5: 30 epochs, batch 64, AdamW betas (.9,.99), lr 3e-4→1e-6, 5 warmup, wd .05, layer decay .65, drop path .1 | Official bridge/scaling match 30 epochs/batch64/betas/lr/warmup/wd/layer decay/drop path; upstream warmup starts at 0 despite `warmup_lr=1e-6`; `clip_grad` unset; release defaults 20 epochs/batch16 not used in bridge | Matches paper recipe on explicit flags; inherited scheduler behavior difference; no clipping matches upstream default |
| NeuroBOLT smoke | Official model class + generic checkpoint; official engine | Custom single-group AdamW lr 3e-4, no layer decay, custom 10%-warmup/cosine, clip 5, bf16, batch 16, 4 epochs, scalar Thalamus, fork state-dict loading | Comparison-limiting smoke |
| UnEBOLT environment | README Python 3.9/PyTorch 2.0.1/CUDA 11.8/timm 0.6.12 | Python 3.11.5/PyTorch 2.12.1/CUDA 13.2/timm 0.4.12 (timm 0.6.12 fails import on Python 3.11) | Environment / comparison-limiting |
| UnEBOLT split/task | MIDL paper 18 train/6 test scans, joint 64-ROI, connectivity | Four-person draw (4 scans), 5 dev participants/6 scans; no paper split; no author checkpoint | Necessary access restriction + adaptation |
| UnEBOLT target | Released native 0.15 Hz + run q95 (docstring says z-score) | Native arm follows released code (retrospective run statistics); release-direct arm raw scale | Matches released code; native retrospective; release-direct project adaptation |
| UnEBOLT loss | Released 0.8 MSE + 0.1 temporal corr + 0.1 ROI corr | Same weights + numerical guard (clamp denominators, constant-vector zero correlation); ordinary-case equals pristine upstream | Necessary verified numerical guard |
| UnEBOLT optimizer | README 20 epochs, batch64, AdamW 3e-4, wd .05, min 1e-6, warmup5, layer decay .65, loss .8/.1/.1, nb_roi64 | Exact same flags; default betas (.9,.999); warmup from 0; no clipping; inherited engine step guard skips one yielded batch/epoch (26/epoch folds, 35 refit) | Matches released config; inherited warmup-zero/step-guard behavior |
| CBraMod task | Paper/README: EEG foundation encoder for classification/downstream tasks; no EEG-to-fMRI paper result | Project adaptation: official encoder + `proj_out=Identity`, pooled channel mean × four ordered 4-s bins → 800-d, fresh `Linear(800,64)` regression head, MSE | Adaptation (no paper-native EEG-to-BOLD protocol) |
| CBraMod optimizer | Official `finetune_main.py`: 50 epochs, batch64, AdamW, lr 1e-4, wd .05, clip 1, multi_lr head lr 5e-4, per-update cosine to 1e-6, no warmup/layer decay | Same optimizer/schedule/clip; selection changed from official classification validation to four-fold participant-macro complete-scan calibration MSE; `EEG-BOLD` branch added; test evaluator disabled | Matches official downstream optimizer on tuned task; adaptation in task/loss/selection |
| CBraMod checkpoint | Official checkpoint `0792cb80…57178`; official downstream replaces `proj_out=Identity` | C2/C3 official checkpoint strict; C4 random seed 12345; fresh seeded head; C2 cached features from adapter-fork commit `49c3909` parity checked exactly against official model on authorized scan | Necessary adaptation; C2 cache lineage caveat |
| LaBraM supervised | Official `935963004/LaBraM` c431221; official `run_class_finetuning.py` classification; official defaults `use_mean_pooling=True`, head trunc-normal × .001, layer decay / warmup conventions | Historical fork `72023b7…`; custom wrapper `use_mean_pooling=False`, fresh default `Linear(200,1)`, single AdamW group lr 3e-4, custom 10%/cosine, clip5, bf16, batch16, 4 epochs, no validation/selection | **Comparison-limiting / smoke**; fork parity established only for default frozen feature path, not supervised fine-tuning |
| LaBraM environment | README Python3.11/PyTorch2.0.1/CUDA11.8 | Project env PyTorch 2.12.1/CUDA13.2 | Environment mismatch |
| All pilots: lock/access | Paper splits include locked tests | 21 permitted scans verified; 5 locked participants/8 scans never opened; no development feedback for checkpoint selection in supervised runs | Necessary access restriction preserved |

---

## 3. Smoke test vs adequately trained scientific comparison

| Run / arm | Schedule evidence | Determination |
|---|---|---|
| ICME NeuroBOLT smoke | 4 epochs, batch 16, 568 updates; one four-person draw; no validation/selection; scalar Thalamus; custom wrapper | **SMOKE** — numerical trainability only |
| ICME LaBraM smoke | 4 epochs, batch 16, 568 updates; one four-person draw; fork + custom wrapper; no selection | **SMOKE** — numerical trainability only |
| NeuroBOLT 4-person official bridge | Full 30-epoch paper schedule, batch64, 4 folds (3,120 updates) + refit; grouped calibration selection/refit; convergence curves; finite gradients | **Scientifically trained partial bridge** |
| NeuroBOLT 12-person scalar diagnostic | Full 30-epoch schedule, 11,910 updates + refit 924; 12 participants/15 scans; grouped calibration selection/refit; convergence curves | **Scientifically trained scalar diagnostic**, but NOT joint64 |
| UnEBOLT 4-person bridge | Full 20-epoch released schedule, 4 folds (2,080 updates) + refit; complete-scan validation selection; convergence curves; finite gradients | **Scientifically trained 4-person bridge** |
| CBraMod C2/C3/C4 | Full 50-epoch schedule, 4 folds (5,400 updates) + refits; curves; independent scoring within 1e-7; preflight finite grads/frozen-state checks | **Scientifically trained 4-person bridges** |
| Full-12 joint-64 supervised reference | No run, config, log, checkpoint or result exists; `ICME_PAPER_READINESS_GATE.md` explicitly lists it as unexecuted ordered gate; full-12 P0/S1/T1 are frozen-feature ridge (`gpu_hours:0`, `checkpoint_loaded:false`) | **ABSENT / not started** |

**Important distinction:** the smoke and four-person findings do not establish that the official supervised models or the cross-modal hypothesis fail. LaBraM supervised negative R² and the CBraMod C4 negative R² are evidence about those *particular training setups/schedules/initializations*, not about the full-12 joint-64 matched reference, which remains untested.

---

## 4. Convergence and gradient-flow evidence

- **NeuroBOLT official bridge/scaling:** finite per-epoch `grad_norm` logged (native 0.33–3.01, release 0.78–9.98, scaling 0.71–1.60); training/validation curves preserved; selected epoch minima reported. No clipping (upstream default).
- **UnEBOLT:** finite grad norms (~0.55–1.31 native, 0.68–3.03 release); training/validation curves preserved; selected epochs 6 native / 8 release.
- **CBraMod:** training/validation curves preserved for all arms; preflight verified finite gradients, actual backbone updates, unchanged frozen state, matched head init, tiny-subset fit; per-step gradient norms were not logged (`UNKNOWN` in historical artifacts). C3/C4 clearly overfit after epochs 5/3 (train MSE falls, validation MSE rises).
- **ICME smokes:** 568 per-step losses stored; finite first-step gradients/backbone update flags; calibration MSE reductions; no convergence to a paper-recipe optimum (only 4 epochs).
- **Frozen-feature work (P0/S1/T1):** no neural optimization; convergence/gradient flow not applicable.

---

## 5. Full-12-participant joint-64 supervised gate status

**Status: ABSENT / not started.** Evidence:
1. `ICME_PAPER_READINESS_GATE.md` states explicitly: *"NeuroBOLT full12 .334 participant/.358 scan r is separate scalar Thalamus native-target diagnostic, not joint64. UnEBOLT and CBraMod supervised only four-person bridges."* It lists full-12 joint-64 supervised baseline as an unexecuted ordered decision gate.
2. `.work/runs/` contains no full-12 joint-64 supervised run directory, config, log or checkpoint for UnEBOLT/CBraMod/LaBraM.
3. Full-12 completed analyses are frozen-feature P0/S1/T1 Ridge/Himalaya (no checkpoint loaded, `gpu_hours: 0`) or downstream classification (ISRUC/ERP).
4. `ICML_S1/S2D` later pivoted away; S3 (privileged-fMRI downstream adaptation) was never run.

The intended sequence (official UnEBOLT full-12 joint-64 release-direct with four grouped calibration folds and calibration-only selection/refit, then CBraMod full-12 pretrained/scratch) remains unexecuted.

---

## 6. Provenance limitations and unlocatable items

- **Split lock:** exact paper splits include locked participants/scans; all results are partial/replication-scoped. Test signals never opened.
- **Environment mismatch:** realized Python 3.11.5 / PyTorch 2.12.1 / CUDA 13.2 / NumPy 2.4.2 / MNE 1.12.1 / timm 0.4.12 differs from NeuroBOLT/UnEBOLT/LaBraM README environments; F1a README-compatible environment blocked by ACCRE `_manylinux.py` policy / missing wheels; no bypass attempted.
- **Checkpoint fingerprints:** historical NeuroBOLT/UnEBOLT production checkpoints lack complete retroactive per-block tensor fingerprints (recorded as F0 blocker); preflight/aggregate weight-coverage checks exist.
- **LaBraM fork:** historical fork `72023b7` is source-divergent from official `c431221`; parity verified only for default frozen feature path (exact max abs 0 on CPU/A6000 and 21-scan P0 features), not supervised fine-tuning.
- **Historical `ctx16` cache:** provenance unresolved (replay mismatch max abs 0.0303), unused by P0.
- **C2 CBraMod cache:** generated from adapter-fork commit `49c3909` with adapters disabled; parity against official model verified on synthetic and an authorized scan.
- **Target normalization:** native NeuroBOLT/UnEBOLT/some targets use evaluation-run statistics (retrospective) and are not deployable; release-direct raw targets have a different scale; report arms separately.
- **Unlocatable:** full-12 joint-64 supervised artifacts (never created); per-step CBraMod/LaBraM smoke gradient norms; exact per-fold CBraMod timings; exact UnEBOLT optimizer step counters (derived from code and example counts); some historical independent-replay reports for Stage C/D, NeuroBOLT bridge/scaling, UnEBOLT; M0 corrected-v4 artifact (only v3 located).

---

## 7. Diagnostic controls proposed for a future D1/D2 stage (not executed)

1. **Full-12 joint-64 matched supervised reference**: run the intended official UnEBOLT (and, after review, CBraMod pretrained/scratch) joint-64 release-direct with four participant-grouped calibration folds, calibration-only epoch selection/refit, verified production checkpoints.
2. **Fair optimization across pretrained/scratch**: prespecify per-family learning rates/regularization or a bounded common tuning budget; do not force identical hyperparameters on pretrained and random models.
3. **Linear-probe-initialized fine-tuning and partial-adaptation controls** (LP-FT-style): compare frozen linear, frozen nonlinear/native-token readout, limited adaptation, full fine-tune, and scratch with matched partitions and selection.
4. **Diagnostic protocol fidelity**: synthetic known-mapping recovery, small-subset overfit, finite gradients, intended trainable masks, optimizer groups, checkpoint reload parity, metric replay, leakage checks before interpreting real performance.
5. **Learning-curve diagnosis only after D1 fidelity**: matched participant budgets (e.g., 3/6/9 within outer-training folds) with identical subsets across families, prespecified repeated draws, fixed outer held-out participants, consistent support and separate reporting of participants/scans/minutes.
6. **Preprocessing/scale audit**: compare release-direct vs centered vs harmonized 1–45 Hz vs upstream 0.5 Hz on identical splits; inspect pretrained-CBraMod feature amplitude scaling (raw total variance ~0.18 vs band power ~310; per-feature StandardScaler amplifies tiny fluctuations) as a potential domain-mismatch factor.

Every proposed experiment requires a separate approved plan and verification gates; none is authorized or executed by this D0 document.
