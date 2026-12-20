# CMJ-0P Implementation Readiness Report

**Stage:** CMJ-0P (ACM MM 2027 Paper B, CM-JEPA-TTA technical preparation)  
**Status:** technical audits completed within CMJ-0P authorization; **no adaptation objective, hyperparameter, preprocessing pipeline, split membership, training, or real-data scoring was implemented or selected**. The items in §6 must be addressed by the researcher or in later approved stages; this report does not claim empirical utility or novelty.

---

## 1. Required data interface (HMC, from official contract)

- **Dataset identity:** HMC sleep staging database v1.1, DOI `10.13026/t79q-fr32`, CC BY 4.0; 151 recording IDs `SN001`–`SN154` excluding `SN014`, `SN064`, `SN135`; official metadata downloaded only (12,011 B), no recordings/labels/headers.
- **Native channels (8):** EEG `F4-M1`, `C4-M1`, `O2-M1`, `C3-M2`; EOG `E1-M2`, `E2-M2` (horizontal derivation `E1-E2` possible); bipolar chin EMG; single modified-lead-II ECG.
- **Timing/labels:** all signals reported at **256 Hz**; manual AASM 2.4 scoring in five 30-s-epoch classes W/N1/N2/N3/R; hypnogram and lights-off/on markers in EDF+ and CSV-style text files; scored intervals clipped between lights-off/on.
- **Required data contract before implementation:** explicit channel use/derivation map for synchronous EEG/EOG/EMG/ECG; verified physical units/headers/pre-filter cutoffs; explicit 30-s epoch windowing/alignment and boundary policy; verified stage-annotation text → class mapping; explicit subject-disjoint 90/20/20/21 split protocol with unique-subject confirmation and sealed-test isolation. **None of these may be inferred silently**; see open items in §6.
- **Provenance:** `CMJ_0P_HMC_TECHNICAL_CONTRACT.md` and `CMJ_0P_SOURCE_PROVENANCE_MANIFEST.json`. Full acquisition is ~12.9 GB ZIP / 15.7 GB uncompressed and is not authorized in CMJ-0P.

---

## 2. Required model and adaptation interfaces

CM-JEPA-TTA's actual mathematical formulation, encoder architecture, view generation, latent target/predictor, and adaptation objective are **not defined by this audit** and remain researcher decisions at protocol freeze. Any approved implementation must explicitly declare:
1. **Input tensor + modality interface:** HMC channel tensor layout, epoch/subject batching, subject-disjoint stream ordering, and label exposure rules (test labels must never enter adaptation).
2. **Encoder/backbone interface:** model class, parameter ownership, frozen vs adapted parameters, normalization layers and whether batch/per-sample statistics are used, and output latent/logit shapes.
3. **Adaptation interface:** exact objective terms, target/pseudo-label construction (if any), projection/slicing sampling, sample filters/reweighting, memory/buffer semantics, online vs episodic behavior, and reset points.
4. **Optimizer/dependency interface:** optimizer/learning-rate/weight-decay/EMA/reset policies, precision/device assumptions, checkpoint loading contract, and deterministic seeding.

### Official reference methods: interface summary (for later approved baselines or adaptation choices)
| Method | Objective (official code) | Adaptable parameters | Normalization behavior | Optimizer / reset (pinned defaults) |
|---|---|---|---|---|
| **Tent** | Mean softmax entropy; 1 step/batch | `BatchNorm2d` affine `weight,bias` only | `model.train()`; BN forced batch stats (`track_running_stats=False`, running stats `None`) | Adam `lr=1e-3`, `betas=(0.9,0.999)`, `wd=0`; `episodic=False`; saves/restores model+optimizer state; `cifar10c.py` resets per corruption×severity |
| **SAR** | Selective entropy (`H<E0`), SAM sharpness ascent/descent, EMA recovery | BN/LN/GN affine `weight,bias`, excluding `layer4`/`blocks.9-11`/`norm*` names | BN forced batch stats; LN/GN native | SGD base inside SAM (`rho=0.05`, `adaptive=False`, momentum `0.9`); lr by model/batch size; `episodic=False`; EMA threshold `0.2`; reset state copy; note exact `self.ema` post-reset quirk |
| **EATA** | Selective sample-adaptive weighted entropy + EWC Fisher penalty (optional `eta` no-Fisher) | `BatchNorm2d` affine `weight,bias` only | BN forced batch stats | SGD `lr=0.00025`, momentum `0.9`; Fisher on clean ImageNet pseudo-labels; `episodic=False`; `each_shift_reset` restores state; probabilities/counters not cleared by class `reset()` |
| **READ** | `loss_ra - loss_bal` (confidence-weighted + class-mass entropy balance) | Fusion attention `blocks_u.0.attn.{q,k,v}` `weight,bias` only | Input audio mean/std and ImageNet video normalization; model LayerNorm unchanged | Adam `lr=1e-4`, betas `(0.9,0.999)`, `wd=0`; GradScaler/autocast; no episodic reset; model recreated per seed |
| **ATTA** | Pseudo-label cross-entropy on EEG+EOG ensemble (probs passed to CE), balanced inverse-KL fusion, memory-neighbor reliability-scaled LR | BN affine `weight,bias` only; retained BN affine updated by EMA `momentum=0.02` | Adaptive BN forced batch stats; retained model BN stats not forced disabled; external `SleepData.normalization()` undocumented in repo | Adam `lr=1e-3`, betas `(0.9,0.999)`, `wd=0` (SGD option); memory size 560, retrieval 70, `beta=1e3`; no reset across batches/subjects in test loop |
| **LeJEPA/SIGReg** | Sliced Epps–Pulley Gaussianity statistic targeting `N(0,1)`; `N`-scaled; mean over slices | None in test statistic (regularizer on embeddings; gradients flow to inputs) | No centering/standardization/EMA in statistic; fixed standard-normal target | No optimizer/reset in `lejepa` test-statistic module; projections seeded by `global_step` under `no_grad`; official training scripts use AdamW/lr/WD externally |

Exact formulas, source files, projections/weights and discrepancies are in `CMJ_0P_OFFICIAL_REFERENCE_IMPLEMENTATION_AUDIT.md`; exact pinned files/SHA-256 are in `CMJ_0P_SOURCE_PROVENANCE_MANIFEST.json`.

---

## 3. Dependency and environment compatibility

**Current login environment inspected (no modifications):** Python `3.11.4`; `torch 2.12.1`, `torchvision 0.27.1`, `numpy 2.4.2`, `scipy 1.17.0`, `scikit-learn 1.8.0`, `einops 0.8.2`, `mne 1.12.1`, `h5py 3.16.0`, `pandas 3.0.0`, `tqdm 4.68.3`, `torchinfo 1.8.0`; **missing:** `timm`, `torchaudio`, `loguru`, `pytest`, `torchmetrics`, `pytorch_lightning`, `pycm`.  
**Existing conda envs:** `/panfs/accrepfs.vampire/home/jiangm5/.conda/envs/cbramod`, `cbramod_seedv_min`, `cbramod_seedv_min2`, `cbramod_smoke` exist (Python 3.11.15, torch/mne/torchvision present; `timm` absent), but direct `bin/python -c "import torch"` in the current login shell fails with `OSError: libze_loader.so.1: cannot open shared object file` because the proper ACCRE module environment is not loaded. No shared environment was modified; no package installs occurred.

| Reference | Declared requirements | Compatibility status |
|---|---|---|
| LeJEPA/SIGReg | `pyproject.toml`: `torch`, `numpy`, `loguru`, `pytest`; README PyTorch ≥1.10, optional `stable_pretraining` | Official package import + tiny CPU synthetic forward/backward probe succeeded on installed `torch 2.12.1` after pinning the tree (see independent verification report). `loguru`/`pytest` absent for tests; `stable_pretraining` absent for full training scripts. |
| Tent | `numpy>=1.19.5`, `torch==1.8.1`, `torchvision==0.9.1`, `yacs==0.1.8`, `iopath==0.1.8`, `robustbench@v0.1` | Legacy pinned stack; `yacs`/`iopath`/`robustbench` not verified installed; illustrative example per README, not exact paper reproduction. |
| SAR | README: Python 3, PyTorch `1.9.0`, `timm==0.6.11`; `main.py` imports `pycm`/`timm` | Missing `timm`, `pycm`; legacy versions conflict with current Python 3.11/torch 2.12 plan without approved minimal env. |
| EATA | README: Python 3, PyTorch `>=1.0`; code imports custom models/utils | Core legacy torch APIs likely basic; missing `timm` if imported transitively by utils; needs approved env test. |
| READ | `torch==1.13.1`, `torchaudio==0.13.1`, `timm==0.6.5`, `scikit-learn==0.22.1`, `numpy==1.21.6` | Missing `torchaudio`/`timm`; official path requires CUDA/DataParallel and legacy `torch.cuda.amp` APIs; no CPU official branch. |
| ATTA | `requirements.txt` pins Python-era stack (`torch==1.11.0`, `mne==1.0.2`, `numpy==1.22.3`, `pandas==1.4.2`, etc.); code also uses `tqdm`, `sklearn` | Missing `torchmetrics`/`pytorch_lightning`; external `utils`/`SalientSleepNet` code, `SleepData.normalization()`, and checkpoints not in repo; preprocess/test scripts not self-contained. |

A future approved implementation must use an existing compatible environment or a stage-private pinned environment approved under a later stage's dependency/resource plan; CMJ-0P did not install anything.

---

## 4. Official implementation fidelity requirements

1. **Pin exact repository + commit + file SHA-256** from `CMJ_0P_SOURCE_PROVENANCE_MANIFEST.json`; any deviation, cherry-pick, or local compatibility patch must be documented with before/after hashes and tests.
2. **Do not substitute unofficial implementations** for LeJEPA/SIGReg, Tent, SAR, EATA, READ, or ATTA without explicit researcher approval. Resolve license conflicts/gaps first (LeJEPA CC BY-NC vs MIT declaration; ATTA no license; READ missing LICENSE file).
3. **SIGReg fidelity checklist:** preserve official projection sampling (`randn`, L2 column normalization, `global_step` generator seed, no-grad projections, no orthogonality assertion), empirical cos/sin means over sample axis, standard-normal target `phi=exp(-t²/2)`, linear-grid trapezoid weights with symmetry doubling and Gaussian window, explicit `N`/DDP world-size scaling, mean-over-slices reduction, default `t_max=3,n_points=17`, no hidden centering/standardization, and gradient flow to embeddings but not projections. Document whether package `SlicingUnivariateTest` or `MINIMAL.md` variant is used; they are not identical.
4. **TTA fidelity checklist:** preserve exact objective signs, sample filtering/reweighting, adaptable parameter masks, forced BN batch-stat behavior, optimizer defaults, EMA/reset semantics (including SAR's low-EMA persistence and EATA's partial reset), and keep input normalization explicit and separate from adaptation.
5. **Documentation/test obligations:** every local compatibility change needs a regression test and a preserved failed-attempt record if a check fails; never modify historical CMST/OOG/B0/B1A artifacts; never commit raw/private data or checkpoints.

---

## 5. Synthetic verification fixtures and independent replay requirements

These fixtures are **requirements for future approved implementation stages**, not implemented/executed empirical experiments in CMJ-0P.

### 5.1 Mandatory synthetic fixtures (CPU, deterministic seeds)
- **SIGReg:** fixed synthetic tensor `x` (`N` small, `D` small) with recorded seed; verify `A` columns are unit norm; same `global_step`/seed yields identical `A`, next call increments step; compare Epps–Pulley statistic against an independent trapezoid/ECF implementation; test `N` scaling and shift/scale distribution responses; verify nonzero finite `x.grad`, no gradient path to projections, and behavior with/without `clip_value`; test `reduction` modes and odd `n_points` assertion; if DDP is used, test world-size equivalence on synthetic tensors.
- **Tent:** toy model with `BatchNorm2d` plus non-adaptable layer; compare entropy to independent formula; assert only BN affine grads; assert forced batch stats in train/eval; verify episodic reset restores model+optimizer exactly; verify non-episodic state persists; if reproducing `Norm`, verify per-batch stats and no running average.
- **SAR:** verify entropy filter boundary `H<E0`; compare SAM first/second-step parameter updates with independent closed-form small tensor; verify EMA update and the exact reset/persistent-EMA behavior; assert excluded module/parameter names receive no grad; verify BN force-batch stats and LN/GN selection.
- **EATA:** verify reliable/redundant filtering and cosine threshold; verify coefficient/weighted loss and EWC term against independent equations; verify no update when selected set empty; verify Fisher accumulation/dividing and EWC target; verify `reset()` does not silently clear model probabilities/counters (document expected behavior).
- **READ:** verify `loss_ra`/`loss_bal` formulas on hand-computable logits (including sign of balance term); assert only fusion-attention q/k/v weight/bias receive grads; verify model evals in no-grad second pass; test CPU-only equivalence with GradScaler disabled/fp32 if a compatibility path is approved.
- **ATTA:** verify inverse-KL similarity and balanced fusion weights/pseudo-label on toy logits; verify FIFO memory capacity/eviction, top-k retrieval, softmax attention weights; verify reliability `alpha` and LR update; verify exact CE-on-probabilities loss; verify retained BN affine EMA (`0.02`) update; test sequential batches/subjects for persistence/no-reset behavior.
- **Data contract fixtures (no raw signals):** synthetic EDF/header fixtures for channel mapping, unit conversion, filter/pre-filter metadata, annotation-text parsing, boundary epochs, subject-disjoint split guard, and fail-closed behavior on missing channels or sealed-test access.

### 5.2 Independent replay requirements
- A separate replay implementation that imports **no production scoring/adaptation module** (AST/import guard), re-derives official equations directly from the pinned source/contract, and independently reproduces fixture outputs with documented tolerances (seed-controlled deterministic fixtures; tolerance tight enough to catch formula/sign/parameter-mask/weight errors).
- Replay must independently verify: pin SHA-256 hashes of all selected official source files and docs; manifest/source URLs; absence of physiological recordings/checkpoints in CMJ-0P artifacts; objective/gradient/loss values; normalization/statistics behavior; optimizer/reset/EMA semantics; fixture edge cases; and resource caps/receipts.
- Failed verification attempts and mismatches must be preserved privately (not overwritten) and not accepted as evidence; re-run only after root-cause fix.
- Hidden/held-out test labels and sealed partitions must be inaccessible to adaptation/replay code; add executable guards/AST checks for any future real-data implementation.

---

## 6. Estimated computational costs and unresolved technical blockers

### CMJ-0P actual costs (this stage)
- CPU: lightweight login-node documentation/source inspection and a tiny CPU SIGReg import/forward/backward probe; estimated total **<0.01 CPU-core-hours** (cap 1.0); exact final verification measured in `CMJ_0P_RESOURCE_CONSUMPTION_RECEIPT.json`.
- GPU: **0 GPU-hours**; no Slurm jobs launched (unrelated `15455151` preserved untouched).
- Network/storage: official metadata 12,011 B + selected reference source/licenses 407,249 B payload downloaded/hashed; conservative total documentation retrieval **<10 MB** (cap 100 MB); no recordings/checkpoints downloaded. Public-safe committed deliverables <1 MB; transient cache ~3.3 MB outside Git; total new storage well below 100 MB cap.

### Estimated costs for future authorized implementation (not executed here)
- Synthetic CPU fixture/replay suite for the approved objective: expected **<0.05 CPU-core-hours** at small tensor sizes; no GPU required for fixture verification.
- HMC acquisition/QA: at least 12.9 GB compressed/15.7 GB uncompressed transfer and corresponding storage, requiring separate resource approval; per-headers QA CPU estimate depends on final pipeline but can be CPU-only at modest core-hours.
- Any future training/adaptation experiments require a separate approved protocol, dataset/checkpoint access, environment plan, and resource request; no empirical run cost is committed in CMJ-0P (GPU budget exists but is unnecessary here).

### Unresolved technical blockers / gates (must be resolved before later execution)
1. **HMC data-access-dependent fields (open):** per-channel EDF units, per-recording pre-filter cutoffs, exact annotation text/EDF+ schema mapping, per-recording missing-channel/header QA, and explicit confirmation that each `SNXXX` maps to one unique participant for subject-disjoint 90/20/20/21 splitting. Exact split membership/seed is not selected. *Resolve in an authorized pre-processing/protocol stage; do not guess.*
2. **License/provenance gaps (open):** LeJEPA `LICENSE` CC BY-NC 4.0 vs `pyproject.toml` MIT; ATTA no license; READ no LICENSE file despite README Apache-2.0 claim. *Researcher must resolve reuse/redistribution permission before copying/redistributing code.*
3. **Environment compatibility (open):** missing `timm`, `torchaudio`, `loguru`, `pytest`, `torchmetrics`, `pytorch_lightning`, `pycm`; `cbramod*` conda torch imports fail without proper ACCRE module environment; official pins include old PyTorch/torchaudio/timm versions incompatible with current Python 3.11/torch 2.12 without an approved isolated overlay. *Resolve in a later approved environment/dependency plan; no shared env changes.*
4. **ATTA standalone reproducibility gap (open):** official repo lacks external `utils`/`SalientSleepNet` preprocessing/normalization code and pretrained checkpoints; cannot reproduce ATTA unmodified from the pinned repository alone. *Pin official external source/weights in a later stage or obtain explicit researcher direction; no unofficial substitution.*
5. **CM-JEPA-TTA formulation/adaptation objective not approved (by design):** no objective, views, hyperparameters, replay/memory design, preprocessing, normalization, or split-selection protocol is chosen in CMJ-0P. *Researcher responsibility at protocol freeze; do not implement/run CMJ-1 until then.*

**Readiness determination:** audits, source pinning, manifest hashing, and synthetic official-SIGReg probe are complete for CMJ-0P; the technical gates above are explicitly documented rather than silently assumed. Stop for researcher review.
