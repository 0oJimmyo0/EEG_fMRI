# CMJ-0P Official Reference Implementation Audit

**Stage:** CMJ-0P technical implementation-fidelity audit (no methodology selection, no training, no real-data scoring).  
**Retrieved (UTC):** 2026-12-20. **Pin method:** exact official repository URL + commit SHA; selected source files are hashed in `CMJ_0P_SOURCE_PROVENANCE_MANIFEST.json`. No unofficial reimplementation was substituted.

---

## 0. Official source pin table

| Method / objective | Official repository (pinned commit) | Official paper / reference | License status observed |
|---|---|---|---|
| LeJEPA / SIGReg | <https://github.com/galilai-group/lejepa> — **`c293d291ca87cd4fddee9d3fffe4e914c7272052`** | arXiv **2511.08544v3** (submitted 2025-11-11; revised 2025-11-14), Balestriero & LeCun | `LICENSE` file is **CC BY-NC 4.0**; `pyproject.toml` declares **MIT** — **conflict must be resolved before redistribution/reuse**. README links `rbalestr-lab/lejepa`, which resolves to the same repository/commit. |
| Tent | <https://github.com/DequanWang/tent> — **`e9e926a668d85244c66a6d5c006efbd2b82e83e8`** | ICLR 2021, *Tent: Fully Test-Time Adaptation by Entropy Minimization* | **MIT** (`LICENSE`; GitHub API); repository archived/pushed 2021-05-20. |
| SAR | <https://github.com/mr-eggplant/SAR> — **`20f6e24b17525f34503510afccedc0629b67b7c4`** | ICLR 2023, *Towards Stable Test-Time Adaptation in Dynamic Wild World* | **BSD-3-Clause** (`LICENSE`; GitHub API). |
| EATA | <https://github.com/mr-eggplant/EATA> — **`f739b3668cc7617e9b9f1979c1a358497a3472c3`** | ICML 2022, *Efficient Test-Time Model Adaptation without Forgetting* | `LICENSE` text is **MIT**; GitHub API reports `NOASSERTION`. |
| READ | <https://github.com/XLearning-SCU/2024-ICLR-READ> — **`2f11912fe6959535928ba5754ce4d5a2cb2661b7`** | ICLR 2024, *Test-time Adaption against Multi-modal Reliability Bias*, OpenReview `TPZRq4FALB` | README states **Apache License 2.0**; no `LICENSE` file in tree; GitHub API metadata license `None`. |
| ATTA (IJCAI 2024) | <https://github.com/ziyujia/ATTA> — **`adb3b4aeb1b12ed648d2177f619204112c362182`** | **ATTA: Adaptive Test-Time Adaptation for Multi-Modal Sleep Stage Classification**, Ziyu Jia, Xihao Yang, Chenyang Zhou, Haoyang Deng, Tianzi Jiang; IJCAI 2024, DOI **10.24963/ijcai.2024/650** | **No LICENSE file in tree; GitHub API license `None`; no license terms in README** — reuse/redistribution permission unresolved. |

ATTA IJCAI-2024 identification was independently resolved: Crossref metadata for DOI `10.24963/ijcai.2024/650` returns the exact title/authors/venue, and the official `ziyujia/ATTA` README states it is the code for that accepted IJCAI 2024 method. Do not confuse it with `gaozhitong/ATTA` (NeurIPS 2023 anomaly-aware segmentation) or `divelab/ATTA` (ICLR 2024 active TTA).

---

## 1. LeJEPA / SIGReg — official implementation details

**Pinned source:** `lejepa/univariate/epps_pulley.py`, `lejepa/multivariate/slicing.py`, `lejepa/univariate/base.py`, `README.md`, `MINIMAL.md`, `pyproject.toml`, `setup.py`, `scripts/launch_*.{py,md}` at commit `c293d291...`; 31 selected files (127,301 B) hashed in manifest. Dependencies in `pyproject.toml`: `torch`, `numpy`, `loguru`, `pytest`; Python `>=3.8`; README says PyTorch `>=1.10`, optional `stable_pretraining`. Package import was tested on CPU with installed PyTorch 2.12.1 after pinning the official tree; see independent verification report.

### 1.1 Objective definition (executable code, not paper paraphrase)
`SIGReg` in README/MINIMAL is the composition:

1. Input embeddings `x` with shape `(*, N, D)`, where `N = x.size(-2)` is the sample count and `D = x.size(-1)` is embedding dimension.
2. `SlicingUnivariateTest.forward(x)` draws projection matrix `A` of shape `(D, num_slices)` using `torch.randn(...)`, each column normalized by its L2 norm (`A /= A.norm(p=2, dim=0)`). It then computes `stats = univariate_test(x @ A)`.
3. `EppsPulley.forward(x)` computes, for every projected coordinate/slice:
   - empirical characteristic function via `cos(x*t).mean(sample_axis)` and `sin(x*t).mean(sample_axis)`;
   - target standard-normal characteristic function `phi = exp(-t^2/2)`;
   - integrand `err = (cos_mean - phi)^2 + sin_mean^2`;
   - weighted trapezoidal integral on `[0, t_max]` with symmetry doubling, then multiplies by sample count `N` (and `self.world_size` under DDP; DDP `all_reduce` uses `AVG` for cos/sin means, so global `N` is `N * world_size`).
4. `SlicingUnivariateTest` reduces slice statistics with `mean` by default (`reduction='mean'`), or `sum`/`None`; optional `clip_value` zeros statistics below threshold. README's quick start instantiates `EppsPulley(num_points=17)` and `SlicingUnivariateTest(..., num_slices=1024)`; `num_slices` has no default and must be passed.

Thus the executable statistic per slice is the Epps–Pulley-style Gaussianity statistic targeting **standard normal** `N(0,1)`, averaged over random unit projections:
`T_slice = N_global * sum_j w_j [ (mean_i cos(t_j <x_i,a>)) - exp(-t_j^2/2) )^2 + (mean_i sin(t_j <x_i,a>))^2 ]`,
with `w_j` combining trapezoid quadrature and `exp(-t_j^2/2)` window.

### 1.2 Projection sampling and randomness
- Projection directions are standard Gaussian (`torch.randn`) then column-normalized to unit L2; they are **not orthogonalized**, not shared across feature dimensions by construction, and not learned.
- `SlicingUnivariateTest` stores a persistent buffer `global_step` (initial `0`). In `forward`, it synchronizes `global_step` via `all_reduce(MAX)`, seeds a reusable `torch.Generator` with `seed = int(global_step)`, samples `A`, and increments `global_step` by 1. Projections are deterministic given `global_step` and device/rank ordering; different calls use different seeds (`0,1,2,...`).
- The `sampler` constructor argument is stored (`sampler="gaussian"` default) but **no branch on `sampler` exists in the inspected `forward`**; all sampling is Gaussian.
- Projection sampling occurs inside `with torch.no_grad():`; `A` is not a differentiable parameter. Gradients flow only to `x` through `x @ A` and through the cos/sin means and squared errors.

### 1.3 Empirical characteristic function, integration weights, normalization
- `t = torch.linspace(0, t_max, n_points, dtype=torch.float32)`; defaults **`t_max=3`, `n_points=17`**; constructor asserts `n_points % 2 == 1`.
- `dt = t_max/(n_points-1)`; `weights = full(2*dt)`, endpoints `[0,-1]` set to `dt`; then `weights *= phi` with `phi = exp(-t^2/2)`. So the trapezoid rule is on `[0,t_max]` with doubled interior weights and Gaussian window; it is mathematically the half-line symmetric integration, but numerical accuracy is fixed by `n_points/t_max`.
- Although `EppsPulley` docstring mentions `'simpson'`/`'gauss-hermite'`, the implementation always constructs the linear-grid trapezoid `t/weights/phi` and the `integration` string is not used to alter quadrature. Only the linear trapezoid behavior is implemented at this pinned commit.
- **Normalization/target:** no centering, variance standardization, whitening, batch-normalization layer, EMA normalization, or trainable target mean/scale is applied inside `EppsPulley`/`SlicingUnivariateTest`. The target is fixed standard normal `phi = exp(-t^2/2)` with zero mean and unit variance; learned embeddings are expected to be regulated toward this isotropic Gaussian target (with optional external projector/normalization in the training code, not in the test statistic). The `center`/mean deviation is part of the differentiable computation through `cos_mean` and `sin_mean`; it is not detached.
- `EppsPulley` returns a statistic per `(feature/slice)` dimension (shape `(*, K)`); `SlicingUnivariateTest` averages over slices by default. `MINIMAL.md`'s compact `SIGReg` snippet hardcodes `t` over `[0,3]` with 17 knots, uses 256 random projections, and multiplies by local `proj.size(-2)` without DDP world-size handling; its own note says the minimal pooling differs slightly from the experiment package. The package classes above are the pinned official implementation audited here.

### 1.4 Batch-size dependence and gradient behavior
- **Explicit batch-size factor:** the statistic contains an explicit factor `N` (`N * world_size` in the package; local `proj.size(-2)` in MINIMAL). Holding the empirical characteristic function fixed, the statistic scales linearly with sample count `N`.
- **Finite-sample dependence:** empirical cos/sin means average over sample axis (`dim=-3`), so empirical CF variance is `O(1/N)`; batch composition/size changes both the statistic value and its gradient variance. There is no batch-size rescaling to a constant expectation; batch-size choice changes optimization scale and noise.
- **Gradient:** projection `A` is detached (sampling under `no_grad`); `x` gradients are nonzero through cos/sin and squared errors; there is no stop-gradient on the center or features. Because there is no running normalization, gradient scale depends on `N`, projection draws, and `t_max/n_points`; the target standard normal is not adapted to training statistics.
- Official launch scripts show the reference configuration space, not a mandate for CM-JEPA-TTA: `scripts/launch_inet10.py` uses `bstat_num_slices=1000`, batch size `512`, lambda grid `0.01,0.02,0.05,0.1`; `launch_epps_ablation.md` sweeps `num_slices=512,1024,4096`, `t_max=1,3,5`, `n_points=5,17,41`; `launch_proj_ablation.md` sweeps `num_slices=1024,4096`; README quick start uses `num_slices=1024`; MINIMAL example uses `lamb=0.02,V=4,proj_dim=16,lr=2e-3,bs=256`. **These are reference-implementation settings only; no CM-JEPA-TTA hyperparameters are selected here.**

---

## 2. Tent — pinned official implementation

**Pinned source:** `tent.py`, `norm.py`, `conf.py`, `cifar10c.py`, `cfgs/{tent,norm,source}.yaml`, `requirements.txt`, `README.md`, `LICENSE` at commit `e9e926a6...`.

- **Objective:** `softmax_entropy(x) = -(x.softmax(1) * x.log_softmax(1)).sum(1)`; batch loss is `mean` over samples. One gradient step per forward by default (`steps=1`).
- **Adaptable parameters:** `tent.collect_params` collects only `weight` and `bias` of `nn.BatchNorm2d` modules. `tent.configure_model` calls `model.train()`, `model.requires_grad_(False)`, then re-enables gradients for `BatchNorm2d` modules and sets `track_running_stats=False`, `running_mean=None`, `running_var=None` so BN uses **batch statistics** in train/eval.
- **Normalization:** only BatchNorm2d is supported (`check_model` asserts at least one BatchNorm2d); no LayerNorm/GroupNorm adaptation in Tent. The separate `Norm` baseline in `norm.py` is forward-only test-time BN estimation (`eps=1e-5`, `momentum=0.1`, options `reset_stats=False`, `no_stats=False`), not gradient adaptation; `cifar10c.py` describes per-batch stats without running estimation.
- **Optimizer:** example builder `setup_optimizer` supports Adam (`betas=(cfg.OPTIM.BETA,0.999)`, default `BETA=0.9`, `LR=1e-3`, `WD=0.0`) or SGD (with momentum/dampening/nesterov config); shipped `cfgs/tent.yaml` uses `Adam`, `STEPS=1`, `LR=1e-3`, `WD=0`, `BETA=0.9`, test batch size `200` (`conf.py` defaults batch `128`; yaml overrides).
- **Reset policy:** `Tent.__init__` deep-copies model and optimizer state. `episodic=False` default means online adaptation persists across batches; if `episodic=True`, `reset()` is called before every forward. In `cifar10c.py`, `model.reset()` is called at the start of each corruption×severity loop (evaluation protocol reset), restoring model and optimizer state; `Norm.reset` restores its saved model state.
- **Dependencies/compatibility:** `requirements.txt` pins `numpy>=1.19.5`, `torch==1.8.1`, `torchvision==0.9.1`, `yacs==0.1.8`, `iopath==0.1.8`, `robustbench@v0.1`; README notes the CIFAR example is explanatory, not exact paper reproduction. Legacy pinned stack is old relative to installed Python 3.11/PyTorch 2.12; inspect API compatibility before any approved execution.

---

## 3. SAR — pinned official implementation

**Pinned source:** `sar.py`, `sam.py`, `main.py`, `tent.py`, `eata.py`, `utils/`, `models/Res.py`, `README.md`, `LICENSE` at commit `20f6e24b...`.

- **Objective / update:** selective entropy minimization with Sharpness-Aware Minimization. First forward computes per-sample softmax entropy; reliable samples satisfy `entropy < margin_e0` (default in `sar.py`/main: `margin_e0 = 0.4*log(1000) ≈ 2.7621` for ImageNet-1000 setting; note `sar.py` constructor default is `0.4*math.log(1000)` and README usage same). First loss is mean entropy over reliable samples, backward, then `optimizer.first_step(zero_grad=True)` perturbs weights by SAM; second forward computes entropy at perturbed weights, filters reliable samples again, mean loss, updates EMA of second loss (`update_ema`: `0.9*ema + 0.1*new`; first value is `new`), backward, `optimizer.second_step(zero_grad=True)` restores original weights and applies base optimizer step.
- **Model recovery:** default `reset_constant_em=0.2`; if EMA is not None and `ema < 0.2`, `reset_flag=True` triggers `self.reset()`. **Exact code nuance:** `reset()` restores saved model/optimizer and sets `self.ema=None`, but `SAR.forward` then executes `self.ema = ema` unconditionally after reset, assigning the returned low EMA back; the low EMA can therefore persist into subsequent batches until updated above 0.2. This is the pinned implementation behavior and must be preserved/tested if reproduced.
- **Adaptable parameters:** `sar.collect_params` collects `weight`/`bias` from `BatchNorm2d`, `LayerNorm`, and `GroupNorm`, excluding modules whose names contain `layer4`, `blocks.9`, `blocks.10`, `blocks.11`, `norm.`, or exactly `norm`. `configure_model` sets `model.train()`, freezes all parameters, then re-enables norm modules; BatchNorm2d uses forced batch stats (`track_running_stats=False`, running mean/var None); LayerNorm/GroupNorm inherently normalize per sample and are not forced like BN.
- **Optimizer:** main uses `base_optimizer = torch.optim.SGD`; `optimizer = SAM(params, base_optimizer, lr=args.lr, momentum=0.9)`. `SAM` defaults `rho=0.05`, `adaptive=False`, no weight decay passed (`sam.py` copied from `davda54/sam`). Learning rate is set by batch size/model in `main.py` (not a CLI `--lr` in inspected code): default batch size `64`; ResNet-50 BN/GN `args.lr=(0.00025/64)*bs*2 if bs<32 else 0.00025`; ViT-Base `args.lr=(0.001/64)*bs`; for `exp_type='bs1'` and SAR, `args.lr = 2*args.lr`.
- **Normalization/data:** `configure_model` forces BN batch stats; no additional input normalization logic in `sar.py` beyond dataloader; ImageNet-C setup/timm 0.6.11 per README.
- **Reset/episodic:** `SAR(..., steps=1, episodic=False)` default; state copies stored at init for episodic or EMA-triggered resets; main constructs model/optimizer per corruption loop (inspect main before reproduction if exact experiment reset semantics are needed).
- **Dependencies:** README requires Python 3, PyTorch `1.9.0`, `timm==0.6.11`; `main.py` also imports `pycm`, `timm`, custom `models.Res`; repo contains bundled ImageNet-C shift index `.npy` files and figures not needed for objective fidelity. Pinned legacy versions are not installed in current login environment (`timm`, `pycm` missing).

---

## 4. EATA — pinned official implementation

**Pinned source:** `eata.py`, `tent.py`, `main.py`, `utils/`, `models/Res.py`, `README.md`, `LICENSE` at commit `f739b366...`.

- **Objective:** sample-adaptive selective entropy minimization plus EWC regularization. `eata.softmax_entropy` computes per-sample entropy at temperature 1. In `forward_and_adapt_eata`:
  1. reliable filter `H < e_margin` (constructor default `log(1000)/2 - 1`; `main.py` default CLI `e_margin = log(1000)*0.40`, and README points to Eq. 3; `d_margin=0.05` default CLI);
  2. if `current_model_probs` exists, redundant filter uses `|cosine_similarity(current_model_probs[None], softmax(outputs[reliable]))| < d_margin`; otherwise keeps reliable set;
  3. per-sample coefficient `1 / exp(H_selected - e_margin)` = `exp(e_margin - H)`; loss = weighted entropy mean;
  4. if `fishers` provided, add `fisher_alpha * sum_{name} (fishers[name][0] * (param - fishers[name][1])**2).sum()` over named parameters in `fishers` (default `fisher_alpha=2000.0`; `eta` variant in main uses `fishers=None`);
  5. backward/optimizer step only when selected sample count is nonzero; `optimizer.zero_grad()` always.
- **Moving average probabilities:** `update_model_probs`: if current is None, set to mean selected softmax probs (or None if empty); else if nonempty update `0.9*current + 0.1*new_mean`; if empty retain current. Counters `num_samples_update_1` (reliable) and `_2` (reliable+non-redundant) track sample counts.
- **Fisher computation in official `main.py`:** for `algorithm='eata'`, loads clean ImageNet `--data` (not the corrupted stream) with `fisher_size=2000`, sets corruption `'original'`, uses model's own max prediction as target (`outputs.max(1)`) with CrossEntropyLoss, accumulates squared gradients per parameter over batches, divides by iteration count at final batch, stores `[fisher, param.data.clone()]`; uses separate `SGD(params, 0.001)` then deletes it. `--fisher_clip_by_norm` default `10.0` is defined in args but **not referenced** in inspected `main.py`/`eata.py`/`utils.py` (CLI arg currently unused in pinned code). `eta` branch creates EATA without fishers/regularization (README: "ours eata w/o regularization").
- **Adaptable parameters:** `collect_params` collects only `weight`/`bias` of `nn.BatchNorm2d` (no LN/GN); `configure_model` sets train mode, freezes all, re-enables BN2d modules with `track_running_stats=False`, `running_mean=None`, `running_var=None` (batch stats). `check_model` requires BatchNorm2d and partial grad.
- **Optimizer:** main uses `torch.optim.SGD(params, 0.00025, momentum=0.9)` for EATA/ETA; README usage example `lr=2.5e-4`. Batch size default `64`; `exp_type` choices `continual` or `each_shift_reset`.
- **Reset policy:** `EATA.__init__` deep-copies model+optimizer; `reset()` restores model/optimizer, but does **not** clear `current_model_probs` or sample counters in `eata.py`. `main.py` for `each_shift_reset` calls `adapt_model.reset()` at each corruption loop start; after evaluating an algorithm `eata`/`eta`, resets `num_samples_update_1/2` to 0. `episodic=False` default; `steps=1` default. `reset_steps`/`reset_model_probs` helpers exist.
- **Dependencies:** README lists Python 3 and PyTorch `>=1.0` only; `main.py` imports `torch`, `torch.nn.functional`, custom utils/dataset/models. `utils` may need standard deps; current env lacks `pycm`/timm only if imported by utils? Inspect before later execution.

---

## 5. READ — pinned official implementation

**Pinned source:** `TTA/READ.py`, `run_read.py`, `models/cav_mae.py`, `dataloader.py`, `utilities/`, `README.md` at commit `2f11912f...`; selected files hashed in manifest.

- **Context/model:** CAV-MAE fine-tuned audio-video multimodal classifier (`models.CAVMAEFT`), audio/video Transformer blocks with LayerNorm; official run uses `DataParallel` and expects CUDA (`va_model.cuda()`, `model.module.forward_eval`).
- **Objective (from `TTA/READ.py` `forward_and_adapt`):**
  - `pred = outputs.softmax(dim=-1)`, `pred_max = pred.max(dim=-1)[0]`;
  - `gamma = exp(-1)`; `t = ones(outputs.shape[0]) * gamma`;
  - `loss_ra = (pred_max * (1 - pred_max.log() + t.log())).mean()` (note `t.log() = -1`, giving the coded reliability-aware expression);
  - `p_sum = outputs.softmax(dim=-1).sum(dim=-2)` (sum of class probabilities across batch/prediction dimension); `loss_bal = -(p_sum.softmax(dim=0) * p_sum.log_softmax(dim=0)).sum()` = entropy of normalized class-mass vector;
  - **`loss = loss_ra - 1 * loss_bal`**; `optimizer.zero_grad()`, `scaler.scale(loss).backward()`, `scaler.step(optimizer)`, `scaler.update()`, then a second `torch.no_grad()` autocast forward returns evaluation outputs. Docstring in code inherited "Tent" wording; the executable objective is the above READ objective, not standard Tent entropy.
- **Adaptable parameters:** `READ.configure_model` sets `model.train()`, `model.requires_grad_(False)`, then re-enables only modules with names `module.blocks_u.0.attn.q`, `module.blocks_u.0.attn.k`, `module.blocks_u.0.attn.v` (the fusion-attention q/k/v modules; `collect_params` extracts their `weight`/`bias`). `run_read.py` creates `optimizer = torch.optim.Adam([{'params': params, 'lr': 1e-4}], weight_decay=0., betas=(0.9,0.999))`; the CLI `--optim` argument exists but this branch hardcodes Adam.
- **Normalization:** model uses LayerNorm inside transformer blocks/mlp head (batch-independent, not adapted); **input normalization** in `run_read.py`/`dataloader.py`: default audio `dataset_mean=-5.081`, `dataset_std=4.4849` applied as `(fbank - mean)/std`; video transform uses ImageNet normalization `mean=[0.4850,0.4560,0.4060]`, `std=[0.2290,0.2240,0.2250]`; eval mode `freqm=0,timem=0,mixup=0,noise=False`, target audio length `1024`, image resolution 224. `configure_model` does not force batch-stat normalization.
- **Optimizer/reset:** Adam lr `1e-4`, betas `(0.9,0.999)`, weight decay `0`; no reset call in `READ` class (no `reset()` method; `copy_model_and_optimizer`/`load_model_and_optimizer` helpers are defined but unused by `READ`). `run_read.py` recreates the model/optimizer per seed (5 seeds per corruption×severity), passes through one shuffled test loader (`shuffle=True`, `drop_last=False`), and updates online across batches. `READ` accepts `steps=1, episodic=False` but does not implement episodic reset in `forward`.
- **Dependencies/compatibility:** README pins `torch==1.13.1`, `torchaudio==0.13.1`, `timm==0.6.5`, `scikit-learn==0.22.1`, `numpy==1.21.6`; imports `torch.cuda.amp.autocast,GradScaler` (legacy API) and `torchaudio`; current login env lacks `torchaudio`/`timm`. Official run path assumes GPU and legacy versions; no CPU-only official branch is provided.

---

## 6. ATTA (IJCAI 2024) — official implementation resolved and audited

**Paper identity/DOI:** *ATTA: Adaptive Test-Time Adaptation for Multi-Modal Sleep Stage Classification*; authors **Ziyu Jia, Xihao Yang, Chenyang Zhou, Haoyang Deng, Tianzi Jiang**; IJCAI 2024; DOI **10.24963/ijcai.2024/650**; proceedings page <https://www.ijcai.org/proceedings/2024/0650> (retrieved metadata via Crossref; site path returned 404 on direct HTML fetch, Crossref title/authors/venue verified).  
**Official code:** <https://github.com/ziyujia/ATTA>, commit **`adb3b4aeb1b12ed648d2177f619204112c362182`**, README explicitly ties code to the IJCAI 2024 accepted method. **No license file or license metadata** is present — unresolved reuse permission.

**Pinned source files:** `README.md`, `requirements.txt`, `memory.py`, `model_modified.py`, `testSHHS.py`, `testSleepedf.py`, `preprocess_shhs.py`, `preprocess_sleepedf.py` (selected files 63,208 B; hashes in manifest). Note preprocess/test scripts import `utils.data`/`utils.file_loader_*` modules **not present in the repository tree** (README points externally to SalientSleepNet); checkpoints (`model_sleepedf_eeg.pth`, `model_sleepedf_eog.pth`/SHHS counterparts) are not included. Full reproducible execution requires resolving these external dependencies; no checkpoints were downloaded.

### 6.1 Model / interface
- Backbone `SleepTTA` (`model_modified.py`) is a simplified SalientSleepNet with dual streams (`eeg_stream`, `eog_stream`) over window `window_size=35` and sequence length `3000` (so model input shape from test scripts is `[B, 1, 35, 3000, 2]`, EEG/EOG channels); Conv/BN/ReLU blocks use `nn.BatchNorm2d`; classifier `conv1`/`conv2` outputs 5 sleep-stage logits per epoch. README says MSE/MMA modules removed relative to SalientSleepNet.
- Preprocessing scripts group 35 epochs (`stride=35`, each `3000` samples in the repository's SleepEDF/SHHS NPZ format; **not HMC**) into `[1,35,3000,3]` arrays, select EEG/EOG channels, and call external `SleepData.normalization()` (implementation not in repo). Do not infer its normalization formula without obtaining the pinned SalientSleepNet source.
- Training/pretraining uses external `SalientSleepNet` scripts and `model_sleepedf_*.pth`/`model_shhs_*.pth` checkpoints; official ATTA repository provides the test-time adaptation procedure, not training code or weights.

### 6.2 Objective and adaptation loop (`testSHHS.py` / `testSleepedf.py`; same adaptation logic, dataset/path differences verified by diff)
For each subject test stream, with two modality-specific adaptive models `eeg_model_a`, `eog_model_a` and retained models `eeg_model_r`, `eog_model_r`:
1. Forward both adaptive and retained models on EEG/EOG inputs; flatten epoch predictions to `[-1,5]`, apply softmax; intra-modal output is average `(output_r + output_a)/2` for each modality.
2. Similarity metric `sim(x,y)` = symmetric inverse KL divergence `0.5*(1/(KL(y.log(),x)+ε) + 1/(KL(x.log(),y)+ε))` (`ε=1e-10`); balanced modality fusion weights `w_eeg = sim_eeg/(sim_eeg+sim_eog)`, `w_eog = 1-w_eeg`; fused output is weighted sum; `pseudo_label = argmax(fused_output)` (balanced fusion strategy; no true labels used for pseudo-label).
3. Average feature keys `(feature_r + feature_a)/2` (detached) are used to query per-modality `Memory` banks of stored feature keys and epoch probabilities. `Memory.get_neighbours` computes cosine similarities, selects top-`k` (`retrieval_size=70`) keys, attention-weights them by softmax(similarity/0.2), and returns weighted neighbor probability predictions. Memory is FIFO with `if len(memory)>size: pop first`, so effective capacity is `size+1` (default `memory_size=560`).
4. If retrieved neighbors exist, compute per-modality reliability weights `alpha_m = sigmoid(beta / KL(p_neighbours, output_m))` with `beta=1e3` default (`similar()` in test script), `alpha=0.5*(alpha_eeg+alpha_eog)`, and set both adaptive optimizers' `param_groups['lr'] = lr0 * alpha`; otherwise keep previous `lr`.
5. Loss: `softmax_entropy(p1,p2,y) = nn.CrossEntropyLoss()(p1, y.long()) + nn.CrossEntropyLoss()(p2, y.long())`, where `p1=eeg_output`, `p2=eog_output` (already softmax probabilities), `y=pseudo_label`. **Implementation fidelity warning:** the function is named `softmax_entropy` but actually applies PyTorch `CrossEntropyLoss` to probabilities and pseudo-labels (not entropy); reproduce exact behavior if authorized, do not silently substitute entropy.
6. Backward, step adaptive EEG and EOG optimizers, zero grads. Update retained model's BatchNorm affine parameters (names from `collect_params(model_r)`) by EMA: `prev = momentum * adaptive_bn_param + (1-momentum) * prev`, then write back to retained model. Re-run no-grad dual-model prediction to update pseudo-label/metrics, and push average feature keys + modality probabilities into memory banks.
- `steps=1` fixed in evaluated code; no reset of adaptive model, optimizer, retained model, or memory across batches or subjects in the inspected loop: `SingleConfig` is called once before the subject loop; models/memory persist sequentially across subjects (online continual stream). Per-subject `eeg_prev_bn_params_r`/`eog_prev_bn_params_r` are initialized from current retained state at subject start; `lr0=args.lr` is read once.

### 6.3 Adaptable parameters, normalization, optimizer
- `collect_params` collects `weight`/`bias` of all `nn.BatchNorm2d` modules; `configure_model(model, "fast")` sets `model.train()`, `requires_grad_(False)`, re-enables BN modules, and sets `track_running_stats=False`, `running_mean=None`, `running_var=None` (batch statistics). Retained model is configured `"slow"`: train mode, all params frozen, BN state not forced disabled; its affine parameters are updated by the EMA procedure above rather than gradient descent.
- Default optimizer in `testSHHS.py` argparse: `--optimizer_method Adam`, `--lr 1e-3`, `betas=(0.9,0.999)`, `weight_decay=0.0`; SGD option uses momentum `0.9`, dampening `0`, weight decay `0`, `nesterov=True`. Defaults: `batch_size=20`, `window_size=35`, `momentum=2e-2`, `memory_size=560`, `retrieval_size=70`, `beta=1e3`.
- Input normalization is only via external `SleepData.normalization()` in preprocess files (not present in repo); BatchNorm2d is the in-model normalization; do not assume normalization constants from the test scripts.

### 6.4 Dependencies / compatibility
- `requirements.txt` pins: `matplotlib==3.5.1`, `mne==1.0.2`, `numpy==1.22.3`, `pandas==1.4.2`, `pytorch_lightning==1.6.2`, `scikit_learn==1.0.2`, `torch==1.11.0`, `torchinfo==1.6.5`, `torchmetrics==0.8.1`; code also imports `tqdm`, `sklearn`. Current login env lacks `torchmetrics`/`pytorch_lightning`; pinned legacy versions not compatible with Python 3.11/installed torch without an approved environment plan. External `utils`, `SalientSleepNet` checkpoints, and `SleepData.normalization()` are additional unresolved reproducibility dependencies.

---

## 7. Cross-method fidelity flags and blockers for later implementation

1. **No method is an approved CM-JEPA-TTA objective yet.** This audit records what each official implementation does; it does not select Tent/SAR/EATA/READ/ATTA/LeJEPA as the CM-JEPA-TTA adaptation algorithm or choose hyperparameters, views, normalization, or replay buffers.
2. **License discrepancies / gaps:** LeJEPA LICENSE CC BY-NC 4.0 vs `pyproject.toml` MIT; ATTA has no license; READ has README Apache-2.0 claim but no LICENSE file and API metadata None. Resolve reuse/redistribution terms before copying code or adding dependencies to a public repository; the source manifest records the exact evidence.
3. **Official-versus-minimal implementation delta for SIGReg:** package `SlicingUnivariateTest` + `EppsPulley` uses `global_step` generator seeding, DDP `world_size` scaling, and `reduction='mean'`; `MINIMAL.md` snippet uses hardcoded 256 projections/local N and no DDP. If reproducing SIGReg, pin the package class path/commit and document which variant is used; do not mix them silently.
4. **Legacy dependency and environment gaps:** current login environment has torch 2.12.1/numpy 2.4.2/scipy 1.17.0/sklearn 1.8.0/einops 0.8.2/mne 1.12.1/h5py 3.16.0/pandas 3.0.0 but lacks `timm`, `torchaudio`, `loguru`, `pytest`, `torchmetrics`, `pytorch_lightning`, `pycm`; existing conda `cbramod*` env torch imports fail in the login shell with `libze_loader.so.1` missing without proper module environment. No shared environment was modified and no installs occurred in CMJ-0P.
5. **Data-dependent contract items** (HMC units, prefilter cutoffs, annotation text mapping, per-recording missing channels, split-selection protocol) remain open in `CMJ_0P_HMC_TECHNICAL_CONTRACT.md`; no physiological recordings or sealed labels were accessed.
