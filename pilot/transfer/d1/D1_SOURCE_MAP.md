# D1 Source Map and Implementation Provenance

Status: verified against pinned local official checkouts (2026-12-15).

## Pinned upstream sources

| Source | Pinned revision | Local read-only upstream | D1 use |
|---|---|---|---|
| NeuroBOLT release | `dcec0d2c7fb2e8902b54f5b0245e847667937ea4` | dataset release metadata + private training manifest | 12-participant/15-scan training partition only |
| CBraMod | `b9e961003214326972c567eff390e75b0287e32a` | `.work/working/CBraMod` | official `models/cbramod.py`, pinned checkpoint `pretrained_weights.pth` SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`; downstream classifier conventions from `finetune_main.py`/`models/model_for_*.py` |
| UnEBOLT | `09a382897b85820854ddd4e47a1f851fa43d32d9` | `.work/working/UnEBOLT` | official `main.py` model/encoder initialization, `engine.py` train/eval loop, `customized_losses.py`, `utils.py`, `optimizer.py`, `dataset_maker/`; historical guard/release-mode patches retained in working copy |
| LaBraM checkpoint | generic base checkpoint | `/data/neurogroup/mingyangjiang/EEGxPlore/LaBraM/checkpoints/labram-base.pth` SHA-256 `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c` | official UnEBOLT initialization only; actual loaded tensors verified in D1-A |
| Himalaya | `8d7a5218081c611ca56687f5d9e466845005744e` | `.work/upstream/himalaya` | historical T1 banded Ridge reference; B0–B2 reuse T1 Ridge definitions via `pilot/transfer/t1/core.py` |
| T1 verified implementation | worktree commit `da4ce3bb580f9d37e3c20f2e7b87acc5c1837cf9` | `pilot/transfer/t1/` | feature/target loader, metrics, training-scale/outer-fold definitions; untouched by D1 |

Official repository modifications already present in the isolated working copies
before D1 (recovered from D0; no new upstream modifications were made for D1):

- `.work/working/UnEBOLT`: guarded intersubject mode and release-direct target
  handling in `main.py`, `dataset_maker/hf_data.py`, `dataset_maker/get_datasets.py`,
  `engine.py`, `customized_losses.py`. D1 imports these files read-only.
- `.work/working/CBraMod`: historical D0 `finetune_trainer.py` edits only;
  `models/cbramod.py` and checkpoint are unchanged official source.

## D1 implementation files (worktree `pilot/transfer/d1/`)

- `common.py`: verified path setup (CBraMod priority over shadowing packages),
  checkpoint/dataset constants, public/private JSON writers, hashing,
  participant-macro normalized MSE, deterministic seeding.
- `d1_config.py`: frozen folds, support, arms, candidate grids and recipes.
- `cache.py`: training-only waveform cache builder (`centered_waveforms`,
  official 0.5/0.15 Hz filtering) and token cache loader/index.
- `classical.py`: B0/B1/B2 matched T1 Ridge refits under D1 outer/inner folds.
- `neural.py`: C1–C4 matched native-token linear head (`all_patch_reps_onelayer`
  analogue: flatten 26×16×200 and one `nn.Linear(83200, 64)`), official CBraMod
  backbone/checkpoint, official-style AdamW groups, per-step warmup+cosine,
  gradient clipping, trajectory/evaluation/archive logic.
- `u1.py`: official UnEBOLT model/loss/optimizer/schedule/sampler wrapper for
  joint-64 supervised training on the frozen D1 training-only support windows.
- `run_classical.py`, `run_neural.py`, `run_u1.py`: resume-safe arm CLIs.
- `fidelity.py`, `run_fidelity.sbatch`: D1-A implementation/training-fidelity gate.
- `test_d1.py`: CPU regression tests for folds, support windows, waveform
  centering, schedule endpoints, schedule horizon and metric matching.

## Necessary deviations and rationale

1. **Native-token head for C1–C4**: joint-64 regression uses the official
   CBraMod downstream pattern (`proj_out = nn.Identity()` and a one-layer
   classifier over flattened patch tokens), with output dimension 64 instead
   of classification classes. Patches per 16 s window are `16` (3200/200).
   C1–C4 share exactly this head and initialization rule; C1 vs B1 changes
   both pooling and readout capacity and is not a pure pooling contrast.
2. **Matched input support**: all D1 arms train and evaluate on the same 501
   frames/scan (33–533 inclusive) and same centered 16 s windows. Historical
   UnEBOLT interscan training used 567-frame scans and its own published
   preprocessing; D1 unifies support to prevent endpoint mismatch. This is a
   frozen protocol deviation, not a claim of exact historical recipe parity.
3. **UnEBOLT optimization wrapper**: official model, composite loss, optimizer
   groups/layer decay (0.65), warmup, cosine schedule, batch-64 cyclic sampler
   semantics and eval path are retained. D1 supplies a deterministic support
   loader equivalent to the official cyclic sampler for a fixed epoch order,
   and uses only outer-training data. Effective optimizer steps/epoch follow
   official floor(n/64) truncation. Outer refits truncate epochs at the
   inner-selected epoch while retaining the recipe's LR horizon. This makes
   outer refits comparable to inner curves without retuning on outer data.
4. **CBraMod recipes**: `CB-R1` follows the official multi_lr idea with
   backbone lr 1e-4/head 5e-4, AdamW wd 0.05, per-update cosine to 1e-6,
   clip 1.0, 50 epochs. `CB-R2` is a prespecified conservative, lower-head-LR,
   regularized, warmup alternative available equally to C3/C4/C1/C2. Head-only
   arms use HEAD-R1/R2 (lr 5e-4 or 2e-5, wd 0.05/0.10, 50 epochs). The recipe
   grid is deliberately small and frozen.
5. **Inner folds**: deterministic three participant-grouped folds (seed 1042)
   within each outer fit set replaces T1's nine LOPO inner splits for neural
   feasibility, as permitted by the D1 prompt and frozen before scientific
   outcomes.
6. **U1 full model**: D1 U1 is the full official UnEBOLT network initialized
   from the pinned LaBraM checkpoint; all released trainable parameters are
   adapted (the only non-trainable tensor is the official `mss_module.index`
   buffer). This is a full task-specific supervised reference, not a frozen
   backbone probe.
7. **No token normalization**: pretrained CBraMod tokens are ~60× larger in
   scale than random-initialization tokens (observed in D1 token cache); no
   standardization is applied because it was not in the official pipeline.
   The shared recipe grid includes lower-LR options for both arms; this scale
   asymmetry is preserved and documented as a limitation of frozen vs scratch
   comparisons.

## No unverified upstream content

No code or checkpoint from an unpinned source is used. Actual loaded checkpoint
tensors, optimizer groups, trainable masks, forward shapes and reload parity
are checked in `pilot/transfer/d1/fidelity.py` and recorded in
`D1_FIDELITY_REPORT.md` / `D1_VERIFICATION_REPORT.md` / readiness receipt.
