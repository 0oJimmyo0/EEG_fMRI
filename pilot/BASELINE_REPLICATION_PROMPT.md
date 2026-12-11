# ICME — official-code-first baseline replication

Read BASELINE_FIRST_WORKFLOW.md, BASELINE_FIDELITY.md, ICME_POST_PILOT_PLAN.md and ICME_PILOT_REPORT.md. Establish reliable published baselines before developing a new method. This batch: **NeuroBOLT only**. Preserve the existing four-person calibration draws, five locked test participants/eight scans and previous results. No new model, expanded budget, dataset processing or preprocessing search.

## 1. Clone, don't reimplement

Use the [paper](https://arxiv.org/abs/2410.05341), [official code](https://github.com/soupeeli/NeuroBOLT), [dataset](https://huggingface.co/datasets/NeurdyLab/NeuroBOLT) and [checkpoints](https://huggingface.co/ssssssup/NeuroBOLT). Reuse the existing audited clone; otherwise:

```bash
mkdir -p .work/upstream
git clone https://github.com/soupeeli/NeuroBOLT.git .work/upstream/NeuroBOLT
git -C .work/upstream/NeuroBOLT checkout --detach b51b966516a9b0c0a87e6ee6a7b997101a443394
```

The revision above is the previously audited source, not a guarantee of exact paper correspondence. Verify it. Never reset existing edits. Reuse original main.py, engine.py, models/, dataset_maker/, optim_factory.py, utils.py, requirements and configurations. Do not write replacement models, training loops, optimizers, loaders or metrics for convenience. Earlier custom supervised.py is a smoke reference, not our replication route. Keep upstream checkout pristine; put unavoidable compatibility, split-access and task-interface patches in a separate local worktree/copy. Record exact diff, reason, source SHA, dependency versions, weight hash and command. Preserve license; do not redistribute upstream code/weights without permission. Use isolated project-local environment and existing read-only data.

## 2. Verify the official protocol

Read paper and original scripts; record data version, split, target labels, synchronization, preprocessing, target low-pass/scaling, initialization, model flags, optimizer/betas, layerwise LR decay, batch size, epochs, warmup, scheduler, checkpoint selection and aggregation. Explicitly reconcile paper's reported settings and repository defaults (30 vs 20 epochs in prior audit). Don't invent missing settings.

Author README example, **reference only; do not run as-is**:

```bash
python main.py --batch_size 64 --finetune ./checkpoints/labram-base.pth --labels_roi Thalamus --dataset VU --train_test_mode full_test --split_index_sheet ./scan_split_example.xlsx
```

Official training can load/evaluate test scans. First audit access path; create a private allowlisted data view and split containing only permitted calibration scans for training/inner validation; dev available only for final exploratory scoring after configuration freeze. Minimal patch to disable test loading/evaluation and enforce the allowlist, if required. Test guard on synthetic metadata. Never score author-trained weights on dev unless their training membership is verified disjoint; otherwise use generic LaBraM initialization.

## 3. Run sequentially

A. Native verification: official forward on authorized/synthetic inputs; verify checkpoint loading keys, output shape, units, finite gradients, actual parameter updates, tiny-subset overfit and original metric calculation. Smoke does not equal reproduction.

B. Exact native feasibility: check original split membership via metadata only. If original split intersects locked test or exceeds approved budget, label exact native reproduction BLOCKED. Do not unlock or add subjects. Report published numbers separately.

C. Paper-recipe bridge: one historical four-participant draw, exact Thalamus target, official architecture and complete verified training schedule. Grouped calibration-only validation and refit; dev scoring only after selection. First use author-native targets, then release-direct on identical allowed samples. Label native versus matched target protocols separately. Compare earlier four-epoch smoke only on identical targets/metrics/windows. Do not tune to published scores or use dev for checkpoint selection. If full grouped training exceeds cap, report incomplete. Run-normalized targets are retrospective; no held-out BOLD normalization of predictions.

D. Matched controls: compare existing band-power and frozen LaBraM readouts on identical Thalamus windows, split and targets; report participant-macro metrics and author aggregation separately. Never compare scalar r to 64-ROI mean. Keep architecture unchanged.

## 4. Report and stop

Proposed initial cap: 2 aggregate A6000 GPU-hours, profile first. Save private logs, predictions, weights and paths under ignored .work. Produce pilot/BASELINE_NEUROBOLT_REPORT.md with paper vs upstream vs executed recipe, command, patches, data/split/target differences, fidelity tests, convergence curves, published vs actually reproduced vs adapted metrics, r, both R² references, RMSE, amplitude/bias, compute, paired minutes and blockers. Distinguish SMOKE PASSED, PARTIAL, PAPER-NATIVE VERIFIED, MATCHED VERIFIED and BLOCKED. No claim of reproduction when original protocol unavailable. Sync public-safe configs, permitted patches/tests and aggregate report to GitHub; update FAST_TRACK. Stop for review.

Later, only after approval, repeat clone-first procedure for [UnEBOLT](https://github.com/neurdylab/UnEBOLT), [LaBraM](https://github.com/935963004/LaBraM), [CBraMod](https://github.com/wjq-learning/CBraMod), and conditional [MARBLE](https://github.com/emeelkaa/marble). For EEG backbones, use official fine-tuning pipelines with minimal necessary regression head adaptation; do not call that paper-native EEG-to-fMRI reproduction. Freeze matched baselines before introducing one model-side change. Same policy applies to ACM MM.

No new experiment executed by writing this prompt.
