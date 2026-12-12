# NeuroBOLT baseline replication

**Status: partial; full replication and authorized bridge incomplete.** This is a running evidence and blocker record, not a completed replication. The five locked participants and eight scans remain excluded. See [baseline fidelity audit](BASELINE_FIDELITY.md) and [pilot report](ICME_PILOT_REPORT.md) for the preceding work.

## Published configuration

The [paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/29c294ddc628c94cd2c636383ef106c1-Paper-Conference.pdf) reports inter-subject training with 30 epochs, batch size 64, AdamW betas (0.9, 0.99), peak learning rate 0.0003, cosine decay to 0.000001, five warmup epochs, weight decay 0.05, layer decay 0.65 and drop path 0.1. These settings require explicit verification against the exact experiment and implementation before launch. The released defaults include 20 epochs and batch size 16. The prior audit describes a 0.5 Hz EEG high-pass, epoch centering and µV/100 scaling; BOLD is low-pass filtered at 0.15 Hz and normalized using the run-centered 95th percentile of absolute amplitude. Confirm all implementation details, signal alignment and split membership before claiming fidelity. Run-specific target normalization uses evaluation-run BOLD statistics and is retrospective.

The [official dataset card](https://huggingface.co/datasets/NeurdyLab/NeuroBOLT) describes 22 participants, 29 scans and DiFuMo-64. The checked dataset revision is `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`; the exact Thalamus label and authorized-scan alignment were checked. The released split includes locked scans, so exact reproduction cannot be executed under current access restrictions. Published numerical results and aggregation remain to be transcribed and verified from the paper.

## Source and safety

The existing clean official checkout is `b51b966516a9b0c0a87e6ee6a7b997101a443394`, remote [soupeeli/NeuroBOLT](https://github.com/soupeeli/NeuroBOLT), GPL-3.0. The dataset card states Apache-2.0; the [checkpoint card](https://huggingface.co/ssssssup/NeuroBOLT) states MIT. Generic LaBraM checkpoint SHA-256 recorded locally: `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c`. Dependency versions are recorded privately in `.work/env/package-versions.txt`; checkpoint provenance and load-key completeness remain to be verified. The task-trained weights have not been evaluated in this audit.

The original `main.py` constructs test datasets before training and its training loop evaluates test data and uses test correlation in checkpoint handling. A separate working copy and minimal patches must prevent both loading and evaluation, and verify calibration-only grouped selection before running. No upstream modifications were made in this audit. A custom earlier feasibility wrapper imported the official model but is not the official training implementation. The current login node has no `nvidia-smi`; a scheduled GPU allocation is needed for GPU verification.

## Results by category

1. **Published results:** inter-subject Thalamus r = 0.453 ± 0.106 and MSE = 0.208 (paper Tables 1 and 6). The split and target protocol differ from this bridge.
2. **Faithfully reproduced results:** none.
3. **Paper recipe on the authorized split:** not run. Both paper-native and release-direct target arms, training curves and checkpoint selection remain outstanding.
4. **Matched protocol:** the following are historical four-epoch feasibility results from the [pilot report](ICME_PILOT_REPORT.md), not a full-schedule replication. They use one four-participant calibration draw, the same Thalamus samples and release-direct targets. They are not comparable to published multi-ROI averages.

| Model | Pearson r | Evaluation R² | RMSE |
| --- | ---: | ---: | ---: |
| Official NeuroBOLT architecture, custom training wrapper | 0.280 | 0.055 | 0.970 |
| Four-bin band power + ridge | 0.266 | 0.047 | 0.975 |
| Frozen LaBraM + ridge | 0.254 | 0.065 | 0.965 |

The historical NeuroBOLT run used 7,906,985 trainable parameters, four epochs and batch 16. It passed finite-gradient and backbone-update checks and reduced full-calibration MSE from 0.992 to 0.801; this is not a demonstrated small-subset overfit. The earlier supervised attempts consumed 0.212 aggregate A6000 hours including failures, and the successful four-epoch NeuroBOLT training took approximately 70 seconds excluding loading and evaluation. The calibration draw's exact minutes, commands, curves, prediction variance and bias are not yet verified for this report. These historical runs are separate from the new two-hour budget and do not establish the requested official-code bridge.

## Remaining gates

- Verify the paper split against the locked manifest without loading locked signals; document whether exact reproduction is permitted.
- Create a separate patched checkout; prohibit test loading and test-based selection, with tests. Preserve the pristine checkout.
- Verify authorized participant membership, timing, units, target columns, checkpoint load keys, original metrics, finite gradients, backbone updates and small-subset overfit.
- Measure GPU throughput and complete grouped calibration-only selection and the 30-epoch schedule for both target arms within the aggregate two A6000-hour budget; stop and report if the verified design exceeds it.
- Evaluate the two arms and matched ridge baselines on identical samples; record commands, environment, curves, r, R², RMSE, bias, variance, exposure and compute. Do not use development outcomes for selection.

## Follow-up data and environment audit

The original four-person draw's first calibration scan was checked directly against the release's LFS SHA-256 hashes and the pinned authors' `download_vu_dataset` and `epoching_seq2one` functions. The permitted scan has 567 usable epochs, each 26 × 3200 samples; the original epoch selection matches the existing release indices exactly and channel order matches. Source EEG is 250 Hz, resampled to 200 Hz. The upstream and existing high-pass/centering EEG arrays differed by at most 0.0000402 µV (mean absolute difference 0.000000922 µV), consistent with numerical precision. The original centers 3201 time points and crops to 3200; this detail matters when testing equivalence. The exact Thalamus label occurs once. Original normalized BOLD and release-direct BOLD were finite, with standard deviations 0.504 and 0.993 respectively on this scan; they must remain distinct target arms. This is a one-scan check, not a verification of every permitted scan. Warnings reported boundary events in the scan; filtering near discontinuities needs assessment.

The example spreadsheet contains 18 train, five validation and six test scans, and all eight locally locked scans occur among its rows. Although the file is named as an example, the pinned commit explicitly says it replaced the example with the original split. This is strong provenance for the released split; its identity with every reported paper experiment still needs independent verification. The upstream full loader reads every listed row before assigning partitions, so using that spreadsheet directly would access locked data. A separate pinned working checkout is being prepared. The five user-provided clones are clean and have the expected official remotes. A separate NeuroBOLT environment was copied from the working pilot environment. It retains a `.pth` reference to a shared LaBraM environment, so it is not fully isolated: torch and MNE currently resolve there. Do not install into that shared environment; establish an independently pinned environment before training. Its package versions also differ from the authors' requested versions. Other models should get separate environments when their turn comes.

## Executable bridge: current run

**Status: partial; the native-target bridge is complete and release-direct cross-validation is running.** Exact paper-split reproduction remains blocked by the locked scan policy. The paper's [Table 1](https://arxiv.org/html/2410.05341) reports inter-subject Thalamus Pearson r = 0.453 ± 0.106 and [Table 6](https://arxiv.org/html/2410.05341) reports Thalamus MSE 0.208; these are published values on the paper's 18/5/6 scan split and are not matched to this bridge. Table 5 confirms the hyperparameters listed above. Paper results are context, not a target for selecting settings.

The private, model-specific Python environment no longer has the shared LaBraM path in `sys.path`. Its captured [package versions](neurobolt/environment-freeze.txt) differ from the authors' Python 3.9, PyTorch 2.0 and MNE 1.4.2 environment; the active environment uses Python 3.11, PyTorch 2.12.1, NumPy 2.4.2 and MNE 1.12.1. This is a compatibility deviation, not an author-identical environment. PyTorch reports CUDA 13.2; an RTX A6000 ran the original model. Dependencies were copied into project-local directories, with no shared-environment installs. The pristine checkout remains clean. The reviewable working diff is [upstream.patch](neurobolt/upstream.patch); the supplementary guard, evaluation interface and tests are in [pilot/neurobolt](neurobolt/). This is an evolving patch pending complete validation.

All four calibration and six development scans passed release checksums, 26-channel ordering, unique Thalamus label, frame alignment, and original EEG processing comparison: 5,670 frames in total and maximum absolute EEG difference 0.000601 µV. All ten scans have an MNE boundary annotation at onset zero; using its recorded duration as a time interval gives 187 epoch-interval overlaps. An EEGLAB boundary duration describes removed data and should not automatically be interpreted as a continuous retained signal interval. The original code's MNE handling was retained; whether these overlaps affect interpretation remains a limitation. Individual details remain private.

The released cosine scheduler starts warmup at zero despite the `warmup_lr` argument, and applies layer-specific multipliers to the scheduled rate; this run retains that code behavior. The original training entry point has been patched to require an allowlisted, calibration-only data view, reject cached pickles, avoid all test construction and test-dependent checkpoint selection, and evaluate complete scans separately. Model, loss, optimizer, scheduler and training engine are the original implementations. Four grouped folds select epoch by mean participant validation MSE, with the lowest epoch breaking ties; refit retains the full 30-epoch schedule and stops at the selected epoch. The test suite passed 15 synthetic and integration checks, including rejected inputs before scan loading and an actual original-engine complete-scan metric check across uneven batches. A data-hash check was added immediately before permitted scan loading.

A 16-example A6000 diagnostic verified the generic LaBraM checkpoint mapping, forward shape, finite gradients and a backbone update. Its initial 30-epoch diagnostic reduced MSE from 0.17049 to 0.11764 but failed the prespecified halving threshold. Extending this diagnostic to 200 epochs gave MSE 0.001249 and passed; this memorization test is not a paper-recipe training run. The model has 7,906,985 trainable parameters. The first native fold launch failed before training because upstream `dist_eval` defaults to true on a single GPU; the guarded condition was corrected and the run relaunched. All such allocations count toward the two-hour cap. The four native folds were then submitted with 30 epochs, batch size 64, and the paper's AdamW and schedule settings. Native development scoring is complete; release-direct fits are running.

## Native-target bridge (completed)

Four grouped 30-epoch folds selected epoch 10 by calibration-only validation MSE. The model was refit for ten epochs on all four permitted participants using the original 30-epoch schedule. The following are five-participant-macro development results on the exact Thalamus target, not the published 18/5/6 split. [Aggregate calibration curves](neurobolt/native-curves.png).

| Model | Pearson r | Evaluation R² | Calibration-mean R² | RMSE | Prediction variance | Bias | Author scan-macro r | Author scan-macro MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official NeuroBOLT | 0.277 | 0.031 | 0.031 | 0.503 | 0.038 | −0.100 | 0.299 | 0.246 |
| Four-bin band power + ridge | 0.281 | 0.052 | 0.053 | 0.497 | 0.004 | −0.008 | 0.305 | 0.243 |
| Frozen LaBraM + ridge | 0.272 | 0.075 | 0.075 | 0.491 | 0.015 | −0.008 | 0.298 | 0.236 |

The native targets use each evaluation run's BOLD filter and normalization and are retrospective. Each row uses the same held-out Thalamus frames. Ridge hyperparameters were selected within calibration by participant-macro Pearson r; NeuroBOLT epoch selection used participant-macro MSE. Correlations and errors are calculated per scan, averaged within participant, then averaged across participants. The author columns average across scans instead. The release-direct arm is now running and is required for the complete bridge.
