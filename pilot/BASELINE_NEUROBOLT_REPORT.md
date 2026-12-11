# NeuroBOLT baseline replication

**Status: smoke-tested; full replication and authorized bridge incomplete.** This is a preliminary evidence and blocker record, not a completed replication. No training or evaluation was launched in this audit. The five locked participants and eight scans remain excluded. See [baseline fidelity audit](BASELINE_FIDELITY.md) and [pilot report](ICME_PILOT_REPORT.md) for the preceding work.

## Published configuration

The [paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/29c294ddc628c94cd2c636383ef106c1-Paper-Conference.pdf) reports inter-subject training with 30 epochs, batch size 64, AdamW betas (0.9, 0.99), peak learning rate 0.0003, cosine decay to 0.000001, five warmup epochs, weight decay 0.05, layer decay 0.65 and drop path 0.1. These settings require explicit verification against the exact experiment and implementation before launch. The released defaults include 20 epochs and batch size 16. The prior audit describes a 0.5 Hz EEG high-pass, epoch centering and µV/100 scaling; BOLD is low-pass filtered at 0.15 Hz and normalized using the run-centered 95th percentile of absolute amplitude. Confirm all implementation details, signal alignment and split membership before claiming fidelity. Run-specific target normalization uses evaluation-run BOLD statistics and is retrospective.

The [official dataset card](https://huggingface.co/datasets/NeurdyLab/NeuroBOLT) describes 22 participants, 29 scans and DiFuMo-64. Dataset revision, exact published split, target label mapping and overlap with locked participants still require verification; an exact reproduction cannot be asserted under the current access restrictions without that check. Published numerical results and aggregation remain to be transcribed and verified from the paper.

## Source and safety

The existing clean official checkout is `b51b966516a9b0c0a87e6ee6a7b997101a443394`, remote [soupeeli/NeuroBOLT](https://github.com/soupeeli/NeuroBOLT), GPL-3.0. The dataset card states Apache-2.0; the [checkpoint card](https://huggingface.co/ssssssup/NeuroBOLT) states MIT. Generic LaBraM checkpoint SHA-256 recorded locally: `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c`. Dependency versions are recorded privately in `.work/env/package-versions.txt`; checkpoint provenance and load-key completeness remain to be verified. The task-trained weights have not been evaluated in this audit.

The original `main.py` constructs test datasets before training and its training loop evaluates test data and uses test correlation in checkpoint handling. A separate working copy and minimal patches must prevent both loading and evaluation, and verify calibration-only grouped selection before running. No upstream modifications were made in this audit. A custom earlier feasibility wrapper imported the official model but is not the official training implementation. The current login node has no `nvidia-smi`; a scheduled GPU allocation is needed for GPU verification.

## Results by category

1. **Published results:** not yet transcribed or independently checked.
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
