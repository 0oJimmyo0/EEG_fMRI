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
# ICME P0 — corrected primary-cohort frozen baselines

**F0.2 feature provenance:** The P0-consumed Stage D LaBraM temporal features match the pinned official LaBraM encoder and generic checkpoint exactly on all 21 permitted training/development scans. The independent P0 metric replay also passed. See [F0.2 cache verification](F0_2_LABRAM_CACHE_REPORT.md) and the [verified baseline registry](p0/results/verified-baseline-registry.json).

**Status:** verified for the authorized project-matched frozen-feature/readout protocol. This is not an exact NeuroBOLT or LaBraM paper reproduction. The five locked test participants/eight scans were not accessed.

## Protocol

The NeuroBOLT release (`dcec0d2c7fb2e8902b54f5b0245e847667937ea4`) supplies 12 training participants/15 scans and five development participants/six scans. The checksum-verified source and preprocessing checks cover all 21 permitted scans. The fixed output is the release-direct 64-ROI DiFuMo array, 567 aligned frames per scan. No additional BOLD filtering or normalization was applied. Each EEG input uses the audited 26-channel, 200 Hz, 16-second upstream preprocessing.

Four participant-grouped calibration folds select each ridge model's α by participant-macro complete-scan MSE over the fixed grid `1e-7` to `1e3`. The chosen α is then fit on all 12 training participants. Development targets are scored only after this selection and refit. Full fold curves, participant-level pseudonyms and aggregate predictions are in [corrected-v2 results](p0/results/primary-cohort-corrected-v2.json); scan-keyed intermediate controls are private.

## Corrected development results

| Model | Pearson r participant / scan | R² eval participant | R² train participant | MSE participant | RMSE participant | Prediction variance | Bias | FC edge r participant | FC edge MSE participant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Training mean | 0.0000 / 0.0000 | -0.0002 | 0.0000 | 0.9940 | 0.9969 | 0.000003 | -0.0083 | 0.0000 | 0.3217 |
| Band power + ridge | 0.2816 / 0.2889 | 0.0680 | 0.0681 | 0.9264 | 0.9619 | 0.0560 | -0.0888 | 0.3633 | 0.1661 |
| Frozen LaBraM + ridge | 0.2763 / 0.2906 | 0.0703 | 0.0704 | 0.9241 | 0.9610 | 0.0326 | +0.0267 | **0.4210** | **0.1328** |
| Frozen pretrained CBraMod + ridge | **0.2991 / 0.3069** | **0.0884** | **0.0885** | **0.9063** | **0.9515** | 0.0532 | -0.0282 | 0.3754 | 0.1569 |
| Frozen random CBraMod + ridge, corrected | 0.2599 / 0.2697 | 0.0672 | 0.0673 | 0.9272 | 0.9625 | 0.0328 | -0.0193 | 0.3748 | 0.1412 |

The selected α was 10 for every feature model. Independent scikit-learn grouped selection matched α=10 and reproduced random-CBraMod development predictions with maximum absolute difference `3.55e-15`. Independent complete-scan scoring matched the primary metrics within `1.67e-16`.

The static training-connectivity reference (mean of the 15 scan-wise training FC matrices) reached participant-averaged edge r `0.6975` and edge MSE `0.02606` against development target FC. For fixed non-wrapping ±120-frame target shifts, each comparison used 447 matched frames; participant-averaged shifted-target r ranged from `-0.0830` to `0.0274` for the frozen models. The JSON includes per-ROI temporal prediction variance and scan-/participant-aggregated controls.

## Correction and result validity

P0 v1 dispatched pretrained CBraMod features to the random-CBraMod row for ten historical scans and random features for eleven newly extracted training scans. Its random r (`-0.0300` participant; `-0.0356` scan), fitted α, predictions, FC scores and ranking are invalid. The corrected row uses one official random encoder across all 21 scans and yields r `0.2599` participant / `0.2697` scan. This is a cache-identity correction, not a performance gain claim.

The corrected official CBraMod encoder replay produced exact feature agreement on all 21 scans for pretrained and random states. It covered 11,907 windows per encoder, with zero maximum absolute and relative-L2 error, using the same official source revision, model weights, preprocessing, batch size and pooling. Feature checks read no development BOLD and no locked scans. Band-power, LaBraM, pretrained-CBraMod and training-mean P0 metrics reproduce their original v1 values to floating-point precision.

Historical four-participant results were independently replayed before the full-cohort fit and are reported separately in [historical replay](p0/results/historical-replay.json). They are not estimates from this 12-participant cohort. The native NeuroBOLT paper reports Thalamus inter-subject Pearson `0.453 ± 0.106` and MSE `0.208` on its own split; those values are not directly comparable with this 64-ROI project-matched protocol.

## Resources and limitations

The fit used 8,505 training windows (297.675 recording minutes) and 3,402 development windows. CPU fit time was 31.1 seconds; independent sklearn verification took about 5.5 CPU minutes. Two A6000 feature jobs plus official encoder replay totaled 123 seconds (`0.0342` GPU-hours). No new neural training or dataset processing was run. The release flags a brief high-amplitude training excursion and boundary annotations; neither was excluded post hoc. See [dataset QA](DATASET_QA_REPORT.md).

See [BASELINE_FIDELITY_AUDIT_REPORT.md](BASELINE_FIDELITY_AUDIT_REPORT.md) for official-source revisions, README/paper/execution differences, coverage counts, checkpoint evidence, repair records, and unresolved model-fidelity blockers. P0 does not establish exact paper reproduction, and it does not authorize P1 or another model.
