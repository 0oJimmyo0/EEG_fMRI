# A3-8C Results Tables

**Evaluation:** frozen A3-8B checkpoints only, no retraining/retuning; primary matched quartets `development_assess` (79 quartets = 316 pair rows, 14 speakers); speaker-equal weights; 5 seeds averaged per speaker; CI/t over 14 speakers (df=13). Primary performance family Bonferroni m=20; mixed-contrast family m=5. Receipt: `receipts/A3_8C_ANALYSIS_RECEIPT.json`.

## 1. Primary matched quartets

| Arm | Raw NLL (95% CI) | Raw NLL p_bonf / decision | AUROC (95% CI) | AUROC p_bonf / decision | Balanced acc / quartet acc | Exact4 | Cal. NLL | Mixed contrast C_bin (95% CI); p_bonf; decision | Class-wise max abs |
|---|---|---|---:|---|---:|---:|---:|---|---:|
| ADD2 | 1.5409 [1.3343,1.7475] | 1.43e-5; differs (worse) | 0.4877 [0.4708,0.5045] | 1.0; no evidence | 0.5645 / 0.5645 (p_bonf=.0084) | 0.0000 | 0.9945 | −0.0000 [−0.0000,0.0000]; 1.0; NOT_DETECTED | 4.77e-7 (zero) |
| ADD7 | 0.9522 [0.8492,1.0553] | .0023; differs (worse) | 0.6179 [0.5719,0.6640] | .0019; differs (better) | 0.5822 / 0.5822 (p_bonf=.0020) | 0.0000 | 0.8700 | 1.2015 [0.7489,1.6542]; .00034; NONZERO positive | 4.77e-7 (zero) |
| ADD7_BIN | 1.1908 [1.0617,1.3200] | 2.89e-5; differs (worse) | 0.5866 [0.5568,0.6165] | .00057; differs (better) | 0.5720 / 0.5720 (p_bonf=.0049) | 0.0000 | 0.9134 | 1.0497 [0.7039,1.3956]; 9.17e-5; NONZERO positive | 4.77e-7 (zero) |
| FUSE2 | 1.0665 [0.9701,1.1629] | 2.72e-5; differs (worse) | 0.5829 [0.5540,0.6118] | .00065; differs (better) | 0.5681 / 0.5681 (p_bonf=.0078) | 0.0000 | 0.9194 | 0.6942 [0.4699,0.9186]; 7.51e-5; NONZERO positive | 1.88 (nonzero) |
| FUSE7 | 0.9879 [0.9315,1.0443] | 8.60e-7; differs (worse) | 0.6259 [0.5872,0.6646] | .00018; differs (better) | 0.5012 / 0.5012 (p_bonf=1.0; no evidence) | 0.0000 | 0.9155 | 0.5210 [0.3487,0.6934]; 9.54e-5; NONZERO positive | 1.32 (nonzero) |

Chance references: NLL `ln 2 = 0.6931`, AUROC/balanced/quartet accuracy `0.5`, exact4 independent-random reference `1/16=0.0625`. All raw NLLs are above `ln 2`; no arm attains the reference. Calibrated NLLs are also above `ln 2` for every arm.

## 2. Collapse operators (seven-logit arms, primary quartets)

| Arm | Hard acc / balanced / quartet acc | Hard exact4 | Linear raw NLL | Linear raw AUROC / balanced / quartet acc | Linear raw exact4 | Linear calibrated NLL |
|---|---:|---:|---:|---:|---:|---:|
| ADD7 | 0.5870 / 0.5870 / 0.5870 | 0.0092 | 1.1995 | 0.4978 / 0.4772 / 0.4772 | 0.0000 | 0.6948 |
| ADD7_BIN | 0.5715 / 0.5715 / 0.5715 | 0.0024 | 1.0381 | 0.4893 / 0.4800 / 0.4800 | 0.0000 | n/a (no frozen T_lin) |
| FUSE7 | 0.5814 / 0.5814 / 0.5814 | 0.0024 | 0.7351 | 0.5461 / 0.5036 / 0.5036 | 0.0000 | 0.6951 |

Hard-argmax metrics are decision-only; no hard-argmax NLL/AUROC is computed.

## 3. Stronger matched variants (descriptive; no thresholded claims)

| Arm | Sentence-matched (13 quartets, 13 speakers) raw NLL / AUROC / bal / C_bin | Intensity-token-matched (62 quartets, 14 speakers) raw NLL / AUROC / bal / C_bin |
|---|---|---|
| ADD2 | 1.586 / 0.500 / 0.538 / 0.000 | 1.511 / 0.505 / 0.548 / −0.000 |
| ADD7 | 0.901 / 0.677 / 0.569 / 1.101 | 0.952 / 0.614 / 0.570 / 1.161 |
| ADD7_BIN | 1.221 / 0.612 / 0.538 / 0.870 | 1.217 / 0.567 / 0.567 / 0.950 |
| FUSE2 | 1.074 / 0.619 / 0.546 / 0.581 | 1.064 / 0.585 / 0.552 / 0.608 |
| FUSE7 | 0.984 / 0.638 / 0.500 / 0.402 | 0.985 / 0.614 / 0.501 / 0.456 |

Sentence variant uses only sentence `IEO` in development; intensity variant uses only token `XX`; non-XX same-intensity quartets are zero-feasible. All are limited/underpowered stronger-match checks, not primary claims.

## 4. Controls on primary quartets

- **Chance:** constant p=0.5 gives NLL 0.6931, AUROC/balanced/quartet accuracy 0.5000, exact4 0.0000 (independent random reference 0.0625).
- **Unimodal theoretical:** exact chance in AUROC/accuracy/balanced accuracy by clip marginal balance; minimum NLL `ln 2`.
- **Empirical modality ablations (existing checkpoints, no retraining):** every arm × {video-only (audio zeroed), audio-only (video zeroed)} gave AUROC = balanced = quartet accuracy = **0.500** exactly; raw NLL range video-only `0.977–1.327`, audio-only `0.991–1.413` (above `ln 2` due non-zero clip biases), exact4 0.000.
- **Metadata controls (source-train Laplace lookup, primary quartets):** same-speaker NLL 2.833/AUROC .500; same-recording 3.068/.500; same-sentence 3.009/.500; same-intensity 1.876/.500; donor-reused 0.701/.500; equal-weight combined 0.744/.500; all have balanced/quartet accuracy .500. Sentence/intensity variants combined NLL .694/.696, AUROC .500. **Target-leakage diagnostic** (parsed emotion-token match, not a legitimate control) gives NLL 0.000/AUROC 1.000 and is excluded.
- **Weight sensitivity:** speaker-renormalized negative-emotion-equal weights change primary raw NLL by <0.0006 and AUROC by <0.0003 for every arm; conclusions unchanged.

## 5. Original development vs matched quartet (distribution-shift sensitivity only)

Original and quartet metrics both use speaker-equal, seed-averaged weighting in this table. Delta is matched-quartet minus original; CI is descriptive 95% speaker t (df=13).

| Arm | Original raw NLL / AUROC / bal / acc | Quartet raw NLL / AUROC / bal / acc | Δ raw NLL (95% CI) | Δ cal NLL | Δ AUROC | Δ acc |
|---|---|---|---|---:|---:|---:|
| ADD2 | 0.5783 / 0.5763 / 0.5806 / 0.8062 | 1.5409 / 0.4877 / 0.5645 / 0.5645 | +0.9626 [0.7352,1.1900] | +0.5027 | −0.0886 | −0.2417 |
| ADD7 | 0.4809 / 0.6711 / 0.6092 / 0.7914 | 0.9522 / 0.6179 / 0.5822 / 0.5822 | +0.4713 [0.3259,0.6166] | +0.3997 | −0.0531 | −0.2093 |
| ADD7_BIN | 0.5310 / 0.6467 / 0.5918 / 0.7872 | 1.1908 / 0.5866 / 0.5720 / 0.5720 | +0.6598 [0.4709,0.8487] | +0.4372 | −0.0601 | −0.2152 |
| FUSE2 | 0.4782 / 0.6387 / 0.5710 / 0.8027 | 1.0665 / 0.5829 / 0.5681 / 0.5681 | +0.5883 [0.4523,0.7243] | +0.4593 | −0.0558 | −0.2346 |
| FUSE7 | 0.4351 / 0.6560 / 0.4996 / 0.8292 | 0.9879 / 0.6259 / 0.5012 / 0.5012 | +0.5528 [0.4731,0.6326] | +0.4822 | −0.0301 | −0.3280 |

This is a distribution-shift sensitivity on frozen models, **not causal proof of shortcut exploitation**.
