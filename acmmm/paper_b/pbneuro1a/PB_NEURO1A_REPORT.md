# PB-NEURO-1A Report — Real HMC Temporal Retention Experiment

**Classification:** `PB-NEURO-1A COMPLETE_VERIFIED — PRIMARY M−S INCONCLUSIVE (CI CROSSES ZERO)`

- **Base HEAD:** `158403c232f2a5fea99786056851745667e5b462` (`codex/acmmm-robust-fusion`).
- **Protocol:** `acmmm/paper_b/pbneuro1a/PB_NEURO1A_PROTOCOL_FROZEN.json`, SHA-256 `fe9b53594758418be0925a5e3579bfc961266856b184c1f3f23a6ff3a59521db`, status `FROZEN_BEFORE_EXTRACTION_TRAINING_SCORING`, freeze commit `3acd6fb...` (pushed before extraction; freeze verification `PB_NEURO1A_PROTOCOL_FREEZE_VERIFICATION.json`).
- **Scope:** full nonsealed HMC cohort (90 source_train / 20 validation / 20 dev_test; 117,227 epochs; 8×3000 signals); three historical checkpoints `[2027,2028,2029]`; dev_test 18,287 epochs used once after validation-only selection. Strictly sealed final 21 and all other sealed datasets untouched. No encoder retraining, TTA, acquisition, installs, external data, or redesign.
- **Outputs:** public aggregates/tables in `acmmm/paper_b/{pbneuro0,pbneuro1a}/`; private artifacts in `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/{pbneuro0,pbneuro1a}/`.

## 1. Phase 0 inventory and compatibility

- **21/21 checks passed** (`acmmm/paper_b/pbneuro0/PB_NEURO0_INVENTORY.json`): raw receipt 390/390 files size+SHA matched; 130 authorized subjects; `90/20/20`; 117,227 epochs; all cached signals normalized float32 `(N,8,3000)` with exact channel mapping; source-only stats SHA `768e7395...`; 0 onset/label gaps; contiguous 30 s timestamps and original indices `0..N-1`; three checkpoint SHA-256/bytes and parameter count `727,173` verified. Discontinuities (`raw_max_adjacent_jump > 0.5*(physmax-physmin)`) occur in 3,337/590/466 source/validation/dev epochs; high clipping is diagnostic only.
- **Reuse gaps (non-blocking):** CMJ-0C2 has source+validation 128-D embeddings/quality features/predictors but no dev_test; CMJ-0C1/C3H are validation diagnostics; WEAR R2/R3 use a separate cohort; ds003768 is planning metadata only with no local data. CMJ-0B cache has no unlabeled epochs, but HMC has zero label/onset gaps.

## 2. Extraction, standardization and arms

- Frozen eval-mode epoch-local extraction completed in 81.2s: 4×128 branch embeddings + fused logits per checkpoint for all 130 authorized subjects. Source parity: CMJ-0C2 source/validation clean embeddings max abs diff `0.0e+00/0.0e+00`; legacy dev source-only probs vs archived CMJ-0B max abs diff `5.96e-07` with `0` argmax mismatches on 3×18,287 rows.
- Standardization uses source_train mean/std (ddof=0, float64, std floor 1e-6) per checkpoint/modality/dim only. History is past-only lag bands `[1,2]` and `[3,8]`, per-modality discontinuity resets, identical counts/masks across temporal arms, zero unavailable summaries, cold-start current fallback. Labels never enter features/masks.
- Arms: `legacy` frozen fused logits; `E` current EEG; `C` all current; `P` C + causal probability EMA (validation-selected alpha; **all 15 runs selected alpha=0.75**); `H` C+EEG history; `F` C+all history fixed unit weights; `S`/`M` identical 1-hidden-layer gate (identical inputs/capacity, **107,677 parameters each**), with S averaging weights across modalities per band and M retaining 8 separate modality×band weights.
- Probe training: linear readout softmax cross-entropy, AdamW lr 1e-3 wd 1e-4, batch 512, 30 epochs fixed, identical budget for all 6 learned arms, 5 paired seeds × 3 checkpoints = 15 runs/arm; best validation primary subject-macro F1 epoch selected (earliest tie). Validation mean selected F1: `E=0.6911`, `C=0.7287`, `P=0.7326`, `H=0.7425`, `F=0.7443`, `S=0.7455`, `M=0.7417`.

## 3. Primary and planned contrast results (dev_test 20 participants, 18,287 epochs)

Paired participant bootstrap: 10,000 shared-index PCG64 draws (seed 20270101) after within-participant averaging across 15 seed×checkpoint runs; 95% percentile intervals.

### 3.1 Arm points (participant-mean)

| Arm | Primary F1 [95% CI] | Fixed-five F1 | NLL | W | N1 | N2 | N3 | R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy | 0.7465 [0.7202, 0.7710] | 0.7465 | 0.5624 | 0.7854 | 0.4578 | 0.8105 | 0.8172 | 0.8614 |
| E | 0.6944 [0.6691, 0.7203] | 0.6944 | 0.5993 | 0.7730 | 0.3359 | 0.8156 | 0.8260 | 0.7216 |
| C | 0.7329 [0.7018, 0.7625] | 0.7329 | 0.6295 | 0.7616 | 0.4544 | 0.7928 | 0.8116 | 0.8443 |
| P | 0.7358 [0.7039, 0.7659] | 0.7358 | 0.5491 | 0.7601 | 0.4533 | 0.7976 | 0.8145 | 0.8535 |
| H | 0.7471 [0.7174, 0.7752] | 0.7471 | 0.5967 | 0.7834 | 0.4701 | 0.8022 | 0.8311 | 0.8486 |
| F | 0.7467 [0.7170, 0.7744] | 0.7467 | 0.6160 | 0.7856 | 0.4681 | 0.7995 | 0.8297 | 0.8505 |
| S | 0.7484 [0.7191, 0.7763] | 0.7484 | 0.6339 | 0.7877 | 0.4727 | 0.8047 | 0.8349 | 0.8419 |
| M | 0.7527 [0.7266, 0.7776] | 0.7527 | 0.6276 | 0.7917 | 0.4834 | 0.8007 | 0.8322 | 0.8554 |

### 3.2 Planned contrasts

| Contrast | Δ primary F1 [95% CI] | Pos/Neg/Tie participants | Δ NLL [95% CI] | Δ fixed-five [95% CI] |
|---|---:|---:|---:|---:|
| M-S | +0.0043 [-0.0006, +0.0093] | 14/6/0 | -0.0063 [-0.0186, +0.0064] | +0.0043 [-0.0006, +0.0093] |
| M-F | +0.0059 [+0.0010, +0.0122] | 10/10/0 | +0.0117 [-0.0080, +0.0293] | +0.0059 [+0.0010, +0.0122] |
| M-P | +0.0169 [+0.0088, +0.0263] | 16/4/0 | +0.0785 [+0.0281, +0.1529] | +0.0169 [+0.0088, +0.0263] |
| M-H | +0.0056 [+0.0005, +0.0123] | 16/4/0 | +0.0310 [+0.0138, +0.0479] | +0.0056 [+0.0005, +0.0123] |
| F-C | +0.0138 [+0.0081, +0.0197] | 17/3/0 | -0.0135 [-0.0261, -0.0010] | +0.0138 [+0.0081, +0.0197] |
| C-E | +0.0385 [+0.0196, +0.0575] | 16/4/0 | +0.0302 [-0.0161, +0.0773] | +0.0385 [+0.0196, +0.0575] |

**Primary M−S:** `+0.0043` (95% CI `[ -0.0006, 0.0093 ]`), 14/6/0 participants positive/negative/tie; seed means 1027:+0.0044, 3407:+0.0004, 42:+0.0039, 666:+0.0039, 67:+0.0087; checkpoint means 2027:+0.0000, 2028:+0.0042, 2029:+0.0086. CI includes zero; modality-specific retention advantage is not established under the primary contrast.

## 4. Transition, stability and short-stage results

Per run mean counts (20 participants): true transitions `3,165`, matched events `1,644.7 (M)/1,619.7 (S)/1,750.4 (C)/1,749.3 (legacy)`, stable interior epochs `13,253`, length-1 runs `1,336`, length-2 runs `570`; no label gaps. Exact/one-to-one matching uses ±1 epoch with correct destination.

| Arm | Transition epoch acc | Stable interior acc | Exact transition recall | One-to-one recall | Missed rate | False changes/h | Signed delay mean | Run1 epoch recall | Run2 epoch recall | Run2 exact preservation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy | 0.6198 | 0.8632 | 0.3670 | 0.5594 | 0.4406 | 13.4162 | -0.0568 | 0.5221 | 0.5527 | 0.3762 |
| E | 0.5738 | 0.8423 | 0.3390 | 0.5403 | 0.4597 | 18.4442 | -0.0672 | 0.4607 | 0.4905 | 0.3204 |
| C | 0.6197 | 0.8479 | 0.3732 | 0.5617 | 0.4383 | 14.9312 | -0.0475 | 0.5422 | 0.5497 | 0.3788 |
| P | 0.5934 | 0.8577 | 0.3332 | 0.5061 | 0.4939 | 11.9214 | -0.0244 | 0.5069 | 0.5457 | 0.3987 |
| H | 0.6004 | 0.8629 | 0.3414 | 0.5206 | 0.4794 | 11.7248 | -0.0263 | 0.5193 | 0.5432 | 0.3871 |
| F | 0.5976 | 0.8618 | 0.3341 | 0.5101 | 0.4899 | 11.0488 | -0.0241 | 0.5206 | 0.5375 | 0.3787 |
| S | 0.6017 | 0.8651 | 0.3388 | 0.5220 | 0.4780 | 10.8134 | -0.0253 | 0.5270 | 0.5443 | 0.3811 |
| M | 0.6054 | 0.8663 | 0.3439 | 0.5287 | 0.4713 | 10.9428 | -0.0269 | 0.5358 | 0.5466 | 0.3810 |

Delay counts (mean/run; -1/0/+1): legacy 354.7/1133.3/261.3; C 343.3/1147.2/259.9; S 315.9/1033.2/270.6; M 319.5/1054.7/270.5.

## 5. Validation matched false-change sensitivity (diagnostic)

Causal probability hysteresis grid `[0,0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50]`, delta selected per run/arm on validation to match C raw validation false-changes/hour; same delta applied to dev. Only E selected nonzero deltas (mean delta 0.137; its dev F1 0.6995 vs raw 0.6944, false-changes/h 13.98 vs 18.44); all other arms selected delta 0 because nonnegative hysteresis cannot raise their lower validation change rate to C target (mean absolute validation mismatch up to 4.52/h). M−S sensitivity point `{res["sensitivity_matched_fcr"]["contrasts"]["M-S"]["primary_subject_macro_f1"]["delta"]:.4f}` CI `[{res["sensitivity_matched_fcr"]["contrasts"]["M-S"]["primary_subject_macro_f1"]["ci_low"]:.4f},{res["sensitivity_matched_fcr"]["contrasts"]["M-S"]["primary_subject_macro_f1"]["ci_high"]:.4f}]`. Full sensitivity table in `PB_NEURO1A_RESULTS.json` (`sensitivity_matched_fcr`).

## 6. Independent verification and failures

- **Verification receipt:** `PB_NEURO1A_VERIFY_RECEIPT.json`, `all_passed=True`, `10/10` checks, 0 failures; zero production imports independent reconstruction of protocol/hashes/partition, source-only normalization, source parity, chronology/prefix invariance, selected predictions, selection rule/P alpha, S/M gate/capacity, all 184 arm + 138 contrast metric cells and bootstrap (max error `0.0`), 4/4 mutations rejected, public aggregate-only safety.
- **Key verification numbers:** source standardized mean/std deviation `<=9.64e-9`; reconstruction max prob diff by arm `<=4.05e-6` with 0 argmax mismatches across all 15 runs × validation+dev_test; prefix/future-perturbation max feature diff `0.0`, max prob diff `2.03e-6`; S effective weights tied, M raw weights separate (modality MAD `0.409`; raw-weight gradient tie `0.0` vs separate MAD `3.0`); matched parameter counts `107,677` each.
- **Verifier repair failures preserved:** original frozen verifier job `15606348` failed (`IndexError` in verifier summarize helper + missing path alias); repaired v2 job `15606352` completed with `all_passed=false` (`contrast_v` indexing bug); repaired v3 job `15606353` passed `all_passed=true`. Original frozen verifier file and protocol code hash were not changed; v2/v3 are post-outcome verifier-only fixes (`PB_NEURO1A_VERIFIER_REPAIR_NOTE.json`; private logs preserved). Production extraction/training/evaluation code, protocol, and outcomes were unchanged.

## 7. Resource accounting and constraints

- Jobs (all `batch_gpu`/`neurogroup_acc`, 1 A6000, 4 CPUs, 24 GiB request): extract `15606319` 87s 0:0; train `15606324` 433s 0:0; evaluate `15606344` 83s 0:0; verify `15606348` 30s failed; verify v2 `15606352` 29s; verify v3 `15606353` 30s 0:0. Totals: **0.1922/12.0 GPU-h**, **0.7689 Slurm core-h** (+0.05 local conservative = **0.8189/16 core-h**), peak RSS **3.83/64 GiB**, private new storage **818,468,930 B (0.762/15 GiB)**, public additions ~0.74 MB. Zero downloads, installs, new encoder training, sealed access.

## 8. Limitations

- Primary M−S CI includes zero; M is numerically highest but a modality-specific retention advantage is not established by this exploratory comparison. Per-stage gains are small and mixed; NLL is worse for M/S than C/P/H/legacy.
- Source branch features are in-sample for historical encoders and checkpoint selection was validation-informed; this is an exploratory probe comparison, not an independently trained representation claim.
- Matched-FCR sensitivity is constrained by a nonnegative hysteresis grid; target mismatch remains for arms already below C change rate.
- No external replication, no encoder retraining/TTA, 20 dev participants; uncertainty is participant-bootstrap only. CMJ-0B cache has no unlabeled signal epochs (zero gaps in HMC), and CMJ0C2/WEAR/ds003768 assets were inventory-only, not reused.
- Transition metrics show high false-change rates for all arms; M/S reduce false changes vs C/legacy but also lower exact transition recall and one-to-one recall, despite higher stable-interior accuracy.

## 9. Artifact map

- Public: `acmmm/paper_b/pbneuro0/{PB_NEURO0_INVENTORY.json,PB_NEURO0_INVENTORY_REPORT.md,pbneuro0_audit.py}`; `acmmm/paper_b/pbneuro1a/{PB_NEURO1A_PROTOCOL_FROZEN.json,PB_NEURO1A_PROTOCOL_FREEZE_VERIFICATION.json,PB_NEURO1A_EXTRACTION_RECEIPT.json,PB_NEURO1A_TRAINING_RECEIPT.json,PB_NEURO1A_RESULTS.json,PB_NEURO1A_COMPARISON_TABLE.csv,PB_NEURO1A_TRANSITION_TABLE.csv,PB_NEURO1A_VERIFY_RECEIPT.json,PB_NEURO1A_VERIFIER_REPAIR_NOTE.json,PB_NEURO1A_RESOURCE_ACCOUNTING.json,PB_NEURO1A_REPORT.md}`, implementation/verifier scripts and sbatch files.
- Private: `.../acmmm-data/paper-b/pbneuro1a/{embeddings/,runs/,receipts/,logs/}` (embeddings, standardization stats, 90 probe models, 105 prediction files, receipts, logs); `.../pbneuro0/pbneuro0_audit_receipt.json`.
