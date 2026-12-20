# P6-A1 — Qualification Protocol (Frozen Before Real-Scan Inference)

Status: **INITIALLY FROZEN_PRE_REAL_SCAN_INFERENCE** (2026-12-19T22:44:25Z); technical amendments v2 (prospective typo cleanup), v3 (F2 fp16 cross-batch tolerance after root-cause debug), and v4 (M1 official CUDA bf16 varlen-attention cross-batch/permutation tolerance after root-cause debug) are recorded prospectively in `P6A1_EXTERNAL_AUDIT_AMENDMENTS.md` and §12 below.
Machine-readable companion: `P6A1_QUALIFICATION_CONFIG.json`
(SHA-256 `983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b`;
frozen before any real-scan EEG waveform inference). Starting commit:
`aa0d960e126005bbb8da8d03b8b1a413f91666d2` (`codex/t0-transfer`).

This protocol governs technical source/implementation/runtime qualification only.
It does not authorize scientific Ridge fitting/scoring, neural training or
fine-tuning, BOLD target decoding, full-cohort feature extraction, five-seed
random-control execution, development-role or exposed locked-test payload access,
external neural dataset payload acquisition, ACM MM access/modification, shared
environment modification, or automatic progression beyond P6-A1. The exposed
locked-test partition remains **EXPOSED** and unavailable; the development
partition remains closed; P4-S0 NO-GO and the NATVIEW infeasibility decision
remain preserved.

## 1. Candidate inventory, source pins and checkpoint identities

| ID | Candidate | Canonical official source revision | Checkpoint / artifact identity | License / preflight |
|---|---|---|---|---|
| C1 | Historical band power | Preserved historical source contract (`pilot/stage_d/tokens.py`, `pilot/transfer/p5/p5b1_production_loader.py`) | None (CPU features) | Not applicable |
| C2 | Band power + log-Euclidean Ledoit-Wolf covariance | Preserved S1 covariance specification (`pilot/icml_privileged/covariance.py`) and historical extraction contract | None (CPU features) | Not applicable |
| F1 | CBraMod | `github.com/wjq-learning/CBraMod` commit `b9e961003214326972c567eff390e75b0287e32a`; `models/cbramod.py` SHA-256 `caa7c5a0…74a14` | Existing local generic `pretrained_weights.pth`; 19,775,842 B; SHA-256 `0792cb80…157178`; Hub `weighting666/CBraMod` rev `500543c7…e21fd` | Code MIT; Hub card Apache-2.0; reuse verified local checkpoint |
| F2 | LaBraM Base | `github.com/935963004/LaBraM` commit `c431221e6cfd23dbfa9950e0180682fb322b0548`; `modeling_finetune.py` SHA-256 `7b3514c9…c29d88` | Existing local generic `checkpoints/labram-base.pth`; 96,612,769 B; SHA-256 `7c505838…c37c` | Code MIT; generic checkpoint from official repo; reuse verified local checkpoint |
| F3 | EEGPT | `github.com/BINE022/EEGPT` commit `ea7282f698c406cd423ccbedbe9960853761144c` | Official Figshare share link `https://figshare.com/s/e37df4f8a907a866df4b`; expected `Files/EEGPT/checkpoint/eegpt_mcae_58chs_4s_large4E.ckpt`; **bytes/SHA-256/license UNVERIFIED**; unverified HF mirror rejected | Code Apache-2.0; weight license not separately stated; **preflight blocked**; no download/install |
| F4 | REVE Base | `github.com/elouayas/reve_eeg` commit `06a7059a07c3dabd80aee60c3dbc1eca4bdbe1c7` | HF `brain-bzh/reve-base` rev `33841986f6cc1438d9dcdbca5a2137d60f6007d9`; `model.safetensors`; 276,773,456 B; LFS OID `8ecc6506…de8fe`; 69,189,632 params | Code MIT; weights `reve-responsible-use-license-v1.0`, Section 2 requires acceptance by downloading/operating; **blocked pending explicit researcher acceptance**; no download/install |
| M1 | Universal Brain Model Base | `github.com/facebookresearch/universal-brain` commit `8bb91c7dfe6336eb3839436aee4568d4b9bad0ed` | HF `facebook/universal-brain-base` rev `821039809dcd3560e2524cf76dc14017cc3c4e32`; `model.safetensors`; 521,567,528 B; SHA-256 `43ff00ec…3aad83`; `config.json` 56,728 B; 130,386,368 params | Code MIT; weights CC BY-NC 4.0 (non-commercial academic research compatible); downloaded/verified |
| M2 | Brain-OF Base | `github.com/HanningGuo/BrainOF` commit `4b6f4e11f928ea9659c66d0b77871d8c2f0e624c` | HF `han-ning/Brain-OF-Base` rev `4ad20e7259e80e01bb921a1d4bc3ed035fa17e5e`; `brainof_base_50M_A22M.pth`; 204,450,919 B; SHA-256 `2d04b795…f067a`; 47.5M total/21.5M active params | Code Apache-2.0; weights CC BY-NC 4.0 (non-commercial academic research compatible); downloaded/verified |

No unverified mirrors are accepted. `strict=False` never substitutes for
loading verification: every neural candidate must enumerate missing, unexpected
and intentionally excluded keys, assert tensor equality after loading against
the checkpoint, verify the intended encoder is loaded, record parameter/tensor
fingerprints, freeze `eval()`/`requires_grad=False`, and verify no parameter
updates occurred. Brain-OF's pretraining dataset-count discrepancy (README/card
37 datasets vs arXiv/project ~40 vs Base pretraining YAML 51 entries) is
documented and unresolved; UBM overlap remains `UNKNOWN_INSUFFICIENT_DISCLOSURE`.

## 2. Standard channel set, coordinate sources, units and temporal support

- **19-channel harmonized order (frozen):** `Fp1, Fp2, F7, F3, Fz, F4, F8, T7, C3, Cz, C4, T8, P7, P3, Pz, P4, P8, O1, O2`.
  Source matching uses exact documented aliases (historical uppercase names for
  C1/C2/CBraMod; official `standard_1020` vocabulary for LaBraM with leading
  0/ESM channel semantics; official `CHANNEL_DICT` uppercase names for EEGPT;
  exact case-sensitive position-bank names for REVE; exact 19 names with
  coordinates for UBM; channel-name-free positional axis for CBraMod and
  Brain-OF). No silent interpolation, zero-padding, channel duplication or
  missing-channel substitution is permitted.
- **Coordinates:** UBM uses explicit 3-D MNI305 coordinates from
  `neuralset.extractors.ChannelPositions(n_spatial_dims=3,
  layout_or_montage_name="colin27_1020", coord_frame="mni", normalize=None)` for
  the 19 names, with matching `raw.set_montage("colin27_1020")` so the official
  Processor's position extractor receives localized channels; exact names,
  units (metres), values and hashes must be verified and reported before
  runtime qualification. REVE, when/if unblocked, requires the pinned
  `brain-bzh/reve-positions` coordinate lookup; source-level name/order/unit
  audit is recorded, runtime blocked by license acceptance. EEGPT and LaBraM
  have no 3-D coordinates (channel vocabulary/learned tables).
- **Units and sampling:** source release is 250 Hz microvolts (`µV`). The common
  observation transform uses event-preserving MNE resampling to 200 Hz with
  `R149` trigger mapping. CBraMod/LaBraM use `µV/100` once (verified no double
  scaling); C1/C2 use microvolt-valued covariance/log-power with documented
  floor; UBM uses the official source processor scaling; Brain-OF's official
  `DataTransform` z-scores each channel within each sample (eps=1e-8), which is
  unit-invariant; EEGPT if unblocked resamples the exact 16-s interval to 256 Hz
  deterministically.
- **Exact historical support (to be independently verified in Task 3):**
  trigger index `t` is the R149 trigger sample in the 200-Hz resampled record;
  each nominal window is `[t-3200, t)` (16 s, left-inclusive/right-exclusive);
  epoch mean-centering subtracts the per-channel mean over the inclusive
  3201-sample extended interval `[t-3200, t]` and retains the first 3200
  samples. Per-window mean centering is not temporal recentering around the
  trigger. All 567 aligned frames per scan are expected, with common support
  frames **33–533 inclusive = 501 frames**. Nominal ordered bins are
  `[t−16,t−12)`, `[t−12,t−8)`, `[t−8,t−4)`, `[t−4,t)` (sample offsets
  `[0,800)`, `[800,1600)`, `[1600,2400)`, `[2400,3200)`). No causal-only
  window, future context or extra samples are introduced. Full-record filtering
  (historical 0.5 Hz FIR; native model filters where used; UBM full-record
  RobustScaler) creates information dependence outside the nominal 16-s
  interval and must be documented explicitly; strict causal/isolated-window
  claims are prohibited.
- **Synthetic support fixtures:** independent impulse, ramp, index-coded and
  boundary fixtures must detect off-by-one errors, temporal reversal, context
  expansion and alignment drift.

## 3. Input preprocessing contracts (Track A primary; Track B sensitivity)

**Track A (primary):** common 16-s observation support with source-supported
model-native preprocessing. The exact per-model contract is frozen in
`P6A1_QUALIFICATION_CONFIG.json`; summary:

- **C1/C2:** historical release 0.5 Hz zero-phase FIR high-pass on the full
  record, 200 Hz, 19 harmonized channels, 3201-sample epoch centering; no extra
  model filter; per-4-s-block Welch log-power (nperseg=400, floor 1e-12) and,
  for C2, per-block Ledoit-Wolf(assume_centered=False) covariance →
  symmetrize → symmetric eigendecomposition → eigenvalue floor
  `lambda_max*1e-12` → matrix log → upper-triangle row-major `sqrt(2)` scaling.
  C2 is **log-Euclidean**, not Riemannian tangent space.
- **F1 CBraMod / F2 LaBraM:** project-matched adaptation frozen for continuity
  with historical 26-channel contracts: release 0.5 Hz high-pass + 3201-sample
  epoch centering, 19 channels in frozen order, `µV/100` once, 16 chronological
  1-s patches `(19,16,200)`. Official source preprocessing differences are
  explicitly documented rather than hidden: CBraMod official TUEG script uses
  0.3–75 Hz band-pass + 60 Hz notch at 200 Hz; LaBraM README uses 0.1–75 Hz
  band-pass + 50 Hz notch at 200 Hz. These are labeled as project-matched
  adaptations, not claims of exact official preprocessing reproduction.
- **F3 EEGPT (blocked before runtime):** source contract 256 Hz, 19 names via
  `CHANNEL_DICT`, deterministic anti-aliasing resample of the exact 16-s
  interval to 4096 samples; primary full-16s `img_size=[19,4096]`, patch 64
  (0.25 s, 64 patches), embed_dim 512, embed_num 4, depth 8. Predeclared
  fallback only for verified technical failure: four contiguous non-overlapping
  4-s native windows `(19,1024)` as a distinct contextual-computation contract.
- **F4 REVE (blocked before runtime):** 200 Hz, 3200 samples, patch_size 200,
  overlap 20, step 180 → 17 patches with starts 0,180,…,2880; last patch covers
  2880..3080, leaving final 120 samples without a patch start; exact position
  bank lookup required. No checkpoint downloaded or license accepted.
- **M1 UBM Base:** official `EegExtractor`/`Processor` config contract (200 Hz,
  notch 50/60 Hz with source harmonics, FIR band-pass 0.1–75 Hz, per-channel
  sklearn RobustScaler fit over the **full recording**, clip ±20, release
  `store_dtype=float16`), split into exact contiguous non-overlapping 8-s
  halves `[t−16,t−8)` and `[t−8,t)`. RobustScaler normalization is across the
  full scan, not independently per half; full-record dependence is explicit.
- **M2 Brain-OF Base:** official `DataTransform(signal_size=(19,3200),
  patch_size=64, max_seq_length=2048, normalization=True)`: per-window
  per-channel z-score (mean/std along time, eps 1e-8), rearrange into 950 valid
  64-sample (0.32 s) tokens (19×50), zero padding to 2048; no dataset-specific
  TUAB/LEMON filter imposed because those are dataset-specific examples, not a
  universal model contract; no extension outside the 16-s support.

**Track B (preprocessing-matched sensitivity only, not replacement):** feed the
same release-derived 19-channel 200-Hz epoch-centered signals (full-record
0.5 Hz FIR + 3201-sample epoch centering), formatted and unit-converted as
needed (`µV/100` for neural models where applicable; EEGPT deterministic
resample to 256 Hz), with no extra model-specific filter or robust scaling.
Track B technical feasibility/input-transform verification is required; it is
not a replacement for Track A and must be reported separately. For C1/C2 and
Brain-OF the Track B path collapses to the Track A input; unavoidable
differences (filtering, scaling, patching, sampling rate, pooling, contextual
computation) are reported explicitly.

## 4. Output layers, token axes and pooling variants

| ID | Official output / layer | Token axes | Primary ordered variant | Supporting global/native variant | Expected dims |
|---|---|---|---|---|---|
| C1 | Block log-power | `[time_block, channel, band]` | `C1_ORDERED4_19CH` | `C1_GLOBAL_MEAN_19CH` | 380 (19×4×5); global 95; historical 26ch 520 |
| C2 | Block band + log-cov | band block-major then logcov upper-triangle | `C2_ORDERED4_19CH` | `C2_GLOBAL_MEAN_19CH` | 1140 = 380+760; global 285; historical 26ch 1924 |
| F1 | Official CBraMod token tensor | `(batch, channel=19, time_patch=16, hidden=200)` | `CBRA_MOD_ORDERED4_800` | `CBRA_MOD_GLOBAL_200` | 800; global 200 |
| F2 | Official LaBraM patch tokens `forward_features(..., return_patch_tokens=True)` | `(batch, channel=19 × time_patch=16, hidden=200)` | `LABRAM_ORDERED4_800` | `LABRAM_GLOBAL_200` | 800; global 200 |
| F3 | Official EEGTransformer target encoder | expected `(batch, time_patch=N, summary_slot=4, hidden=512)`; summary slots are learned tokens, not chronological bins | `EEGPT_TIME_ORDERED4_SUMMARY_8192` (4 ordered 4-s bins × 4 summary slots × 512) if runtime valid; blocked | `EEGPT_NATIVE_SUMMARY_GLOBAL_2048`; predeclared fallback distinct computation `EEGPT_4x4S_NATIVE_CONTEXT_FALLBACK` | ordered 8192 provisional; global 2048; blocked, source-level only |
| F4 | Official `Reve.forward` | `(batch, channel=19, patch=17, hidden=512)` | `REVE_ORDERED4_2048` (patch-center rule half-open bins, expected patch counts [4,5,4,4]); blocked | `REVE_GLOBAL_512`; official `REVE_ATTENTION_POOL_512` secondary | 2048; global/attention 512; blocked |
| M1 | Official wrapped encoder `representation="tokens"` | expected `(batch, 19×16=304, hidden=768)` with space-major then time-major flatten; no register tokens in token representation; runtime verify | `UBM_ORDERED2_1536` (two ordered native 8-s half-mean vectors, identical representations used for both variants) | `UBM_GLOBAL_768` (arithmetic mean of same two half vectors) | 1536; global 768 |
| M2 | Official model `num_classes=0` output after ARNESS(128 latents)+DINT+avgpool | expected `(batch, 256)` pooled native latent representation; no explicit temporal-bin output | `BRAINOF_NATIVE_256` (native only) | none (no artificial four-bin structure) | 256 |

Pooling mappings must be independently verified with synthetic distinguishable
token values, an independent reference implementation, ordered vs permutation
fixtures, chronology, special-token handling, channel aggregation, concatenation
order, boundary handling, determinism and cache integrity. Position inspection
and source-supported synthetic perturbations are used where practical. Ordered
pooling preserves coarse token position but contextualized tokens may depend on
the full input; no claim is made that matching bin counts equalizes expressive
capacity or improves BOLD prediction before scientific evaluation. Proposed
primary pooling choices are based on source fidelity and temporal-information
retention, not outcomes.

## 5. Precision, tolerances and verification gates

Predeclared model-specific tolerances are in the machine-readable config and
justified by official precision contracts: historical CUDA-autocast fp16 for
CBraMod (batch 16) and LaBraM (batch 8) with fp32 pooled storage; fp32/f64 CPU
computation for C1/C2; fp32 frozen inference for UBM and Brain-OF; synthetic
independent references for C2; direct official-reference vs adapter parity,
checkpoint identity/loading, deterministic repeated inference, batch-one vs
larger-batch consistency, autocast/precision verification and output-layer checks
for every qualified neural model. Tolerances may not be relaxed merely because a
check fails; systematic debugging must establish root cause, with a prospective
technical amendment ledger (original contract, evidence, correction, new config
hash) before any rerun. The independent verifier must not call the same wrapper
and compare it with itself.

## 6. Bounded real-scan qualification and role guards

Only the same **3 metadata-selected training-role scans** in the frozen private
allowlist may be read: selection reuses the exact P5-B0-Q metadata-only rule
(three distinct training participants covering available deterministic
recording lengths; immutable split SHA-256 `be6d8f1f…f359`, role manifest SHA-256
`dc542c4f…c120`; private allowlist SHA-256 `c605cdf8…0033d`). The private
allowlist contains actual scan IDs and is not committed; public reports omit
scan/participant identifiers. Only EEG `.set/.fdt` source objects (verified
against the training-only release metadata SHA-256 `9adac3fa…d781c` before
decode) and timing metadata are read; BOLD target pickles are never opened or
decoded. Role/unauthorized-scan rejection tests are mandatory. Qualification
stores only minimal pooled arrays/aggregate stats/hashes under the private task
root; no full raw-token caches are retained; full-cohort feature extraction is
prohibited. Feature variance/non-degeneracy and repeated-extraction consistency
are technical checks only, never model selection or downstream utility evidence.

## 7. Resource allocations, caps and timeboxes

Hard cumulative caps (allocated resources including failed attempts): ≤**2.0 GB**
new checkpoint/source-package transfer; ≤**12.0 allocated CPU-core-hours**;
≤**6.0 allocated A6000 GPU-hours**; ≤**1 A6000 GPU at a time**; ≤**30 GB** new
private storage including environments, dependencies, checkpoints, caches and
logs; **zero** new neural dataset payload acquisition. CPU-core-hours are
tracked as allocated cores × elapsed allocated duration (scheduler allocation
for jobs; conservative one-core equivalent for interactive commands), including
failed attempts. GPU jobs use scheduler-compliant isolated Slurm jobs with
explicit per-job walltime limits (≤30 min per job) and no GPU computation on
login nodes. Dependency downloads are accounted separately from
checkpoint/source-package transfers; both are reported.

CPU reserves: **3.0** essential/shared infrastructure, **7.5** conditional model
qualification total, **1.5** final independent verification and closeout. Each
conditional model has a hard maximum of **2.5** allocated CPU-core-hours
including troubleshooting, preprocessing and verification. The final
verification reserve is not consumed for model troubleshooting; if essential
qualification requires additional resources, reduce the conditional budget or
request authorization rather than compromising essential verification.
Per-model GPU timeboxes: CBraMod ≤0.75, LaBraM ≤0.75, UBM Base ≤1.5, Brain-OF
Base ≤1.5, with 1.5 contingency/failed-attempts allowance inside the 6.0-hour
cap. Qualification priority order: **C1, C2, CBraMod, LaBraM → REVE Base → UBM
Base → EEGPT → Brain-OF Base**. Cheap checkpoint/license/dependency/platform
preflights are performed for all conditional models before expensive
environment installation; a blocked conditional candidate cannot prevent the
next candidate from being attempted. If a conditional candidate reaches its
timebox or fails a prerequisite, fail closed, preserve diagnostic evidence, and
continue only within remaining authorization.

## 8. Technical failure, amendment and stopping rules

Every candidate receives one final status: `SOURCE_AND_RUNTIME_QUALIFIED`,
`CONDITIONAL_TECHNICAL_GATE_FAILED`, or `EXCLUDED_TECHNICAL_FAILURE`. Failures
from license/checkpoint/env/timebox/parity/coordinate/support gates are technical
qualification failures, not negative scientific findings. Preserve all failed
attempts and resource usage. Never silently exceed caps, alter methodology,
weaken guards, relax tolerances, substitute unverified mirrors, decode targets,
or allow a blocked candidate to block independent candidates. Stop after P6-A1
deliverables, independent verification, public-safe commit/push and live remote
branch/PR-head verification; do not proceed to P6-B0/P6-B1/P6-C/P6-D/P7.

## 12. Prospective technical amendments after failed technical gates

The initial freeze (v1) preceded all real-scan waveform inference. Subsequent
technical amendments were made only after systematic root-cause debugging of
failed qualification gates, with original contract, evidence, proposed
correction and new hash recorded prospectively before the successful rerun.
No scientific fitting/scoring, outcome, model-selection or target-decode result
informed any amendment.

- **v2 config (prospective typo cleanup):** removed a conflated dataset typo
  literal from the prospective P6-A1 config; no methodological change. Config
  SHA-256 `6368c551b1153002475c6e80711333e15e01a8591d0d055e8d1ce5e54ee27a17`;
  protocol `e0fd28ef21876d411286c1085145c33a0eb010c4a90cc15043b2a56653008f79`.
- **v3 config (F2 LaBraM CUDA autocast fp16 cross-batch tolerance):** original
  synthetic batch/permutation tolerance `atol=5e-3, rtol=1e-2` failed on GPU
  fp16; debug job `15453987` established same-batch repeat exact `0.0`, CPU
  fp32 batch1-vs-batch8 max abs `5.25e-6`, GPU fp16 ordered4 max abs `0.01280`
  at absmax `10.106` (mean abs diff `0.00231`) from reduction order/kernel
  selection under fp16 autocast. Corrected cross-batch/permutation consistency
  tolerance to `atol=0.02, rtol=0.02` (~0.2% max output), preserving historical
  cache parity and same-batch repeat tolerances. Config SHA-256
  `77e12bb1beafec843320faf18ccd9f5213a809d56b05c72e2294f803fa0e1d30`; protocol
  `533dd9a4fd62ee20b796deded28dd2287ad28d2ee6b71d5c3801a7b350fe99d4`.
- **v4 config (M1 UBM official CUDA bf16 varlen-attention tolerance):** original
  synthetic batch/permutation tolerance `atol=1e-4, rtol=1e-3` failed under
  official runtime. Root-cause evidence (debug jobs `15454012`, `15454013`,
  `15454024`, `15454027`): same-batch repeat exact `0.0`; CPU fp32
  batch1-vs-batch2 max abs `3.1e-6`; GPU batch1-vs-batch2 max abs `0.00907`
  at absmax `6.865` (mean `0.00091`); plain Linear GPU-vs-CPU max abs
  `2.03e-6`; forcing SDPA math backend or explicit IEEE fp32 flags did not
  change GPU output; official `neuraltrain 0.5.0` `_titan.Attention` casts
  q,k,v to `torch.bfloat16` for CUDA Ampere varlen flash attention even with
  float32 weights/activations. Matched-position channel permutation max abs
  `0.00088` ordered / `0.00055` global. Corrected cross-batch consistency and
  matched-position permutation consistency tolerance to `atol=0.02, rtol=0.01`
  (~0.3% absmax), preserving strict repeat determinism `atol=1e-6, rtol=1e-5`
  and pooling/independent-reference tolerances unchanged. Config SHA-256
  `983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b`.

