# P6-A1 — Temporal Pooling Specification (All Candidates and Variants)

Status: specification and source-level/technical qualification record; no scientific fitting, scoring or BOLD outcome use was performed. Machine-readable contracts are frozen in `P6A1_QUALIFICATION_CONFIG.json`. Ordered variants are primary where source-supported; global/native variants are supporting diagnostics. Matching temporal-bin counts does not imply equal expressive capacity, and ordered pooling is not claimed to improve BOLD prediction before scientific evaluation.

## 1. Common observation support and bins

- Historical trigger index `t` is the R149 trigger sample in the 200-Hz event-preserving resampled recording; nominal input interval is `[t−3200, t)` (16 s, left-inclusive/right-exclusive), with inclusive 3201-sample epoch-centering support `[t−3200, t]`. See `P6A1_HISTORICAL_SUPPORT_AUDIT.md` for executable-code and fixture verification.
- Ordered nominal 4-second bins are half-open `[t−16,t−12)`, `[t−12,t−8)`, `[t−8,t−4)`, `[t−4,t)`, corresponding to window sample offsets `[0,800)`, `[800,1600)`, `[1600,2400)`, `[2400,3200)` at 200 Hz, flattened in chronological bin order.
- No candidate consumes EEG samples outside the nominal 16-s interval as model input. Full-record release/native filtering (0.5 Hz FIR; model-native filters; UBM full-record RobustScaler) induces information dependence outside the nominal interval through the preprocessing receptive field and is documented explicitly in `P6A1_HARMONIZATION_VERIFICATION.md`; no strict causal/isolated-window claim is made.
- Raw/native token caches are never persisted: native token outputs are streamed into pooled representations per batch; only pooled qualification arrays and aggregate receipts are retained privately.

## 2. Candidate token axes and pooling variants

### C1 — Historical band power
- Feature layout: four chronological 4-s blocks × 19 channels × 5 bands, flattened `[time_block, channel, band]` (`380-d`); historical 26-channel parity layout `520-d`.
- Ordered primary: `C1_ORDERED4_19CH` (`380`). Supporting global diagnostic: `C1_GLOBAL_MEAN_19CH` (`95`), arithmetic mean over the four block band-power vectors. No special tokens or model pooling; Welch `nperseg=400`, band sums `>=lo & <hi`, `log(max(sum,1e-12))`.
- Temporal resolution: 4-s band-power summaries; no cross-block phase waveform retained.

### C2 — Band power + log-Euclidean Ledoit-Wolf covariance
- Feature layout: band power (`380-d`) concatenated with per-block log-covariance (`760-d`), ordered `[time_block, channel, band]` then `[time_block, upper-triangle-row-major]`; `1140-d`; historical 26-channel parity `1924-d` (520 band + 1,404 logcov).
- Covariance per 4-s block: `(800 time, channels)` input, `LedoitWolf(assume_centered=False)`, symmetrize, symmetric eigendecomposition, floor `max(eigenvalue, lambda_max*1e-12)`, matrix log, symmetrize, upper triangle `i<=j` row-major with off-diagonal `sqrt(2)`. Log-Euclidean, not Riemannian tangent.
- Ordered primary: `C2_ORDERED4_19CH` (`1140`). Supporting global diagnostic: `C2_GLOBAL_MEAN_19CH` (`285`: mean block band `95` + mean block logcov `190`). Constant/rank-deficient/near-singular behavior is verified in `P6A1_CONVENTIONAL_BASELINE_VERIFICATION.md`.

### F1 — CBraMod
- Official output: `CBraMod()` token tensor `(batch, channel=19, time_patch=16, hidden=200)` for `(B,19,16,200)` input (16 chronological 1-s patches of 200 samples at 200 Hz). `proj_out=Identity`; no special/class token returned; model architecture positional conv uses channel/time patch axis.
- Ordered primary: `CBRA_MOD_ORDERED4_800` — channel mean over 19, then four chronological groups of four 1-s tokens (`tokens.reshape(B,19,4,4,200).mean(dim=3)` after channel mean), flatten `[time_bin, hidden]` (`800-d`).
- Supporting global: `CBRA_MOD_GLOBAL_200` — mean over channel and all 16 time-patch tokens (`200-d`).
- Token mapping: time-patch index 0..15 chronological from input reshape `(16,200)`; verified with source inspection, synthetic perturbation and independent pooling reference. Contextual attention mixes tokens across all 16 time patches and channels.

### F2 — LaBraM Base
- Official output: `forward_features(x, input_chans=picks, return_patch_tokens=True)` -> patch tokens `(batch, C*T=19*16=304, hidden=200)` for `x` shape `(B,19,16,200)`. Token order is channel-major then time-patch (official `pos_embed`/`time_embed` `expand(...).flatten(1,2)` layout; `channel_time_tokens(tokens,C)=reshape(B,C,16,200)`); no cls token in returned patch tokens; no VQ quantizer in downstream forward.
- Ordered primary: `LABRAM_ORDERED4_800` — reshape `(B,19,16,200)`, channel mean, then mean over four chronological groups of four 1-s tokens, flatten `[time_bin, hidden]` (`800-d`).
- Supporting global: `LABRAM_GLOBAL_200` — mean over all channel×time patch tokens (`200-d`).
- Input channel mapping `input_chans=[0]+[vocab.index(channel)+1]` preserves channel identity/tied positional embeddings; channel permutation with matching channel list should be equivariant for channel-mean pooled features (verified in qualification receipt).

### F3 — EEGPT (source-level design only; checkpoint/license gate blocked runtime)
- Official output layout source-inspected: `EEGTransformer.forward(x, chan_ids)` appends learned `summary_token` `(1, embed_num=4, 512)` to each time-patch token sequence, runs transformer blocks, selects only the summary tokens, and returns shape `(B, N_time_patches, 4, 512)` with `chan_embed` learned channel table and frozen RoPE temporal frequencies. Native summary slots are learned query tokens, **not chronological time bins**.
- Primary full-16s source path: input `(1,19,4096)` at 256 Hz (`img_size=[19,4096]`, patch 64 = 0.25 s, `N=64`), expected output `(B,64,4,512)`.
- Ordered temporal proposal (only if runtime layout confirms): `EEGPT_TIME_ORDERED4_SUMMARY_8192` — partition chronological time-patch axis 64 into four ordered bins of 16 patches (4 s each), mean over patches within each bin separately for each of 4 summary slots, concatenate `[time_bin, summary_slot, 512]` (`4×4×512=8192` provisional). Summary slots are not reinterpreted as temporal bins; contextual attention spans all bins.
- Supporting native/global variant: `EEGPT_NATIVE_SUMMARY_GLOBAL_2048` — mean over all 64 time patches per summary slot, concatenate `4×512` (`2048`).
- Predeclared fallback (only on verified technical failure, not activated): `EEGPT_4x4S_NATIVE_CONTEXT_FALLBACK` — four contiguous non-overlapping 4-s native windows at 256 Hz `(19,1024)` each encoded separately → output `(B,16,4,512)`; distinct contextual-computation contract, mean over 16 patches per summary slot then concat four windows (`8192`). Not merely a pooling change.
- Runtime blocked before inference; no checkpoint downloaded; expected dimensions are source-level only and must be re-verified if unblocked.

### F4 — REVE Base (source-level design only; custom license acceptance blocked)
- Official source: `patch_size=200`, `patch_overlap=20`, step `180`; `eeg.unfold(dim=2,size=200,step=180)` on a 3200-sample 16-s window yields `H=17` patches with starts `0,180,…,2880`; each patch spans `[start,start+200)` and lasts 1 s with 0.9 s effective step; last patch covers `2880..3080`, leaving final `120` samples (3080..3200) without a patch start (source behavior). Official output `(B,19,17,512)`; no special token returned by `forward`; `cls_query_token` used only by separate `attention_pooling`.
- Source patch-center assignment rule (frozen before any future runtime): `center = start + 100` samples; half-open bins `[0,800)`, `[800,1600)`, `[1600,2400)`, `[2400,3200)`; `bin = center // 800`; no center lies on a bin boundary; expected patch counts `[4,5,4,4]` (17 total), no empty bins. Do not reshape 17 tokens into four equal groups.
- Ordered primary: `REVE_ORDERED4_2048` — mean over 19 channels and assigned patches per bin, concatenate four bins ×512 (`2048-d`).
- Supporting global: `REVE_GLOBAL_512` — mean over all 19×17 channel-patch tokens (`512-d`). Secondary official variant: `REVE_ATTENTION_POOL_512` — official learned `cls_query_token` attention pooling (`512-d`).
- Overlapping patches and contextual attention span bins; ordered pooling retains coarse token position but does not make contextualized tokens depend only on their assigned 4-s interval. Runtime blocked; no checkpoint downloaded.

### M1 — Universal Brain Model Base
- Official wrapped encoder (`representation="tokens"`) output expected `(B, N_tokens=304, hidden=768)` for each native 8-s input window `(19,1600)` at 200 Hz; source tokenizer patchifiers order `(space=19 channels, time=16 half-second patches)` and `NamedTensor` flatten gives channel-major then time-patch token order (`304` patch tokens); no register tokens in `representation="tokens"` output (register tokens are separate representation); verified shapes/runtime in qualification receipt.
- Native 8-s halves: for each frame `[t−16s,t)` split exactly into half0 `[t−16s,t−8s)` and half1 `[t−8s,t)` (1600 samples each at 200 Hz; contiguous, non-overlapping, ordered; no gap/overlap).
- Ordered primary: `UBM_ORDERED2_1536` — encode both halves natively (same half representations used for ordered and global variants), mean over 304 patch tokens per half -> `v0` (`768`), `v1` (`768`), concatenate `[v0, v1]` (`1536-d`).
- Supporting global: `UBM_GLOBAL_768` — arithmetic mean `(v0+v1)/2` (`768-d`).
- Special-token/register handling: patch-token mean uses the 304 tokens returned by `representation="tokens"`; register tokens are not in this output and are not folded into patch-token mean.
- Normalization scope: official `EegExtractor`/`Processor` RobustScaler is fit per channel over the full recording (not independently within each half); full-record dependence documented. Two independent 8-s forwards are not equivalent to a native 16-s forward; paired multimodal/device pretraining does not establish EEG–BOLD alignment.

### M2 — Brain-OF Base
- Official output: `DintTransformer` with `num_classes=0` receives `DataTransform` signal `(B,2048,64)` and mask `(B,2048)`; `patch_embed` `TemporalConv`, `ARNESS` maps valid input tokens to `128` shared latents (`num_latents=128`), `DintTransformerEncoder` contextualizes latents, `norm`, `avgpool` over latent axis, `head=Identity` -> `(B,256)`. Official `enable_lp` 2-layer 4× MLP head is separate and not used for project Ridge.
- Native variant only: `BRAINOF_NATIVE_256` (`256-d`). **No explicit temporal-bin output exists** in the official model output; no artificial four-bin temporal structure is imposed on latent indices; latent indices are learned shared representation indices, not proven chronological time bins.
- DataTransform: per-channel per-window z-score along time (eps `1e-8`), rearrange `N=19 channels × P=50 patches` of 64 samples (`0.32 s`), `950` valid tokens padded to `2048`; no truncation; context computation is over all valid tokens and latents.

## 3. Special-token and aggregation summary

| Model | Special tokens | Channel aggregation | Token aggregation | Ordered output order |
|---|---|---|---|---|
| C1/C2 | none | explicit channel axis in block features | time-block features | block 0→3, channel→band |
| F1 CBraMod | none returned | channel mean | 4 groups of 4 time patches | bin 0→3, hidden |
| F2 LaBraM | cls excluded by `return_patch_tokens=True` | channel mean | 4 groups of 4 time patches | bin 0→3, hidden |
| F3 EEGPT | 4 learned summary tokens per time patch (not chronological bins) | mean over channels/summary aggregation | time-patch mean per bin/slot | bin 0→3, summary 0→3, hidden |
| F4 REVE | none returned; cls_query_token separate pooling | channel mean | patch-center-assigned patch mean per bin | bin 0→3, hidden |
| M1 UBM | no register tokens in token representation | patch-token mean (channels×time) per half | ordered concatenation of half means | half0→half1, hidden |
| M2 Brain-OF | none exposed at output; latent avgpool | channel axis flattened into token sequence | ARNESS latent→avgpool | native 256 only |

## 4. Claims and limitations

- Ordered/global pooling technical qualification uses synthetic distinguishable token values, independent reference implementations, permutation fixtures, boundary/determinism checks and, where practical, model-token perturbation/source position inspection; results are in `P6A1_TEMPORAL_POOLING_VERIFICATION.md`.
- Ordered pooling preserves coarse temporal position but contextualized tokens (transformers, cross-channel attention, brain-signal encoders) can depend on tokens assigned to other bins and on full-record preprocessing; no claim of strict localized receptive field or causal independence is made.
- No claim that matching four bins makes representations equally expressive, nor that ordered pooling improves BOLD prediction; final prospective primary pooling choices are based on source fidelity and temporal-information retention and remain supporting/treatment choices for future P6-B0 evaluation without outcome-driven selection.
