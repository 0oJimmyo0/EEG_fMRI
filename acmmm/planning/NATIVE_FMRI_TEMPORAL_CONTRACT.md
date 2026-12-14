# Native fMRI temporal-input contract — MM-2F update

**Prior MM-2D status:** source-level comparison complete; no fMRI weights or inference. The MM-2F update below preserves the separate physical-time and model-context gates.

## MM-2F actual ROI and model-input disposition (2026-12-14)

The approved CPU path produced and independently replayed a private `[450,288]` float32 series at the original 2.1-s BOLD sampling. The array is ordered Tian-S3 1–50, then Schaefer-400 1–400. No temporal normalization, resampling, trimming, or EEG-derived timing selection was applied. All rows are finite and nonconstant; the float32 replay matched the saved array exactly.

This qualifies the ROI extraction as a source-backed **spatial** adaptation only. It does not satisfy Brain-JEPA's original temporal preparation. Meta's maintained documentation describes the author's downstream path as population robust-scaling per ROI, recording-wide z-scoring, and resampling to 0.4535147 Hz before 160-frame segments. The exact population statistics are not present in the approved assets. Meta's separate NeuralBench path uses per-recording detrending/z-scoring at 1 Hz and is explicitly an adaptation. Neither is executable as a faithful original-preprocessing inference here without the missing statistics/terms or a separately approved adapted protocol.

At TR 2.1 s, a 160-frame input spans 336 s by frame bins (333.9 s between first and last onset). The run contains 288 volumes, so one 160-frame fMRI-only input can be formed, but not two disjoint full contexts. This is sufficient for a technical independent forward if all source, rights and preprocessing gates pass, not for a meaningful same-run full-context retrieval gallery. The shorter-context Meta model accepts `[B,450,N]`, mean-pads to a multiple of 16, and emits ROI-major tokens; it still has context-wide attention. It cannot be used to claim local or 2.1-s independent token support.

The 288-marker/288-volume ordinal correspondence remains conditional on unknown run-specific dummy-volume handling. Independent fMRI inference does not need this pairing gate; any cross-modal evaluation does. Do not select offset, lag, normalization or context based on cross-modal similarity.

## MM-2F model-context update (2026-12-14)

Brain-JEPA original 160-frame input at TR 2.1 s has 336-s frame-bin support and can yield at most one disjoint input within 288 retained BOLD volumes. This is an independent fMRI input-context count; it is not a synchronized EEG–fMRI candidate count. The short-context Meta adaptation's candidate upper bounds by volume count are 18 disjoint 16-frame, 9 disjoint 32-frame, or 4 disjoint 64-frame inputs before any preprocessing or eligibility margins. Global attention means each output uses its whole chosen context. These counts do not qualify retrieval or Gate B.

The source target context is sampled at approximately 1/(3×0.735 s) ≈0.4535 Hz (~2.205 s/frame), while NATVIEW is TR 2.1 s. The exact original pretraining normalization statistics are not available. Any resampling to match frame rate or any substitute normalization must be labeled as an adaptation and cannot be selected using EEG–fMRI similarity. The 16-frame adapter also changes temporal positions/padding and preprocessing; run it only after the original-context/source comparison and all asset/use gates pass. Current status: no fMRI inference and Gate B blocked.

## Terms used in this contract

- **Nominal input support:** physical duration represented by the chosen sample indices, distinguishing first-to-last onset span from frame-bin support.
- **Pretraining context:** duration/rate/sequence distribution the released checkpoint saw during training.
- **Architecturally accepted length:** tensor length the implementation accepts; not proof of pretrained validity.
- **Effective receptive field:** all input samples that can affect an output; global or shifted attention can make local-looking tokens context-dependent.
- **Physiological support:** delayed/integrated BOLD observation; separate from scanner clock and model context.
- **Pooling support:** samples mixed by the selected downstream representation head.

## Brain-JEPA

Official [Brain-JEPA source](https://github.com/Eric-LRL/Brain-JEPA/tree/b1dfa93eb331d1e70476446b06fc8a1ac3c92345), inspected revision `b1dfa93eb331d1e70476446b06fc8a1ac3c92345`. Its source/config uses 450 ordered regions (50 Tian Scale III subcortical then 400 Schaefer cortical) and a 450×160 example. The source loader can read a longer series, select/downsample temporal input and interpolate to 160 frames; the approximately 0.735-s pretraining series with stride 3 yields nominal ~2.205-s frame spacing and a ~352.8-s 160-frame bin support. This is an observed source configuration, not a universal minimum for all possible forward calls. A shortened tensor or resized temporal axis is an adaptation unless matching pretraining/evaluation semantics are documented. Attention/output token scope must be assessed from the exact chosen path; token count alone does not establish locality.

For NATVIEW TR 2.1 s, 160 consecutive retained volumes have 333.9 s between first and last volume onsets and 336 s of frame-bin support. Applying the private physical-time map and requiring the complete 336-s support to lie within one uninterrupted EEG interval yields 11 candidate starts, but only **one maximum disjoint context**; a valid candidate avoids both gap-contained marker ordinals. Additional filter/resampling/physiological margins can only reduce this. Thus the current run is not qualified for multi-candidate full-context retrieval with Brain-JEPA. Exact 450-ROI atlas extraction, order, coordinate map, normalization, checkpoint and run-specific dummy-volume provenance remain required.

### Source-backed shorter-context adaptation

Meta's NeuralBench adaptation is pinned to `facebookresearch/neuroai` revision `feb4a95409e7e3510bfc09f9be607d40a1662d40` (release 0.5.0). Its Brain-JEPA wrapper supports short time series by padding each ROI series to a multiple of the 16-frame patch size, adding the input channel dimension, and using temporal-position construction adjusted for the available temporal patch count. This changes the original implementation's fixed 10-position temporal grid; it is not native original-context inference. The wrapper's default frame rate is 1 Hz while original Brain-JEPA pretraining's 160-frame inputs were sampled at approximately 0.4535 Hz. Applying the adapter to NATVIEW's native 2.1-s TR without interpolation yields 16-frame support of 33.6 s, but remains a project adaptation in temporal sampling and normalization. No interpolation should be described as restoring absent physiological samples.

Original Brain-JEPA and Meta adaptation can be compared at 160 frames on identical already-prepared input to audit checkpoint-tensor and token/position behavior; exact parity must be tested, not presumed. A conditional 16-frame input is useful for technical context feasibility only after spatial, atlas and normalization gates pass. The architecture has global self-attention over all ROI-by-time tokens, so even the 16-frame output's effective support is the entire 16-frame input, not a single 2.1-s token. Candidate counts must use full-window exclusion. The current recording's long uninterrupted EEG interval can hold multiple disjoint 16-frame windows geometrically; this does not clear timing gate B or constitute a valid retrieval experiment.

## SwiFT

Official [SwiFT repository](https://github.com/Transconnectome/SwiFT/tree/0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c), inspected commit `0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c`; paper: [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8313b1920ee9c78d846c5798c1ce48be-Abstract-Conference.html). The README documents `pretrained_models/contrastive_pretrained.ckpt` as contrastively pretrained over HCP, ABCD and UKB. The pinned Git tree reports a 52,998,337-byte object. A no-checkout clone unexpectedly fetched the checkpoint blob into its Git pack; the temporary clone was removed without opening, checking out or deserializing the checkpoint. The transfer encoding bytes were not isolated from the Git pack. The Git blob object ID is not a cryptographic checksum. A distinct checkpoint license/artifact redistribution grant and the checkpoint's exact embedded config remain unverified; source license alone is insufficient.

The sample configuration uses volumetric input `[B,C,96,96,96,20]`, 20 frames, embed dimension 36, window/patch configuration in the repository, and a spatiotemporal Swin hierarchy. The temporal patch size is one; 20 frames remain temporal tokens. The contrastive model includes an embedding head producing a normalized 128-D representation, while the encoder also emits spatial/temporal feature maps. A full-context representation must be named before use. Because shifted-window attention and later-stage full MSA are configurable, do not treat any local feature token as independent of other frames without auditing the exact checkpoint config and extraction layer.

At NATVIEW's 2.1-s TR, 20 consecutive frames represent 42 s of frame-bin support (39.9 s from first to last volume onset). Under the private event map and requiring every full 42-s support to fit inside one continuous EEG interval, 226 candidate starts and at most **13 disjoint windows across all intervals** are available before additional margins. The longest individual interval allows at most eight. This could support a small same-run retrieval candidate design in principle, unlike Brain-JEPA's long full context, but temporal coverage alone does not qualify the model input.

SwiFT's official preprocessing path expects a registered MNI-space volumetric input, a brain mask and training-matched normalization. The released NATVIEW volume is 3 mm, 61×73×61, with an `mni152.3mm` derivative suffix and source-supported MNI152-registration path; SwiFT/NeuralBench documentation describes 96³, 2-mm MNI152NLin6Asym data and input normalization differences. Resampling to that space would require exact reference-template provenance, mask, interpolation choice and explicit audit. Temporal interpolation cannot restore information absent from NATVIEW's 2.1-s sampling or make it equivalent to the checkpoint's pretraining TRs. This is a substantial, unverified conversion, not a native bridge.

The 96³×20 float32 input alone is 70,778,880 bytes (67.5 MiB) per sample; float16 halves the input buffer. This excludes model weights, intermediate activations, workspaces and feature caches. The four-dimensional first-stage patching creates many spatial-temporal tokens; actual peak GPU memory, latency and run cost require separately approved profiling. SwiFT is not yet shown to be a faster or more resource-efficient path than an ROI encoder.

NeuralBench's [SwiFT adapter documentation](https://facebookresearch.github.io/neuroai/stable/neuralbench/models/swift.html) is a third-party adaptation. Its described HCP-style preprocessing/normalization and conversion requirements are not the official NATVIEW pathway and cannot be used to claim native compatibility.

## BrainLM (deferred)

The pinned BrainLM contract remains the 424-region AAL input with released-checkpoint context settings distinct from repository defaults. At NATVIEW TR 2.1 s, 200 consecutive samples cover 420 s by frame bins (417.9 s onset span), exceeding the 358.168-s continuous EEG interval. Upsampling to 1 Hz does not restore missing temporal information. BrainLM adds a different atlas/coordinate bridge and license review; it does not solve the current timing or spatial issue, so remains deferred.

## Candidate comparison and decision

| Candidate | Spatial bridge | Context/support on current continuous segment | Retrieval candidates before margins | Practical role |
|---|---|---:|---:|---|
| Brain-JEPA | 450 ordered Schaefer/Tian regions; transform and atlas still conditional | 336 s bins at 2.1 s; one disjoint full context fits | 1 maximum disjoint context | Lower-dimensional single-forward smoke after exact atlas/space approval; not a same-run full-context retrieval test |
| SwiFT | 96³ 2-mm MNI reference, mask and model-matched normalization; substantial unverified resampling | 42 s bins at 2.1 s | At most 13 disjoint contexts across the recording's separate continuous intervals (8 in longest interval) | Shorter-context candidate if spatial/preprocessing bridge is justified and checkpoint config/license are resolved; no inference/resource advantage established |
| BrainLM | 424 ordered AAL regions and spatial coordinates | 420 s bins at 2.1 s | 0 | Deferred; longer context and separate spatial bridge |

**Decision:** retain Brain-JEPA as the first independent fMRI anchor candidate for a minimal representation smoke because it avoids dense volumetric model activations and its temporal subsampling is near NATVIEW's TR. This does not support a multi-candidate retrieval test. Keep SwiFT as a conditional shorter-context option, not a selected default: its potential 13 disjoint windows across the full run address candidate count in principle, but it requires a sizeable, unverified spatial resampling/normalization bridge and has no measured resource advantage. If retrieval is essential to the RQ2 diagnostic, later work must independently validate a SwiFT-style pipeline or expand participants/runs; each requires separate authorization. Do not loosen overlap controls to manufacture candidates.

## Source/registration timeline caveat

The original NATVIEW preprocessing paper reports five discarded initial fMRI volumes. The official CCS function-processing script accepts `ndvols` and drops that many volumes; its standard-space script uses an MNI152 template reference and outputs the `.mni152.${res_std}mm` suffix. The exact run-specific command/log is absent from the 17-file allowlist. The 288 original EEG `urevent` R128 markers have 2.1-s spacing and match the 288 retained BOLD volumes ordinally; do not subtract five from that matched sequence. Any future window must avoid EEG boundary gaps, including the gap-containing trigger ordinals 0 and 201, unless a separately justified input construction is approved.

No signal, atlas, template or spatial-transformation payload was acquired, and no atlas extraction, preprocessing, inference, alignment, GPU profiling or training occurred during MM-2D. The temporary SwiFT source clone inadvertently fetched its checkpoint Git blob; this deviation and its cleanup are documented in `MM_2D_VERIFICATION_REPORT.md`.

## MM-2G verified SwiFT support update (2026-12-14)

The pinned contrastive checkpoint's actual input is `[B,1,96,96,96,20]` and its official backbone output is `[B,288,2,2,2,20]`. With NATVIEW TR 2.1 s, the input covers 42 s of volume bins and 39.9 s from first to last volume onset. The last-stage full-MSA setting makes these output tokens context-dependent over the full 20-frame window; they are not independent 2.1-s local observations. Six same-run nonoverlapping smoke windows were processed only for technical throughput and output validity. No retrieval or cross-modal scores were computed.

For a later temporal evaluation, treat each feature as supported by its complete 20-frame context and use fixed candidates with no overlapping support plus prespecified physiological/filter margins. The current run's 288-volume extent does not resolve the event-to-volume time origin or dummy-volume convention, so no paired EEG–fMRI window is yet approved. The whole-run spatial normalization used for the smoke test also sees the full run distribution; a later temporal split must explicitly authorize this transductive statistic or fit/freeze it on its permitted calibration interval.

The measured batch-one path is computationally feasible for development, but batch two did not meet the frozen parity tolerance and remains unqualified. See `../audits/MM_2G_VERIFICATION_REPORT.md`; the smoke-test timings are not publication-grade throughput evidence.
