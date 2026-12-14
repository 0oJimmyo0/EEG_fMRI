# MM-2B minimum native-input smoke proposal

**Status: NOT AUTHORIZED.** MM-2D supports a source-consistent retained-volume event map and MNI152 3-mm registration lineage, but no model is native-verified. A 52,998,337-byte SwiFT checkpoint blob was inadvertently fetched into a temporary source clone, not checked out/opened/deserialized; that clone was removed and the deviation is recorded in `MM_2D_VERIFICATION_REPORT.md`. No other weights, atlases, templates or model environments were acquired; no model forward was run.

## Candidate model pair

| Modality | Candidate and pinned source | Candidate artifact metadata | Current input status |
|---|---|---|---|
| EEG | CBraMod, official source `b9e961003214326972c567eff390e75b0287e32a`, model `models/cbramod.py` | Author-linked HF `weighting666/CBraMod/pretrained_weights.pth`; provider metadata lists 19,775,842 bytes and SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`; model card reports Apache-2.0. File not downloaded. Exact pretrained channel contract still must be reconciled with the 60-channel NATVIEW montage. | Conditional: 200-Hz, 200-sample patches; anti-aliased 250→200-Hz resampling and one explicit volt-to-microvolt conversion if required; boundary-safe. |
| fMRI | Brain-JEPA, official source `b1dfa93eb331d1e70476446b06fc8a1ac3c92345` | Author Drive folder is linked from the repository. NeuralBench's maintained model docs identify `jepa-ep300.pth.tar`, Drive ID `1LL3gM-i5SLDWCFyvj71M3peLeU6V2qMR`, size 1,513,861,285 bytes, plus a 450-region gradient map. This is third-party artifact metadata; no provider checksum or explicit checkpoint license has been confirmed. File not downloaded. | Conditional: ordered 450-region (Tian-S3-50 then Schaefer-400) sequence, length 160; exact atlas/template, mapping, normalization and run-specific volume trimming remain unresolved. |

The checkpoint metadata above allow a bounded acquisition proposal but are not approval to obtain the files. Verify current provider identity, size, available hash, terms, and exact config before any later download. Treat serialized weights as untrusted executable input and load only in the reviewed isolated environment.

## Exact minimum forward test after blockers and separate approval

**Recording:** already acquired development recording only. Deterministically select the earliest 160-frame fMRI block contained in the longest verified continuous EEG interval, avoiding both gap-contained marker ordinals and preserving its full 2.1-s volume-bin support. The private timeline indicates a candidate within the first long segment; do not copy the participant identity or event rows into public records. The EEG window is centered on the corresponding fMRI context midpoint, with CBraMod's documented 30 one-second patches after the officially approved sampling/unit/channel mapping. This deliberately tests each model's documented native input path; it does not claim matched effective temporal support.

**Proposed sequence:**

1. Acquire only the exact two checkpoint objects and exact Schaefer-400/Tian-S3-50/gradient/template metadata needed, each under a separate explicit allowlist. Review model and artifact licenses first.
2. Build and independently audit the MNI152-to-atlas ROI extraction into 450 ordered traces; verify exact output order, spatial identity, finite values, normalization and 160-frame indexing. Do not repair source NIfTI headers in place.
3. Build one boundary-contained, anti-aliased 200-Hz EEG input from the corresponding physical-time interval; verify original-time/sample mapping, channel coordinates/order and one-time unit scaling.
4. Run exactly one batch-one CBraMod forward on the 30×200×60 candidate tensor after the channel contract is verified, and one Brain-JEPA forward on `[1,450,160]`. Capture loaded model-state fingerprints, input hashes, output semantics/shape, finiteness, noncollapse checks, peak GPU memory and runtime.
5. Stop. Do not compute cross-modal similarity, retrieval, lag, fit a mapping, train, tune, or inspect another participant/run.

If the official CBraMod pretrained layout cannot be matched without an undocumented channel adaptation, stop before EEG inference and request a revised model choice. If the exact Brain-JEPA gradient mapping or source-compatible atlas extraction is unavailable, stop before fMRI inference. A finite tensor or successful forward pass is a technical smoke only.

## Spatial and timing gates

- The NATVIEW CCS source and `.mni152.3mm` product naming support MNI152 3-mm transform lineage. The qform/sform code mismatch remains. Before ROI extraction, establish exact template-vintage affine/grid and correct header semantics in a derived copy if required; do not infer from dimensions or modify the original.
- The 288 original EEG `urevent` R128 events map ordinally to 288 BOLD volumes at 2.1-s spacing, including two event times inside removed EEG intervals. The 286 retained sample-linked events reconstruct original timing with <1e-9-s residual. The run-specific `ndvols` invocation is absent; the paper's five-volume removal is not grounds for subtracting five from this sequence.
- Keep scanner clock, BOLD acquisition support, EEG removed intervals and physiological hemodynamic delay distinct. No physiological lag was estimated.

## Resource request to prepare only

If exact atlas/template assets and checkpoint identity pass review, a later MM-2B request may propose at most **0.25 aggregate A6000 GPU-hours** for the two batch-one forwards, revised only from measured preflight evidence and separately approved. The spatial resampling/extraction is CPU work and requires a separately approved public asset allowlist. This is a planning cap, not current authorization. No further checkpoint, atlas/template payload, environment installation, GPU or Slurm use is authorized now.

## Current decision

The actual recording provides one disjoint long-context Brain-JEPA forward but not multi-candidate full-context retrieval. SwiFT's shorter 20-frame volumetric context has at most 13 disjoint windows across separate continuous intervals (eight in the longest), but NATVIEW→SwiFT requires a larger unverified 3-mm to 2-mm 96³ spatial and normalization bridge; it is not selected as the first anchor. Brain-JEPA remains the lower-dimensional minimal-forward candidate, conditional on an explicit atlas/reference/checkpoint authorization. The next work package should be narrowly scoped to public artifact/template identity metadata and exact atlas/reference allowlists, then a separate MM-2B request—not another dataset survey.
