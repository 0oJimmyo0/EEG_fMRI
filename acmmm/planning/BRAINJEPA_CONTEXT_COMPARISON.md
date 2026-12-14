# Brain-JEPA original and shorter-context source comparison

**Status:** targeted public-source audit complete; no checkpoint, atlas, template, or transformation payload acquired; no fMRI inference.

## Pinned references

| Reference | Revision / artifact | Evidence inspected |
|---|---|---|
| [Original Brain-JEPA](https://github.com/Eric-LRL/Brain-JEPA/tree/b1dfa93eb331d1e70476446b06fc8a1ac3c92345) | `b1dfa93eb331d1e70476446b06fc8a1ac3c92345` | `src/models/vision_transformer.py` SHA-256 `95101ab92ef4a67e0b51270b5eba435f40a364fd7abf08e4beed476d8b34da46`; `src/datasets/hca_sex_datasets.py` `e44365837b809e91447340b545f4ec35272dd9a9b198aebe30cc0713a38c2b5d`; `src/datasets/ukbiobank_scale.py` `8c9410a4f28c36bff4d9a5acc0f1437caa2374f6d5d75eb4561cffec8bb588eb`; `configs/ukb_vitb_ep300.yaml`; `data/gradient_mapping_450.csv` Git blob SHA-1 `403ba2d6ad0d3d64fe6d40079a4e71f6549a329b`, 344,558 bytes. |
| [Meta NeuralBench adapter docs](https://facebookresearch.github.io/neuroai/stable/neuralbench/models/brainjepa.html) and [implementation](https://github.com/facebookresearch/neuroai/tree/feb4a95409e7e3510bfc09f9be607d40a1662d40) | `feb4a95409e7e3510bfc09f9be607d40a1662d40` (release 0.5.0) | `neuraltrain-repo/neuraltrain/models/brainjepa/model.py` SHA-256 `e84d80f9a9d5f0e0566c46c60ab4f05bd91d562bdae412bc1780f2f5cc80216f6`; loader SHA-256 `9872b6a9e05d484bec0bfe6085845d797a30bc3bef3bd48f0f267e05b37ed37c`; ViT SHA-256 `6ebb0b620d8649032ea1265d82d70236a50105451992360ff95e53bab96433fd`; `neuralbench-repo/neuralbench/models/brainjepa.yaml` SHA-256 `d265fedddfe9ad6af694be770145d83ec9c41f19a07f893dfe6d19ae4d8a7f58`. |

## Verified input and representation behavior

- Both paths use 450 ROI time series: Tian-S3-50 subcortical first, then Schaefer-400 cortical. The original dataset-level `[450,160]` series gets a channel axis; model input is `[B,1,450,T]` in the original source. Meta's wrapper accepts `[B,450,N]` and adds the singleton channel dimension.
- The original ViT uses temporal patches of 16 frames and the 160-frame configuration has ten temporal positions. The gradient mapping has 450 rows and 30 features. Original positional construction/repetition is tied to its configured patch grid; arbitrary shorter temporal inputs are not documented as the original pretrained protocol.
- Brain-JEPA uses global self-attention over the ROI-by-temporal-patch sequence. A token is not a local-time-only feature: its effective support includes the full input context for that forward.
- The Meta wrapper is an adaptation: it pads a non-multiple-of-16 series with each ROI's temporal mean, adds the input channel axis, and constructs/slices temporal positional embeddings for the resulting patch count. It loads the pretrained target encoder, not the JEPA predictor or training machinery. Its documentation says preprocessing includes 1-Hz parcel detrending/z-scoring for NeuralBench; the original model recipe instead describes population robust scaling, temporal sampling near `1/(3×0.735 s) ≈ 0.4535 Hz`, and 160-frame segments. One recording cannot reproduce the author population statistics; substituting per-recording statistics is an adaptation.
- At NATVIEW TR 2.1 s, 16 frames represent 33.6 s of frame-bin support (31.5 s onset-to-onset); 32 and 64 frames represent 67.2 and 134.4 s. These are physical durations only. They do not make a 2.1-s acquisition equivalent to 1-Hz sampling or the original ~0.4535-Hz pretraining sequence.

## What is not established

The original Brain-JEPA GitHub repository API reports no declared repository license and its root `LICENSE` path returns 404. The official README links to an author Google Drive folder but does not specify a checkpoint cryptographic hash or explicit checkpoint license. The Meta loader identifies the ep300 target-encoder artifact by Drive ID `1LL3gM-i5SLDWCFyvj71M3peLeU6V2qMR`, expected size 1,513,861,285 bytes, and checks byte size; it does not provide a provider-authenticated cryptographic digest. The Meta source code is MIT licensed, but that does not establish license terms for Brain-JEPA weights or atlas data. Do not acquire the checkpoint until its use terms, provenance, exact identity and storage authorization are confirmed.

The source `gradient_mapping_450.csv` has an exact path, Git blob identifier and byte size, but repository license is undeclared. The exact Tian-S3-50 and Schaefer-400 label volumes, coordinate space, resampling reference, ROI order and licenses required to extract NATVIEW signals have not been pinned to approved asset revisions. NATVIEW's source path supports MNI152 3-mm registration lineage, but its actual qform/sform codes are scanner-anatomical and its template vintage/run-specific transform are not verified. Therefore Brain-JEPA input construction remains blocked.

## Future verification, not current execution

If exact spatial and license dependencies are approved, first compare original and adapted implementations at matched 160-frame inputs, verifying shared checkpoint tensor loading, temporal and gradient positional tensors, token order, output axes and repeatability. Only after that check may a separate, explicitly adapted 16-frame technical forward be proposed. Padding sensitivity and temporal-context effects must be evaluated as distinct factors. No cross-modal score may select context length. A 16-frame technical forward is not retrieval and does not clear the synchronized timing gate.
