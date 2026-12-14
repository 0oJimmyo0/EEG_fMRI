# MM-2F independent fMRI inference contract

**Status:** fMRI inference BLOCKED pending checkpoint and gradient-map use terms; original normalization statistics are unavailable. Spatial/ROI work is separable and may proceed under the exact asset allowlist in `MM_2F_FMRI_ASSET_MANIFEST.md`. No checkpoint, gradient file or new signal has been acquired for this stage at the time of this contract.

## Gates

### Gate A — Independent fMRI representation

This gate does not require acquisition-start correspondence with EEG. It does require a valid fMRI spatial input, correctly ordered 450-region series, defensible temporal sampling/normalization, authorized checkpoint use, strict checkpoint identity/loading, valid model inputs and independently audited output. A Gate A pass is not an alignment result.

### Gate B — Synchronized alignment

Still blocked. The ordinal mapping of 288 original R128 markers to 288 retained BOLD volumes is source-consistent, but two events occur in removed EEG intervals and run-specific dummy-volume history remains unresolved. Do not calculate cross-modal similarity, retrieval, alignment or lag-selection metrics under this contract.

## Frozen source and model contract

- Original Brain-JEPA: `Eric-LRL/Brain-JEPA`, commit `b1dfa93eb331d1e70476446b06fc8a1ac3c92345`; inspect `src/models/vision_transformer.py`, `src/datasets/ukbiobank_scale.py`, `src/datasets/hca_sex_datasets.py`, `configs/ukb_vitb_ep300.yaml`, and `data/gradient_mapping_450.csv`.
- Meta NeuralBench adapter: `facebookresearch/neuroai`, commit `feb4a95409e7e3510bfc09f9be607d40a1662d40`; implementation `neuraltrain-repo/neuraltrain/models/brainjepa/{loader.py,model.py,vision_transformer.py}` and config `neuralbench-repo/neuralbench/models/brainjepa.yaml`.
- Original model input after the dataset loader adds the channel axis is `[B,1,450,160]`. The 450 ROI order is Tian S3 50 first, then Schaefer 400 with 17-network naming/order. The original ViT uses temporal patches of 16 and global self-attention across the flattened ROI-by-time tokens.
- At NATVIEW TR 2.1 s, 160 consecutive frames represent 336 seconds of frame-bin support (333.9 seconds from first to last onset). The run contains only one maximum disjoint 160-frame fMRI window, independent of the unresolved EEG timing.
- Meta's shorter context wrapper is an adaptation. Its documented route accepts ROI time series, pads to a multiple of 16, adjusts/slices temporal positions, and uses a different preprocessing configuration (1-Hz detrending/z-scoring). A 16-frame NATVIEW context is 33.6 seconds by frame bins (31.5 seconds onset span) and still has a full-window receptive field due to global attention. Do not call it native original-pretraining inference or local-token inference.

## Checkpoint and preprocessing blockers

The official Meta loader identifies `jepa-ep300.pth.tar` by Drive ID `1LL3gM-i5SLDWCFyvj71M3peLeU6V2qMR`, expected size 1,513,861,285 bytes, and loads the author model's `target_encoder` with `weights_only=True`; it verifies the byte size but supplies no provider-authenticated cryptographic digest. The original Brain-JEPA repository has no declared license. Official issue #18 asks whether academic use is permitted and remains open without a maintainer response as of 2026-12-14. Meta's MIT code license does not grant rights to the authors' weights. Do not download or deserialize the checkpoint until its use terms and identity are independently established.

The 344,558-byte `gradient_mapping_450.csv` has exact source revision and Git blob SHA-1 in the asset manifest, but its repository declares no license. It is excluded from the spatial allowlist and may not be acquired/used until terms are clarified. The original population-level `normalization_params_train.npz` has not been located; the existing one-run NATVIEW data cannot reproduce population normalization. Per-run normalization would be an adaptation, not a native reproduction.

Draft author inquiry (not sent): please confirm noncommercial academic use and restrictions for the checkpoint and gradient mapping; provide a provider-verifiable checkpoint digest and intended target-encoder key coverage; and identify/share the exact training normalization statistics and their terms. If a maintainer responds, update the asset manifest and obtain any exact allowlist revision/receipt required before acquisition.

## Conditional execution, only after all gates pass

1. Finish spatial identity QA and source-backed ROI extraction using the frozen nine-object spatial manifest. Independently verify all 450 labels, order, parcel occupancy, finite nonconstant values and the preserved 288-volume time axis.
2. Recover original normalization statistics and establish whether the NATVIEW temporal sampling follows the original ~2.205-s frame spacing. If not, freeze an explicitly labeled adaptation before model evaluation.
3. After permission, integrity and safe-loading gates pass, run a single batch-one original-context forward on a deterministic 160-frame fMRI-only interval. Verify checkpoint tensor identity, expected 450×10 temporal-spatial tokens, position tensors, finite/noncollapsed outputs, repeatability and resource use. Do not use EEG or downstream outcomes to choose the interval/context.
4. Only after the original-context implementation is verified, compare original and Meta adapter at a common supported context, then run one source-backed 16-frame technical test if parity/position checks pass. Keep checkpoint, atlas, labels, normalization and samples fixed; document the adapter's temporal-padding and preprocessing changes.

No step above is currently an executable authorization until the excluded checkpoint/gradient dependencies are resolved. The current aggregate A6000 ceiling is 0.5 hours, one GPU and batch one; stop if measured memory/runtime, identity, license, spatial QA, normalization or tests fail. Training is prohibited.

## Estimated compute

The original 160-frame input produces 450×10=4,500 tokens. The source's normal attention implementation forms a dense 12-head attention matrix; one fp32 `[12,4500,4500]` matrix is about 0.97 GB before Q/K/V, MLP and workspace. A single no-grad forward is plausibly feasible on one 48-GB A6000, but no measured fMRI profile exists. Profile batch one first after authorization; a 0.5-GPU-hour cap is a stop ceiling, not a promised runtime. The 16-frame adapter has 450 ROI×time-patch tokens but does not establish independent local temporal support.

## Stop and reporting rules

- If the checkpoint license remains unresolved, stop checkpoint download/inference; preserve spatial ROI work.
- If the gradient data terms remain unresolved, do not use the source gradient mapping; stop original Brain-JEPA inference.
- If population normalization remains unavailable, do not call the run native/pretraining-faithful; request a distinct, explicitly adaptation-scoped decision before using a substitute.
- If the input-space, ordered atlas, full label occupancy or loaded model state fails, stop dependent inference.
- Gate B remains blocked until authoritative run-specific dummy-volume/physical-time evidence is established. No alignment or retrieval is authorized here.
