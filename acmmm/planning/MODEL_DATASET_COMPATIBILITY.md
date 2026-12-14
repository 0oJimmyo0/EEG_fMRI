# Foundation-model and dataset compatibility

## MM-2R simultaneous-recording update (source/metadata only)

No model has been run on NATVIEW; labels below are source-level pathways, not verified native inference.

| Dataset and model | Current classification | Evidence and remaining requirements |
|---|---|---|
| NATVIEW Inscapes processed EEG → CBraMod | CONDITIONAL NATIVE PATH | Individual processed `.set` plus BIDS metadata is available by official row-filtered object manifests. Must inspect continuity, exact channel order/units/reference, sampling/resampling history and scanner artifact-removal provenance after access approval; then apply only an approved official model processor. |
| NATVIEW Inscapes processed EEG → LaBraM | CONDITIONAL NATIVE PATH | Same data gates, plus official LaBraM unit/filter/reference/channel mapping and 200-Hz temporal context contract. No historical feature cache is reusable by assumption. |
| NATVIEW Inscapes volumetric BOLD → Brain-JEPA | REQUIRES SUBSTANTIAL VERIFIED PROCESSING; CANDIDATE ONLY | Official MNI152 3-mm preprocessed BOLD candidate and Schaefer-400 TSV are listed. Brain-JEPA requires 50 Tian-S3 subcortical plus 400 Schaefer cortical signals, exact order/coordinates or mapping, source-compatible normalization and 160-frame sequence semantics. The listed products do not provide the 450 vector directly. A 600-s run supports only one nonoverlapping 160-frame context at the documented 2.1-s TR. |
| NATVIEW Inscapes volumetric BOLD → BrainLM | NON-NATIVE ADAPTATION REQUIRED / POOR FIT | Official released checkpoint config is 424 AAL-424 regions ordered by Y-coordinate × 200 frames with temporal patch 20; NATVIEW product is MNI152 3-mm with no AAL-424 file in the candidate allowlist, and 2.1-s sampling differs materially from the model's ~1-Hz pretraining. Code/model license is CC BY-NC-ND 4.0; check intended adaptation rights. Do not upsample/interpolate and call native. |
| NATVIEW Inscapes volumetric BOLD → Brain-OF | UNVERIFIED | Requires model-specific ROI extraction/order, normalization and temporal contract; exact public checkpoint and pretraining compatibility remain open. |
| NATVIEW Inscapes volumetric BOLD → UBM | BLOCKED / NO DOCUMENTED NATIVE PATH | The currently listed NATVIEW product is not verified fs_LR 91,282 grayordinate CIFTI in UBM order; converting from volumetric MNI space requires a documented surface/grayordinate route and timing validation. |
| CineBrain CIFTI → UBM | UNVERIFIED | Separate advertised CIFTI product; axes/order, TR, license and run correspondence remain unverified. |

Official model source revisions: Brain-JEPA `b1dfa93eb331d1e70476446b06fc8a1ac3c92345`; BrainLM `eded39c86c27e03f5ead1d6a14311e92d1305e5e`; NATVIEW preprocessing source `a7ac63d526e13817e1031e8a910cc58b46a18ae7`. The BrainLM public checkpoint list and license are metadata findings only; no checkpoint bytes were acquired. See `NATIVE_FMRI_TEMPORAL_CONTRACT.md` and `NATVIEW_ACQUISITION_CONTRACT.md`.

## MM-2D update: inspected NATVIEW recording and SwiFT alternative

| Dataset and model | MM-2D classification | Evidence / remaining bridge |
|---|---|---|
| NATVIEW EEG → CBraMod | CONDITIONAL NATIVE PATH | Actual 60-channel, 250-Hz, average-referenced data; 288 original scanner markers, 286 retained sample-linked markers, 358.168-s longest continuous interval. Future route needs official anti-aliased resampling to 200 Hz, units converted once (MNE volts vs provider µV), exact pretrained channel-order/layout and boundary-aware segmentation. No checkpoint or inference. |
| NATVIEW BOLD → Brain-JEPA | CONDITIONAL SPATIAL/TIMING PATH; NOT NATIVE VERIFIED | CCS source plus exact `.mni152.3mm` derivative naming support MNI152 3-mm transform lineage, but NIfTI q/sform codes are scanner-anatomical and no run-specific warp log/template overlay exists. Requires exact ordered Tian-S3-50 + Schaefer-400 atlas extraction and Brain-JEPA gradient map. The retained-volume trigger sequence maps 288 events to 288 volumes; exact per-run dummy-volume count remains undocumented. One 160-frame context can fit; not multiple disjoint full contexts. |
| NATVIEW BOLD → SwiFT | SUBSTANTIAL UNVERIFIED VOLUMETRIC CONVERSION | Official source contains contrastive checkpoint path (52,998,337-byte Git object at pinned revision) and uses 96³×20 volumetric input. The no-checkout clone unexpectedly fetched the checkpoint blob into its Git pack; its disposable clone was removed without opening/deserializing the payload. Public repository license is Apache-2.0. NATVIEW requires exact template/mask, resampling from 3-mm MNI grid to model's 2-mm/96³ contract, and training-matched normalization. Private timing-map arithmetic yields at most 13 nonoverlapping 20-frame windows across the ten separate EEG intervals (eight in the longest interval), before margins. No native bridge or cost advantage is established. |
| NATVIEW BOLD → BrainLM | NOT A DROP-IN; DEFERRED | AAL-424 spatial bridge and 200-frame context remain; 2.1-s data imply 420-s bin support, too long for the longest continuous EEG segment. |
| NATVIEW BOLD → Brain-OF / UBM | CONDITIONAL / BLOCKED | Existing spatial pathways remain as previously documented; neither provides a simpler independent fMRI anchor for this volume. |

Timing details and correction of the prior longest-segment estimate are in `RECORDING_TIMING_CONTRACT.md` and `NATIVE_RECORDING_INSPECTION.md`. No native inference or alignment has occurred.

## v2 simultaneous-data status

The following older tables preserve the semantic/NeuroSync dataset screen. They do not establish compatibility for a simultaneous physiological dataset.

| Candidate pairing | Status | Required verification before claiming compatibility |
|---|---|---|
| CineBrain continuous EEG → LaBraM | UNVERIFIED; potential compatibility after official preprocessing | Exact released continuous products, units, montage/coordinates, sampling, artifact state, boundaries and native context. |
| CineBrain continuous EEG → CBraMod | UNVERIFIED; potential compatibility after source-verified conversion | Channel order, sampling, patch/window contract, model-supported context and official preprocessing. |
| CineBrain fMRI/CIFTI → Brain-JEPA | REQUIRES SUBSTANTIAL UNVERIFIED CONVERSION | Brain-JEPA expects 450 ordered Schaefer-400/Tian III-50 ROI series with its temporal/normalization contract. CineBrain CIFTI axis/header/crosswalk not verified; arbitrary vectors are not acceptable. |
| CineBrain fMRI/CIFTI → Brain-OF | UNVERIFIED | Released checkpoint processor, spatial/temporal contract, and pretraining exposure. |
| CineBrain fMRI/CIFTI → UBM | REQUIRES VERIFIED STANDARD PROCESSING; currently UNVERIFIED | UBM documentation calls for 91,282 fs_LR grayordinates, 1-Hz sampling and 16-s windows; actual file axis/order, preprocessing and model variant must match. |
| NATVIEW continuous EEG → LaBraM/CBraMod | UNVERIFIED; likely requires verified preprocessing | Exact sharing runs, marker provenance, units, montage, artifact status and native context. |
| NATVIEW fMRI → Brain-JEPA/Brain-OF/UBM | UNVERIFIED; likely requires standard spatial processing | Exact derivative, ROI/grayordinate order, TR, normalization/confounds and simultaneously overlapping run. |
| BrainFLORA/THINGS fMRI response vectors → independent fMRI foundation model | NOT NATIVE COMPATIBLE on the verified released product | F1 audit identifies selected visual beta-response vectors, not continuous ROI/CIFTI series. Keep task-specific unless original signal route and defensible conversion are separately qualified. |
| BrainFLORA/THINGS EEG epochs → LaBraM/CBraMod | UNVERIFIED; original acquisition/reprocessing likely required | Released epochs do not establish native context. Do not concatenate unrelated trials to satisfy a window. |

No model import, signal, checkpoint or inference was used to establish these labels. Proceed only through a separately approved MM-2 audit.

## v2 simultaneous-data status

The tables below preserve the earlier semantic/NeuroSync dataset screen. They are not evidence that a selected simultaneous dataset has passed native inference. For the v2 direction, the current source-level screen is:

| Candidate pairing | Status | Required verification before any compatibility claim |
|---|---|---|
| CineBrain continuous EEG → LaBraM | UNVERIFIED; potential compatibility after official preprocessing | Exact released continuous products, units, montage/coordinates, sampling, artifact state, boundaries and native temporal context. |
| CineBrain continuous EEG → CBraMod | UNVERIFIED; potential compatibility after source-verified conversion | Channel order, sampling, patch/window contract, model-supported context and official preprocessing. |
| CineBrain fMRI/CIFTI → Brain-JEPA | REQUIRES SUBSTANTIAL UNVERIFIED CONVERSION | Brain-JEPA expects 450 ordered Schaefer-400/Tian III-50 ROI series with its temporal/normalization contract. CineBrain CIFTI axis/header/crosswalk not verified; arbitrary voxel/ROI vectors are not acceptable. |
| CineBrain fMRI/CIFTI → Brain-OF | UNVERIFIED | Released checkpoint processor, exact spatial and temporal contract, and checkpoint training exposure. |
| CineBrain fMRI/CIFTI → UBM | REQUIRES VERIFIED STANDARD PROCESSING; currently unverified | UBM source documents 91,282 fs_LR grayordinates, 1-Hz temporal sampling and 16-s windows; actual CIFTI ordering, processing pipeline and exact released model must match. |
| NATVIEW continuous EEG → LaBraM/CBraMod | UNVERIFIED; likely requires verified preprocessing | Exact shareable runs, marker provenance, units, montage, artifact-cleaned/raw status and native context. |
| NATVIEW fMRI → Brain-JEPA/Brain-OF/UBM | UNVERIFIED; likely requires standard spatial processing | Exact derivative, ROI/grayordinate order, TR, normalization, confounds and simultaneously overlapping run. |
| BrainFLORA/THINGS fMRI response vectors → independent fMRI foundation model | NOT NATIVE COMPATIBLE on the verified released product | F1 audit identifies selected visual beta-response vectors, not continuous ROI/CIFTI time series. Preserve as task-specific semantic retrieval only unless original acquisition and defensible conversion are separately qualified. |
| BrainFLORA/THINGS EEG epochs → LaBraM/CBraMod | UNVERIFIED; original acquisition/reprocessing likely required | Released epochs do not establish native context. Do not concatenate unrelated trials to satisfy a model window. |

No model import, signal, checkpoint or inference was used to establish these labels. Proceed only through a separately approved MM-2 native-input audit.

**Interpretation:** Documentation compatibility is not inference validation. No model was imported, weights downloaded or inference run for MM-1.1. Source revisions are pinned only where the project had already recorded them in the inspected baseline files; public-web checks of other repositories used their official default-branch documentation, not an immutable source checkout. Those rows remain partial until commit hashes and source blobs are captured.

| Model | Official source and documented native input | Dataset fit under public metadata | Classification / unresolved requirements |
|---|---|---|---|
| **LaBraM** | Official `935963004/LaBraM`, ICLR 2024; project audit records upstream revision `c431221e6cfd23dbfa9950e0180682fb322b0548`. Base checkpoint is public. Source patch embed uses 200 samples (1 s) and 200-d embeddings; project baseline records 200 Hz, 16-s windows, 26 channels, µV with signal divided by 100, and 10–20 channel vocabulary. Official released source code is MIT; checkpoint license/variant must be rechecked at acquisition. | ds003768/ds006040/ds007216 and other 5 kHz cohorts need a verified artifact-correction → reference/montage mapping → resampling path. NeuroBOLT has 26 channels and 200-Hz windows in its published recipe, but it is a task-baseline input path rather than a generic shared embedding benchmark. | **COMPATIBLE AFTER STANDARD PROCESSING** for compatible scalp montage and 16 s windows. Need per-dataset exact channel-name mapping/positions and artifact provenance. Do not assume old feature caches match official weights; project F0.1 reports historical cache mismatch for one context cache and labels Stage-D provenance unresolved. |
| **CBraMod** | Official `wjq-learning/CBraMod`, ICLR 2025; project audit records revision `b9e961003214326972c567eff390e75b0287e32a` and checkpoint SHA `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`. Paper pretraining uses TUEG, 200-Hz EEG, 30-s segments and 1-s patches; official code/checkpoint license details are recorded in local audit docs as MIT/Apache-2.0 respectively, but confirm at download. | 5-kHz MR EEG needs artifact and channel harmonization plus model-specific window/channel formatting. ds003768 and other 32–64 channel candidates need explicit channel selection/order. | **COMPATIBLE AFTER STANDARD PROCESSING**, with source-level input checks required. Do not call a 16-s adapted input “native” without checking the official model’s exact shape/config and original released processor. |
| **UBM EEG** | Official `facebookresearch/universal-brain`; public v0.1 xtiny/tiny/small/base weights; code MIT, weights CC BY-NC 4.0. README documents 200 Hz, 0.1–75 Hz bandpass, 50/60-Hz notches, per-channel robust scaling clipped at ±20, 8-s windows, 0.5-s/channel tokens, MNI305 channel positions in metres. README notes v0.1 uses only a subset of the paper’s pretraining studies. | Simultaneous OpenNeuro EEG can potentially be standardized after MR artifact correction, consistent reference/channel labels and electrode coordinates. CineBrain (64 channels, 1 kHz) and ds006040 (64-channel cap) are plausible. Any channel coordinate transformation to UBM’s expected frame and filtering conventions remains to be verified. | **COMPATIBLE AFTER STANDARD PROCESSING** by documentation. No current dataset has verified native UBM EEG inference. Unknown checkpoint-specific training overlap. |
| **UBM fMRI** | Same official UBM release. README requires 1-Hz detrended, z-scored fMRI on 91k fs_LR CIFTI grayordinates in standard order; 16-s model windows offset by five seconds after the stimulus window; 2-s tokens correspond to Glasser parcels/subcortex. | CineBrain advertises CIFTI derivatives, but axis/grayordinate order and current file access were not inspected. Other candidate fMRIPrep MNI-volume sources need surface projection and standard-order fs_LR conversion; arbitrary ROIs do not satisfy the input. | CineBrain: **UNVERIFIED** until native CIFTI axes are checked. Most OpenNeuro candidates: **REQUIRES SUBSTANTIAL CONVERSION** from volumetric BOLD; UBM eligibility is not established from ROI data. No claim of successful native inference. |
| **Brain-JEPA** | Official `Eric-LRL/Brain-JEPA`, NeurIPS 2024. Repository says data use 450 ROIs (50 Tian Scale III subcortical + 400 Schaefer cortical); public pretrained and example fine-tuned checkpoints are linked through Drive. Source repository README does not state a license. Public benchmark adaptation uses 450×160 sample inputs and model-specific cortical ordering/global normalization; the source code and full weights were not independently pinned here. | Requires exact Schaefer/Tian ROI definitions, order, gradients/positional inputs, standardization and sequence context. NeuroSync’s Brain-JEPA frozen representation uses a long context `[s−128,s+192)` seconds for a 32-s patch, so its feature can encode far more than one retrieval interval. | **REQUIRES SUBSTANTIAL CONVERSION** for generic ROI products; **UNVERIFIED** for dataset-level native fit. License and weight-file identity are blockers to a reproducible use. |
| **BrainLM** | Official paper/source describe 424 AAL-424 parcels ordered by y-coordinate and 200 time points; pretraining uses HCP-like TR around 0.72–0.735 s. Public benchmark adapts ROI-order/scaling from released code with a 32-s target patch but a very long context. | NeuroSync provides a 424-ROI atlas option, but source TRs (1.28–2.1 s) differ materially from training data. Atlas mapping, temporal-context semantics, weights and licensing must be pinned. | **REQUIRES SUBSTANTIAL CONVERSION**; otherwise **UNVERIFIED**. ROI count alone is not compatibility. |
| **Brain-OF** | Official `HanningGuo/BrainOF`, NeurIPS 2026; official code Apache-2.0, weights CC BY-NC 4.0. Public Base/Large/Huge checkpoints listed. Model uses 64-sample channel/ROI patches and ARNESS to 128 latent tokens; its official docs accept variable channel/ROI counts. Benchmark extractor uses fMRI 246 Brainnetome ROIs × 64, per-ROI z-score and pooled representation. README environment (Python 3.14/PyTorch 2.10/CUDA 13) is not the existing project environment. | EEG source can be represented as channels×samples after exact preprocessing; fMRI should follow official preprocessing/ROI order rather than arbitrary ROI vectors. NeuroSync reports a long context for Brain-OF fMRI too. The 37-dataset pretraining list includes LEMON and various common cohorts; overlap with each paired participant is unknown. | **COMPATIBLE AFTER STANDARD PROCESSING** at documentation level; exact processor/weights/checkpoint overlap and a 48-GB inference smoke remain unverified. |

## Compatibility-by-dataset (planning classification)

| Dataset | LaBraM | CBraMod | UBM EEG | UBM fMRI | Brain-JEPA | BrainLM | Brain-OF |
|---|---|---|---|---|---|---|---|
| ds003768 | COMPATIBLE AFTER STANDARD PROCESSING | COMPATIBLE AFTER STANDARD PROCESSING | COMPATIBLE AFTER STANDARD PROCESSING | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION | COMPATIBLE AFTER STANDARD PROCESSING |
| ds006040 | COMPATIBLE AFTER STANDARD PROCESSING | COMPATIBLE AFTER STANDARD PROCESSING | COMPATIBLE AFTER STANDARD PROCESSING | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION | COMPATIBLE AFTER STANDARD PROCESSING |
| ds007216 | COMPATIBLE AFTER STANDARD PROCESSING | COMPATIBLE AFTER STANDARD PROCESSING | COMPATIBLE AFTER STANDARD PROCESSING | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION | COMPATIBLE AFTER STANDARD PROCESSING |
| ds002739 | COMPATIBLE AFTER STANDARD PROCESSING | COMPATIBLE AFTER STANDARD PROCESSING | COMPATIBLE AFTER STANDARD PROCESSING | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION | COMPATIBLE AFTER STANDARD PROCESSING |
| ds002725 | COMPATIBLE AFTER STANDARD PROCESSING | COMPATIBLE AFTER STANDARD PROCESSING | COMPATIBLE AFTER STANDARD PROCESSING | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION | COMPATIBLE AFTER STANDARD PROCESSING |
| NATVIEW | COMPATIBLE AFTER STANDARD PROCESSING | COMPATIBLE AFTER STANDARD PROCESSING | COMPATIBLE AFTER STANDARD PROCESSING | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION | COMPATIBLE AFTER STANDARD PROCESSING |
| NeuroBOLT released derivatives | COMPATIBLE AFTER STANDARD PROCESSING | REQUIRES SUBSTANTIAL CONVERSION (input/window differs) | COMPATIBLE AFTER STANDARD PROCESSING | INCOMPATIBLE from the released 64+2 ROI series alone | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION |
| CineBrain | COMPATIBLE AFTER STANDARD PROCESSING | COMPATIBLE AFTER STANDARD PROCESSING | COMPATIBLE AFTER STANDARD PROCESSING | UNVERIFIED (CIFTI route advertised; axes unverified) | REQUIRES SUBSTANTIAL CONVERSION | REQUIRES SUBSTANTIAL CONVERSION | COMPATIBLE AFTER STANDARD PROCESSING |

These are documentation screens. **COMPATIBLE AFTER STANDARD PROCESSING** means the modalities could plausibly be converted to the documented model input; it does not mean the conversion has been implemented or validated. For every row, checkpoint pretraining membership remains **UNKNOWN PRETRAINING OVERLAP** unless an exact study manifest proves otherwise.

## MM-2A source-only refinement (2026-12-13)

The earlier broad screen is superseded for CineBrain/NATVIEW by the following more conservative source-contract status. No native inference was performed.

| Dataset | CBraMod | LaBraM | Brain-JEPA | Brain-OF | UBM EEG | UBM fMRI |
|---|---|---|---|---|---|---|
| CineBrain release | CONDITIONAL NATIVE PATH; continuous 200-Hz-compatible input unverified | CONDITIONAL NATIVE PATH; paper band/filter differs from LaBraM contract | BLOCKED/UNVERIFIED: exact 450 ROI extraction/order and TR semantics absent | NON-NATIVE ADAPTATION REQUIRED pending verified ROI product | CONDITIONAL NATIVE PATH; continuous 8-s windows/channel positions unverified | BLOCKED pending CIFTI manifest, license, fs_LR axes/order and TR verification |
| NATVIEW/NEMAR | CONDITIONAL; exact derivative continuity/reference/channel mapping unverified | CONDITIONAL; same plus source preprocessing compatibility | BLOCKED/UNVERIFIED: atlas mapping/order and temporal semantics absent | NON-NATIVE ADAPTATION REQUIRED pending explicit ROI route | CONDITIONAL; electrode positions and continuous input route unverified | BLOCKED: standard fs_LR 91k derivative not established |

These labels mean source-level route plausibility only. None is `NATIVE VERIFIED`; that status requires an independently authorized and audited forward pass on verified data. CineBrain's provider archive segmentation and NATVIEW's catalog metadata do not establish physical-time continuity. Brain-JEPA's 450 ROI count is necessary but not sufficient; ROI definitions, order, gradients and temporal sampling must match. UBM CIFTI dimensionality alone is insufficient without brain-model axis/order identity.

## MM-2F targeted update (2026-12-14)

| Product | Model | Current MM-2F state | Required next check |
|---|---|---|---|
| Existing NATVIEW BOLD NIfTI | Brain-JEPA original | **SPATIAL INPUT UNDER QUALIFICATION; INFERENCE BLOCKED** | Verify CCS reference identity, then exact 450 ROI definitions/order/occupancy. Checkpoint and gradient-map terms, integrity, and original normalization remain unresolved. |
| Existing NATVIEW BOLD NIfTI | Brain-JEPA Meta short-context wrapper | **ADAPTED INPUT PATH, NOT EXECUTED** | Same spatial/asset blockers; compare original/adapted source before any shorter-context inference. |
| Existing NATVIEW BOLD NIfTI | CBraMod/LaBraM | **INCOMPATIBLE MODALITY** | EEG encoders are not fMRI encoders. |
| Existing NATVIEW EEG | CBraMod | **FROZEN PRIOR TECHNICAL RESULT** | Do not rerun in MM-2F. Prior pass used documented project-specific input adaptation, not complete original-preprocessing equivalence. |
| NATVIEW EEG–BOLD pair | Any pair | **GATE B BLOCKED** | No cross-modal calculation until run-specific dummy-volume/time-origin convention is resolved. |

The exact nine public spatial products are listed in `MM_2F_FMRI_ASSET_MANIFEST.md`; no asset payload has been reported acquired yet. The nine-object allowlist does not include the Brain-JEPA checkpoint, gradient mapping CSV, or population normalization statistics.

## MM-2F actual outcome (2026-12-14; supersedes the earlier MM-2F placeholder rows)

| Product | Model | Updated classification | Evidence and limit |
|---|---|---|---|
| Existing NATVIEW processed EEG | CBraMod | **RELEASED-CODE FROZEN INFERENCE VERIFIED WITH PROJECT-SPECIFIC INPUT ADAPTATION** | Prior one-batch result is frozen; no rerun in this MM-2F stage. |
| Existing NATVIEW BOLD after pinned template transform and ordered atlas extraction | Brain-JEPA | **SPATIAL ROI INPUT PREPARED; MODEL FORWARD BLOCKED** | Private `[450,288]` float32 array, Tian-first then Schaefer order, all 450 finite/nonconstant rows and exact float32 independent replay. The source-supported transform/atlas pipeline is a spatial adaptation. Author checkpoint and gradient map use terms and original population normalization are unresolved; no weights were loaded. |
| Existing NATVIEW BOLD | Meta short-context Brain-JEPA wrapper | **SOURCE-BACKED ADAPTATION; MODEL FORWARD BLOCKED** | Meta accepts variable `N` but pads to a multiple of 16 and uses global context; it does not clear checkpoint rights or original normalization barriers. |
| Existing NATVIEW BOLD | SwiFT | **CONDITIONAL FALLBACK; NOT EXECUTED** | Still requires the 2-mm volumetric input, appropriate normalization/mask and checkpoint-use review. The spatially qualified ROI pathway reduces the immediate need to expand model registry. |
| NATVIEW EEG–BOLD recording | CBraMod + Brain-JEPA | **GATE B BLOCKED** | Run-specific dummy-volume/physical-time convention remains unresolved. No cross-modal metric was calculated. |

The exact nine public spatial assets have been acquired and independently checked against their frozen manifest sizes and private local SHA-256 receipt. The frozen JSON manifest is retained unchanged because its digest is part of the acquisition receipt. It does not include the checkpoint, gradient CSV or normalization statistics. The one-run output remains a technical-development sample and must not be described as untouched confirmation.

## Staged source checks before later inference authorization

1. Pin official Git commit, README blob, checkpoint version/hash, license and input processor for each selected encoder.
2. From metadata only, create a BIDS/run/derivative inventory; verify source EEG reference/units/channel names, MR gradient/BCG state, scanner events, BOLD TR, surface/volume axes, atlas labels/order and censoring files.
3. Write a model-by-model written input contract. For UBM fMRI require matching CIFTI axes and standard 91k ordering; do not use arbitrary ROI series as a proxy.
4. Only after plan review, seek authorization for a tiny permitted smoke input and record output shape, finite values, device memory and exact source/checkpoint identity. No such test occurred in MM-1.1.
# MM-2B compatibility update

| Dataset product | Model | Updated status | Evidence / limitation |
|---|---|---|---|
| NATVIEW processed EEG from the single inspected run | CBraMod | **RELEASED-CODE INFERENCE VERIFIED WITH PROJECT ADAPTATION** | One deterministic boundary-contained, 19-channel, 30×200-sample input passed a strict frozen forward using the pre-existing checkpoint. The path performs one-time unit handling and 250→200-Hz resampling. NATVIEW's complete filter/reference processing equivalence to TUEG pretraining remains unresolved; not native-preprocessing fidelity or a downstream reproduction. |
| NATVIEW preprocessed BOLD NIfTI | Original Brain-JEPA | **BLOCKED** | MNI152 3-mm transform lineage is source-supported, but actual header codes are scanner-anatomical; exact template vintage/overlay and run warp unavailable. No ordered Tian-S3-50 + Schaefer-400 series or approved atlas products. |
| NATVIEW preprocessed BOLD NIfTI | Meta NeuralBench short-context Brain-JEPA | **SOURCE-BACKED ADAPTATION; INPUT BLOCKED** | Meta provides variable-length 450-ROI target-encoder wrapper. It changes context handling and uses mean padding; global attention still spans entire input. Same spatial, atlas, checkpoint-term and normalization blockers as original model. |
| NATVIEW preprocessed BOLD NIfTI | SwiFT | **CONDITIONAL / NOT SELECTED** | Needs exact 2-mm MNI 96³ reference, mask and trained normalization bridge; no measured runtime advantage. Do not broaden work until Brain-JEPA's smaller ROI path is resolved. |
| NATVIEW EEG–BOLD pair | CBraMod + any fMRI encoder | **GATE B BLOCKED** | Independent EEG qualification does not establish corresponding physical-time windows. The retained ordinal event map is source-consistent, but run-specific dummy-volume history is unresolved. No crossmodal similarity or retrieval was computed. |

## MM-2G update (2026-12-14): single-modality SwiFT result

| Dataset product | Model | Updated status | Evidence / limitation |
|---|---|---|---|
| Existing NATVIEW preprocessed BOLD, transformed to the approved 2-mm reference and prepared as 96³×20 windows | SwiFT contrastive backbone | **BATCH-ONE FROZEN INFERENCE VERIFIED WITH DOCUMENTED SPATIAL/INPUT ADAPTATION** | Pinned official source and exact checkpoint identity verified; strict loading and tensorwise equality passed for 165 required backbone tensors. One batch-one forward returned finite/nonconstant `[1,288,2,2,2,20]` float32 features and same-input repeat max-absolute difference 0. This is not native NATVIEW preprocessing equivalence or paper reproduction. Batch-two parity exceeded the prespecified tolerance and is unqualified. |
| NATVIEW EEG–fMRI matched observations | CBraMod + SwiFT | **GATE B BLOCKED** | The source-consistent 288 marker/volume ordinal sequence still lacks authoritative run-specific dummy-volume/time-origin history. No paired metric, similarity, lag selection, alignment or retrieval was run. |

The MM-2G decision supersedes the earlier MM-2D row that marked SwiFT “conditional/not selected” for independent technical development. It does not resolve Brain-JEPA's separate checkpoint/use and normalization limitations or establish SwiFT-native spatial preprocessing. Preserve the one-run participant as development-only.
