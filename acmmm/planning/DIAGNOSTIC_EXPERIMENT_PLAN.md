# RQ1/RQ2 diagnostic experiment plan — MM-3A execution record

**Status:** D0–D3 were executed under MM-3A for two technically eligible development roles. Results and limits are recorded in `../audits/MM_3A_SCIENTIFIC_DIAGNOSTIC_REPORT.md`. This original design remains preserved below as historical protocol input; it is superseded for execution by the frozen pre-score contract. The inspected NATVIEW participant is development data and cannot be described as untouched confirmation.

## Verified design inputs and limitations

- The source-consistent retained BOLD/EEG event sequence has 288 volume ordinals at TR 2.1 s. Two event times fall inside removed EEG intervals, so each analysis window must use only measured contiguous support and avoid the gap-contained ordinals (0 and 201). Exact run-specific dummy-volume provenance remains conditional.
- The longest uninterrupted EEG interval is 358.168 s. The processed BOLD has 288 frames. The 17-file acquisition did not include atlas/template payloads or a run-specific registration log.
- The derivative filename and pinned CCS registration code support MNI152 3-mm lineage, but the NIfTI qform/sform codes are scanner-anatomical. Do not extract atlas features until the spatial semantics and exact template grid are independently checked.
- CBraMod offers 1-s EEG patches at 200 Hz after a future verified anti-aliased 250→200-Hz conversion and channel-layout review. Brain-JEPA's candidate 160-frame context is 336 s in 2.1-s frame bins; the private time map permits 11 starts but at most one disjoint context. SwiFT's 20-frame context is 42 s in frame bins; 226 starts and at most 13 disjoint contexts across separate continuous intervals (eight in the longest segment) fit before margins, but its 96³/2-mm volumetric preprocessing bridge is unverified. No model is native-verified.

## RQ1 proposal: independently pretrained geometry

### Candidate experiment (only after future authorization)

| Item | Frozen proposal |
|---|---|
| Dataset/products | Same approved NATVIEW technical-development run, but only after spatial and clock contracts plus exact ROI/reference products are approved. This run is feasibility/development, not independent validation. |
| Models | Primary candidate CBraMod + Brain-JEPA; SwiFT is a conditional shorter-context alternative if its spatial conversion is independently justified. Exact checkpoints must be pinned before authorization. |
| Unit | One eligible matched physical-time interval, with full EEG and fMRI model support recorded. Do not use overlapping windows as independent units. |
| Primary outcomes | None frozen for this one-run feasibility test. A later multi-participant protocol must choose one bidirectional retrieval metric and calibrated geometry metric before results are seen. |
| Controls | Independent frozen representations; conventional EEG band-power and fMRI ROI controls; random-feature controls; same-run temporal block/circular-shift nulls preserving autocorrelation; nuisance-only controls. Candidate counts and negative exclusion must be identical. |
| Exposure | Calibration/selection pair counts for layer, lag, view or normalization selection are zero in a pure source-model smoke; any later selection exposure must be explicitly counted. |
| Stop | Stop if sample-to-volume identity, atlas order, spatial reference, model state or no-boundary support is unresolved. A finite forward output is only technical evidence. |

## RQ2 proposal: timing and effective temporal context

| Contrast | Verified factor | Fixed conditions and controls | Eligibility and stop condition |
|---|---|---|---|
| Retained-volume timestamp vs EEG marker | Sequence ordinal mapping; no five-marker subtraction | Same event map; preserve the two missing EEG samples; compare against source-recorded timing only | Per-run `ndvols` is unknown. Do not label exact whole-run origin verified; do not infer offset by signal similarity. |
| Brain-JEPA vs shorter-context SwiFT | 160 frames vs 20 frames, each in its own documented checkpoint configuration | Report input duration, training context, token scope, pooling, and physiology separately | Brain-JEPA fits at most one disjoint full context; SwiFT at most 13 disjoint 42-s contexts across all intervals (eight in the longest), before filter/edge margins. Stop if atlas/space conversion changes the scientific input contract. |
| Lag | Zero plus a source-supported acquisition/physiology lag only if independent records define it | Freeze sign convention and physical times; far-offset and block-shift nulls preserve dependence | No lag grid is approved yet. Calibration-only selection on future distinct development participants; do not optimize this single inspected run. |
| fMRI temporal weighting | Native sequence; uniform pooling; only later, a source-justified physiological weighting | Compare smoothness-matched nonphysiological kernels and equal support | Keep fixed samples and context. No HRF kernel can be chosen from this run's cross-modal score. |
| EEG preparation | Existing processed 250-Hz signal to CBraMod 200-Hz input | Anti-aliasing, unit scale once, exact channel identity/order; segment before filter/resample across gaps | Stop if checkpoint training montage or signal units are not verified. |
| Spatial pathway | Brain-JEPA ROI extraction vs candidate SwiFT volumetric path | Preserve exact template, atlas order, masks and preprocessing; no arbitrary ROI/voxel substitution | Requires separate exact allowlist for reference/atlas assets and reviewed CPU transformation. No extraction occurred here. |

## Candidate counting and retrieval validity

For a 160-frame Brain-JEPA input at TR 2.1 s, physical support is 336 s when counting 160 frame bins (333.9 s from first to last onset). The private map yields 11 possible starts but only one maximum disjoint context across the boundary-free intervals; a valid context can avoid the two gap-contained event ordinals. This is enough for a single-pair forward smoke, not retrieval.

For a 20-frame SwiFT input, the physical frame-bin support is 42 s (39.9 s onset span). The private event map yields 226 valid candidate starts and at most 13 disjoint full contexts across the ten separate EEG segments; at most eight lie in the single longest segment. Counts decrease with any predeclared filtering, resampling, lag, stimulus, or edge margin. Full-context SwiFT embeddings cannot be counted as local samples merely because the model returns a spatial token map. A retrieval protocol must treat every representation as depending on its complete 20-frame context unless the chosen source path proves otherwise.

The current recording therefore supports no multi-candidate full-context retrieval comparison with Brain-JEPA. SwiFT could provide a small candidate set after margins, but does not yet supply a valid native spatial path and the 13 disjoint windows are temporally clustered within one participant/run. Do not treat them as independent participants or weaken exclusion margins. A later publication-quality study likely needs additional authorized participants/runs and independent validation; propose each expansion against a specific validated claim and reviewer need.

## Non-execution statement

MM-2D performed no cross-modal similarity computation, lag search, retrieval construction, atlas extraction, model inference, GPU profiling, training or final evaluation. Any future experiment requires a separate stage authorization and a fresh verification receipt.

## MM-2B evidence update and source-backed Brain-JEPA context contrast

The one-recording CBraMod independent forward passed under the input adaptation documented in `../audits/MM_2B_EEG_VERIFICATION_REPORT.md`. This establishes neither cross-modal geometry nor synchronized alignment. Gate B remains blocked by the unresolved per-run dummy-volume history.

Original Brain-JEPA (160 frames) versus the Meta short-context adapter (16 frames) is a future fMRI-only technical/source contrast, not a cross-modal diagnostic. Before execution, hold fixed checkpoint, atlas, ROI order, spatial positions, input normalization (or label the explicit adaptation), and selected NATVIEW recording; compare original and adapted implementations first at 160 frames. Verify checkpoint tensors, temporal and gradient positional values, token order, outputs and repeatability. Only then consider the adapter's 16-frame path (33.6 s frame-bin support at TR=2.1 s). Since attention is global, candidate exclusion must use the full 16-frame support. Do not select the context by EEG–fMRI similarity. This source-backed adaptation is not a new method claim. The exact fMRI model, assets, terms and stopping conditions are in `MM_2B_FMRI_ASSET_MANIFEST.md` and `MM_2B_FMRI_EXECUTION_CONTRACT.md`.

## MM-2G update: qualified independent fMRI development output

The official SwiFT contrastive backbone now has one technically verified batch-one forward on the existing NATVIEW recording under the documented 3-mm-to-2-mm volumetric spatial/input adaptation. Its output remains globally context-dependent over each 20-frame window, and batch size two is unqualified because its comparison exceeded the frozen tolerance. This establishes neither cross-modal geometry nor any RQ1/RQ2 result. Use the output only as an independently qualified development feature if a later stage separately authorizes it.

Before the first scientific paired experiment, resolve Gate B's run-specific dummy-volume/time-origin convention; freeze one time mapping, candidate set, whole-run-versus-calibration normalization policy, overlap/exclusion margins, and participant-level split. Start with CBraMod, SwiFT, band-power and the verified 450-ROI representation as controls, but count windows only as repeated observations nested within the participant/run. The current one-run result cannot support inferential or publication-grade claims. Any additional participants, runs, independent confirmation data, backbones, or functional/multimedia outcomes must be proposed when the verified findings make a specific scientific or reviewer need apparent, with cost and bounded authorization.
