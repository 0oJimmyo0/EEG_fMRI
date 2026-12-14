# MM-5 diagnostic proposal (not authorized)

This is a bounded future proposal for RQ1/RQ2. MM-0/MM-1 do not authorize sample acquisition or computation. Exact file manifests, checkpoints and metrics must be frozen only after MM-2 qualification and later approval.

## Shared design constraints

- Development: one verified CineBrain run from an eligible participant only after source/rights/timing qualification; confirmation: NATVIEW after a frozen analysis. Six CineBrain participants require exploratory framing and participant-level reporting; do not claim population adequacy.
- Candidate primary encoder pair: one native LaBraM or CBraMod EEG checkpoint and one native Brain-JEPA fMRI checkpoint. Brain-OF Base/UBM are conditional shared-backbone comparisons only after native processing and exposure audit. Exact checkpoint identities are not selected.
- Keep query interval, paired event/time, eligible participant/run set, effective support, candidate labels, negative exclusion, temporal boundaries and evaluation code identical across factors. Use participant/run grouping; never random-split overlapping windows.
- Paired exposures include lag, layer, view, hyperparameter and mapping selection. Split participants into calibration and evaluation before any selection; reuse identical calibration draws across methods.
- Primary proposal: participant-macro bidirectional same-run Recall@K at a predeclared fixed candidate count; exact K, lag sign, candidate exclusion and aggregation remain unfrozen until source and protocol review. Calibrated geometry and predictive error are secondary.
- Cost plan: CPU geometry/linear analysis first. Native embedding smoke later under MM-2's provisional <=10 A6000-hour envelope; no estimate for full training until throughput is measured. Diagnostic pilot allocation later proposed <=25 GPUh aggregate and needs explicit approval.

## RQ1: Is there useful cross-modal geometry?

| Test | Dataset/products | Model/source/checkpoint | Factor and fixed conditions | Primary outcome/control | Eligibility, pair exposure and stop |
|---|---|---|---|---|---|
| R1.1 frozen independent geometry | One source-verified simultaneous CineBrain run; continuous EEG and continuous native fMRI representation, exact timing | LaBraM/CBraMod + Brain-JEPA; exact checkpoints TBD | Frozen direct representations, selected native layer(s); no trained cross-modal map; fixed aligned windows and same participants | Calibrated local/global similarity plus bidirectional retrieval; random-init and conventional feature controls | Requires native input pipeline and pair manifest. Paired test examples are evaluation only; any calibration must be separately counted. Stop if one modality is not native-compatible or pairing provenance fails. |
| R1.2 shared vs independent | Same run/queries/candidates as R1.1 | Brain-OF Base or UBM only if both inputs supported; same independent pair | Shared-backbone representation vs independent pair; measure output dimensions/context and training exposure | Retrieval and geometry, not raw cross-coordinate cosine; within-modality/mean baseline | Same eligibility and no extra pair selection. Stop if shared model's processor/checkpoint/corpus is unresolved. |
| R1.3 calibrated geometry and nulls | Same frozen cache; CineBrain dev participants | Same source pins | Similarity calibration, neighborhood metric and directed prediction held fixed | Aristotelian-style calibrated geometry; random feature; within-run block/circular shifts preserving autocorrelation where valid; nuisance/stimulus-only control | Null construction must account for boundaries, autocorrelation and effective support. Stop if null invalidates score or information leakage exists. |

## RQ2: What explains temporal mismatch?

| Test | Data/model | Experimental factor | Fixed factors/outcome | Control | Pair and stop conditions |
|---|---|---|---|---|---|
| R2.1 lag | Same CineBrain query/run and native encoders | Zero lag, source-reported fixed lag, calibration-selected lag; exploratory grid later prespecified with sign convention | Same candidate sets, window and support; retrieval as primary, calibration-fitted lag only | Far-lag/time-shift controls; same calibration draw for all methods | Count every calibration pair. Stop if release has already shifted one modality or clock offset is unknown. |
| R2.2 nominal/effective support | Same data; native encoder layers/tokens | Documented native context and any officially supported shorter/longer context; local vs pooled layer | Track physical input support, token dependencies, pooling support and eligible examples; retrieval | Matched duration/pooling control; do not concatenate unrelated trials or truncate undocumented context | No adaptation until source semantics verified. Stop if contexts can't be matched without changing input semantics. |
| R2.3 temporal aggregation | Same windows and native embeddings | Uniform mean; source-based HRF-inspired weighting; generic low-pass and smoothness-matched kernels | Fix total support, output dimensionality and candidate population | Randomized/symmetric smooth kernel with matched temporal smoothness; no learned kernel on eval | Kernel/lag selection only in calibration, count pairs. Stop if kernel uses unsupported HRF assumptions or held-out tuning. |
| R2.4 layer/locality | Same windows, participants, checkpoint | Intermediate/final layers; token/local versus pooled where official API supports | Same pair draws and fixed candidate sets | Prespecified layer subset or calibration-only selection, parameter-free pooling controls | Count layer choice as selection exposure. Stop if output semantics cannot be traced. |

## Joint stop/go interpretation

Stop the method idea if a fixed conventional lag/context/pooling/smoothing control eliminates the residual, or if the apparent signal is explained by stimulus identity, run/participant, nuisance or overlapping support. Advance to a single predictive-view method only if RQ1 is reproducible, RQ2 leaves a meaningful residual across a second encoder or cohort, and MM-1 novelty/scope review remains distinct from ICML/ICME. No result, metric threshold or final evaluation protocol is selected here.
