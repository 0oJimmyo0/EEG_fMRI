# A3-8F Prospective Protocol — Ranked Cross-Domain Validation Options

**Status:** design only (not executed; A3-8E classification `EXISTING_COMM_FALLBACK_PREFERRED`).  
**Novelty scope:** strictly bounded to calibrated binary-logit utility identity/controls and nuisance characterization; strict ranking/Group score and double-centering interaction recovery are established prior art (see `A3_8E_NOVELTY_MATRIX.md`).

## Rank 1 (preferred): CoMM cached-feature matched-quartet validation

**Why ranked first:** immediately accessible cached CREMA-D-independent image features, globally split-isolated, full binary-logit utility validation possible without inference/downloads/installs; supports exact additive/XOR ceilings and controlled training. **Limitation:** image features paired in two input slots (single modality), not true image–text cross-modal retrieval; does not by itself validate image–text compositionality or CREMA-D seven-class taxonomy.

### Data and split controls
- Use union deduplicated cached CoMM ResNet18 512-D features across 10 cached seeds (`COHORTS=[42,1042,...,9042]`): union train 3,000 images, union test 893 images, **global overlap 0**; do not treat cached seeds as independent replicates.
- Primary evaluation is the untouched union test (893 images): deterministic outcome-blind **206** same-shape color-match quartets (750 train available; exact greedy/manifest construction; four distinct images, all same shape, two color categories, diagonals same color y=0, off-diagonals different y=1). Secondary alternative class texture: 210 test quartets; stronger same shape+texture color variant has **0** test quartets and cannot be evaluated without new data (no relaxation).
- For fit/selection/calibration, deterministically partition union-train images **image-disjoint and shape-stratified** (within each shape and color stratum, hash-sorted split 60/20/20) into fit, selection, and calibration pools; construct only image-disjoint quartets within each pool; verify zero image overlap and minimum quartets/label balance before freezing. Never use union-test labels for selection/calibration.
- Features-only inputs: **exclude filenames/shape/texture/color metadata from model inputs** (filenames encode attributes; treat as target leakage). Keep global image/shape IDs for grouping only.
- Model initialization seeds exactly `[42,1027,3407,67,666]`; data cohorts are cached pools, not model seeds. No new feature extraction, downloads, installs, GPU, or sealed access.

### Arms and primary endpoints
- Primary binary-logit arms with matched encoders/initialization/budgets: `ADD2` (additive binary logits; theoretical `U≤0`, `C=0`, strict impossible) and `FUSE2` (nonlinear concat fusion); optionally predeclared matched FUSE width controls. Any multi-class/seven-class extension requires separate approval (CoMM color classes do not reproduce CREMA-D seven-class taxonomy).
- Train on fit quartets, select checkpoint/lr on selection raw binary NLL (weighted shape-equal/quartet-equal), calibrate temperature on calibration only, evaluate on untouched union-test 206 quartets. Use exact binary mismatch identities `NLL=ln2−C/8+M`, `U=C/8−M`.
- **Primary endpoint:** paired shape-aware `U(FUSE2) − U(ADD2)` on union-test quartets (speaker/shape-equal weights; shape is grouping/analogue nuisance; only 10 shapes, so predeclare shape-cluster paired t df=9 plus image-cluster bootstrap over shape-stratified quartets); one-sided alpha=.05, meaningful margin `0.01` nats. Report raw U, C, B, M, NLL, AUROC, balanced accuracy, Group/Exact4, strict ranking, orientation-null, calibrated U. Multiplicity: primary m=1 contrast; secondary family (arms/metrics/controls) Bonferroni reported transparently.

### Controls and falsification criteria
- **Controls:** chance p=.5; unimodal ablations (`first-image-only`, `second-image-only`); shape/color metadata lookup baselines (including filename-token leakage audit, excluded from legitimate controls); within-quartet randomized orientation labels (5 deterministic masks ×5 model seeds) expected negative U/chance; label-permutation training negative control if budget permits; negative-emotion/color-class-equal weighting sensitivity; temperature/intercept calibration controls.
- **Falsification:** (F1) if split/image overlap nonzero, quartet constraints/weights fail, filenames leak, or any legitimate metadata/unimodal/orientation control exceeds its predeclared null, invalidate run; (F2) if `ADD2` has U>0 or nonzero strict ranking beyond tolerance, treat as implementation/leakage failure; (F3) if `FUSE2−ADD2` raw U fails to exceed +0.01 nats with shape-aware CI/permutation significance, reject cross-domain interaction-learning claim; (F4) if advantage vanishes under calibrated U or is fully explained by logit magnitude penalty/orientation-null, report calibration/scale artifact rather than interaction; (F5) no claim of external image–text validity from this single-modality fallback.
- **Estimated cost:** metadata/quartet manifest build ~0.1 CPU-s; cached feature payload 47.9 MB; training 5 arms×5 seeds×2 lr (or subset) ~0.2–0.5 CPU core-h conservative plus one-time feature I/O (network filesystem load should be budgeted; full feature duplicate scan was I/O-heavy and aborted), <50 MB private outputs, 0 GPU, 0 downloads.

## Rank 2 (conditional secondary): Winoground official per-example score validation

**Precondition:** authorized researcher must accept the Hugging Face gated research license (`facebook/winoground` rev `b400e173…`, `gated:auto`), read `license_agreement.txt` and confirm derivative-analysis permission; then inspect schema of `statistics/model_scores/*.jsonl` (19 models + human) without redistributing scores. If license terms prohibit, stop this rank.

- **Primary endpoints (ordinal/structural only):** (i) exact reconstruction of Winoground Text/Image/Group scores from four pair scores using EqBen-compatible definitions and equality of Group with strict diagonal ranking (`min(s00,s11)>max(s01,s10)`) for every example/model (expected 100%, implementation check); (ii) additive row/column nuisance decomposition and double-centered interaction `D`/`C`, reporting offset-vs-ranking separation (cf. arXiv:`2611.30538`, `2608.22432`); (iii) score-scale/temperature/intercept sensitivity of C/M without fitting to evaluation.
- **Calibration restriction:** scores are retrieval similarities, not binary logits. Cross-fitted calibration/U analysis is allowed only if predeclared, example-level stratified folds, license-permitted, and clearly labeled as calibration of retrieval similarity—not original model log-odds; otherwise restrict claims to ordinal/group/additive identities. No causal shortcut-exploitation inference.
- **Controls/multiplicity:** random score/permutation negative controls; row/column shift invariance of C/D vs non-invariance of Group; model-level paired comparisons across 19 models; predeclare multiplicity over models/metrics; no leaderboard/state-of-art tuning.
- **Cost:** score metadata ~20×80 KB = ~1.6 MB (no model inference); analysis CPU <<0.1 core-h; no model weights/data downloads.

## Rank 3 (not preferred): EqBen / ARO / SugarCrepe external inference

Requires model inference, large image/data downloads and separate licenses/permissions (EqBen Apache-2 code, public annotations/Drive data; SugarCrepe MIT + COCO images; ARO MIT + source retrieval datasets). EqBen offers 2×2 Group-compatible examples but no released multi-model score arrays; SugarCrepe/ARO lack 2×2 geometry. Not authorized under A3-8E caps and higher cost/leakage risk.

## Rank 4: stop/no new empirical stage

If reviewers judge the calibrated-logit identity/nuisance characterization insufficiently incremental, stop with A3-8A–D results and this negative feasibility/novelty matrix; do not launch new data/inference or overstate strict ranking as novel.
