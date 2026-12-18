# TIL-1H Interaction Observability and Transport Results (H3/H4) — HAC

**Date:** 2026-12-18
**Branch / Worktree:** `codex/acmmm-mm11` / `.work/acmmm-mm11`
**Status:** **H3 COMPLETE — HAC interaction observability NOT ESTABLISHED. H4 COMPLETE — transport assessment descriptive; no source-qualified configuration, no material-loss claim, no stable interaction control.**
**Dataset family:** HAC only (`dataset_family_count=1`, `dataset_families=["HAC"]`; human/animal/cartoon are three domains of one development dataset family, not three independent families).
**Primary metric:** stable **unclipped group-macro NLL** (lower is better; positive `I = NLL(additive comparator) - NLL(interaction model)` means the additive comparator has worse/higher NLL than the interaction model). `U = NLL(selected unimodal) - NLL(selected additive)`, `I = NLL(selected additive) - NLL(int_erm)`, `M = NLL(selected unimodal) - NLL(int_erm) = U + I`, `L_I = I_src - I_tgt`.

## 1. Frozen Protocol and Technical Fidelity

- **Frozen before any assessment scoring:** manifests, feature arrays, roles/groups, 3 LODO configurations, 7 approved model families (`unimodal_a`, `unimodal_b`, `add_indep`, `add_joint`, `add_cap`, `int_erm`, `frozen_add_plus_res`), seeds `0..4`, hyperparameters (`hidden_dim=64`, `epochs=80`, `lr=1e-3`, `weight_decay=1e-3`, `capacity_tol=0.05`), source_train-only normalization, source_select-only comparator selection, calibration on source_select only, deterministic EMAP subsets (`max_n=300`), intervention seeds (`cc=3000+seed`, `gc=4000+seed`), thresholds, and resource ceilings.
- **No target labels entered training, selection, calibration, or model fitting.** Predictors were fit on `source_train` and evaluated on `source_assess`/`target_assess`; target labels were used only for assessment metrics and diagnostics. No target refit was performed for H4.
- **Pre-score verification:** `acmmm/til/diagnostics/til1h_hac_runner.py` pre-score verification passed **105/105 checks** (`15.03s`); receipt SHA-256 `1608b545297d200e83c7d5a06920b82c7db8ddd576ba416469af8084afb236a0`. It verified frozen hashes, role/group/label counts, source-only normalization, approved 7-family param counts (`int_erm 168,519`, `add_cap 167,531`, hidden-dimension matching relative diff `0.00586 <= 0.05`), deterministic EMAP subsets/reference behavior, and source-only selection contracts.
- **H3/H4 execution:** Slurm job `15439438` (`4` CPUs, no GPU, `00:04:28`, exit `0:0`) fit all `3 configs × 5 seeds = 15` config-seed folds; final-epoch models states/normalization statistics were persisted privately with hashes; per-seed and group-paired prediction arrays were persisted privately in `h3h4_predictions_private_v1.npz` (SHA-256 `e6d0d8d27e0e25d23690552dedc5abfa50fa6d37f4a5739a07791b99a6cc02f6`); full private records are in `h3h4_results_private_v1.json` (SHA-256 `0345c8a95a5910d995aca7f4eb63b7e92c3c00256473d049e40b7de17a2c3661`); public-safe aggregate is `hac_interaction_results_v1.json` (SHA-256 `033d951eace4fa6e60898bf9fa9dd1c26e15fec1a982b28ecf70a4b9ed005632`).
- **Technical fidelity:** Gate 1 PASS for all 3 configurations (trained model artifact/hash checks, finite predictions, frozen model-selection logic, H2 baseline receipt present with `gate_h2_passed=true`, all 7 model families and 5 seeds evaluated).
- **Frozen H3 thresholds were not weakened:** mean source `I_src >= 0.02`; positive `I_src` in `>= 4/5` seeds; source group positivity `>= 60%`; mean source EMAP gap `>= 0.02`; temperature-scaled mean source `I_src > 0`. Gate 4 remains **UNRESOLVED** as a qualification gate because physical group independence is not established; it is reported with `passed=null` and is never silently converted into a pass.

## 2. H3 Source Interaction Observability Results

### 2.1 Mean utilities and source interaction summary (5 seeds per config)

| Config (train sources -> target) | Selected unimodal (per seed) | Selected additive (per seed) | `U_src` | `I_src` | `M_src` | `I_src_temp` | `EMAP gap src` | Source group `>0` fraction |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `HAC_LODO_AC_TO_HUMAN` (animal+cartoon -> human) | all `unimodal_a` | 4 `add_indep`, 1 `add_cap` | `+0.068868` | **`-0.005877`** | `+0.062991` | `-0.019242` | `+0.006165` | `0.329787` (`124/376`) |
| `HAC_LODO_HC_TO_ANIMAL` (human+cartoon -> animal) | all `unimodal_a` | 4 `add_indep`, 1 `add_cap` | `+0.060444` | **`-0.007659`** | `+0.052785` | `-0.022873` | `+0.018953` | `0.301619` (`149/494`) |
| `HAC_LODO_HA_TO_CARTOON` (human+animal -> cartoon) | all `unimodal_a` | 3 `add_joint`, 1 `add_cap`, 1 `add_indep` | `+0.018141` | **`+0.014599`** | `+0.032740` | `+0.004012` | `+0.016120` | `0.230415` (`100/434`) |

- All three configurations show positive mean unimodal gain `U_src` and positive mean aggregate gain `M_src`, but the **source interaction advantage `I_src` is negative in two configurations and below the predeclared `+0.02` threshold in all three** (largest is `+0.014599` for `HA_TO_CARTOON`).
- The selected unimodal comparator is `unimodal_a` in every seed/config fit; selected additive comparators vary by source_select NLL only, as frozen. No target information was used to choose them.
- Positive source interaction is seed-fragile: per-seed `I_src` ranges are `[-0.037075, +0.043521]` for `AC_TO_HUMAN`, `[-0.033310, +0.024257]` for `HC_TO_ANIMAL`, and `[-0.033258, +0.043322]` for `HA_TO_CARTOON`; only `1/5`, `2/5`, and `4/5` seeds are positive respectively (`HA_TO_CARTOON` is the sole config meeting the `>=4/5` seed-count rule, while still failing mean `I_src`, group consistency, and EMAP gap).

### 2.2 Frozen H3 gate outcomes (all configurations reported)

| Gate | Frozen threshold | `AC_TO_HUMAN` | `HC_TO_ANIMAL` | `HA_TO_CARTOON` |
|---|---|---|---|---|
| 1. Technical fidelity + H2 baseline observability | pass required | **PASS** | **PASS** | **PASS** |
| 2. Mean source `I_src` | `>= 0.02` | **FAIL** (`-0.005877`) | **FAIL** (`-0.007659`) | **FAIL** (`+0.014599`) |
| 3. Positive source `I_src` seeds | `>= 4/5` | **FAIL** (`1/5`) | **FAIL** (`2/5`) | **PASS** (`4/5`) |
| 4. Source group consistency | `>= 60%` groups and physical independence resolved | **UNRESOLVED / numeric FAIL** (`32.98%`, `n=376`) | **UNRESOLVED / numeric FAIL** (`30.16%`, `n=494`) | **UNRESOLVED / numeric FAIL** (`23.04%`, `n=434`) |
| 5. Mean source EMAP non-additivity gap | `>= 0.02` | **FAIL** (`+0.006165`) | **FAIL** (`+0.018953`) | **FAIL** (`+0.016120`) |
| 6. Mean temperature-scaled source `I_src` | `> 0` | **FAIL** (`-0.019242`) | **FAIL** (`-0.022873`) | **PASS** (`+0.004012`) |
| **Overall H3 qualified interaction positive** | all required gates | **FALSE** | **FALSE** | **FALSE** |

- **Gate 4 status:** physical group independence is unresolved (approximate source-video links and exact duplicate clip/label clusters from H1 partition audit), and the numeric positivity fraction also fails the frozen `>=60%` threshold in every configuration. The unresolved status is therefore not the only reason H3 fails, but it independently prevents any future full qualification claim without independent group resolution.
- **No configuration is source-qualified for H3 interaction qualification or H4 transport interpretation.** `H3_numeric_all_gates_pass_excluding_unresolved_group_independence` is `false` for all three configs; `H3_qualified_interaction_positive` is `false` for all three.

### 2.3 Group-level vs seed-level variation for primary `I_src` (`add_selected vs int_erm`)

| Config | Source groups | Group mean | Group SD | Group SE | Group median | Group range | Positive groups | Seed mean | Seed SD | Seed range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `AC_TO_HUMAN` | 376 | `-0.005877` | `0.374130` | `0.019294` | `-0.001986` | `[-2.415899, +2.066489]` | `124` (`32.98%`) | `-0.005877` | `0.029739` | `[-0.037075, +0.043521]` |
| `HC_TO_ANIMAL` | 494 | `-0.007659` | `0.337552` | `0.015187` | `-0.000235` | `[-1.440196, +2.118295]` | `149` (`30.16%`) | `-0.007659` | `0.024084` | `[-0.033310, +0.024257]` |
| `HA_TO_CARTOON` | 434 | `+0.014599` | `0.214707` | `0.010306` | `-0.000266` | `[-0.755768, +1.654811]` | `100` (`23.04%`) | `+0.014599` | `0.031077` | `[-0.033258, +0.043322]` |

Group-level medians are near zero or negative even in `HA_TO_CARTOON`, and the large group-level SD/range versus much smaller seed-level SD reflects strong within-domain sample heterogeneity (and correlated/repeated source items) rather than a uniform shift. Both group and seed levels are reported separately; neither substitutes for the other.

### 2.4 Temperature scaling, calibration, and class metrics

- All `3 × 5 × 7 = 105` fitted source_select temperatures were finite, positive, strictly inside the frozen bounds (`min 1.072752`, `max 1.603390`; boundaries `(-3,3)` in log-temperature), with `0` boundary hits and `0` near-flat objective flags.
- Temperature-scaled source interaction `I_src_temp` is negative in `AC_TO_HUMAN` (`-0.019242`) and `HC_TO_ANIMAL` (`-0.022873`), and only slightly positive in `HA_TO_CARTOON` (`+0.004012`), so scaling does not create a consistent source interaction signal.
- Selected-model source and target ECE (15-bin, seed mean) and per-class macro recall are available in the private per-seed record; target diagnostics are summarized in Section 3.4.

### 2.5 Functional non-additivity via EMAP (identical deterministic subsets, official reference implementation)

- EMAP was run on deterministic group-stratified subsets: source subsets of `300` samples per seed/config; target assessment subsets contain all target samples (`276`, `176`, `218` respectively). The official reference EMAP implementation was verified in pre-score checks and independently replayed in H5.
- Mean source EMAP gaps are `+0.006165` (`AC_TO_HUMAN`), `+0.018953` (`HC_TO_ANIMAL`), and `+0.016120` (`HA_TO_CARTOON`): all positive but all below the frozen `>= 0.02` threshold. Per-seed source gaps are positive in every seed (`5/5` each) yet ranges are modest (`0.003223..0.009572`, `0.011305..0.026774`, `0.011232..0.022199`), and target gaps are mixed/negative means (`-0.012099`, `-0.007040`, `+0.004269`).
- EMAP target subset metrics (`int_erm`) are close to original full-model subset metrics (e.g., projected vs original target NLL `0.7084 vs 0.7205`, `1.0668 vs 1.0739`, `2.6835 vs 2.6792`), while source subset projected vs original are `0.4784 vs 0.4723`, `0.6788 vs 0.6598`, `0.3742 vs 0.3580`. Complete subset arrays and projected predictions are privately persisted and independently replayed.

### 2.6 Dependence interventions and donor receipts

- Both class-conditional (CC) and group-conditioned (GC) repairing were applied to `source_assess` and `target_assess` using frozen seeds, with exact global donor arrays persisted and verified for permutation/role-closure/stratum invariance/empirical B-feature multiset preservation; all stored intervention metadata are marked verified across all 15 folds. `unimodal_a` logits are exactly invariant under every intervention (`max_abs_diff = 0.0`), confirming modality-B-only edits do not leak into the unimodal-A predictor.
- CC donor replacement changes a large fraction of rows (seed-mean `0.958–0.975`), while GC changes are necessarily sparse because many groups are singletons: source CC/GC changed fractions are `0.9675/0.0426` (AC), `0.9753/0.0000` (HC; all source groups are singleton samples in this split), and `0.9735/0.0372` (HA); target CC/GC are `0.9739/0.0000` (human), `0.9580/0.0955` (animal), and `0.9752/0.0000` (cartoon). Zero GC change means an intervention is undefined/degenerate for that role, not evidence of invariance.
- Mean CC shift in primary NLL difference (`repaired - original`, source/target) for `int_erm` is `-0.0082/-0.0162` (AC), `-0.0146/-0.0723` (HC), `-0.0056/-0.0323` (HA); GC shifts are essentially zero (`<=0.0005` magnitude) where applicable. Full 7-model CC/GC metrics and shifts are in the private result JSON and are replay-verified.

### 2.7 H3 decision

**H3 interaction observability is NOT ESTABLISHED for HAC.** No LODO configuration passes the frozen source interaction criteria: mean `I_src` is below `0.02` in all three, positive-seed counts fail in two, group positivity fails in all three, EMAP non-additivity fails in all three, and temperature-scaled `I_src` fails in two. Gate 4 physical group independence remains unresolved. These are negative empirical findings under the frozen protocol; no threshold, feature, split, seed, model family, or comparator was changed.

## 3. H4 Interaction Transport Assessment

### 3.1 Fixed source predictors on `target_assess` (no target refit)

All source-selected predictors were fixed after source_train fitting/source_select selection and evaluated on target official-test-only `target_assess`. Target utilities (mean over 5 seeds per config):

| Config | Target domain | `U_tgt` | `I_tgt` | `M_tgt` | Source `I_src` | `L_I = I_src - I_tgt` | `I_tgt_temp` | `EMAP gap tgt` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `AC_TO_HUMAN` | human | `-0.080193` | `+0.028883` | `-0.051309` | `-0.005877` | `-0.034761` | `-0.008610` | `-0.012099` |
| `HC_TO_ANIMAL` | animal | `+0.038793` | `+0.019105` | `+0.057898` | `-0.007659` | `-0.026764` | `-0.041384` | `-0.007040` |
| `HA_TO_CARTOON` | cartoon | `+0.317275` | `+0.044768` | `+0.362043` | `+0.014599` | `-0.030168` | `-0.041889` | `+0.004269` |

- **Source qualification:** `source_qualified_for_transport_interpretation=false` for all three configs because mean source `I_src < 0.02` (and other source gates fail). Therefore `L_I` is **reported descriptively only** and is **not** interpreted as loss of previously useful interaction; no causal interaction-mechanism claim is made.
- **Material transport loss (`L_I >= 0.02`) only for source-qualified:** `false` for all three (and source qualification itself is false for all three). Mean `L_I` is negative in all three configs (`-0.034761`, `-0.026764`, `-0.030168`), i.e., the source-selected interaction-minus-additive gap is not larger on target on average, but this descriptive pattern cannot be used as evidence of transport of a qualified interaction because source interaction was not established.
- **Stable interaction control (`I_src >= 0.02` and `I_tgt >= 0.02`):** `false` for all three configs (`I_src` thresholds fail and target `I_tgt` is also not >=0.02 in any config; target means are `+0.028883`, `+0.019105`, `+0.044768`, all below `0.02`).

### 3.2 Marginal degradation by model (mean unclipped group-macro NLL, source -> target; positive degradation = worse target)

| Config | `unimodal_a` src / tgt / deg | `unimodal_b` src / tgt / deg | `add_indep` src / tgt / deg | `add_joint` src / tgt / deg | `add_cap` src / tgt / deg | `int_erm` src / tgt / deg | `frozen_add_plus_res` src / tgt / deg |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AC_TO_HUMAN` | `0.5844 / 0.6692 / +0.0848` | `1.3942 / 2.0882 / +0.6940` | `0.5120 / 0.7864 / +0.2744` | `0.5243 / 0.7338 / +0.2095` | `0.5263 / 0.6925 / +0.1662` | `0.5214 / 0.7205 / +0.1991` | `0.5257 / 0.6947 / +0.1691` |
| `HC_TO_ANIMAL` | `0.5745 / 1.1318 / +0.5572` | `1.5538 / 1.5752 / +0.0214` | `0.5142 / 1.1031 / +0.5888` | `0.5223 / 1.0690 / +0.5467` | `0.5217 / 1.1091 / +0.5874` | `0.5218 / 1.0739 / +0.5521` | `0.5214 / 1.1284 / +0.6070` |
| `HA_TO_CARTOON` | `0.3441 / 3.0413 / +2.6971` | `1.4375 / 2.1709 / +0.7334` | `0.3079 / 2.4507 / +2.1428` | `0.3352 / 2.9118 / +2.5767` | `0.3245 / 2.6969 / +2.3724` | `0.3114 / 2.6692 / +2.3678` | `0.3241 / 2.7089 / +2.3848` |

Every approved model family degrades on target, with the largest degradation in `HA_TO_CARTOON`; target group-macro NLL remains far above source levels and no target adaptation was performed.

### 3.3 Group-level paired differences and variability (target)

For target `add_selected vs int_erm`, target group-level descriptive (seed-averaged per group) is: `AC_TO_HUMAN` `n=276` groups mean `+0.028883`, SD `0.410088`, SE `0.024684`, median `-0.000008`, range `[-1.855972, +2.550681]`, positive `131/276` (`47.46%`); `HC_TO_ANIMAL` `n=158` groups mean `+0.019105`, SD `0.540386`, SE `0.042991`, median `-0.002437`, range `[-2.644721, +1.665681]`, positive `50/158` (`31.65%`); `HA_TO_CARTOON` `n=218` groups mean `+0.044768`, SD `0.509390`, SE `0.034500`, median `-0.000789`, range `[-1.576703, +2.204086]`, positive `104/218` (`47.71%`). Target seed-level `I_tgt` SDs are large for `HA_TO_CARTOON` (`0.367266`, seed range `[-0.587802, +0.287787]`) and `HC_TO_ANIMAL` (`0.051785`), showing target-interaction estimates are unstable across seeds and dominated by a few high-variance groups; no target tuning was applied to exploit this.

### 3.4 Calibration, class errors, EMAP, and target interventions

| Config | Target selected-add macro recall / macro class NLL | Target `int_erm` macro recall / macro class NLL | Target ECE raw (`int_erm`) | Target ECE temp-scaled (`int_erm`) | Target CC shift `int_erm` NLL diff | Target GC shift `int_erm` NLL diff |
|---|---:|---:|---:|---:|---:|---:|
| `AC_TO_HUMAN` | `0.7807 / 0.7473` | `0.7793 / 0.7176` | `0.1241` | `0.1043` | `-0.0162` | `+0.0000` |
| `HC_TO_ANIMAL` | `0.6890 / 1.0142` | `0.6740 / 0.9857` | `0.1684` | `0.1231` | `-0.0723` | `-0.0005` |
| `HA_TO_CARTOON` | `0.3464 / 2.8099` | `0.3257 / 2.7654` | `0.4533` | `0.3917` | `-0.0323` | `+0.0000` |

Target per-class recall for `int_erm` (mean over 5 seeds) is heterogeneous: `AC_TO_HUMAN` `[0.785, 0.795, 0.641, 0.490, 1.000, 0.895, 0.850]`; `HC_TO_ANIMAL` `[0.350, 0.846, 0.488, 0.314, 0.967, 0.800, 0.953]`; `HA_TO_CARTOON` `[0.209, 0.900, 0.143, 0.046, 0.304, 0.377, 0.303]`. Target calibration is poorest in `HA_TO_CARTOON` (raw ECE `0.4533`, temperature-scaled `0.3917`), and CC repairing generally lowers NLL by making target/source class-conditional audio replacements easier, while GC repairs have negligible effect where groups are singletons. Target EMAP subset gaps are `-0.012099`, `-0.007040`, `+0.004269` (descriptive only; no source-qualified transport interpretation).

### 3.5 H4 decision

**H4 transport is not established for useful source interaction.** No configuration is source-qualified (`I_src < 0.02` all three), so `material_interaction_transport_loss_L_I_ge_0.02=false`, `stable_interaction_control=false`, and `interpret_transport_loss_as_loss_of_useful_interaction=false` for all three. H4 metrics are complete descriptive accounting on fixed source-selected predictors; no target refit or causal mechanism claim was made.

## 4. Limitations and Interpretation Boundaries

- **HAC is a development qualification dataset** with rotating LODO targets and approximate recording independence (source-video links and duplicate clusters; mixed-label animal groups per H1 audit). Physical group independence remains **unresolved**, so Gate 4 can never be silently upgraded to pass; even if numeric thresholds later changed, independent-group verification would be required.
- **24 fps timing limitation:** official preprocessing hardcodes 24 fps timing assumptions while only `297/3357` (`8.85%`) of HAC videos are 24 fps (`95` clips have end > duration per H1 report). The official code was not altered, so timing mismatch remains a benchmark limitation.
- **Official ERM vs frozen-feature TIL remain distinct protocols:** the official H2.3 ERM baseline trains SlowFast layer4/head + newly initialized AudioAttGenModule 512-D branch end to end (AVENet frozen; official target combined test+train protocol; top-1 accuracy; single-seed default recipe; `num_workers=16` runtime setting), whereas H3/H4 use frozen pre-extracted SlowFast `2304-D` RGB + AVENet `256-D` audio features, 7 frozen model families, source-only selection, and target-test-only evaluation. Published Table 1 ERM reference `75.91/77.48/53.40` (`68.93%` mean) is multi-trial/3-seed context, not a reproduction target.
- **No causal interaction-mechanism claims:** additive-preference decomposition and comparator selection are predictive/diagnostic only; dependence interventions and EMAP are evidence about functional dependence/calibration under this protocol, not causal mechanisms. Because source interaction is not established, all target `L_I` values remain descriptive.

## 5. Public-Safe Artifacts and Reproducibility

- Frozen contract and pre-score evidence: `acmmm/til/TIL_1H_PRE_SCORE_PROTOCOL_FREEZE.md`; `acmmm-data/til1h-results/hac_h3_pre_score_verification_v1.json`; H2 baseline receipt `hac_official_erm_baseline_completion_v1.json` (`gate_h2_passed=true`).
- H3/H4 public aggregate: `acmmm-data/til1h-results/hac_interaction_results_v1.json`; private predictions/results/model states under `acmmm-data/til1h-hac/results/` (never committed).
- Code: `acmmm/til/diagnostics/til1h_hac_runner.py` (frozen runner + pre-score verification), `acmmm/til/baselines/models_v2.py` (optional state/normalization return only), `acmmm/til/diagnostics/interventions.py` (donor-returning wrappers preserving RNG), `acmmm/til/tests/test_til1h_synthetic.py` (H0 prerequisite), and `acmmm/til/tests/test_til1h_hac_replay.py`.
