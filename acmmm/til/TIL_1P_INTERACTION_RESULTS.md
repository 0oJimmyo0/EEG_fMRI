# TIL-1P P3 — HAC Interaction Preservation and Representation Sufficiency Results

**Date:** 2026-12-18
**Branch / Worktree:** `codex/acmmm-mm11` / `.work/acmmm-mm11`
**Frozen Contract:** `acmmm/til/TIL_1P_PRE_SCORE_PROTOCOL_FREEZE.md`, SHA-256 `c7324bbaff0b1858973ffb900cef691c549b2ece1f9725f40472ca39c61a7d06`
**Primary Decision (frozen rule):** **`MIXED OR INCONCLUSIVE EVIDENCE`**
**Run:** Slurm CPU job `15448592` (`4` CPUs, `64G`, `00:33:52`, exit `0:0`), screening across `3` LODO configs × `4` representation interfaces × `5` seeds = `60` folds; all fits source_train/source_select-only; assessment labels used only for scoring/diagnostics. Private assessment artifacts under `acmmm-data/til1p-results/assessment_v1/`; private results JSON SHA `38707de2...`, private predictions NPZ SHA `09491429...`, public aggregate JSON SHA `2b93c827...`.

## 1. Interfaces, Models, and Persistence

Frozen interfaces (all on identical sample support; no exclusions in P3):
- **R00**: official 24-fps timing + historical global pooling (`RGB 2304-D + audio 256-D = 2560-D`).
- **R10**: official timing + native temporal flattened features (`RGB 24576-D + audio 16128-D = 40704-D`; spatial/frequency-averaged native axes, no interpolation/alignment).
- **R01**: corrected physical decoded-PTS timing + global pooling (`2560-D`).
- **R11**: corrected physical timing + native temporal features (`40704-D`).

Frozen fitters (`models_v3p.py` SHA `54a01e47...`): `hidden_dim=64`, `epochs=80`, `lr=1e-3`, `weight_decay=1e-3`, `capacity_tol=0.05`, `residual_rank=16`, Adam full-batch CE, checkpoint selected by source_select micro unclipped NLL; comparator selection by source_select unclipped group-macro NLL; all eight approved families fitted (`unimodal_a/b`, `add_indep/add_joint/add_cap`, `int_erm`, `lowrank_bilinear`, `frozen_selected_add_plus_res`), no MRO model; five reported entities: `selected_uni` (all `unimodal_a` across all 60 folds), `selected_add`, `int_erm`, `lowrank_bilinear`, `frozen_selected_add_plus_res` (base always equals source-selected additive, verified frozen state invariance). Source-selected additive counts per config/interface are persisted: e.g., R00 `add_indep/add_joint/add_cap` counts `4/0/1` (AC), `4/0/1` (HC), `1/1/3` (HA); all seed/interface selections were source_select-only.

**Capacity and provenance:** R00/R01 `int_erm`/`add_cap`/`lowrank` params `168,519 / 167,531 (rel 0.59%) / 168,530 (rel 0.006%)`; residual trainable `41,175` atop selected frozen base. R10/R11 `int_erm`/`add_cap`/`lowrank` params `2,609,735 / 2,614,407 (rel 0.179%) / 2,609,746 (rel 0.0004%)`; residual trainable `651,479`. Training budget identical across all models/folds; residual intentionally differs in trainable parameter count because it freezes the selected additive base (documented unavoidable difference). All 60 per-fold model-state files (including states/normalization stats/history summaries) persisted privately (`60` files, `2,450,208,749` B total). All temperatures positive, finite, inside frozen `[-3,3]` log bounds; global temperature range across all folds/models `0.955246..2.558969`, `0` boundary hits, `0` near-flat flags. Source_train→source_select micro NLL gaps were large across models (e.g., AC R00 `0.3975..0.4681`, HC R00 `0.3717..0.4799`, HA R00 `0.2286..0.2686`; temporal interfaces larger up to `~0.79`), consistent with finite-data full-batch optimization overfit.

## 2. Utility and Representation-Interface Results (5-Seed Means)

`U = R(selected_uni)-R(selected_add)`, `I = R(selected_add)-R(int_erm)`, `M = U+I`, `I_lowrank = R(selected_add)-R(lowrank_bilinear)`, `I_residual = R(selected_add)-R(frozen_selected_add_plus_res)`; all values are unclipped group-macro NLL differences on the outcome role (positive favours the comparator/interaction predictor).

### 2.1 Source assessment (`source_assess`)

| Config | Interface | `U` | `I` (`int_erm`) | `I_temp` | `M` | `I_lowrank` | `I_residual` | EMAP gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| AC_TO_HUMAN | R00 | `+0.0677` | `-0.0047` | `-0.0185` | `+0.0630` | `+0.0036` | `-0.0005` | `+0.0062` |
| AC_TO_HUMAN | R10 | `+0.0842` | `-0.0266` | `-0.0459` | `+0.0576` | `-0.3031` | `+0.0003` | `-0.0167` |
| AC_TO_HUMAN | R01 | `+0.0523` | `+0.0029` | `-0.0073` | `+0.0552` | `+0.0148` | `-0.0022` | `+0.0027` |
| AC_TO_HUMAN | R11 | `+0.0791` | `-0.0177` | `-0.0311` | `+0.0614` | `-0.2976` | `-0.0009` | `-0.0172` |
| HC_TO_ANIMAL | R00 | `+0.0614` | `-0.0086` | `-0.0221` | `+0.0528` | `-0.0039` | `-0.0011` | `+0.0189` |
| HC_TO_ANIMAL | R10 | `+0.0498` | `-0.0232` | `-0.0327` | `+0.0266` | `-0.1935` | `-0.0000` | `-0.0032` |
| HC_TO_ANIMAL | R01 | `+0.0436` | `+0.0036` | `-0.0181` | `+0.0472` | `+0.0080` | `+0.0018` | `+0.0187` |
| HC_TO_ANIMAL | R11 | `+0.0263` | `+0.0120` | `-0.0040` | `+0.0384` | `-0.2069` | `-0.0003` | `+0.0010` |
| HA_TO_CARTOON | R00 | `+0.0285` | `+0.0043` | `-0.0020` | `+0.0328` | `-0.0094` | `+0.0025` | `+0.0161` |
| HA_TO_CARTOON | R10 | `+0.0234` | `-0.0222` | `-0.0301` | `+0.0012` | `-0.2054` | `+0.0029` | `-0.0125` |
| HA_TO_CARTOON | R01 | `+0.0197` | `+0.0135` | `+0.0004` | `+0.0331` | `-0.0038` | `+0.0015` | `+0.0144` |
| HA_TO_CARTOON | R11 | `+0.0156` | `-0.0259` | `-0.0330` | `-0.0103` | `-0.2021` | `+0.0037` | `-0.0147` |

### 2.2 Target assessment (`target_assess`, descriptive)

| Config | Interface | `U` | `I` (`int_erm`) | `I_temp` | `M` | `I_lowrank` | `I_residual` | EMAP gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| AC_TO_HUMAN | R00 | `-0.0925` | `+0.0407` | `+0.0015` | `-0.0518` | `+0.0437` | `-0.0035` | `-0.0120` |
| AC_TO_HUMAN | R10 | `-0.2135` | `+0.0845` | `-0.0086` | `-0.1289` | `-0.4725` | `-0.0001` | `-0.0508` |
| AC_TO_HUMAN | R01 | `-0.0795` | `+0.0341` | `+0.0111` | `-0.0454` | `+0.0474` | `-0.0050` | `-0.0075` |
| AC_TO_HUMAN | R11 | `-0.1729` | `+0.0273` | `-0.0326` | `-0.1456` | `-0.5677` | `+0.0025` | `-0.0570` |
| HC_TO_ANIMAL | R00 | `+0.0273` | `+0.0310` | `-0.0283` | `+0.0583` | `+0.0364` | `+0.0097` | `-0.0070` |
| HC_TO_ANIMAL | R10 | `+0.0075` | `-0.0771` | `-0.0864` | `-0.0696` | `-0.5572` | `+0.0056` | `-0.0162` |
| HC_TO_ANIMAL | R01 | `+0.0730` | `-0.0109` | `-0.0700` | `+0.0621` | `-0.0123` | `-0.0047` | `+0.0007` |
| HC_TO_ANIMAL | R11 | `-0.0019` | `-0.0571` | `-0.0760` | `-0.0590` | `-0.5146` | `+0.0007` | `-0.0129` |
| HA_TO_CARTOON | R00 | `+0.2585` | `+0.1025` | `+0.0147` | `+0.3610` | `+0.1598` | `+0.0005` | `+0.0043` |
| HA_TO_CARTOON | R10 | `+0.6429` | `+0.2003` | `+0.1023` | `+0.8432` | `-0.7730` | `+0.0052` | `-0.0565` |
| HA_TO_CARTOON | R01 | `+0.2718` | `+0.0633` | `-0.0887` | `+0.3351` | `+0.1263` | `-0.0088` | `+0.0127` |
| HA_TO_CARTOON | R11 | `+0.6531` | `+0.1782` | `+0.0584` | `+0.8314` | `-0.8220` | `+0.0025` | `-0.0409` |

**Sensitivities:** The full 10-key metric blocks (unclipped/clipped micro/group/class-balanced NLL, Brier micro/group, balanced accuracy, macro-F1) are persisted for every role/model/fold and independently replayed. Selected-model means are summarized here for `int_erm` source/target: AC R00 `NLL_grp 0.5214/0.7209`, micro NLL `0.5051/0.7209`, bacc `0.8261/0.7793`, Brier `0.2566/0.3208`, macro-F1 `0.8245/0.7758`; HC R00 `0.5218/1.0740`, `0.5218/1.0488`, `0.8126/0.6740`, `0.2560/0.5189`, `0.8115/0.6483`; HA R00 `0.3114/2.6794`, `0.3124/2.6794`, `0.9007/0.3257`, `0.1534/1.0221`, `0.9010/0.3103`. Native-temporal R10/R11 generally increase source-target NLL gaps (e.g., HA R10 target `NLL_grp=1.6180`, bacc `0.4513`; lowrank temporal readout degrades strongly in NLL, e.g., source R10 `I_lowrank` from `-0.3031` to `-0.1935`, indicating train/selection optimization/scale limitations for that readout under 40k-D features). Source-only temperature scaling did not remove the negative interaction signs (table `I_temp`), and all temperatures remained within frozen bounds (`0` boundary/near-flat flags).

## 3. Factorial Contrasts and Screening (Primary `int_erm`, `source_assess`)

### 3.1 Six predeclared contrasts (`mean over 5 seeds`, NLL units)

| Config | Contrast (primary I) | Source mean / positive seeds | Source temp-scaled mean / positive seeds | Target mean / positive seeds |
|---|---|---:|---:|---:|
| AC_TO_HUMAN | `pooling_official` (R10-R00) | `-0.0219` / `2/5` | `-0.0273` / `2/5` | `+0.0438` / `4/5` |
| AC_TO_HUMAN | `timing_global` (R01-R00) | `+0.0076` / `4/5` | `+0.0112` / `5/5` | `-0.0066` / `3/5` |
| AC_TO_HUMAN | `combined_native_corrected` (R11-R00) | `-0.0130` / `2/5` | `-0.0126` / `3/5` | `-0.0134` / `2/5` |
| AC_TO_HUMAN | `pooling_corrected` (R11-R01) | `-0.0205` / `2/5` | `-0.0238` / `3/5` | `-0.0068` / `2/5` |
| AC_TO_HUMAN | `timing_native` (R11-R10) | `+0.0089` / `3/5` | `+0.0147` / `3/5` | `-0.0572` / `2/5` |
| AC_TO_HUMAN | `factorial_interaction` (R11-R10-R01+R00) | `+0.0013` / `2/5` | `+0.0035` / `2/5` | `-0.0506` / `2/5` |
| HC_TO_ANIMAL | `pooling_official` | `-0.0147` / `2/5` | `-0.0105` / `3/5` | `-0.1081` / `1/5` |
| HC_TO_ANIMAL | `timing_global` | `+0.0122` / `5/5` | `+0.0040` / `4/5` | `-0.0419` / `1/5` |
| HC_TO_ANIMAL | `combined_native_corrected` | `+0.0206` / `3/5` | `+0.0181` / `3/5` | `-0.0881` / `1/5` |
| HC_TO_ANIMAL | `pooling_corrected` | `+0.0084` / `2/5` | `+0.0141` / `3/5` | `-0.0462` / `1/5` |
| HC_TO_ANIMAL | `timing_native` | `+0.0353` / `5/5` | `+0.0286` / `5/5` | `+0.0200` / `3/5` |
| HC_TO_ANIMAL | `factorial_interaction` | `+0.0231` / `4/5` | `+0.0246` / `5/5` | `+0.0620` / `4/5` |
| HA_TO_CARTOON | `pooling_official` | `-0.0265` / `0/5` | `-0.0281` / `0/5` | `+0.0978` / `2/5` |
| HA_TO_CARTOON | `timing_global` | `+0.0092` / `4/5` | `+0.0024` / `3/5` | `-0.0392` / `1/5` |
| HA_TO_CARTOON | `combined_native_corrected` | `-0.0302` / `0/5` | `-0.0311` / `0/5` | `+0.0757` / `2/5` |
| HA_TO_CARTOON | `pooling_corrected` | `-0.0394` / `0/5` | `-0.0335` / `0/5` | `+0.1149` / `3/5` |
| HA_TO_CARTOON | `timing_native` | `-0.0037` / `1/5` | `-0.0030` / `2/5` | `-0.0220` / `2/5` |
| HA_TO_CARTOON | `factorial_interaction` | `-0.0129` / `0/5` | `-0.0054` / `1/5` | `+0.0172` / `3/5` |

Alternative interaction readouts (`lowrank_bilinear`, `frozen_selected_add_plus_res`) are also persisted/replayed for all same contrasts and temp-scaled versions. Notable descriptive pattern: `lowrank_bilinear` shows large negative native-temporal vs global contrast (`pooling_official` source means `-0.3067`, `-0.1896`, `-0.1960` and target `-0.5162`, `-0.5935`, `-0.9328`), while frozen residual contrasts remain small in magnitude (`|mean| <= 0.0166` across all contrasts/roles; selected examples `pooling_official` source `+0.0008/+0.0011/+0.0004`, target `+0.0035/-0.0041/+0.0047`); these do not satisfy screening.

### 3.2 Screening criteria results (all configurations reported; none weakened)

Representation-enrichment screen (primary `int_erm`, source_assess; criteria: `mean ΔI>=0.02` & `mean new I>=0.02`; positive ΔI in ≥4/5 seeds; mean temp-scaled ΔI>0; mean ΔM>=0.02 & mean ΔI>=mean ΔU):

| Config | Pooling official | Timing global | Combined R11-R00 | Config pass? |
|---|---|---|---|---|
| AC_TO_HUMAN | `ΔI=-0.0219`, new `I=-0.0266`, 2/5, `ΔI_temp=-0.0273`, `ΔM=-0.0054`, `ΔU=+0.0165` → all fail | `ΔI=+0.0076`, new `I=+0.0029`, 4/5, `ΔI_temp=+0.0112`, `ΔM=-0.0078`, `ΔU=-0.0154` → fails gain/new-I/ΔM | `ΔI=-0.0130`, new `I=-0.0177`, 2/5, `ΔI_temp=-0.0126`, `ΔM=-0.0016` → all fail | **False** |
| HC_TO_ANIMAL | `ΔI=-0.0147`, new `I=-0.0232`, 2/5, `ΔI_temp=-0.0105`, `ΔM=-0.0263` → all fail | `ΔI=+0.0122`, new `I=+0.0036`, 5/5, `ΔI_temp=+0.0040`, `ΔM=-0.0056`, `ΔU=-0.0178` → fails gain/new-I/ΔM | `ΔI=+0.0206`, new `I=+0.0120`, 3/5, `ΔI_temp=+0.0181`, `ΔM=-0.0145`, `ΔU=-0.0351` → fails new-I/seeds/ΔM | **False** |
| HA_TO_CARTOON | `ΔI=-0.0265`, new `I=-0.0222`, 0/5, `ΔI_temp=-0.0281`, `ΔM=-0.0315` → all fail | `ΔI=+0.0092`, new `I=+0.0135`, 4/5, `ΔI_temp=+0.0024`, `ΔM=+0.0004`, `ΔU=-0.0088` → fails gain/new-I/ΔM | `ΔI=-0.0302`, new `I=-0.0259`, 0/5, `ΔI_temp=-0.0311`, `ΔM=-0.0431` → all fail | **False** |

No predeclared representation-enrichment contrast passes all criteria in ≥2/3 configs (`representation_screen=false`; each contrast `0/3` configs passing).

Readout-accessibility screen under R00 (alternative vs `int_erm`, source_assess): `lowrank_bilinear` mean `ΔI=+0.0083` (AC,4/5 seeds, `alt I=+0.0036`, fails gain/new-I/ΔM), `+0.0047` (HC,3/5, `alt I=-0.0039`, fails), `-0.0137` (HA,1/5, fails); `frozen_selected_add_plus_res` `+0.0043` (AC,3/5, `alt I=-0.0005`), `+0.0075` (HC,3/5, `alt I=-0.0011`), `-0.0018` (HA,1/5, `alt I=+0.0025`): all fail criterion 1 (`mean ΔI>=0.02` & absolute alt I>=0.02) and others; **`readout_screen=false`**.

**Partial signal (frozen decision input): true.** Positive point-estimate rows exist, e.g., target `pooling_official` for AC (`+0.0438`) and HA (`+0.0978`), source `timing_global` for all three configs (`+0.0076`, `+0.0122`, `+0.0092`, positive 4–5/5 seeds and positive temp deltas but mean gain <0.02/new I<0.02), target `combined` for HA (`+0.0757`), target lowrank readout HA (`+0.0573`), and small positive source readout deltas in AC/HC. Because representation and readout screens are both false while partial positive signals exist, the frozen precedence yields **`MIXED OR INCONCLUSIVE EVIDENCE`**. This is a development-screen outcome; no threshold was changed and no subset was selected post hoc.

## 4. Diagnostics and Variability

- **EMAP gaps:** source gaps for R00 were `+0.0062/+0.0189/+0.0161`; R10 `-0.0167/-0.0032/-0.0125`; R01 `+0.0027/+0.0187/+0.0144`; R11 `-0.0172/+0.0010/-0.0147` (AC/HC/HA). Target gaps were R00 `-0.0120/-0.0070/+0.0043`; R10 `-0.0508/-0.0162/-0.0565`; R01 `-0.0075/+0.0007/+0.0127`; R11 `-0.0570/-0.0129/-0.0409`. Native temporal interfaces did not produce positive mean source or target EMAP gaps for R10 (all six negative: AC `-0.0167/-0.0508`, HC `-0.0032/-0.0162`, HA `-0.0125/-0.0565`); R11 was negative for AC/HA and near zero for HC source/target (`+0.0010/-0.0129`). No post-hoc EMAP threshold was imposed.
- **Class-conditional re-pairing:** CC repairs showed mostly negative NLL shifts for `int_erm` (e.g., AC R00 src/tgt `-0.0081/-0.0161`; HC R00 `-0.0146/-0.0723`; HA R00 `-0.0056/-0.0324`; temporal ranges similar/wider; `unimodal_a` shifts exactly `0.0` by construction), with donor receipt verification all folds `all_verified=true` and exact donor hashes persisted. CC shifts are descriptive diagnostics only and did not enter screening.
- **Group-level paired effects (`add_selected_vs_int_erm` source/target):** source group count/mean/SD/positive fraction: AC R00 `376 / -0.0047 / 0.3694 / 33.5%`; AC R10 `376 / -0.0266 / 0.4301 / 31.1%`; AC R01 `376 / +0.0029 / 0.3357 / 44.9%`; AC R11 `376 / -0.0177 / 0.4165 / 37.2%`; HC R00 `494 / -0.0086 / 0.3457 / 32.0%`; HC R10 `494 / -0.0232 / 0.3435 / 36.2%`; HC R01 `494 / +0.0036 / 0.4017 / 28.1%`; HC R11 `494 / +0.0120 / 0.3279 / 34.8%`; HA R00 `434 / +0.0043 / 0.1713 / 25.4%`; HA R10 `434 / -0.0222 / 0.3139 / 43.5%`; HA R01 `434 / +0.0135 / 0.2112 / 25.4%`; HA R11 `434 / -0.0259 / 0.2928 / 38.7%`. Target group pairs are highly variable (e.g., HA R10 target mean `+0.2003` SD `0.683` positive `57.8%`, AC R10 target `+0.0845` SD `0.779` positive `36.6%`). Group and seed descriptive stats are stored separately; group effects are much wider than seed means and physical group independence remains unresolved, so no population/causal claims are made.

## 5. Interpretation and Limitations

- The frozen practical screen did **not** establish representation-dependent interaction loss recovery or readout-limited interaction accessibility on HAC: no contrast passed all criteria in ≥2/3 configs. **Decision: `MIXED OR INCONCLUSIVE EVIDENCE`** (due to partial positive target/small source signals despite failed screens).
- Native temporal features did not improve source interaction utility overall (often degraded it, and low-rank bilinear readout degraded substantially under `40,704-D` temporally flattened features); corrected physical timing gave small positive source `I` gains and temperature-calibrated improvements in all three configs (`+0.0076/+0.0122/+0.0092` mean source `ΔI`, positive 4–5/5 seeds) but failed the predeclared `>=0.02` gain/new-I threshold and total `M` criterion; target timing effects were mixed/negative. Frozen selected-additive residual improved interaction slightly on source in some cells but also failed magnitude/seed/absolute screens.
- **Dataset interpretation caution:** failure of these screened readout/representation hypotheses must **not** be interpreted as proof that HAC contains no interaction information; it reflects the tested frozen interfaces, readouts, sample size/seed variability, and unresolved benchmark limitations.
- Limitations preserved: HAC development qualification/rotating LODO; unresolved physical group independence and duplicate/source-video clusters; official 24-fps timing mismatch (`297/3357` exact 24 fps; corrected timing differs in `3,053` clips); native temporal axes have no established one-to-one cross-modal temporal correspondence (audio 10-s tiled spectrogram vs video frame window); no causal/population claims; no TIL-2 started.
