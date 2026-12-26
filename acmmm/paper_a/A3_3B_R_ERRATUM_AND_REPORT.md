# A3-3B-R — Statistical Closeout Erratum & CREMA-D Readiness Report

**Status:** `A3_3B_R_COMPLETE_VERIFIED_STOP_AFTER_A3_3B_R`  
**Branch / Starting HEAD / Freeze:** `codex/acmmm-audit` / `c9ff966a56f01584acf6b3ac81ad93847bd109f8` / `0a83410658bea4ce2f2cbc251f917f5118a415be`  
**CREMA-D Readiness Verdict:** **`CREMAD_READY_WITH_LIMITATIONS`** *(outcome-blind metadata/provenance audit only; zero fitting, zero outcome scoring)*  
**Frozen Protocol:** [A3_3B_R_FROZEN_PROTOCOL.json](A3_3B_R_FROZEN_PROTOCOL.json)  
**Receipts:** [Gate 1 Stats & Design Audit](receipts/A3_3B_R_GATE1_STATS_RECEIPT.json) · [Gate 2 Zero-Import Verifier](receipts/A3_3B_R_GATE2_VERIFY_RECEIPT.json) (`5/5`, `max_err = 0.0`, `decision_mismatches = 0`, tamper rejected) · [Gate 3 CREMA-D Readiness](receipts/A3_3B_R_GATE3_CREMAD_READINESS_RECEIPT.json)  
**Compute:** CPU-only (`0` GPU-h, `0` downloads, `0` installs, `0` training, `0` CREMA-D outcome scoring). Historical A3-3B artifacts preserved byte-identically.

---

## 1. Versioned Erratum to A3-3B (`A3_3B_SCIENTIFIC_REPORT.md` Unmodified)

A3-3B reported **nominal** TOST `p`-values (`α = 0.05`, 90% CI) alongside Bonferroni `M = 3` two-sided 95% CIs, and labeled four contrasts as "TOST-equivalent within `±0.01` nats." Applying Bonferroni `M = 3` multiplicity correction to the TOST tests (`p_bonf = min(1, 3 × p_nom)`, `96.6667%` two-sided CI) **flips all four equivalence decisions from `true` to `false`**:

| Contrast (`INTACT_GKL − MASKED_GKL`) | Mean (nats) | Nom 90% CI | Bonf `M=3` TOST CI | `p_nom` | **`p_bonf`** | Flip? | Exploratory NI `p_bonf` (ub) |
|---|---:|---:|---:|---:|---:|:---:|---:|
| **`B1026 raw_nll M_B`** *(primary)* | `-0.0039` | `[-0.0086, +0.0009]` | `[-0.0110, +0.0033]` | `0.02571` | **`0.07713`** | **YES (`T→F`)** | **`0.00515`** (`+0.0033`) ✓ |
| **`B1026 cal_nll M_B`** | `-0.0037` | `[-0.0082, +0.0007]` | `[-0.0104, +0.0029]` | `0.01962` | **`0.05887`** | **YES (`T→F`)** | **`0.00417`** (`+0.0029`) ✓ |
| `B8190 raw_nll M_B` | `-0.0005` | `[-0.0097, +0.0088]` | `[-0.0143, +0.0133]` | `0.04645` | **`0.13936`** | **YES (`T→F`)** | `0.10948` (`+0.0133`) |
| `B8190 raw_nll D_mask` | `-0.0038` | `[-0.0085, +0.0008]` | `[-0.0107, +0.0031]` | `0.02330` | **`0.06990`** | **YES (`T→F`)** | **`0.00463`** (`+0.0031`) ✓ |
| `B1026 raw_nll M_A` | `-0.0206` | `[-0.0476, +0.0064]` | `[-0.0609, +0.0197]` | `0.77500` | `1.00000` | No | `0.10960` (`+0.0197`) |
| `B1026 cal_nll M_A` | `-0.0011` | `[-0.0172, +0.0150]` | `[-0.0252, +0.0229]` | `0.15271` | `0.45812` | No | `0.32177` (`+0.0229`) |
| `B1026 raw_nll D_mask` | `+0.0167` | `[-0.0139, +0.0474]` | `[-0.0291, +0.0625]` | `0.66801` | `1.00000` | No | `1.00000` (`+0.0625`) |
| `B1026 cal_nll D_mask` | `-0.0026` | `[-0.0191, +0.0139]` | `[-0.0272, +0.0221]` | `0.19553` | `0.58659` | No | `0.26867` (`+0.0221`) |
| `B8190 cal_nll D_mask` | `-0.0056` | `[-0.0142, +0.0030]` | `[-0.0185, +0.0072]` | `0.16936` | `0.50808` | No | **`0.02692`** (`+0.0072`) ✓ |

**Corrected interpretation:**
- **Under frozen Bonferroni `M = 3` TOST**, two-sided equivalence within `±0.01` nats is **NOT established** on any primary `INTACT_GKL − MASKED_GKL` contrast (`n = 5, df = 4`; `B1026 raw M_B p_bonf = 0.07713`, `cal M_B p_bonf = 0.05887`).
- **Under exploratory/retrospective one-sided non-inferiority** (`H0: M = INTACT − MASKED >= +0.01`, Bonf `M = 3`), `INTACT_GKL` **is non-inferior to `MASKED_GKL`** on `B1026 raw M_B` (`p_bonf = 0.00515`, UB `+0.0033`), `B1026 cal M_B` (`p_bonf = 0.00417`, UB `+0.0029`), `B8190 raw D_mask` (`p_bonf = 0.00463`, UB `+0.0031`), and `B8190 cal D_mask` (`p_bonf = 0.02692`, UB `+0.0072`). Because non-inferiority is strictly retrospective/exploratory, it cannot replace the pre-specified two-sided TOST claim.

---

## 2. Direct Contrasts vs `INTACT_L2` (`F_L2, M=6`) and `LABEL_SMOOTH` (`F_LS, M=6`)

- **No method shows a statistically significant two-sided difference** (`p_two_bonf >= 0.32` across all `24` `F_L2` and `24` `F_LS` raw/cal comparisons).
- **Bonferroni `M = 6` TOST equivalence at `±0.01` nats IS established** for `INTACT_GKL − INTACT_L2` at:
  - `B4095 Task_B raw_nll`: `+0.0010` (`tost_p_bonf = 0.0001`), `cal_nll`: `+0.0011` (`tost_p_bonf = 0.00029`)
  - `B4095 Task_A raw_nll`: `-0.0032` (`tost_p_bonf = 0.0314`)
  - `B8190 Task_B raw_nll`: `-0.0005` (`tost_p_bonf = 0.0160`)
- All `LABEL_SMOOTH` contrasts (`F_LS`, `M = 6`) are **inconclusive** (wide `n = 5` CIs; neither superior nor TOST-equivalent).

---

## 3. A3-3B Design, Overlap & Penalty-Boundary Audit

1. **`val_sel` / `val_cal` source-image overlap:** `fit` vs `val` is completely disjoint (`max_fit_vs_val_mod1_overlap = 0`, `mod2 = 0`), and `val_sel` vs `val_cal` share `0` identical pairs (`max_pair_overlap = 0`). **However**, because `val_sel` (`70/cell = 630`) and `val_cal` (`30/cell = 270`) split pairs inside each cell rather than by source image, they share on average **`146.7` mod1 and `149.6` mod2 source images** (out of ~`150`). Future protocols should split `val_sel`/`val_cal` by source image/speaker.
2. **Penalty-grid lower-edge saturation:** Across the `60` cells per method, **`INTACT_GKL` selected `pen = 0.01` on `60/60` (100%)**, `INTACT_L2` `59/60`, `MASKED_L2` `58/60`, `MASKED_GKL` `56/60`, and `LABEL_SMOOTH` `eps = 0.02` on `44/60`. Correspondingly, `mean T` dropped to `0.69–0.81` (`min T = 0.40–0.55`) at `B4095/B8190` (mild over-regularization / under-confidence).
3. **Seed & tuning parity:** `SEEDS = [42, 1027, 3407, 67, 666]` mapped 1-to-1 to distinct pools `seed42..seed4042`. All 5 regularized methods searched exactly `6` configs (`2 lr × 3 pen`); `VANILLA` searched `2` (`2 lr`).

---

## 4. Gate 3 — CREMA-D Outcome-Blind Readiness Audit

**Verdict: `CREMAD_READY_WITH_LIMITATIONS`.** All `12` pairwise video/audio speaker overlaps across Protocol R's `4` roles are **`0`**:

| Role | Clips | Video Spks | Audio Spks | Donor Edges | 6-Class Encoder Trained? | `G0` min bin | Max 3×3 no-reuse (`cart w/ reuse`) |
|---|---:|---:|---:|---:|:---:|---:|---:|
| `source_train` | `2,753` | `43` | `43` | `459` | **YES** | `813` | `2,439` (`5.9M`) |
| `source_select` | `628` | `10` | `10` | `105` | **YES** | `183` | `549` (`301k`) |
| `source_assess` | `661` | `10` | `10` | `110` | No | `198` | `594` (`353k`) |
| `development_assess` | `878` | `14` | `14` | `146` | No | `264` | `792` (`627k`) |

**Three prespecified balanced semantic groupings** (no performance selection):
- `G0_valence_arousal`: `{NEU,HAP}` / `{FEA,ANG}` / `{SAD,DIS}`
- `G1_approach_withdraw`: `{NEU,DIS}` / `{HAP,ANG}` / `{SAD,FEA}`
- `G2_valence_split_alt`: `{NEU,SAD}` / `{HAP,FEA}` / `{DIS,ANG}`

**Key limitations:**
1. **Encoder-training overlap:** Only `24` speakers (`source_assess`: `10`, `development_assess`: `14`) are unseen by the frozen 6-class `Audio_ResNet` / `Video_ResNet` encoders; `source_train`/`source_select` (`53` speakers) were directly supervised on the 6 base emotions defining Task A/B.
2. **Modest encoder quality:** Frozen `source_select` accuracy is `56.8%` (audio) / `57.3%` (video), far below CoMM raw probe accuracy (`95.3–99.3%`), which will attenuate the empirical `B−A` excess-risk gap (cf. A3-1 noise analysis).
3. **Synthetic vs natural pairing:** Official `alpha_1.0` ironic donor edges connect all `63` train speakers into 1 component (A1-E0); synthetic role-local pairing must be kept distinct from natural ironic clips.

**Proposed minimal A3-4 (NOT executed):** Compare `NL_ADD`, `CONCAT`, `MASKED_GKL`, `INTACT_GKL`, `INTACT_L2` across `G0/G1/G2`, `Task_A/Task_B`, and `SEEDS = [42, 1027, 3407, 67, 666]` using strictly speaker-disjoint splits with encoder-unseen evaluation (`development_assess`), explicitly disclosing encoder-training overlap if `source_train`/`source_select` supply fusion training pairs (or regenerating generic pretrained AV features beforehand if strict zero-overlap is required).

**Explicit STOP after A3-3B-R.** No training, CREMA-D outcome scoring, MSCR, downloads, installs, sealed evaluation, manuscript, ICME, or Paper B work executed.
