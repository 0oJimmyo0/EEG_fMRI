# A3-3A Scientific Report — SynIB Interaction-Selectivity Evaluation

**Status:** `A3_3A_COMPLETE_VERIFIED_STOP_AFTER_A3_3A`  
**Classification:** **`GENERIC_REGULARIZATION_GAIN`** + **`HIGHER_PID_TASK_PREFERENCE`** *(mixed outcome; NO selective gain for LP-infeasible `Task B`)*  
**Branch / Starting HEAD / Freeze:** `codex/acmmm-audit` / `18cb2f95e6bd404f801facd0507dfcf6f83c5d76` / `e944e99e7fdc3901ec6268382a04e8afe8675412`  
**Official SynIB Pin:** `kkontras/SynIB` commit `3f3d3b86b7487a51175fe362e3b911ddd4c06e16` (`arXiv:2606.09853`, MIT)  
**Frozen Protocol:** [A3_3A_FROZEN_PROTOCOL.json](A3_3A_FROZEN_PROTOCOL.json)  
**Receipts:** [Gate 1 Fidelity](receipts/A3_3A_GATE1_FIDELITY_RECEIPT.json) (`5/5`) · [Gate 2 Results](receipts/A3_3A_GATE2_RESULTS_RECEIPT.json) · [Gate 3 Independent Verifier](receipts/A3_3A_GATE3_INDEPENDENT_VERIFICATION_RECEIPT.json) (`3/3`, `1,200/1,200` `.npz`, `max_metric_err = 2.98e-16`, `max_ci_err = 5.55e-17`, tamper rejected).  
**Compute:** `3` A6000 Slurm allocations (`15531452`: `02:00:13` timeout at `585/600`, `15531453`: `01:59:01`, `15532482`: `00:06:07` resume; total **`4.089 / 12.0` A6000 GPU-h**, max `2` concurrent; `0` downloads, `0` installs, `0` backbone training).

---

## 1. Gate 0–1 — Official Source Audit & Fidelity Matrix

Line-by-line inspection of `src/synib/models/vlm/synib_mask_model.py` (`3f3d3b86...`) uncovered **two material paper/code details** reproduced faithfully:
1. **Batch-permutation fill (`lines 723–726`):** Even when `perturb.fill="ema"` is configured, `get_random_mask_multiclass` comments out `noise_fn(z, ema)` and fills masked coordinates with `eps = z[torch.randperm(z.size(0))]` (`p_destroy = 0.20`).
2. **Anchor indexing (`lines 1299–1300`):** In `FusionIBModel_Mask_U`, `pred_randmask0` (`z1` clean, `z2` masked) is anchored to `uni_pred_2.detach()`, and `pred_randmask1` (`z1` masked, `z2` clean) is anchored to `uni_pred_1.detach()`.
3. **Gate 1 fixture verification (`5/5`):** Zero-penalty parity **`0.0`** across all 4 regularized methods vs `VANILLA`; Gaussian KL diff **`0.0`**; forward unimodal-anchor KL diff **`5.96e-8`** (`detach` verified); empirical destroy rate **`0.20017`**; finite gradients across all `5` methods.

---

## 2. Gate 2 — Controlled 10-Seed Evaluation on A3-2R `perm_no_self` (`1,200` Fits)

Aggregate NLL / Accuracy / 10-bin ECE across `10` independent paired data seeds (averaging `2` mappings × `2` init seeds within each seed):

| Budget | Task | `VANILLA` | `SYNIB_RAND_GAUSS` | `CTRL_CONF_PEN` (no mask!) | `SYNIB_RAND_U` | `CTRL_MASK_CE` (no KL!) |
|---|---|---:|---:|---:|---:|---:|
| **`B1026`** | `Task_A` | `0.6163` (`78.4%`, `.085`) | **`0.3543` (`87.8%`, `.036`)** | **`0.3661` (`87.1%`, `.039`)** | `0.6579` (`72.1%`, `.068`) | `0.6017` (`80.4%`, `.093`) |
| **`B1026`** | `Task_B` | `0.5367` (`84.1%`, `.085`) | **`0.3193` (`88.9%`, `.032`)** | **`0.3281` (`88.5%`, `.030`)** | `0.6104` (`75.2%`, `.058`) | `0.5370` (`85.0%`, `.085`) |
| `B4095` | `Task_A` | `0.3008` (`93.4%`, `.043`) | `0.1711` (`95.0%`, `.039`) | **`0.1604` (`95.0%`, `.027`)** | `0.2556` (`91.7%`, `.034`) | `0.2879` (`94.3%`, `.043`) |
| `B4095` | `Task_B` | `0.2448` (`93.6%`, `.041`) | `0.1742` (`94.9%`, `.039`) | **`0.1648` (`94.9%`, `.028`)** | `0.2318` (`92.2%`, `.029`) | `0.2742` (`93.9%`, `.044`) |
| `B8190` | `Task_A` | `0.2531` (`94.2%`, `.039`) | `0.1600` (`95.5%`, `.038`) | **`0.1475` (`95.5%`, `.025`)** | `0.1880` (`94.1%`, `.024`) | `0.2750` (`95.0%`, `.040`) |
| `B8190` | `Task_B` | `0.2242` (`94.5%`, `.038`) | `0.1593` (`95.5%`, `.039`) | **`0.1419` (`95.8%`, `.027`)** | `0.1807` (`94.1%`, `.023`) | `0.2353` (`94.9%`, `.038`) |

---

## 3. Gate 3 — Paired Selectivity Inference (`10` Data Seeds, `df = 9`, Bonferroni `M = 6`)

$$G_t = \mathrm{NLL}(\text{VANILLA})_t - \mathrm{NLL}(M)_t, \qquad D_{\text{syn}} = G_B - G_A.$$

| Budget | Method | `G_A` Mean `[95% CI]` | `G_B` Mean `[95% CI]` | **`D_syn` `[95% CI]`** | **`D_syn` `[Bonf M=6]`** |
|---|---|---:|---:|---:|---:|
| **`B1026`** | **`SYNIB_RAND_GAUSS`** | `+0.2619` (`[.., +0.290]`) | **`+0.2175`** | **`-0.0444 [-0.0704, -0.0185]`** | **`[-0.0830, -0.0058]`** |
| **`B1026`** | `CTRL_CONF_PEN` | `+0.2501 [+0.2242, +0.2761]` | `+0.2087 [+0.1837, +0.2336]` | **`-0.0415 [-0.0714, -0.0115]`** | `[-0.0861, +0.0031]` |
| **`B1026`** | `SYNIB_RAND_U` | `-0.0416` | `-0.0736` | **`-0.0320 [-0.0603, -0.0037]`** | — |
| **`B1026`** | `CTRL_MASK_CE` | `+0.0146 [-0.0044, +0.0335]` | `-0.0003 [-0.0379, +0.0373]` | `-0.0148 [-0.0595, +0.0298]` | `[-0.0812, +0.0515]` |
| `B8190` | **`SYNIB_RAND_GAUSS`** | `+0.0931 [+0.0634, +0.1229]` | `+0.0648 [+0.0421, +0.0875]` | **`-0.0283 [-0.0443, -0.0124]`** | **`[-0.0521, -0.0046]`** |
| `B8190` | `CTRL_CONF_PEN` | `+0.1057 [+0.0769, +0.1344]` | `+0.0823 [+0.0618, +0.1028]` | **`-0.0233 [-0.0405, -0.0062]`** | `[-0.0488, +0.0021]` |
| `B8190` | `SYNIB_RAND_U` | `+0.0651 [+0.0338, +0.0964]` | `+0.0434 [+0.0233, +0.0635]` | `-0.0217 [-0.0507, +0.0073]` | `[-0.0648, +0.0215]` |
| `B8190` | `CTRL_MASK_CE` | `-0.0219 [-0.0540, +0.0102]` | `-0.0111 [-0.0331, +0.0109]` | `+0.0108 [-0.0318, +0.0533]` | `[-0.0525, +0.0740]` |

---

## 4. Key Findings & Strongest Reviewer Objections

1. **`SYNIB_RAND_GAUSS`'s massive gain is generic confidence regularization, NOT cross-modal masking:** Removing masking completely (`CTRL_CONF_PEN`, intact-input Gaussian KL) matches `SYNIB_RAND_GAUSS` at `B1026` (`0.366/0.328` vs `0.354/0.319`) and **beats** it on raw NLL & ECE at both `B4095` (`0.160/0.165` vs `0.171/0.174`) and `B8190` (`0.148/0.142` vs `0.160/0.159`). Meanwhile, masking alone (`CTRL_MASK_CE`, zero KL) yields **zero** reliable gain!
2. **NO selective advantage for LP-infeasible `Task B`:** Across `B1026` and `B8190`, `SYNIB_RAND_GAUSS` yields **significantly negative `D_syn` even after Bonferroni `M=6`** (`-0.0444 [-0.0830, -0.0058]` at `B1026`, `-0.0283 [-0.0521, -0.0046]` at `B8190`) — gaining **more on strictly additive `Task A` (higher `S_PID = 0.791`)** than on LP-infeasible `Task B` (lower `S_PID = 0.520`)!
3. **Strongest reviewer objections:** (a) Only the random-mask variant was tested (not the learned-mask variant); (b) CoMM uses frozen ResNet-18 embeddings rather than end-to-end fine-tuned backbones; (c) `SYNIB_RAND_U` reproduces official lines `1299–1300` (which pairs `randmask0` with `uni_pred_2`). All three are disclosed explicitly as scope boundaries — no universal claim is made against SynIB's end-to-end or learned-mask variants.

**Explicit STOP after A3-3A.** No MSCR, CREMA-D, new datasets, sealed evaluation, manuscript preparation, ICME, or Paper B work executed.
