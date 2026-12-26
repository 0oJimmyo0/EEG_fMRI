# A3-4 Scientific Report — Independent Audio-Visual Validation (CREMA-D)

**Status:** `A3_4_COMPLETE_VERIFIED_STOP_AFTER_A3_4`  
**Branch / Starting HEAD / Freeze:** `codex/acmmm-audit` / `c9bfc5bd4898b8d9b085d9a87e8d6406ad825449` / `c92aa9a6662dc5bdab46eaf35b3cf267b796d3e1`  
**Classifications:**
- **Architecture selectivity (`D_arch`):** **`ATTENUATED_REPLICATION`** *(raw NLL inconclusive `+0.0094`; speaker-disjoint temp-calibrated NLL significantly positive **`+0.0124 [+0.0047, +0.0200]`**, `p_two_bonf = 0.00256` — ~`18×` attenuated vs CoMM `+0.2290`, matching Gate 2's confusion-channel prediction `+0.007–+0.009`!)*
- **Masking benefit (`M_B`):** **`NO_MASKING_BENEFIT_EQUIVALENT_TO_INTACT`** *(strict Bonferroni `M=2` TOST equivalence at `±0.01` nats on BOTH raw **`-0.0035, p_bonf = 0.00872`** and calibrated **`-0.0006, p_bonf = 6.42e-8`** NLL across `14` unseen speakers; `INTACT_L2` matches both GKL variants without a variance head!)*

**Frozen Protocol:** [A3_4_FROZEN_PROTOCOL.json](A3_4_FROZEN_PROTOCOL.json)  
**Receipts:** [Gate 1/2 Prepare & Probes](receipts/A3_4_GATE12_PREPARE_RECEIPT.json) · [Gate 3/4 Results](receipts/A3_4_GATE34_RESULTS_RECEIPT.json) · [Gate 4 Zero-Import Verifier](receipts/A3_4_GATE4_VERIFY_RECEIPT.json) (`5/5`, `15` manifests, `420/420` `.npz`, `max_metric_err = 2.22e-16`, `max_stat_err = 5.33e-15`, tamper rejected).  
**Compute & Storage:** `2` A6000 Slurm shards (`15533175`: `00:08:41`, `15533176`: `00:05:52`, both `ExitCode 0:0`; total **`0.242 / 12.0` A6000 GPU-h**); private stage **`106 MiB / 6.0 GiB`**; `0` downloads, `0` installs, `0` backbone training.

---

## 1. Gate 1–2 — Matched Construction & Outcome-Blind Confusion-Channel Prediction

- **Feature alignment & dedup verified:** Audio features map via `audio_source_clip_id` (`max_dup_diff = 0.000e+00` across all `4` roles); video features map via `video_clip_id`; true base emotions come from `clip_emo[clip_id]`.
- **Zero speaker overlap across all `4` roles:** `source_train` (`43` spks: `B_low = 1,161`, `B_full = 3,870`, nested `3/10` per spk/cell), `source_select` (`10` spks: `900` pairs, selection/early stop), `source_assess` (`10` spks: `900` pairs, **temperature calibration ONLY** — fixes A3-3B's `val_sel`/`val_cal` image overlap!), `development_assess` (`14` spks: `1,260` pairs, evaluation ONLY). Every pair is within-speaker, distinct-clip, uniform 3×3, balanced across speakers, and identical across `Task_A`/`Task_B`.
- **Disclosure:** Frozen 6-class `Audio_ResNet` (`56.85%`) and `Video_ResNet` (`57.32%`) were trained on `source_train + source_select` (`53` speakers). Synthetic Task A/B relabeling is NOT natural irony detection.
- **Gate 2 training-only probes & confusion-channel prediction (zero `development_assess` labels):**

| Semantic Grouping | Audio `source_assess` Acc | Video `source_assess` Acc | Predicted `B−A` Gap | Oracle Gap | Attenuation Ratio |
|---|---:|---:|---:|---:|---:|
| `G0_valence_arousal` | `61.6%` | `66.0%` | **`+0.00714`** | `+0.30805` | **`2.32%`** |
| `G1_approach_withdraw` | `68.3%` | `69.0%` | **`+0.00732`** | `+0.30805` | **`2.38%`** |
| `G2_valence_split_alt` | `68.7%` | `68.1%` | **`+0.00868`** | `+0.30805` | **`2.82%`** |

---

## 2. Gate 3 — Aggregate Evaluation (`5` Paired Seeds × `3` Groupings = `420` Fits)

Mean `raw_nll / cal_nll / acc / macro-F1 / ECE / ||l|| / T`:

| Budget | Task | `U_AUDIO` | `U_VIDEO` | `NL_ADD` | `CONCAT` | `MASKED_GKL` | `INTACT_GKL` | `INTACT_L2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `B_low` | `Task_A` | `1.054/1.015` (`46.7%`) | `1.147/1.074` (`41.0%`) | `1.105/.975` (`52.0%`, `T=2.29`) | `.974/.964` (`53.9%`) | `.974/.963` (`54.3%`) | `.975/.962` (`54.6%`) | **`.973/.961`** (`54.5%`) |
| `B_low` | `Task_B` | `1.053/1.014` (`46.5%`) | `1.145/1.073` (`40.9%`) | `1.129/.985` (`49.9%`, `T=2.35`) | `.970/.964` (`52.0%`) | `.973/.964` (`52.6%`) | `.977/.962` (`53.5%`) | **`.977/.962`** (`53.7%`) |
| **`B_full`** | `Task_A` | `1.063/1.011` (`46.9%`) | `1.151/1.069` (`41.6%`) | `1.175/.971` (`53.8%`, `T=2.76`) | `1.076/.962` (`54.9%`, `T=2.08`) | `.999/.960` (`55.2%`, `T=1.50`) | `.993/.961` (`55.0%`, `T=1.44`) | **`.991/.960`** (`55.0%`, `T=1.44`) |
| **`B_full`** | `Task_B` | `1.065/1.011` (`47.1%`) | `1.152/1.071` (`40.7%`) | `1.158/.981` (`50.8%`, `T=2.65`) | `1.050/.960` (`54.4%`, `T=2.05`) | `.990/.958` (`55.1%`, `T=1.55`) | **`.986/.958`** (`55.2%`, `T=1.49`) | `.987/.958` (`55.2%`, `T=1.49`) |

**Penalty boundary selections (`60` cells/method):** Unlike CoMM (which saturated the **lower** edge `0.01`), noisy CREMA-D pushed **`MASKED_GKL` (`59/60`), `INTACT_GKL` (`58/60`), and `INTACT_L2` (`59/60`) onto the UPPER edge `0.1`**, confirming that noisier real audio-visual embeddings require stronger regularization (`T ≈ 1.44–1.55` vs `2.05–2.76` unregularized).

---

## 3. Gate 4 — Speaker-Level Primary Inference (`n = 14, df = 13`, Bonf `M = 2`)

| Budget | Scale | Contrast | Mean (nats) | Bonf 95% CI | `p_two_bonf` | Bonf TOST `±0.01` (`p_bonf`) | NI `p_bonf` (UB) |
|---|---|---|---:|---:|---:|---:|---:|
| **`B_full`** | **`raw_nll`** | `D_arch` | `+0.0094` | `[-0.0138, +0.0325]` | `0.6506` | `0.9450` (No) | `0.9450` (`+0.0291`) |
| **`B_full`** | **`raw_nll`** | **`M_B`** | **`-0.0035`** | `[-0.0088, +0.0019]` | `0.2530` | **`0.00872` (YES ✓)** | **`2.54e-5`** (`+0.0011`) ✓ |
| **`B_full`** | **`cal_nll`** | **`D_arch`** | **`+0.0124`** | **`[+0.0047, +0.0200]`** | **`0.00256`** | `1.0000` (No) | `1.0000` (`+0.0189`) |
| **`B_full`** | **`cal_nll`** | **`M_B`** | **`-0.0006`** | `[-0.0028, +0.0016]` | `1.0000` | **`6.42e-8` (YES ✓)** | **`1.56e-8`** (`+0.0013`) ✓ |
| `B_low` | `raw_nll` | `D_arch` | `+0.0282` | `[+0.0131, +0.0433]` *(nom)* | `0.0014` *(nom)* | `0.9892` | — |
| `B_low` | `cal_nll` | `D_arch` | `+0.0098` | `[+0.0021, +0.0175]` *(nom)* | `0.0161` *(nom)* | `0.4786` | — |
| `B_low` | `cal_nll` | `M_B` | `-0.0016` | `[-0.0056, +0.0024]` *(nom)* | `0.4006` *(nom)* | **`0.0003` (YES ✓)** | — |

- **Seed-level variability (`B_full, n=5, df=4`):** `cal D_arch = +0.0124 (sd=0.0044)`, `cal M_B = -0.0006 (sd=0.0009, tost_p_bonf = 0.00002)`.
- **Mapping sensitivity (`B_full raw_nll`):** `D_arch`: `G0 +0.0225`, `G1 +0.0021`, `G2 +0.0035`; `M_B`: `G0 -0.0070 (tost_p=0.0190)`, `G1 +0.0012 (0.0669)`, `G2 -0.0046 (0.0016)`.

---

## 4. Cross-Benchmark Synthesis: CoMM (`A3-2R/A3-3B-R`) vs CREMA-D (`A3-4`)

| Dimension | CoMM Trifeatures (`A3-2R / A3-3B-R`) | CREMA-D Audio-Visual (`A3-4`) |
|---|---|---|
| Modality pair & probe accuracy | Synthetic RGB `(texture, color)`, `95.3–99.3%` | Real AV `(Audio_ResNet, Video_ResNet)`, `61.6–69.0%` |
| Predicted `B−A` gap (oracle `+0.308`) | Near-oracle (clean features) | `+0.0071–+0.0087` (`2.3–2.8%` of oracle) |
| Empirical `D_arch` (`CONCAT` vs `NL_ADD`) | **`+0.2290 [+0.1874, +0.2705]`** (`B8190`) | Raw `+0.0094` (inconcl.); **Cal `+0.0124 [+0.0047, +0.0200]`** |
| Empirical `M_B` (`INTACT_GKL − MASKED_GKL`) | `B1026`: `-0.0039` (`p_bonf=0.077`, NI `0.005`) | **`-0.0035` (`p_bonf=0.0087`)**; **Cal `-0.0006` (`p_bonf=6.4e-8`)** |
| Penalty boundary behavior | Hit lower edge `0.01` (`60/60`) | Hit upper edge `0.1` (`58–59/60`) |
| Simpler `INTACT_L2` vs `MASKED_GKL` | Matches/beats without variance head | Matches (`cal .960/.958`, `acc 55.0/55.2%`) |

**Takeaway:** Representation quality directly controls how large the empirical interaction gap appears—matching our confusion-channel theory quantitatively—yet across **both** clean synthetic CoMM and noisy real audio-visual CREMA-D, **random-mask Gaussian KL SynIB confers zero detectable advantage over intact Gaussian KL or simple logit-L2 shrinkage** (`M_B` strictly TOST-equivalent within `±0.01` nats on CREMA-D).

**Explicit STOP after A3-4.** No backbone training, MSCR, new datasets, downloads, installs, sealed evaluation, manuscript, ICME, or Paper B work executed.
