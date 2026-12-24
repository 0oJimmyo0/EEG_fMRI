# A2-S7D-R Audit Report — Methodological Erratum, Supervision Ledger, and Neural Replay

**Status:** `A2_S7DR_COMPLETE_VERIFIED_STOP_AFTER_A2S7DR`  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `ae0f6563042f107dc62957b24989962270d2365b`  
**Frozen Config:** `A2S7DR_FROZEN_AUDIT_CONFIG.json` SHA-256 `4542429a311e2b36be84f60a0d54566039cd887fb75498f8816434d3978e59eb`  
**Historical Preservation:** All A2-S7D (`A2S7D_FROZEN_EXPERIMENT_CONFIG.json`, `A2S7D_SCIENTIFIC_RESULTS_RECEIPT.json`, `A2S7D_INDEPENDENT_VERIFICATION_RECEIPT.json`, `A2S7D_SCIENTIFIC_REPORT.md`) and A2-S7C-R2 (`A2S7CR2_FROZEN_EXPERIMENT_CONFIG.json`) artifacts verified **byte-identical**.

## 1. Executive Summary of Audit Findings

A2-S7D-R audited every methodological edge case in A2-S7D without modifying historical files. **The core scientific conclusions of A2-S7D survive**, with **four explicit methodological corrections/qualifications** that must accompany any citation of A2-S7D:

1. **Supervision accounting correction (`Task 2`):** Nominal budgets `n = {256, 1024, 4096}` are **per-fit training-prefix sizes**, NOT total unique pair/image supervision consumed by selection + outer refit (`n=256` consumes `4,088.5` unique pairs = `15.97×` nominal and `2,321.7` unique images; `n=1024` consumes `7,128.7` = `6.96×`; `n=4096` consumes `19,204.9` = `4.69×`). Inner-fold train/val source-image overlap is **0** across all 30 seed×budget rows.
2. **Multiplicity correction (`Task 1`):** Under stricter Bonferroni families (`M=72` Task 2, `M=48` Task 3 utility, `M=96`/`192` Task 3 EMAP), **1/72** Task 2 contrast changed (`d32 n=4096 E_ADD_vs_PREV` negative→inconclusive) and **2** Task 3 `L_D1` cells lost practical-positive support (`raw n=4096 nat MIF` drops at `M=96`; `d32 n=4096 nat LRTF` drops at `M=192`). **All 3 joint-positive cells (`U>0` AND `L_D1>0` AND beating `PREV`) remain invariant under all three schemes** (`d32 n=4096 nat MIF`, `d32 n=4096 bal MIF`, `raw n=4096 bal LRTF`).
3. **Zero-init `RES` causal language correction (`Task 3`):** Zero final-layer init only zeros `residual[0]` gradients on **step 1** (`step1_grad_res_first=0.0`, `step1_grad_res_last=0.22–0.33`). Across training, `RES` residual weights move substantially (`L2 = 1.36–1.93`), and replacing zero init with `Normal(0, 1e-2)` yields **identical** NLL/AUROC/best_epoch (`2–4`). Thus, `RES` failure is **not** a permanent zero-init trap — it reflects early stopping at epoch `2–4` under dominant additive gradients (`~6×` larger) and non-multiplicative MLP residual bias.
4. **Regime D nested cross-fitting verification (`Task 2`):** Strictly nested inner-fold probe CV/PCA confirms historical Regime D results are **materially preserved**: `n=1024, 4096` NLL shifts are `≤0.0015` nats (`d32`: `-0.0003`/`-0.0007`; `raw`: `+0.0015`/`+0.0007`), and `n=256` shifts are `-0.0029` (`d32`) / `-0.0066` (`raw`).

## 2. Task 1 — Multiplicity & Direct `E_BILINEAR` vs Neural Contrasts

Receipt: `A2S7DR_TASK1_INFERENCE_AUDIT_RECEIPT.json` (max reconstruction error `0.0`).

- **Task 3 utility vs `PREV` (`M=48`):** Only **3 / 48** cells beat `PREV` with adjusted practical-positive support (`n=256/1024`: **0 / 32** cells):
  - `d32 n=4096 nat MIF`: **`+0.0436 [+0.0264, +0.0608]`** | `L_D1 = +0.1232 [+0.0595, +0.1869]` (M=192, excludes 0.005)
  - `d32 n=4096 bal MIF`: **`+0.0329 [+0.0185, +0.0472]`** | `L_D1 = +0.0988 [+0.0105, +0.1870]` (M=192, excludes 0.005)
  - `raw n=4096 bal LRTF`: **`+0.0414 [+0.0182, +0.0645]`** | `L_D1 = +0.1603 [+0.0317, +0.2889]` (M=192, excludes 0.005)
- **Retrospective `E_BILINEAR` vs expressive neural (`d32`, `M=24` Bonferroni):** At `n=4096`, convex `E_BILINEAR` significantly beats **7 / 8** expressive neural models (`nat MIF +0.0301 [+0.0191,+0.0411]`, `bal MIF +0.0408 [+0.0322,+0.0493]`, `nat LRTF +0.0745 [+0.0588,+0.0901]`, `nat CONCAT +0.0796 [+0.0634,+0.0959]`, `nat RES +0.0843 [+0.0646,+0.1040]`, `bal CONCAT +0.0867`, `bal RES +0.0826`; `bal LRTF +0.0552 [-0.0458,+0.1561]` inconclusive). At `n=1024`, `E_BILINEAR` beats both `nat MIF (+0.0235)` and `bal MIF (+0.0272)`. **Convex bilinear inductive bias clearly dominates expressive neural capacity on `d32`.**

## 3. Task 3 — Deterministic Neural Replay, Exhaustive EMAP & `RES` Diagnostic

Receipt: `A2S7DR_TASK3_NEURAL_AUDIT_RECEIPT.json` (run on 1× A6000 GPU, `157.1s` = `0.044` GPU-h).

- **12 / 12 representative deterministic replays** (covering all 5 multimodal archs, `d32` & `raw`, `natural` & `balanced_prior_corrected`, `{256, 1024, 4096}`, seeds `42` & `1042`): **`max_nll_abs_diff = 0.0`** (exact bitwise match!).
- **Independent exhaustive nonlinear EMAP verification** (direct weighted double loop on refitted neural network outputs with prior offset and logit centering): **`max_emap_exhaustive_err = 3.62e-7`** (float32).
- **Disclosure:** Original A2-S7D did not save neural `state_dict` checkpoints; these are deterministic exact reruns from identical seeds, code, data, and hyperparameters.

## 4. Independent Verification, Resources, and Stop Boundary

- **`A2S7DR_INDEPENDENT_VERIFICATION_RECEIPT.json`:** `A2S7DR_INDEPENDENT_VERIFICATION_VERIFIED` — **7 / 7 checks passed** (zero production imports; 5/5 historical pins byte-identical; 3/3 official refs pinned; independent M=192 CI error `<=1e-12`; 30/30 ledger rows 0 overlap; neural replay/EMAP/RES bounds verified; tamper sentinels detected; stage storage `0.0001 GiB` << `4 GiB` cap).
- **Resources:** CPU `<0.2 / 12.0` core-h; GPU **`0.044 / 2.0`** A6000 GPU-h; storage **`<0.01 / 2.0`** GiB; transfer **`0 / 0`** MB; `0` installs.
- **Stop boundary:** **STOP after A2-S7D-R.** No A2-S7E, new datasets, sealed/reserve access, or manuscript preparation.
