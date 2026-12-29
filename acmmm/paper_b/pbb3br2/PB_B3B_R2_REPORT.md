# PB-B3B-R2 Report — Final Bounded Physical Mechanism Validation

**Classification:** `RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS` (OpenPack v1.0.0, DOI `10.5281/zenodo.8145223`, commit `0485a97c508c74018320dfc3eb90a1b6bc2d7d54`).  
**JEPA official references:** `github.com/facebookresearch/ijepa`, `github.com/facebookresearch/jepa` (`torch.no_grad()` + `.detach()` stop-gradient target encoder, cosine EMA `m ∈ [0.996, 1.0]`).  
**PyTorch masking reference:** `nn.MultiheadAttention(..., key_padding_mask=ctx_pad_mask)` (`True` = ignored padding token, per official PyTorch docs).  
**Freeze commit:** `58f372c164d9fb5485985ac64096ce901104326f` (PB-B3B & PB-B3B-R1 preserved untouched).  
**Errata:** [CMJ_PBB3BR2_ERRATA.json](CMJ_PBB3BR2_ERRATA.json) (`ERR-B3BR2-01..06`).  
**Access boundary:** Trained ONLY on S1 visual (`U0101/0102/0104`). `U0206/0208/0209` exposed diagnostic evaluation ONLY. Zero target fitting, anchors, IMU-only, sealed workers, downloads, or pretrained weights. PoseWarper stage-2 temporal provenance limitation preserved (`ISS-05`).

---

## 1. Repaired Verification & Raw Data Audits

- **Repaired R1 verifier (`pbb3br1_r2_repaired_verify.py`):** Replaced hardcoded `pbb3br1_standalone_verify.py:73` check. Clean replay passed **`6/6`** ([CMJ_PBB3BR1_REPAIRED_VERIFICATION_RECEIPT.json](CMJ_PBB3BR1_REPAIRED_VERIFICATION_RECEIPT.json)): `18,497/0` raw disjoint windows, S1 normalization parity **`0.0`**, `source_mean` parity `3.64e-7`, `E_future_phys` native replay **`3.58e-7`**, `F_jepa_pooled` `effR` error `0.0022`, real optimizer pre/post EMA **`0.0`**. All **5/5** real corruption modes (Slurm `15576177_0..4`: `timestamps`, `targets`, `weights`, `metrics`, `ema`) exited with **`code 1`**.
- **R2 raw post-cutoff leakage & masking audit:** `ctx_diff = 0.0`, `fut_diff = 5.001` (`passed = True`). `18,497 / 0` strictly disjoint 3s windows (`S1=9889`, `U02=8608`, `within_op_S1=5527`); `dup_ctx=127`, `dup_fut=117`, `max_dt_miss_ctx=498 ms`, `max_dt_miss_fut=230 ms`, `clip_frac=0.00436`, `scale q05/q50/q95 = [86.6, 157.7, 185.8]`, `mean_ub_conf=0.8278`, `frac_low_conf_ub=0.00401`.
- **Actual-dt & masking fixes:** Masked `12-d` upper-body mean displacement primary, actual raw `dt` masked mean wrist speed secondary/ablation. Token JEPA cross-attention applies `key_padding_mask=(ctx_valid==0)` AND masks invalid future tokens in the MSE loss.

---

## 2. Static Pose vs Temporal Dynamics (Masked Displacement, S1→U02, LOWO-Tuned)

| Model | `3s` MSE | `3s` MAE | `q50` / `q90` L2 | `1s` MSE | Role |
|---|---:|---:|---|---:|---|
| `persistence_zero_disp` | `0.1460` | `0.2122` | `0.679 / 1.816` | `0.0803` | Null |
| `source_mean_disp` | `0.1461` | `0.2136` | `0.681 / 1.824` | `0.0804` | Source mean |
| `source_mean_fut_pose_minus_cur_pose` | `0.1776` | `0.2466` | `0.777 / 1.891` | `0.1626` | Static target mean |
| `constant_velocity_raw` | `1.5002` | `0.6182` | `1.994 / 5.782` | `0.2049` | Undamped velocity |
| `constant_velocity_lowo_ridge` | `0.1469` | `0.2188` | `0.703 / 1.848` | `0.0790` | Damped velocity |
| `genuine_F0_ridge` | `0.1350` | `0.2117` | `0.694 / 1.713` | `0.0782` | Handcrafted F0 |
| `last_frame_ridge` | `0.1183` | `0.2073` | `0.653 / 1.659` | `0.0726` | **Static pose** |
| `last_frame_mlp` | `0.1222` | `0.1991` | `0.621 / 1.527` | `0.0807` | Static nonlinear |
| **`last3_ar_ridge`** | **`0.1101`** | `0.1997` | `0.623 / 1.569` | **`0.0675`** | Short temporal |
| **`full_context_ridge`** | **`0.1077`** | **`0.1963`** | `0.641 / 1.504` | `0.0693` | Full 3s linear |

- **Static vs temporal separation:** Moving from `persistence_zero_disp` (`0.1460`) to pure static `last_frame_ridge` (`0.1183`) accounts for **`-0.0277` (`72%`)** of the total reduction achieved by `full_context_ridge` (`0.1077`). Adding temporal history adds a real, consistent **`-0.0082` (`last3_ar_ridge`) to `-0.0106` (`full_context_ridge`)** beyond static pose (`1s`: `0.0726 → 0.0675`).

---

## 3. Matched Representation Controls (3 Paired Seeds, Independent RNG Streams)

| Arm | `d3` Ridge | `d3` MLP | `d1` Ridge | `nat3` | `effR` | Pair Cov |
|---|---:|---:|---:|---:|---:|---:|
| `B_rand_frozen` | `0.1265` | `0.1301` | `0.0761` | — | `33.8` | — |
| **`E_future_phys_disp`** | **`0.1167`** | **`0.1094`** | **`0.0728`** | **`0.1114`** | `27.8` | — |
| `E_future_phys_disp_spd_ablation` | `0.1200` | `0.1128` | `0.0829` | `0.1132` | `31.7` | — |
| `F_jepa_pooled_correct` | `0.1285` | `0.1254` | `0.0744` | — | **`75.6`** | `100%` |
| `F_jepa_pooled_global_wrong` | `0.1252` | `0.1420` | `0.0765` | — | `37.7` | `100%` |
| `F_jepa_pooled_matched_wrong` | `0.1400` | `0.1356` | `0.0789` | — | `47.7` | `99.51%` |
| **`F_jepa_pooled_pose_matched_neg`** | `0.1293` | **`0.1252`** | `0.0764` | — | **`71.2`** | `99.51%` |
| `G_jepa_token_correct` | `0.1271` | `0.1247` | `0.0739` | — | **`73.9`** | `100%` |
| `G_jepa_token_global_wrong` | `0.1303` | `0.1467` | `0.0801` | — | `39.3` | `100%` |
| `G_jepa_token_matched_wrong` | `0.1414` | `0.1367` | `0.0792` | — | `50.8` | `99.51%` |
| **`G_jepa_token_pose_matched_neg`** | `0.1290` | **`0.1280`** | `0.0762` | — | **`70.9`** | `99.51%` |

- **Displacement-only vs speed auxiliary ablation:** `E_future_phys_disp` beats `E_future_phys_disp_spd_ablation` on **every** metric (`d3r -0.0033`, `d3m -0.0034`, `d1r -0.0101`, `nat3 -0.0018`). `E_future_phys_disp` MLP (`0.1094`) beats static `last_frame_ridge` (`0.1183`) and `last3_ar_ridge` (`0.1101`), while trailing linear `full_context_ridge` (`0.1077`).
- **Critical pose-matched negative discovery:** Both global wrong and same-worker/session/op matched wrong futures sharply degrade `effR` (`75.6→37.7/47.7`, `73.9→39.3/50.8`) and MLP 3s MSE (`0.1254→0.1420/0.1356`, `0.1247→0.1467/0.1367`). **Holding pose constant (`pose_matched_neg`) recovers nearly all of both** (`effR 71.2 / 70.9`, `d3m 0.1252 / 0.1280`), while 1s `d1r` retains a small gap favoring `correct` (`0.0744 vs 0.0764`, `0.0739 vs 0.0762`).
- **Sensitivities:** Within-operation sampling (`n=5527`) worsens `E` (`0.1167→0.1345`); **6s context** (`9,237/0` disjoint) improves **both** `E` (`0.1167→0.1088`) and `G_jepa_token` (`0.1271→0.1176`).

---

## 4. 100× Temporal Controls & Semantic Evaluation

- **100× Temporal Controls (3 seeds mean, physical 3s MSE / semantic `regC λ=0` T1):**
  - `B_rand_frozen`: completely order-invariant (`phys=0.1265` across all controls; `sem=0.4314–0.4321`).
  - `E_future_phys_disp`: strongly order-sensitive (`phys_native: 0.1114` vs `rev=0.3417, frame=0.2111, blk5=0.2362, lfp=0.1435`; `sem: 0.3890` vs `rev=0.3173`).
  - `F_jepa_pooled_correct`: `phys: 0.1285` vs `rev=0.1536, frame=0.1449, blk5=0.1453, lfp=0.1316`; `sem: 0.4293` vs `rev=0.3702`.
  - `G_jepa_token_correct`: `phys: 0.1271` vs `rev=0.1599, frame=0.1460, blk5=0.1469, lfp=0.1301`; `sem: 0.4260` vs `rev=0.3745, lfp=0.4258` (preserving the last frame leaves semantic Top-1 virtually unchanged!).
- **Semantic anticipation (`regC_h3` / `regB_h3`):**
  - `regC_h3 λ=1`: `prior_only=0.8276`, `hist_resid=0.8498`, `A_F0=0.8503`, learned arms `0.8273–0.8350` (all session/box bootstrap 95% CIs vs `A_F0` strictly `< 0`: `[-0.0327, -0.0069]`; `frac_directed_overcomes_gap = 0.0` on all `271` unique wrong rows).
  - `regB_h3 λ=0`: `F_jepa_pooled` (`0.4160`) and `G_jepa_token` (`0.4097`) slightly beat `A_F0` (`0.3945`) and `B_rand` (`0.3843`), while `λ=1` ties (`0.8321` vs `0.8325`).

---

## 5. Mechanistic Verdicts (Distinguishing Static, Temporal, JEPA & Cross-Modal Feasibility)

- **Static pose:** **DOMINANT** — explains `72%` of the 3s displacement MSE gain over persistence (`0.1460 → 0.1183`).
- **Temporal dynamics:** **SUPPORTED** — adds a real, order-sensitive `-0.0082` to `-0.0106` 3s MSE gain (`last3_ar=0.1101`, `full_context_ridge=0.1077`, `E_future_phys_disp` MLP `0.1094` / native `0.1114`).
- **JEPA incremental utility:** **NOT ESTABLISHED BEYOND STATIC POSE** — while beating global and op-matched wrong futures, pose-matched negatives recover almost all `effR` (`71.2/70.9 vs 75.6/73.9`) and 3s MLP MSE (`0.1252/0.1280 vs 0.1254/0.1247`), and preserving the last frame leaves `G_jepa_token` semantic Top-1 unchanged (`0.4258 vs 0.4260`).
- **Cross-modal feasibility:** **FEASIBLE FOR PHYSICAL/MOTION TARGETS** (semantic procedural-prior dominance does not preclude cross-modal fusion on physical motion/short-horizon targets, where `last3_ar`, `full_context_ridge`, and `E_future_phys_disp` show genuine temporal signal).

---

## 6. Verification & Resources

- **Slurm GPU job `15576171`:** `COMPLETED (0:0)`, `00:36:53` wall, `37:54.315` CPU, `3.18 GiB` peak RSS, `1× RTX A6000` (`0.615` GPU-h).
- **R1 repaired verifier & corruptions (`15576177_0..4`):** clean `6/6 PASSED`; `5/5` real corruptions rejected (`exit=1`).
- **R2 independent verifier & corruptions (`15576443_0..5`):** clean **`8/8 PASSED`** ([CMJ_PBB3BR2_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBB3BR2_FINAL_VERIFICATION_RECEIPT.json), zero production imports); **`5/5` real corruptions rejected (`exit=1`)** ([CMJ_PBB3BR2_CORRUPTION_RECEIPT.json](CMJ_PBB3BR2_CORRUPTION_RECEIPT.json)).
- **Coverage matrix:** **`10/10 COMPLETE`** ([CMJ_PBB3BR2_COVERAGE_MATRIX.json](CMJ_PBB3BR2_COVERAGE_MATRIX.json)).
- **Resource accounting:** GPU `0.615 / 12.0` GPU-h, CPU `~1.05 / 30.0` core-h, peak RAM `3.18 / 32.0` GiB, downloads/installs `0` ([CMJ_PBB3BR2_RESOURCE_ACCOUNTING.json](CMJ_PBB3BR2_RESOURCE_ACCOUNTING.json)).

**STOP after PB-B3B-R2. No cross-modal training or redirection.**
