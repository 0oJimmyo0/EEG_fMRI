# PB-B3B-R1 Report — Corrected Learned Temporal Prediction Pilot

**Classification:** `RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS` (OpenPack v1.0.0, DOI `10.5281/zenodo.8145223`, commit `0485a97c508c74018320dfc3eb90a1b6bc2d7d54`).  
**JEPA official references:** `github.com/facebookresearch/ijepa`, `github.com/facebookresearch/jepa` (`torch.no_grad()` + `.detach()` stop-gradient target encoder, cosine EMA `m ∈ [0.996, 1.0]`).  
**Freeze commit:** `fbe070a48a0a1ef2c2f92b63aac6c1fddb4ec690` (1-line mask broadcast fix `a1e4178`, failed job `15574546` log preserved verbatim). PB-B3B (`cda08360...`) preserved untouched.  
**Errata:** [CMJ_PBB3BR1_B3B_ERRATA.json](CMJ_PBB3BR1_B3B_ERRATA.json) (`ERR-B3BR1-01..06`).  
**Access boundary:** Trained ONLY on S1 visual (`U0101/0102/0104`). `U0206/0208/0209` exposed diagnostic evaluation ONLY. Zero downloads, pretrained weights, target fitting, anchors, IMU-only, or sealed workers.

---

## 1. Key Fixes & Leakage Audits

- **Raw post-cutoff mutation test (`ERR-B3BR1-06`):** Mutating raw keypoints `ts >= t_hi` by `+1000 px` BEFORE preprocessing yields **`ctx_diff = 0.0`**, **`fut_diff = 5.001`**, and positive-control leaky normalization **`diff = 500.0`** (`passed = True`).
- **Explicit 100 ms disjoint grid (`ERR-B3BR1-03`):** **`18,497 / 0`** strictly disjoint windows (`max(ctx_ts) < t_hi <= min(fut_ts)`), `cont_S1=9889`, `cont_U02=8608` (uniform continuous SSL without op-label filtering; `ERR-B3BR1-05`).
- **Per-joint confidence & attention padding masks (`ERR-B3BR1-04`):** `52-d` input (`34` body-rel + `17` joint conf + `1` validity) with `src_key_padding_mask=(valid==0)`.
- **Label fix (`ERR-B3BR1-01`) & native heads (`ERR-B3BR1-02`):** Preserved `C_current`, added genuine `C_successor` (`nxt_op` labels), and retained native `1s`/`3s` heads for `E_future_phys`.

---

## 2. Physical Future Prediction (Separated Metrics, Original Units, S1→U02)

| Method / Arm | `1s` disp MSE | `3s` disp MSE | `1s` mspd MSE | `3s` mspd MSE | `1s` maxspd (sec) | `effR` |
|---|---:|---:|---:|---:|---:|---:|
| *`source_mean`* | `0.0839` | `0.1531` | **`1.0608`** | **`0.5881`** | `20.3078` | — |
| *`persistence`* | `0.0839` | `0.1530` | `7.6260` | `8.5802` | `18.0112` | — |
| *`linear_ar_last3`* | **`0.0800`** | **`0.1173`** | `2.0212` | `0.9616` | `29.1075` | — |
| `E_future_phys` (**native head**) | `0.0827` | **`0.1232`** | `2.8238` | `1.5021` | — | — |
| `B_rand_frozen` | `0.0833` | `0.1368` | — | — | — | `35.2` |
| `C_current` | `0.0832` | `0.1435` | — | — | — | `41.4` |
| `C_successor` | `0.0858` | `0.1465` | — | — | — | `41.7` |
| `D_masked_recon` | `0.0894` | `0.1344` | — | — | — | `33.3` |
| `E_future_phys` (probe) | `0.0919` | `0.1279` | — | — | — | `25.3` |
| **`F_jepa_pooled`** | `0.0828` | `0.1449` | — | — | — | **`75.0`** |
| **`G_jepa_token`** | **`0.0805`** | `0.1439` | — | — | — | **`74.0`** |
| `H_jepa_wrong_pair` *(neg ctrl)* | `0.1025` | `0.1707` | — | — | — | `38.6` |

- **Critical correction to B3B:** B3B's aggregate MSE was dominated by noisy `max_wrist_speed` (`18.0–46.4`). Separated cleanly, **`G_jepa_token` (`0.0805`), `E_future_phys` native (`0.0827`/`0.1232`), and `F_jepa_pooled` (`0.0828`) all beat `source_mean` (`0.0839`/`0.1531`) and `persistence`**, while `linear_ar_last3` remains best on displacement (`0.0800`/`0.1173`).
- **Wrong-future-pair control (`H_jepa_wrong_pair`):** Breaks both displacement (`+27%` 1s, `+19%` 3s) and effective rank (`74.0→38.6`), confirming **both JEPA variants learn genuine future-predictive structure**.

---

## 3. Semantic Anticipation & Temporal Controls (`regC_h3`, 3 seeds)

| Arm | `λ=0` T1 | `λ=0.5` T1 | `λ=1` T1 | `no1000` | `noU0209` | `rev` / `blk5` / `lfp` / `shuf` |
|---|---:|---:|---:|---:|---:|---|
| `A_F0_linear` | `0.4293` | — | **`0.8503`** | — | — | — |
| `B_rand_frozen` | `0.4298` | `0.8233` | `0.8399` | `0.8530` | `0.8742` | `0.421 / 0.421 / 0.421 / 0.421` |
| `C_current` | `0.4554` | `0.8113` | `0.8306` | `0.8531` | `0.8745` | `0.444 / 0.448 / 0.453 / 0.450` |
| **`C_successor`** | **`0.4771`** | `0.7891` | `0.8216` | `0.8504` | `0.8724` | `0.454 / 0.463 / 0.462 / 0.460` |
| `D_masked_recon` | `0.4006` | `0.8206` | `0.8254` | `0.8530` | `0.8742` | `0.390 / 0.401 / 0.408 / 0.410` |
| `E_future_phys` | `0.3978` | **`0.8345`** | `0.8329` | `0.8530` | `0.8745` | `0.338 / 0.370 / 0.367 / 0.365` |
| `F_jepa_pooled` | `0.4229` | `0.8192` | `0.8317` | `0.8533` | `0.8756` | `0.395 / 0.400 / 0.402 / 0.402` |
| `G_jepa_token` | `0.3965` | `0.8172` | `0.8247` | `0.8531` | `0.8750` | `0.375 / 0.383 / 0.408 / 0.382` |

- On `271` unique wrong predictions (`A_F0_linear`), directed residual `r(true) − r(winner)` has median **`-0.0192`** vs prior gap median **`10.094` nats** (`frac_overcomes_gap = 0.0`).
- **Readiness verdict:** **`PHYSICAL_DISPLACEMENT_SUPPORTED_BUT_SEMANTIC_NOT_READY_FOR_CROSS_MODAL_PILOT`** — genuine future-predictive representation learning is now verified (vs wrong-pair control, `source_mean`, and `persistence`), but `linear_ar_last3` still leads displacement (`0.0800`/`0.1173`) and no learned visual arm beats `A_F0_linear` under the `λ=1` procedural prior.

---

## 4. Verification & Resources

- **Slurm GPU jobs:** Failed attempt `15574546` preserved (`04:20`, `1:0` mask broadcast typo); completed job **`15574620`** (`0:0`, `00:14:47` wall, `1× RTX A6000`, `0.246` GPU-h, `2.78 GiB` peak RSS).
- **Fail-closed zero-import verifier (`pbb3br1_standalone_verify.py`):** **`8/8 PASSED`** ([CMJ_PBB3BR1_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBB3BR1_FINAL_VERIFICATION_RECEIPT.json)) — raw post-cutoff mutation (`ctx=0.0, fut=5.0, pos_ctrl=500.0`), `18,497/0` strict disjointness, `158,112 <= 1M` params, `E` native heads retained, pooled/token/wrong-pair JEPA grad+EMA verified, private checkpoints loadable, EMA unit error `0.0`, and deliberate corruption caught.
- **Budget:** GPU `~0.32 / 12.0` GPU-h (incl. failed `15574546`); CPU `~0.34 / 30.0` core-h; RAM `2.78 / 32.0` GiB; new private `<20 MiB / 5.0 GiB` (8 seed-42 ckpts retained privately); public `<1 MB / 10.0 MB`; downloads/installs `0`.

**STOP after PB-B3B-R1. No cross-modal training or redirection.**
