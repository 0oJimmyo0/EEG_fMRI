# PB-S1A Report — Real-Data Asynchronous Training Degradation Audit

**Classification:** `RETROSPECTIVE_DEVELOPMENT_DESCRIPTIVE_ONLY` (WEAR `sbj_1..17` development cohort; **zero `sbj_0`/sealed access**; no downloads/installs).  
**Freeze commit:** `8348ab6db9093a7541549692319345078ed7ea69` ([CMJ_PBS1A_PROTOCOL_FROZEN.json](CMJ_PBS1A_PROTOCOL_FROZEN.json)).  
**Historical erratum:** [CMJ_PBS1A_HISTORICAL_ERRATUM.json](CMJ_PBS1A_HISTORICAL_ERRATUM.json) — `pbasy1r/aggregate_pbasy1r.py:sign_adjust()` negated `ci95_low`/`ci95_high` without swapping endpoints when `sign < 0`, creating **`578` reversed CI endpoints** in `PB_ASY1R_RESULTS.json` and **`36`** in `PB_ASY1R_CONSOLIDATED_FINAL_REPORT.md` (historical files preserved untouched).  
**Historical parity (`0.000000` exact across all evaluated regimes):** `A vs R6` (`fixed0`): **`diff = 0.0`**; `B vs M4` (all 7 regimes): **`diff = 0.0`**.  
**Evaluation counts:** `103,431` total rows, `1,093` transition rows, `4,356` post-change `0–3` rows (`140` trained/evaluated configurations: `4` rotations × `5` seeds × `7` arms).

---

## 1. Macro-F1 Across All 7 Delay Regimes & Robustness Summary

| Arm | Description | `fixed0` | `fixed1` | `fixed2` | `fixed4` | `fixed8` | `iid_0_8` | `corr_0_8` | Mean 6 nz | Worst (regime) | Drop nz / worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **A** | zero delay, 20ep | **`0.6994`** | `0.6967` | `0.6881` | `0.6679` | `0.6532` | `0.6419` | `0.6548` | **`0.6671`** | `0.6419` (`iid`) | `+0.0323` / `+0.0575` |
| **B** | IID `U[0,8]`, 20ep | `0.6411` | `0.6402` | `0.6391` | `0.6316` | `0.6122` | `0.6404` | `0.6368` | `0.6334` | `0.6122` (`fix8`) | `+0.0077` / `+0.0289` |
| **C** | **50% zero / 50% B, 20ep** | **`0.6830`** | **`0.6802`** | **`0.6755`** | **`0.6596`** | **`0.6405`** | **`0.6595`** | **`0.6624`** | **`0.6630`** | **`0.6405`** (`fix8`) | `+0.0200` / `+0.0425` |
| **D** | const `U[0,8]`/seq, 20ep | `0.6534` | `0.6534` | `0.6516` | `0.6389` | `0.6202` | `0.6190` | `0.6294` | `0.6354` | `0.6190` (`iid`) | `+0.0180` / `+0.0344` |
| **E** | 50% zero / const `U[1,8]`, 20ep | `0.6717` | `0.6710` | `0.6662` | `0.6528` | `0.6340` | `0.6304` | `0.6423` | `0.6495` | `0.6304` (`iid`) | `+0.0222` / `+0.0412` |
| **F** | B, 40ep | `0.6429` | `0.6430` | `0.6407` | `0.6308` | `0.6144` | `0.6388` | `0.6388` | `0.6344` | `0.6144` (`fix8`) | `+0.0085` / `+0.0285` |
| **G** | C, 40ep | `0.6742` | `0.6730` | `0.6673` | `0.6573` | `0.6364` | `0.6583` | `0.6600` | `0.6587` | `0.6364` (`fix8`) | `+0.0155` / `+0.0378` |

---

## 2. Synchronized (`fixed0`) Detailed Metrics & Training Arrival Statistics

| Arm | `macro_f1_19` | `fg_f1_18` | `accuracy` | `CE` | `tr_f1` | `tr_acc` | `pc0–3 acc` | Zero seqs | `empty` | `multi` | `sync_single` | `tail_drop` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | `0.69940` | `0.69349` | `0.77337` | `1.1190` | `0.14217` | `0.35014` | `0.51198` | `3400/3400` | `0.000` | `0.000` | `1.000` | `0.00000` |
| B | `0.64107` | `0.63445` | `0.72914` | `1.2578` | `0.13826` | `0.35884` | `0.49077` | `0/3400` | `0.347` | `0.264` | `0.043` | `0.00066` |
| **C** | **`0.68296`** | **`0.67742`** | **`0.75946`** | **`1.0987`** | `0.13095` | `0.34847` | `0.49818` | `1659/3400` | `0.177` | `0.134` | `0.513` | `0.00034` |
| D | `0.65343` | `0.64748` | `0.73627` | `1.1917` | `0.13932` | `0.35328` | `0.49795` | `353/3400` | `0.001` | `0.000` | `0.103` | `0.00067` |
| E | `0.67169` | `0.66609` | `0.74894` | `1.1006` | `0.14457` | `0.35246` | `0.49998` | `1659/3400` | `0.000` | `0.000` | `0.491` | `0.00038` |
| F | `0.64290` | `0.63647` | `0.72964` | `1.4268` | `0.13362` | `0.35417` | `0.48767` | `0/6800` | `0.347` | `0.264` | `0.043` | `0.00066` |
| G | `0.67422` | `0.66834` | `0.75492` | `1.3220` | `0.12033` | `0.32891` | `0.48445` | `3370/6800` | `0.174` | `0.133` | `0.519` | `0.00033` |

---

## 3. Primary & Secondary Paired Participant Contrasts (`10,000` Draws, Correctly Ordered 95% CIs)

| Contrast | `fixed0` `Δ` (`[lo, hi]`, W/T/L) | `fixed4` `Δ` | `fixed8` `Δ` | `iid_0_8` `Δ` | `corr_0_8` `Δ` |
|---|---|---:|---:|---:|---:|
| **`B − A`** | **`-0.058322`** (`[-0.080524, -0.036783]`, `2/0/15`) | `-0.0363` | `-0.0410` | `-0.0015` | `-0.0180` |
| **`C − B`** | **`+0.041885`** (`[+0.030242, +0.052806]`, `15/0/2`) | **`+0.0281`** | **`+0.0283`** | **`+0.0190`** | **`+0.0256`** |
| `D − B` | `+0.012355` (`[-0.000126, +0.024970]`, `11/0/6`) | `+0.0074` | `+0.0080` | `-0.0214` | `-0.0074` |
| `E − C` | `-0.011268` (`[-0.026281, +0.003333]`, `7/0/10`) | `-0.0069` | `-0.0065` | `-0.0290` | `-0.0201` |
| `F − B` | `+0.001825` (`[-0.013258, +0.016655]`, `8/0/9`) | `-0.0008` | `+0.0023` | `-0.0016` | `+0.0020` |
| `G − C` | `-0.008740` (`[-0.019365, +0.001914]`, `7/0/10`) | `-0.0023` | `-0.0041` | `-0.0012` | `-0.0024` |
| `E − D` | `+0.018262` (`[+0.006122, +0.031282]`, `11/0/6`) | — | — | — | — |
| `G − F` | `+0.031321` (`[+0.013454, +0.050324]`, `14/0/3`) | — | — | — | — |

---

## 4. Verification, Resources & Limitations

- **Slurm GPU array:** `15592397_0` (`00:37:56`, `0:0`) & `15592397_1` (`00:39:14`, `0:0`), `1.29 / 15.0` GPU-h, peak RAM `5.03 / 32.0` GiB. Initial aggregate `15592725` failed on `R6` regime `KeyError` (fixed cleanly; `R6` existed only on `fixed0` in `PB_ASY1R_RESULTS.json`).
- **Independent zero-production-import verifier ([CMJ_PBS1A_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBS1A_FINAL_VERIFICATION_RECEIPT.json)):** **`6/6 PASSED`** (`missing=0`, `sbj0_leaks=0`, `fg_ep20_diff=0.0`, `reversed_cis=0`, `boot_err=0.0`, `chunk_err=5.72e-6`, `future_leak_err=0.0`, `pos_ctrl=6.637`, `ci_reversal_mutation_caught=1`).
- **Resources ([CMJ_PBS1A_RESOURCE_ACCOUNTING.json](CMJ_PBS1A_RESOURCE_ACCOUNTING.json)):** GPU `1.29 / 15.0` GPU-h, CPU `1.26 / 40.0` core-h, peak RAM `5.03 / 32.0` GiB, private `347 MiB / 8.0 GiB`, public `<1 MiB / 10.0 MiB`.
- **Limitations:** Descriptive development evidence on `WEAR sbj_1..17` only; zero `sbj_0`/sealed access. No method invention, literature review, or research-direction selection. **STOP after PB-S1A.**
