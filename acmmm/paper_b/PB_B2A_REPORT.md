# PB-B2A — Procedural Ambiguity & Cross-Modal Predictive Information Qualification

- **Stage:** PB-B2A (**STOP after PB-B2A**)
- **Direction A:** `ARCHIVED_PAUSED` (unchanged)
- **Freeze commit (before sensor outcomes):** `af541ad963fef219e3637c75de67250f68229923` (`CMJ_PBB2A_PROTOCOL_FROZEN.json` SHA-256: `438cf993812bbc97eac1442468d77547201d9cc0940fd71bf4bf570e8ae6e2f9`)
- **Independent verification:** **`9/9 PASSED`** (`zero_production_imports: true`)
- **Pre-registered frozen recommendation:** **`PAUSE`** (exploratory Simpson's paradox diagnostic documented separately below without altering the frozen outcome!)

## 1. PB-B1 Parity & Causal Window Support (Task 1)
- Exact PB-B1 parity verified: `Null/Exclude` `8100: 132s`, `8200: 66s`; within-box transitions `5,006` (`564` `END` terminal events excluded; `32` gaps `> 1.5 s`).
- Actual continuous **3 s causal sensor window** ending `h` seconds before transition (strictly `t_trans - (h+3)s <= t <= t_trans - hs`):
  - `h=1 s`: `4,994 / 5,006` valid (`12` outside box start; `0` missing kpt/ATR)
  - `h=3 s` (primary): **`4,973 / 5,006` valid** (`33` outside box start; `2,405` S1 vis, `2,568` U02 vis+IMU)
  - `h=5 s`: `4,850 / 5,006` valid (`156` outside box start)

## 2. Genuine Procedural Ambiguity & S1 Edge Support (Task 2)
On exposed `U02` (`U0206, U0208, U0209`, `2,600` transitions; **distinct boxes required**):

| Context | `#ctx` | `#ambig ctx` | `#trans in ambig` | `#multi-worker trans` | Minority | `H` (bits) |
|---|---:|---:|---:|---:|---:|---:|
| `cur` | `10` | `10` | `2,600` | `2,600` | `261` | `0.4092` |
| `cur + h1` | `33` | `15` | `2,258` | `2,256` | `225` | `0.3271` |
| `cur + h1 + scen` | `70` | `28` | `1,801` | **`1,801`** | `216` | `0.2947` |
| `cur + h1 + scen + worker` | `135` | `37` | `1,048` | `0` | `91` | `0.1458` |
| `cur + h1 + scen + time` | `110` | `36` | `1,679` | `1,662` | `208` | `0.2774` |

- **S1 support for `U02`'s `451` deviation (non-canonical) transitions:**
  - Seen common (`>=5` in S1): **`2` (`0.4%`)**
  - Seen rare (`1–4` in S1): **`127` (`28.2%`)**
  - **Completely unseen (`0` in S1): `322` (`71.4%`)**

## 3. Causal Sensor Diagnostics (Task 3, primary `h=3 s`)

### 3A. Source-only S1 visual probes (regularization `C=1.0` chosen strictly on S1 LOWO)
Evaluated on identical `n=2,568` exposed `U02` events (`2,118` canonical, `450` deviation; `2,247` seen, `321` unseen):

| Arm | S1 LOWO LL | U02 All LL | U02 Brier | U02 Top-1 | U02 Macro-Rec | Dev LL | Unseen LL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `history` | `0.0891` | **`1.1742`** | `0.3050` | `0.8271` | `0.7630` | `6.5931` | `6.3899` |
| `history + timing` | `0.0790` | `1.2080` | `0.3134` | `0.8255` | `0.7616` | `6.7918` | `6.7319` |
| `history + visual` | `0.0748` | `1.3126` | **`0.2959`** | **`0.8298`** | **`0.7653`** | `7.3368` | `6.6570` |
| `history + timing + visual` | `0.0739` | `1.2937` | `0.3057` | `0.8252` | `0.7613` | `7.2321` | `6.6681` |

Adding visual features **helps S1 LOWO** (`0.0891 -> 0.0739`) and slightly improves U02 Brier (`0.3050 -> 0.2959`), **but worsens U02 log loss** (`1.1742 -> 1.3126`) because **71.4% of U02 deviations are unseen in S1** (`dev LL 6.59–7.34`), confirming **source-support failure** under canonical S1 supervision!

### 3B & 3C. Target-label-free U02 conditional similarity & Simpson's paradox diagnosis
- **Frozen pooled `(scenario, cur, h1)` (`88,344` distinct-box pairs; `28` contexts):**
  - `vis_delta_sim = -0.14875` (`p=0.001`), `imu_delta_sim = -0.11771` (`p=0.001`)
  - **Cross-modal Spearman `r = +0.45621` (`p=0.002`)** (`h=1s: +0.52448`)
- **Post-hoc within- vs cross-worker decomposition ([`CMJ_PBB2A_SIMPSONS_DIAGNOSTIC.json`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb2a/CMJ_PBB2A_SIMPSONS_DIAGNOSTIC.json)):**
  - **Cross-worker pairs** (`same=46,096`, `diff=11,540`): `vis = -0.2239`, `imu = -0.2234` (severe worker-identity confounding!)
  - **Within-worker distinct-box pairs** (`same=28,411`, `diff=2,297`): **`vis = +0.0100`**, **`imu = +0.0864`**
  - **Within-worker unweighted per-context mean (`26` contexts):** **`vis = +0.1467`**, **`imu = +0.1441`**!

## 4. Task 4 Scientific Classification (Frozen Criteria, Primary `h=3 s`)
| Axis | Frozen Classification | Note |
|---|---|---|
| Genuine branch ambiguity | **`SUPPORTED`** | `1,801` trans in `28` multi-worker `(scen, cur, h1)` contexts |
| Visual predictive info (`U02`) | **`NOT_SUPPORTED` (pooled)** | Pooled `-0.1488` driven by cross-worker Simpson's paradox; within-worker `+0.0100` pooled / `+0.1467` per-ctx |
| IMU predictive info (`U02`) | **`NOT_SUPPORTED` (pooled)** | Pooled `-0.1177` driven by cross-worker Simpson's paradox; within-worker `+0.0864` pooled / `+0.1441` per-ctx |
| `S1 → U02` visual generalization | **`NOT_SUPPORTED_SOURCE_SUPPORT_FAILURE`** | `71.4%` (`322/451`) of U02 deviations unseen in S1 |
| Cross-modal correspondence | **`SUPPORTED`** | Spearman `r = +0.4562` (`p=0.002`) on `h=3s`, `+0.5245` on `h=1s` |
| **Frozen Recommendation** | **`PAUSE`** | Under pre-registered pooled criterion; note exploratory within-worker signal + source-support gap if revisited |

## 5. Resources
- New private storage (`pbb2a/`): `0 B` (`22.39 GiB` cumulative / `25.0 GiB` cap)
- CPU: `~0.04` / `10.0` core-hours (`149.1s`); GPU: `0`; downloads/installs: `0`; RGB/depth/LiDAR/sealed access: `0`

**STOP after PB-B2A.**
