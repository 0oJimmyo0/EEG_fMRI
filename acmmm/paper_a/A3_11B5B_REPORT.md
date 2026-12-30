# A3-11B5B Report — Full-Fit Accessibility and Nested Distinguishing-Support Certification

- **Stage:** `A3-11B5B` (branch `codex/acmmm-audit`, starting HEAD `e2fa5259e001bd2480d00a60aa00eb0b191a51ef`, date `2026-12-29`)
- **Status:** **`A3_11B5B_COMPLETE_VERIFIED_STOP_AFTER_A3_11B5B`**
- **Scope:** Cached `B5A v2` features only (`SHA-256 32a4f0ff...`); `20` fit + `3` dev speakers (`10` eval speakers strictly sealed); seeds `[42, 1027, 3407, 67, 666]`. Zero downloads, extraction, backbone training, or distinguishing-budget outcome experiments.

---

## 1. Joint Nested Distinguishing-Support Certification (`A3_11B5B_NESTED_K_RECEIPT.json`)

Status: **`A3_11B5B_NESTED_K_3OF3_CERTIFIED`** (`6.27 s`, zero relaxation).

All **`3`** assignments satisfy **`k20 ⊂ k200 = B200 ⊂ k600 = B600`** strictly inside repaired `v2` `B600` blocks (`nested_inventories_20fit_v2.json`), with identical `B600` background inventory, exact speaker balance (`1 / 10 / 30` per fit speaker), exact `cmd`/`col` incidence (`10 / 100 / 300` each), exact `≤ 3/100` (`0.03`) 4-state categorical bounds, and exact `ln(2)` additive convexity certificates (`max |grad(0)| = 0.0`):

| Assignment | `k20` max `|dev|` (exact `≤ 3/100`) | `k200 = B200` max `|dev|` | `k600 = B600` max `|dev|` | Pairwise `k20` Block / Rec Overlap |
|---|---:|---:|---:|---:|
| `a0` | `1/40` (`0.0250`, PASS) | `3/100` (PASS) | `3/100` (PASS) | `a0 vs a1 = 0 / 0` |
| `a1` | `11/400` (`0.0275`, PASS) | `3/100` (PASS) | `3/100` (PASS) | `a0 vs a2 = 0 / 0` |
| `a2` | `1/40` (`0.0250`, PASS) | `3/100` (PASS) | `3/100` (PASS) | `a1 vs a2 = 0 / 0` |

---

## 2. Shared Training Duration CV on `B600` Fit Speakers Only

Deterministic 5-fold round-robin speaker-grouped CV (`16` train / `4` val; fold-local raw `PCA128` + video std; `complete_block`: `3` blks/spk/upd = `48` blks / `1,536` rows/upd):

| Updates | CV `cmd_mismatch` `U` (AUROC) | CV `col_mismatch` `U` (AUROC) | Mean CV Raw `FUSE2` `U` | Selected |
|---:|---:|---:|---:|---|
| `20` | `+0.0626` (`0.7256`) | `+0.2365` (`0.9209`) | `+0.1496` | |
| `40` | `+0.1845` (`0.8237`) | `+0.4551` (`0.9612`) | `+0.3198` | |
| **`80`** | **`+0.2015`** (`0.8633`) | **`+0.4612`** (`0.9663`) | **`+0.3314`** | **SELECTED** |
| `120` | `+0.0932` (`0.8607`) | `+0.4250` (`0.9660`) | `+0.2591` | |
| `160` | `-0.0417` (`0.8569`) | `+0.3955` (`0.9657`) | `+0.1769` | |

Selected duration **`80` updates** frozen before dev scoring. Under `3` blks/spk/upd × `20` fit speakers = `60` blks / `1,920` rows/upd (`153,600` row presentations):
- `B200`: `24` exact full cycles/spk (`min=max=24` visits/blk, `remainder=0`)
- `B600`: `8` exact full cycles/spk (`min=max=8` visits/blk, `remainder=0`)
- `B1200`: `4` exact full cycles/spk (`min=max=4` visits/blk, `remainder=0`)

---

## 3. Accessibility Results & Unchanged Raw Gates (`A3_11B5B_RECEIPT.json`)

Parameters: `ADD2 = 66,052`, `FUSE2 = 74,178`, `AUDIO_ONLY = 12,546`, `VIDEO_ONLY = 53,506`.

### Primary `B600` & Secondary `B200` / `B1200` (speaker-macro raw, 5-seed mean)

| Inventory | Target | `ADD2` AUROC (`U`) | `FUSE2` AUROC (`sd`) | `FUSE2` Acc | `FUSE2` NLL (`U`) | `FUSE2−ADD2` | Gap (`tr−dv`) | Raw Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `B200` (sec.) | `cmd_mismatch` | `0.4987` (`-0.0041`) | `0.7992` (`0.0171`) | `0.7281` | `0.8544` (`-0.1613`) | `+0.3006` | `0.2006` | FAIL (`1/3`) |
| `B200` (sec.) | `col_mismatch` | `0.5012` (`-0.0041`) | **`0.9160`** (`0.0067`) | `0.8618` | `0.4770` (`+0.2162`) | **`+0.4148`** | `0.0840` | **PASS (`3/3`)** |
| **`B600` (pri.)** | **`cmd_mismatch`** | `0.4967` (`-0.0028`) | **`0.9015`** (`0.0121`) | `0.8201` | `0.4128` (`+0.2804`) | **`+0.4048`** | `0.0741` | **PASS (`3/3`)** |
| **`B600` (pri.)** | **`col_mismatch`** | `0.5034` (`-0.0026`) | **`0.9434`** (`0.0074`) | `0.8813` | `0.3495` (`+0.3437`) | **`+0.4400`** | `0.0557` | **PASS (`3/3`)** |
| `B1200` (sec.) | `cmd_mismatch` | `0.4969` (`-0.0022`) | **`0.9199`** (`0.0043`) | `0.8392` | `0.3593` (`+0.3338`) | **`+0.4230`** | `0.0310` | **PASS (`3/3`)** |
| `B1200` (sec.) | `col_mismatch` | `0.5001` (`-0.0021`) | **`0.9374`** (`0.0054`) | `0.8799` | `0.3532` (`+0.3399`) | **`+0.4372`** | `0.0574` | **PASS (`3/3`)** |

**Per-speaker `B600` primary `FUSE2` raw AUROC (`U`):**
- `cmd_mismatch`: `s13=0.8707 (+0.2024)`, `s18=0.9105 (+0.2997)`, `s28=0.9233 (+0.3392)`
- `col_mismatch`: `s13=0.9974 (+0.6254)`, `s18=0.9492 (+0.3195)`, `s28=0.8838 (+0.0861)`

`B600` unimodal controls: `AUDIO_ONLY` (`0.5000 / 0.5000`), `VIDEO_ONLY` (`0.5000 / 0.5000`).

---

## 4. Controls, Word Probes, Privileged PM & Secondary Calibration (`B600`)

- **Shortcut controls (all `< 0.60`, zero flags):**
  - `cmd_mismatch`: `timing=0.5237`, `prefix=0.5000`, `nuisance=0.5315`
  - `col_mismatch`: `timing=0.5514`, `prefix=0.5000`, `nuisance=0.5200`
- **Word probes (`B600` fit → `3` unseen dev speakers):**
  - Audio: `cmd=80.56%`, `col=90.97%`
  - Video: `cmd=92.36%`, `col=88.89%`
- **Privileged posterior matching (diagnostic only):**
  - `PM_cmd`: `AUROC=0.9185, U=+0.2646, acc=80.56%`
  - `PM_col`: `AUROC=0.9258, U=+0.3464, acc=86.63%`
- **Secondary fit-only OOF scalar temperature calibration (`B600` primary):**
  - `cmd_mismatch`: `T=1.722` → `cal_U=+0.2963` (`raw +0.2804`), `ECE-10: 0.0681→0.0518`, `Brier: 0.1293→0.1265`, `AUROC=0.9015`
  - `col_mismatch`: `T=1.493` → `cal_U=+0.4012` (`raw +0.3437`), `ECE-10: 0.0753→0.0412`, `Brier: 0.0926→0.0867`, `AUROC=0.9434`

---

## 5. Verification, Resources & Stop Boundary

- **Replay (`A3_11B5B_TRAIN_REPLAY_RECEIPT.json`):** **`A3_11B5B_REPLAY_EXACT`**, `max_abs_diff = 0.000e+00` over `8` arrays.
- **Independent zero-production-import verifier (`A3_11B5B_VERIFY_RECEIPT.json`):** **`A3_11B5B_VERIFY_VERIFIED`** (`max_metric_err = 9.71e-16`, `max_temp_err = 0.0`, `max_cal_u_err = 0.0`, `7/7` actual corrupted-input injections rejected).
- **Resources:** `113.17 s` A6000 (`212.85 MiB` peak GPU, `≤ 10` GPU-h cap), `6.27 s` CPU HiGHS MILP (`≤ 40` core-h cap), `1.6 MiB` private storage (`≤ 5 GiB` cap), `0` downloads.
- **Discrepancies / blockers:** None. All `3` disjoint nested `k20 ⊂ k200 = B200 ⊂ k600 = B600` distinguishing supports are certified and **`B600` raw accessibility PASSES `3/3` on BOTH targets**.
- **Stop boundary:** **STOP after A3-11B5B.** No distinguishing-budget outcome experiments, confirmatory evaluation, ICME, or Paper B.
