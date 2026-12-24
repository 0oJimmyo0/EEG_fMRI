# ICME-R14A — Additive Errata for R13B/C/D & Implementation-vs-Claim Matrix

**Status:** `COMPLETE_VERIFIED` (`15/15 PASS`, `r14a_corrections_and_verification.json`).  
**Preservation:** All historical R13B/C/D files, failed receipts, and numbers remain byte-identically unchanged.

## 1. Erratum A1 — Ranking Orientation (`desc G` vs `asc G`)

R13C and R13D ranked representations by **ascending `G` (`argmin(G)`)**, which identifies **strongest `N3` preference** (most negative `G = NMSE(N3) - NMSE(N_high)`), NOT greatest diversity gain (`argmax(G)`). Corrected rankings (`A vs C`):

| Dataset / Budget | Greatest Diversity Gain (`desc G`, `argmax`) | Top `A` / `C` (`boot p`) | `A vs C` `tau_b` / `rho` / revs | Negation invariant? |
|---|---|---|---|:---:|
| `ds003768 B270` | `A`: `F1 > R2 > R1 > F2 > C2 > C1` \| `C`: `F2 > F1 > R2 > R1 > C1 > C2` | **`F1` (`0.621`) / `F2` (`0.281`)** | `+0.467` / `+0.600` / `4` | ✓ |
| `ds003768 B180` | `A`: `R2 > C1 > F2 > C2 > F1 > R1` \| `C`: `R2 > R1 > F2 > C1 > C2 > F1` | **`R2` (`0.588`) / `R2` (`0.495`)** | `+0.333` / `+0.371` / `5` | ✓ |
| `ds002725 B360` | `A`: `R1 > C2 > C1 > R2 > F2 > F1` \| `C`: `F1 > F2 > C2 > R2 > R1 > C1` | **`R1` (`0.851`) / `F1` (`0.645`)** | `-0.600` / `-0.714` / `12` | ✓ |
| `ds002725 B180` | `A`: `F2 > F1 > R2 > C1 > C2 > R1` \| `C`: `F1 > C2 > F2 > C1 > R2 > R1` | **`F2` (`0.470`) / `F1` (`0.542`)** | `+0.333` / `+0.486` / `5` | ✓ |

*All 4 expected greatest-`G` `A/C` anchors verified exact.*

## 2. Erratum A2 — Practical Reversal Magnitude Thresholds (`OR` vs Strict `BOTH`)

R13D reported `OR` thresholds (`max(|diff_A|, |diff_C|) >= ε`). Adding strict **both-readout** thresholds (`min(|diff_A|, |diff_C|) >= ε`):

| Dataset / Budget | Total reversals | `OR` `{0.0005, 0.001, 0.002, 0.005}` | Strict `BOTH` `{0.0005, 0.001, 0.002, 0.005}` | Strict `0.002` anchor |
|---|---:|---|---|---|
| `ds003768 B270` | `4` | `3 / 1 / 0 / 0` | `1 / 0 / 0 / 0` | **`0`** ✓ |
| `ds003768 B180` | `5` | `4 / 2 / 0 / 0` | `0 / 0 / 0 / 0` | **`0`** ✓ |
| `ds002725 B360` | `12` | `11 / 10 / 9 / 2` | `9 / 5 / 0 / 0` | **`0`** ✓ |
| `ds002725 B180` | `5` | `5 / 5 / 4 / 3` | `4 / 2 / 1 / 0` | **`1`** ✓ |

*Under the strict both-readout criterion at `ε = 0.002`, even `ds002725 B360` drops from `9` reversals to **`0`**!*

## 3. Task A3 — Secondary & Control Verification Completeness

- **Leave-one-random-seed-out `J`:** Computed across all 4 designs, both architectures (`R1, R2`), and all 4 readouts (`A, H, C, R100`) in `results/r14a_corrections_and_verification.json`. On `ds003768 B270 F1 vs R1` Arm A (full 5-seed mean `+0.001143`), all 5 LOO-seed means remain positive (`+0.001002` to `+0.001248`; dropping seed `137` moves unadjusted `t_p` from `0.036` to `0.058`).
- **All 6 R13B primary-family secondary participant vectors & Holm:** Independently reconstructed from source checkpoints; **`max_mean_diff = 0.0`**, **`max_p_diff = 0.0`**, **`max_holm_diff = 0.0`**.
- **All 5 `ds003768 B270` temporal-shift & mismatch controls (`eval_shift_k30/k45`, `full_shift_k30/k45`, `mismatch_derange`):** Compared numerically against stored R13B summary values via R13C arrays; **`max_diff <= 1.02e-16`**.

## 4. Implementation-vs-Claim Matrix

| Historical Claim / Item | Status | Evidence / Remaining Gap |
|---|---|---|
| R13B primary `ds003768 B270 D = +0.001711` | **EXACT_VERIFIED** | R13C full independent `sklearn` replay (`480` outer fits, `max_nmse_diff=4.44e-16`) |
| R13B 6 Holm secondaries | **EXACT_VERIFIED** | R14A A3 (`max_diff = 0.0` from checkpoints) |
| R13B `ds003768 B270` 5 controls numeric parity | **EXACT_VERIFIED** | R14A A3 (`max_diff <= 1.02e-16` vs R13C arrays) |
| R13C/D "top-ranked representation" wording | **ERRATUM_ISSUED** | R13C/D reported `argmin(G)` (`N3` preference); A1 adds explicit `argmax(G)` |
| R13D `>= 0.002` reversal count (`9` on `ds002725 B360`) | **ERRATUM_ISSUED** | Was `OR` threshold; strict `BOTH` count at `0.002` is **`0`** |
| Leave-one-random-seed-out `J` | **COMPLETED_IN_R14A** | Was missing in R13B; now verified across all 4 designs |
| Remaining gap: full `sklearn` refit of `C2/F2/R1/R2` & `B180` controls | **DISCLOSED_GAP** | Replayed via checkpoints/R13C arrays; full independent refit done for primary `F1/C1` `B270` and `ds002725` dedup |
