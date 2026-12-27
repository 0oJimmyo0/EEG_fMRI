# ICME-R18Y Verification Ledger

- **Baseline HEAD:** `8fd5d6bf779ea1c07116efdee3a7d6546ea74e64` (`codex/t0-transfer`, PR #3)
- **Template:** Unmodified official IEEE SPS `ieeeconf.cls` V1.1 (`SHA-256: 77950d4bb10945d218da497a94db5c880545ee5f0d9358f1cf0fbeac2d74ddc8`, `doubleanonymous`).

## 1. Independent Promotion Denominator Verification
| Item | Verified Count / Value | Match? |
|---|---|---|
| Real NMSE prefs (`N3/N6/N9`) | `79 / 41 / 0` (`120` rows) | **PASS** |
| Real Pearson `r` prefs (`N3/N6/N9`) | `120 / 0 / 0` (`120` rows) | **PASS** |
| Real Eval. `R²` prefs (`N3/N6/N9`) | `38 / 82 / 0` (`120` rows) | **PASS** |
| Pairwise disagreements (`NMSE-r`, `NMSE-R²`, `r-R²`) | `41/120`, `41/120`, `82/120` | **PASS** |
| Pearson `|D^(r)|` restricted-shift expectation (`k=9..111`) | `0.004668 → 0.000050` (`-98.94%`) | **PASS** |
| Synthetic Pearson `r` (`18` `F1` pairs) | `6/18` strict, `3/8` useful strict, `4/8` boot-EP, `2/6` orig useful strict (`3/6` orig boot-EP) | **PASS** |
| `F1` per-ROI pairs (`candidate / useful / strict`) | `orig: 15/9/7`, `offset: 15/10/8`, `pc: 15/15/12` (`boot`: `7/8/12`) | **PASS** |
| Top-`k` ROI subset (`k=7, 16`) | `183/768` point-est, `0/768` 95% CI, `0/768` useful, all `R² < 0` | **PASS** |
| Excluded (`P8–P11`) | Superseded `R18X-R` mismatched runs + budget-capped `C1` per-ROI omitted from promoted tables | **PASS** |

## 2. Build, Font, Format & Anonymity Verification
| Check | `main_anonymous_icme2027.pdf` | `supplement_anonymous_icme2027.pdf` |
|---|---|---|
| Pages | **6** (`<= 6` incl. refs) | **4** |
| Page size | `612 x 792 pts` (US Letter) | `612 x 792 pts` (US Letter) |
| Abstract words | **142** (`100–150` target) | N/A |
| Warnings / Overfull / Undefined | `0` overfull/undef (1 `lineno` ref notice) | **`ZERO_WARNINGS`** |
| Type 3 / Unembedded fonts | **`0` Type 3, `100%` embedded** | **`0` Type 3, `100%` embedded** |
| Anonymity | `Anonymous ICME Submission`, withheld affiliation | `Anonymous ICME Submission`, withheld affiliation |
| AI disclosure | Present (unnumbered before References) | N/A |
| Visual inspection | Pages 4–6 inspected (`Fig. 1–3`, `Table 4`, refs clean) | Page 4 inspected (`Table S5–S8` clean) |
| ZIP sizes | `overleaf_icme2027_r18y.zip`: **`138K`** | `supplement_anonymous_icme2027.zip`: **`946K`** (`<= 20 MB`) |

## 3. Fresh Skeptical Reviewer Assessment (Post-Integration)
- **Strengths:** Cleanly integrates the strongest reviewer-facing ablations directly into the narrative (`Table 4` metric sensitivity + Pearson-`r` shift collapse in main; matched synthetic Pearson-`r`, per-ROI $\alpha_r$, and top-`k` diagnostics in `S7–S9`) while preserving every negative finding, exclusion, and exact denominator. Zero `\resizebox`, crisp vector graphics, authentic SPS `ieeeconf.cls` V1.1.
- **Remaining honest limitations (explicitly disclosed in paper):** (1) Weak real-data usefulness (`0/90` historical, `0/360` seeded, `0/768` top-`k` CI-supported); (2) 9-participant universe-level ROI ranking in top-`k` subsetting; (3) `C1` per-ROI synthetic check omitted at compute cap (`1/12` useful global arms); (4) `main.pdf` uses full 6 pages (page 6 holds refs 2–13, half-full); (5) single-sentence `lineno` reference warning from `ieeeconf.cls` double-anonymous mode (cosmetic, harmless).
- **Recommendation:** **Ready for author final read-through and submission check.**
