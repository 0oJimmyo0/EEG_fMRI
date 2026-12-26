# Prioritized Six-Page Revision Plan — ICME-R17B (Gate 4)

All P0–P2 fixes use **existing verified evidence only** (zero new experiments required!). Note: interim `IEEEtran.cls` page count (`5` pages) will **not** transfer identically to the official SPS `ieeeconf.cls` (`04d2932`); budget carefully after migration.

## P0 — Scientific Errors / Invalid Scope (Fix Immediately in R17C)
| ID | Location | Problem | Proposed Correction | Cost | Existing Evidence? |
|---|---|---|---|---|---|
| P0-1 | Sec. III-A | $V_{u,r}$ defined over "nine" training participants (invalid for `ds002725`, which has 6) | Specify "$9$ participants for ds007216/ds003768; $6$ for ds002725" | +12 words | Yes |
| P0-2 | Document class | Interim `IEEEtran.cls` still in use | Migrate `main.tex` to authentic SPS `ieeeconf.cls` V1.1 (`\documentclass[10pt,doubleanonymous]{ieeeconf}`) extracted from verified archive at `04d2932` | Re-layout | Yes (`04d2932`) |

## P1 — Major Rejection Risks & Missing Details
| ID | Location | Problem | Proposed Correction | Cost | Existing Evidence? |
|---|---|---|---|---|---|
| P1-1 | Table 2 (`tab:robustness`) | Compressed `N3 / N3 / N3--N6 (2/3)` hides per-seed preferences; historical `p_sf` shows `---` | List explicit per-seed prefs (`s42: N6/N3/N3; s1024: N3/N3/N3; s3407: N3/N3/N6`); populate historical `p_sf` from `R15B` | +2 lines | Yes (`R16C-R`, `R15B`) |
| P1-2 | Sec. IV & V-C | Synthetic reversal benchmark described in only 1 sentence | Add 1 concise paragraph describing the 3 distinct teacher--SNR settings, 6 pairs, offset-removal sensitivity, and percentage regret formula | ~110 words | Yes (`R12I-V`, `R16A`) |
| P1-3 | Sec. V-A | Exact denominator missing for "no readout prefers `N9`" | Add `(0/30 F1; 0/120 across all four representations and five readouts)` | +10 words | Yes (`R16CR_PER_SEED_METRICS.csv`) |
| P1-4 | Table 3 (`tab:external_controls`) | Five controls omit explicit "unadjusted" note | Add caption sentence: "Control $p$-values are unadjusted negative-control diagnostics." | +8 words | Yes (`R13B`) |
| P1-5 | Sec. IV & V-B | Missing brief preprocessing/confound summary & `CV-1SE` saturation explanation | Add 2–3 sentences covering EEG/fMRI artifact handling, circular-shift preserved quantities, and why `CV-1SE` is identical across `alloc_only`/`joint` (`alpha_norm=1e5` saturation) | ~75 words | Yes |

## P2 — Narrative, Readability & Bibliography Polish
| ID | Location | Problem | Proposed Correction | Cost | Existing Evidence? |
|---|---|---|---|---|---|
| P2-1 | `references.bib` | `IEEEtran.bst` lower-cases acronyms (`cbramod`, `eeg`, `fmri`, `bci`) | Protect acronyms with `{...}` braces | 0 words | Yes |
| P2-2 | Sec. I / III | Define `TR` and `DiFuMo-64` on first mention | Add brief parenthetical definitions | +10 words | Yes |
| P2-3 | Fig. 2 caption | State explicitly that 6 runs share the same `n=13` evaluation participants | Add half-sentence to caption | +8 words | Yes |
| P2-4 | Sec. V-B | Note `ds002725` shared-stimulus task caveat & exact `p_sf` resolution floors (`1/4096`, `1/8192`, `0.0625`) | Add 1 sentence | +25 words | Yes |
