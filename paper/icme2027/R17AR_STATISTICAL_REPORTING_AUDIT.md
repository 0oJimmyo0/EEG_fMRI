# ICME-R17A-R Statistical Reporting Audit

Fixes the Gate 2 mismatch between `ICME-R17A` Methods (which described exact sign-flip $p$-values) and Results (which reported paired-$t$ `p_t` values from `R16CR_SUMMARY.json`). Both `p_t` and `p_sf` (exact sign-flip) are now reported explicitly everywhere in `main.tex`, tables, and captions.

| Contrast | Cohort / Unit | Estimate | 95% Paired-$t$ CI | `p_t` | Exact `p_sf` | Source Field |
|---|---|---|---|---|---|---|
| `F1 A - C` (`alloc_only_historical`) | ds007216, $n=13$ (3-seed avg) | `-0.001240` | `[-0.002023, -0.000458]` | `0.004784` | `0.001221` | `R16CR_SUMMARY.json` |
| `D` (`alloc_only_historical`) | ds007216, $n=13$ (3-seed avg) | `+0.000168` | `[-0.002238, +0.002575]` | `0.881483` | `0.882324` | `R16CR_SUMMARY.json` |
| `F1 A - C` (`joint_historical`) | ds007216, $n=13$ (3-seed avg) | `+0.000124` | `[-0.000328, +0.000576]` | `0.561352` | `0.559570` | `R16CR_SUMMARY.json` |
| `D` (`joint_historical`) | ds007216, $n=13$ (3-seed avg) | `+0.001537` | `[-0.000710, +0.003784]` | `0.161915` | `0.160400` | `R16CR_SUMMARY.json` |
| `D` (prospective primary `B270`) | ds003768, $n=12$ (`9/12` pos) | `+0.001711` | `[+0.000298, +0.003124]` | `0.02196` | `0.01465` | `R13B ds003768_B270_summary.json` |
| `D` (sensitivity `B180`) | ds003768, $n=12$ (`6/12` pos) | `-0.000607` | `[-0.002606, +0.001392]` | `0.51780` | `0.60840` | `R13B ds003768_B180_summary.json` |
| `eval_shift_k30` | ds003768 B270, $n=12$ (`12/12` pos) | `+0.002704` | `[+0.001514, +0.003893]` | `0.00040` | `0.00049` | `R13B ds003768_B270_summary.json` |
| `eval_shift_k45` | ds003768 B270, $n=12$ (`12/12` pos) | `+0.003381` | `[+0.002214, +0.004548]` | `0.00005` | `0.00049` | `R13B ds003768_B270_summary.json` |
| `full_shift_k30` | ds003768 B270, $n=12$ (`12/12` pos) | `+0.002181` | `[+0.001352, +0.003010]` | `0.00012` | `0.00049` | `R13B ds003768_B270_summary.json` |
| `full_shift_k45` | ds003768 B270, $n=12$ (`9/12` pos) | `+0.001039` | `[+0.000198, +0.001880]` | `0.01993` | `0.02441` | `R13B ds003768_B270_summary.json` |
| `mismatch_derange` | ds003768 B270, $n=12$ (`11/12` pos) | `+0.003170` | `[+0.001672, +0.004667]` | `0.00070` | `0.00098` | `R13B ds003768_B270_summary.json` |

All tests are two-sided. Between-seed SD is always reported separately from participant-level uncertainty (`n=13` ds007216, `n=12` ds003768).
