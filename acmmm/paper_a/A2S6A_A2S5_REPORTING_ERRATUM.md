# A2-S6A Versioned Erratum — A2-S5 Retrained-Addition Utility Sign Reporting

**Erratum ID:** A2S6A-ERRATUM-1  
**Date:** 2026-12-23  
**Targets:** A2-S5 public report, frozen analysis configuration, and report/visualization generator code on branch `codex/acmmm-audit`.  
**Status:** Reporting correction only. No A2-S5 numerical result, prediction, interval, decision flag, receipt value, frozen config byte, or classification count is changed. Historical A2-S5 artifacts remain byte-for-byte preserved.

## Correct definition and sign convention

For frozen model `B` and retrained additive `A`, with NLL the group-balanced mean negative log-likelihood (lower is better):

`U_B = NLL(A) - NLL(B)`

- **`U_B > 0`** means `NLL(B) < NLL(A)`: `B` has lower NLL than retrained additive `A`; `B` improves over `A` (positive incremental interaction-model utility relative to `A`).
- **`U_B < 0`** means `NLL(B) > NLL(A)`: retrained additive `A` has lower NLL than `B`; `A` performs better than `B` (`B` has negative incremental utility relative to `A`).

The same sign rule applies to analogous estimates `U_model = NLL(A) - NLL(model)` for `C`, `D`, and matched models, and to `U_Bmatched = NLL(A_matched) - NLL(B_matched)`.

The A2-S5 frozen decision rule — simultaneous support when the multiplicity-adjusted 95% CI for `L_B` lies entirely above 0 and the adjusted 95% CI for `U_B` lies entirely below 0 — remains numerically and logically valid. Under the corrected reading, supported cells identify coexistence of positive fitted interaction reliance (`L > 0`) with a **negative** incremental utility of the interaction model relative to retrained additive `A` (`U < 0`, so `A` outperforms `B`). Thus the A2-S5 classification label `SUPPORTED_IN_MULTIPLE_DATASET_TASKS` and all supported-cell counts remain numerically unchanged, but the explanatory prose that called `U_B < 0` "B improves over A" was sign-reversed.

## Audited occurrences

| Artifact | Line(s) | Audited status | Historical text / behavior | Correct reading |
|---|---:|---|---|---|
| `acmmm/paper_a/A2S5_SCIENTIFIC_REPORT.md` | 9 | **Incorrect prose** | "`U_B = NLL(retrained A) - NLL(B)` (negative = B improves over retrained additive A)" | Negative `U_B` means `NLL(B) > NLL(A)`: retrained additive `A` performs better than `B`. Positive `U_B` means `B` improves over `A`. |
| `acmmm/paper_a/A2S5_SCIENTIFIC_REPORT.md` | 65 | **Incorrect prose** | "negative U_B means B outperforms retrained additive A (positive retrained utility)" | Negative `U_B` means `B` has higher NLL than `A`; `A` outperforms `B` and `B` has negative incremental utility relative to `A`. |
| `acmmm/paper_a/A2S5_SCIENTIFIC_REPORT.md` | 254 | **Ambiguous/clarifying** | "`U_B = NLL(A) - NLL(B)` directly quantifies B's incremental value over retrained additive A" | State sign explicitly: positive `U_B` favors `B`, negative `U_B` favors `A`; do not describe negative values as positive utility. |
| `acmmm/paper_a/A2S5_FROZEN_EXPERIMENT_CONFIG.json` | 9, 195 | **Incorrect/ambiguous definitions text** | "negative retrained interaction utility (U<0)"; "`U_B`: ... negative means B improves on retrained additive A." | `U_B = NLL(A) - NLL(B)`; negative `U_B` means additive `A` has lower NLL (performs better) than `B`. Historical config bytes remain frozen and unchanged; this erratum supersedes the prose interpretation only. |
| `acmmm/paper_a/a2s5_write_report.py` | 87, 134-135, 257 | **Incorrect prose in generator** | Generator emitted "negative = B improves over retrained additive A", "negative U_B means B outperforms retrained additive A (positive retrained utility)", and the unsigned "incremental value" phrasing. | Use the corrected sign statement above. Historical generator file remains preserved; the erratum is the versioned correction. |
| `acmmm/paper_a/a2s5_analyze.py` | 101, 295-315, 333-336, 368-385 | **Correct numerical logic** | `practical_negative = mean <= -0.005`; simultaneous support uses `L` adjusted lower bound > 0 and `U` adjusted upper bound < 0; `practical_both = practical_positive(L) and practical_negative(U)`. | Numerically consistent with the stated rule `L>0 and U<0`; no code or numeric change. |
| `acmmm/paper_a/a2s5_independent_verification.py` | 172, 635, 641, 665, 700, 720, 961 | **Correct numerical replay** | Independently replays `L` and `U` signs, adjusted intervals, simultaneous flags and `practical_negative` using the same formula. | Confirms all historical numerical flags/intervals remain valid; no change. |
| `acmmm/paper_a/a2s5_visualize.py` | 45, 88-92 | **Mathematically correct, clarify caption** | Axis/labels use `-U_B = NLL(B) - NLL(A)`; upper-right quadrant has `L_B>0`, `-U_B>0` i.e. `U_B<0`. | The plotted transform is correct: upward on `-U_B` means `B` has worse NLL than `A`. Figure values are unchanged; read captions with the corrected sign wording. |
| `acmmm/paper_a/A2S5_FROZEN_EXPERIMENT_CONFIG.json` / `A2S5_EXPERIMENT_RESULTS_RECEIPT.json` | table formulas / numeric rows | **Numerical values correct; prose definition corrected only** | All stored `U_B` values equal `NLL(A) - NLL(B)`, and all decisions use `U_B<0`. | No receipt values, counts, intervals or classifications are modified. |

## Effect on A2-S5 conclusions

1. **Numerical outcomes unchanged:** 120/120 jobs, 24 cells, all `L_B`, `U_B`, C/D, C-contrast, normalization, matched-search and classification counts remain exactly as in `A2S5_EXPERIMENT_RESULTS_RECEIPT.json`.
2. **Corrected interpretation:** Cells labeled with simultaneous directional disagreement (`L_B > 0` and `U_B < 0`) show fitted reliance on interactions in `B` together with retrained additive `A` achieving lower NLL than `B` (negative incremental utility of `B` relative to `A`). They do not show `B` improving over `A`.
3. **No retrospective relabeling:** The frozen classification labels (`SUPPORTED_IN_MULTIPLE_DATASET_TASKS`, per-task supported counts, and `NOT_SUPPORTED` tasks) are retained because their numerical rule is unchanged. The erratum corrects only the sign wording and semantic explanation.
4. **Downstream use:** A2-S6A analyses and reports use the corrected sign convention everywhere (`U > 0` favors `B`; `U < 0` favors `A`). Historical A2-S5 files and receipts remain untouched.

## Preservation statement

- Historical A2-S5 frozen config SHA-256: `ffaccd57571fcbf1419626ffb23b5d685ba96da9c12d9d6f9c6177beba654100` (unchanged).
- Historical A2-S5 results receipt SHA-256: `0ff4cd267931e1b585bea47c4130f674d89c3b8893e8965ea32bed31bd7d383c` (unchanged).
- Historical A2-S5 report SHA-256: `f95fbcb9f52b164876b03c100f6c990495aa2ce92c037b9f7522ad3d760f60d5` (unchanged).
- This erratum is versioned under A2-S6A and does not alter any historical artifact.
