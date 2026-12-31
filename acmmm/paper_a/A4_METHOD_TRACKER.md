# Paper A (A4) — Method Tracker

Tracks corrective learning revision hypotheses R1–R9 on real VQA v2 (`B40` split seed `42`, init seeds `[42, 1027, 3407, 67, 666]`, **`development` role UNOPENED/SEALED**). Factual results only; no speculative conclusions.

| ID | Revision | Status | Scope / Stage | Factual Summary |
|---|---|---|---|---|
| **R1** | Reduced correction weight (`alpha in [0.02, 0.10, 0.50]`) | `active` | A4-1D | Active in A4-1D full factorial (`L = (1 - alpha) * L_bg + alpha * L_corr`). Pending execution. |
| **R2** | Preserved background exposure (`BG128` vs `BG64`) | `active` | A4-1D | Active in A4-1D (`bg_main_64 + bg_extra_64` matching `REPLAY128` vs reused A4-1C `BG64/FULL/0.50` + new `REPLAY64`). Pending execution. |
| **R3** | Two-answer endpoint correction (`ENDPOINT` softplus margin) | `active` | A4-1D | Active in A4-1D (`mean[(softplus(-m1) + softplus(-m2)) / 2]`, raw logits). Pending execution. |
| **R4** | Relational contrast correction (`RELATION` softplus margin) | `active` | A4-1D | Active in A4-1D (`mean[softplus(-(m1 + m2) / 2)]`, raw logits). Pending execution. |
| **R5** | Retention-aware functional regularization | `pending` | — | Not implemented in A4-1D. |
| **R6** | Adaptive correction weighting | `pending` | — | Not implemented in A4-1D. |
| **R7** | Positive/negative transfer-aware selection | `pending` | — | Not implemented in A4-1D. |
| **R8** | Gradient projection | `reserved` | — | Not implemented in A4-1D. |
| **R9** | Alternative method | `fallback` | — | Not implemented in A4-1D. |

## Baseline Reference (A4-1C, `BG64/FULL/0.50`, `u80`, 5-seed mean)

- Source: `acmmm/paper_a/A4_1C_REPORT.md` / `receipts/A4_1C_RUN_RECEIPT.json` / `receipts/A4_1C_VERIFY_RECEIPT.json` (`510/510` ckpts verified, `max_err = 0.00e+00`).
- `REPLAY128`: `p_yn_pair_acc = 0.3763`, `p_yn_pair_gain = +0.0177`, `p_yn_mastered_ret = 0.8768`.
- `Y-MATCH-O`: `sel_pair_acc = 0.9495`, `p_yn_pair_acc = 0.3738`, `p_yn_pair_gain = +0.0152`, `p_yn_mastered_ret = 0.8324`, `Δ vs REPLAY128 = -0.0025`.
- `Y-RANDOM`: `sel_pair_acc = 0.8854`, `p_yn_pair_acc = 0.3642`, `p_yn_pair_gain = +0.0056`, `p_yn_mastered_ret = 0.8122`, `Δ vs REPLAY128 = -0.0122`.
- `Y-MATCH-R`: `sel_pair_acc = 0.7604`, `p_yn_pair_acc = 0.3638`, `p_yn_pair_gain = +0.0051`, `p_yn_mastered_ret = 0.8262`, `Δ vs REPLAY128 = -0.0126`.
- `Y-LOSS`: `sel_pair_acc = 0.7891`, `p_yn_pair_acc = 0.3562`, `p_yn_pair_gain = -0.0025`, `p_yn_mastered_ret = 0.7360`, `Δ vs REPLAY128 = -0.0202`.
- `Y-MATCH-O - Y-MATCH-R` (`u80` `yes/no` probe pair gain): `+0.01005` (`4/5` seeds positive, range `[-0.00029, +0.01987]`).

## A4-1D Results

_Pending pre-outcome freeze and execution._
