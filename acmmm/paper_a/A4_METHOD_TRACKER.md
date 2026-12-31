# Paper A (A4) — Method Tracker

Tracks corrective learning revision hypotheses R1–R9 on real VQA v2 (`B40` split seed `42`, init seeds `[42, 1027, 3407, 67, 666]`, **`development` role UNOPENED/SEALED**). Factual results only; no speculative conclusions.

| ID | Revision | Status | Scope / Stage | Factual Summary |
|---|---|---|---|---|
| **R1** | Reduced correction weight (`alpha in [0.02, 0.10, 0.50]`) | `active` | A4-1D | Tested in A4-1D (`BG128`). Reduces forgetting sharply (`mastered_ret`: `0.7978–0.8408` at `a=0.50` to `0.8713–0.8761` at `a=0.02`). `7/40` cells exceed `REPLAY128` mean gain (`+0.00000` to `+0.00193`), but `sel_pair_acc` drops sharply at `a=0.02` (`0.020–0.294`). |
| **R2** | Preserved background exposure (`BG128` vs `BG64`) | `active` | A4-1D | Tested at `FULL/a=0.50`. `REPLAY128 − REPLAY64 = +0.00456` (`3/5` pos). For corrective arms, `BG128 − BG64` is `-0.00257` to `+0.00298` on gain and `-0.00896` to `-0.00002` on `mastered_ret` (no consistent retention gain alone). |
| **R3** | Two-answer endpoint correction (`ENDPOINT` softplus margin) | `active` | A4-1D | Tested in A4-1D (`BG128`). Highest acquisition (`sel_acc = 0.9829` mean at `a=0.50`, `Y-MATCH-O 0.999`); modest retention improvement over `FULL` at `a=0.50` (`0.8130` vs `0.7978`); still below `REPLAY128` on mean gain (`-0.00123` for `Y-MATCH-O`). |
| **R4** | Relational contrast correction (`RELATION` softplus margin) | `active` | A4-1D | Tested in A4-1D (`BG128`). Best forgetting reduction at `a=0.50` (`mastered_ret = 0.8408` vs `FULL 0.7978`, mean gain `+0.01017` vs `+0.00609`, near-orthogonal gradients `cos ≈ -0.002` to `-0.039`), with lower acquisition (`sel_acc = 0.6036`); `Y-MATCH-O` is `-0.00093` vs `REPLAY128`. |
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

## A4-1D Results (Completed & Verified 2026-12-31)

- Source: `acmmm/paper_a/A4_1D_REPORT.md`, `receipts/A4_1D_AGGREGATE_RECEIPT.json`, `receipts/A4_1D_VERIFY_RECEIPT.json`. Pre-outcome freeze `f633286aeb9a1356a49e6678a464f06c955b14c3`.
- Verified `3,060 / 3,060` checkpoints in pure NumPy (`max_pair_acc_err = 0.00e+00`, `max_bidir_acc_err = 0.00e+00`, `max_u0_obj_err_np <= 1.34e-05`), `9/9` exact `validate_bundle` rejections.
- `REPLAY128`: `gain +0.01770`, `ret 0.8768`; `REPLAY64`: `gain +0.01315`, `ret 0.8849` (`REPLAY128 - REPLAY64 = +0.00456`, `3/5` pos).
- `7/40` corrective cells exceed `REPLAY128` mean gain at `u80` (`+0.00000` to `+0.00193`); only `Y-MATCH-R / BG128 / FULL / a=0.02` is `5/5` positive (`+0.00193`, `sel_acc 0.020`).
- Matched `Y-MATCH-O - Y-MATCH-R` (`BG128`, `u80`): `a=0.50` is `+0.01291` (`FULL`), `+0.01233` (`ENDPOINT`), `+0.01198` (`RELATION`) — all `5/5` seeds positive; shrinks to `+0.00257`–`+0.00432` at `a=0.10` and `-0.00193`–`+0.00047` at `a=0.02`.
- Resources: `0.19/5.0` GPU-h, `<1.0/50.0` CPU-core-h, `12/30 GiB` additional private storage. `development` role UNOPENED/SEALED.
