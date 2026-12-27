# A3-8D Preflight and Analytical Diagnostics

**Status:** `A3_8D_PREFLIGHT_VERIFIED`  
**Date:** 2026-12-27  
**Starting HEAD:** `9a54e05089c96512681cb0dcc490e9e959fe1996` (clean tracked tree, local = remote)  
**Receipt:** `receipts/A3_8D_PREFLIGHT_DIAGNOSTICS_RECEIPT.json`  
**Protocol freeze:** `A3_8D_FROZEN_PROTOCOL.json` (`0d848fc5bf50150d0317f498d849da5ba2b7899dd78797d6a2362c946111e3d8`), frozen before training outcomes.

## 1. Reuse, isolation and exposure checks

- All required skills present/read/activated: source-driven-development `36d95022…`, verification-before-completion `2befe7fc…`, systematic-debugging `4dde5f76…`, execution-efficiency `a051a9fb…`, karpathy-guidelines `6e22cc54…`.
- SynIB official pin preserved: `kkontras/SynIB` HEAD `3f3d3b86b7487a51175fe362e3b911ddd4c06e16`, `Irony_Cremad/dataloader.py` SHA `1f365274…`.
- All 12 A3-8C manifest hashes match the frozen construction receipt; primary quartet rows `1,024/224/236/316` for train/select/assess/development.
- Primary quartet weights verified: total weight = 1 per role; each speaker total = `1/n_speakers`; four rows equal within each quartet; two positive/two negative rows per quartet; zero duplicate clips within a quartet.
- Role speaker/clip isolation re-verified: zero cross-role overlap for primary manifests.
- A3-8B architecture parameter counts verified: `ADD2 74,244`, `ADD7/ADD7_BIN 74,894`, `FUSE2 82,370`, `FUSE7 82,695`; all 25 A3-8B checkpoint hashes preserved unchanged.
- **Previous development exposure (recorded before training):** A1E1A frozen 512-D audio/video features were trained on `source_train` and checkpoint-selected on `source_select`; `source_assess`/`development_assess` were evaluated historically in A1E1B/A1E1C/A3-4/A3-4R/A3-5/A3-6R/A3-8B/A3-8C. A3-8D trains new quartet checkpoints only on `source_train` primary rows, selects on `source_select`, calibrates/adjusts only on `source_assess`, and leaves `development_assess` labels untouched until final evaluation. It is prospective on previously exposed cached features, not a pristine unseen dataset.

## 2. Exact binary-mismatch identities

For a quartet define the four binary mismatch logits in row order

`s = [s00, s01, s10, s11] = [s(V1,A1), s(V1,A2), s(V2,A1), s(V2,A2)]`

with labels `y=[0,1,1,0]` (diagonals congruent y=0, off-diagonals ironic y=1) and cross contrast

`C = s01 + s10 - s00 - s11`.

Using `log(1+e^s)=s/2+ln2+logcosh(s/2)` for y=0 and `log(1+e^{-s})=-s/2+ln2+logcosh(s/2)` for y=1,

> **NLL = ln2 − C/8 + mean(logcosh(s/2))**  
> **U = ln2 − NLL = C/8 − mean(logcosh(s/2))**  
> interaction benefit `B = C/8`, logit-magnitude penalty `M = mean(logcosh(s/2))`, so **U = B − M**.

The preflight Monte Carlo certification (2,000 random quartets) gave max identity error `4.44e-16` and U-identity error `4.44e-16`. All A3-8D analysis and verification pipelines independently recompute these identities from logits; maximum measured error across all trained arms/variants is `4.44e-16`.

## 3. Additive bounds and strict-ranking impossibility

For additive binary logits `s_ij = u_i + v_j` (video score plus audio score):

- `C = (u1+v2)+(u2+v1)-(u1+v1)-(u2+v2) = 0` identically.
- Therefore `NLL = ln2 + mean(logcosh(s/2)) >= ln2` and `U <= 0`, with equality only when all logits are zero.
- **Strict quartet ranking** is `min(s01,s10) > max(s00,s11)`. It implies `s01>s00` and `s10>s11`, hence `C = (s01-s00)+(s10-s11) > 0`, contradicting `C=0`; strict ranking is impossible for any additive binary logits (independent random/exhaustive checks: 2,000/2,000 additive cases had no strict ranking; max |C| `0.0`; minimum NLL `0.696468`, slightly above `ln2`).
- Additive binary maximum accuracy is at most 75% (A3-8C certificate; `s00+s11=s01+s10` forbids all four strict inequalities).

## 4. Post-training certificate checks

- `ADD2` trained arm satisfied per-speaker `U <= 0` on all roles and seeds: max U `−1.94e-5`, violations `0` across all `385` role-speaker-seed combinations (`5×(43+10+10+14)`); max class-wise mixed-logit contrast `2.38e-7` (zero).
- `ADD7` and `ADD7_BIN` additive class logits also had zero class-wise mixed contrast (`4.77e-7`) but non-zero collapsed binary contrast: nonlinear probability-sum collapse produces binary interaction ordering not representable by an additive binary logit.
- `FUSE2`/`FUSE7` had non-zero class-wise mixed contrasts (`2.60`/`2.42` max abs) and non-zero binary contrasts.
- `U=B−M` was verified for every arm and every evaluation variant; exact identity error ≤`4.44e-16`.
