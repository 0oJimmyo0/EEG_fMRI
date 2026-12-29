# A3-11A Feasibility & Metadata Audit Report — GRID Audiovisual Speech Corpus

**Date:** 2026-12-28 · **Status:** `A3_11A_AUDIT_COMPLETE` / `A3_11A_VERIFY_VERIFIED` (`zero_production_imports=True`)  
**Scope:** Metadata/alignments ONLY (`19.23 MiB` downloaded / `250 MiB` cap). Zero audio/video downloads, checkpoints, installs, feature extraction, training, or outcome scoring.

## 1. Gate Summary

| Gate | Status | Finding |
|---|---|---|
| Gate 1 — Official metadata & checksums | **PASS** | Zenodo `3625687` (`10.5281/zenodo.3625687`, v1.0, `CC-BY-4.0`, open). `alignments.zip` (`20,091,485` B, MD5 `df892a5a…`) and `jasagrid.pdf` (`73,193` B, MD5 `d601d028…`) exact match. |
| Gate 2 — Speaker availability (`33/34`) | **PARTIAL** | `34` alignment speakers (`34,000` real utterances excluding `34,000` `__MACOSX` entries, `0` malformed, `0` duplicates); **`s21.zip` is missing from Zenodo video archives (`33` video speakers available)**. Exact target split `20 fit / 3 dev / 10 eval = 33` still fits with `0` speaker overlap. |
| Gate 3 — Nested `k20 ⊂ k200` feasibility | **PASS** | Min `121` recording-disjoint `2×2×2` blocks/video speaker (`4,062` total across 33 speakers = `20×` headroom). MILP-certified nested `k20 ⊂ k200`: **`10/10/10/10`** commands & colors (`k20`) and **`100/100/100/100`** (`k200`). |
| Gate 4 — Certificates & bounds | **PASS** | Zero self-pairs (`audio_id != video_id`), zero `q0/q1` ordered-pair overlap, zero slot command/color imbalance, exact weighted `P(C,K)` across `k20/k200` for `up/down × {0.01, 0.10}`, singleton version space `{0011}` (`C`) / `{0101}` (`K`), optimal alt NLL `H_b(q)`, additive/unimodal bound `ln(2)`. |
| Gate 5 — Nuisance metadata audit | **PASS** | `k200`: `prep` max dev `0.0131`, `dig` `0.0031`, `adv` `0.0119`; duration abs-diff `q0=0.1732s` vs `q1=0.1729s`; onset abs-diff `q0=0.1255s` vs `q1=0.1247s`; note `letter` match rate **`q0=0.0788` vs `q1=0.0388`** (`max dev 0.0388` from chance `0.040`) — flag for future letter-balanced pairing or control probe! |
| Gate 6 — Local speech/lip encoders | **PARTIAL** | Local checkpoints exist in `acmmm-data/til1r-hac-preflight/checkpoints/` (`vggsound_avgpool.pth.tar` `136 MB`, `slowfast_r101_8x8x1_256e_kinetics400_rgb…pth` `252 MB`), **but neither is speech-recognition or lip-reading pretrained** (general audio / Kinetics-400 action domain mismatch). |

## 2. Official Corpus & Acquisition Cost Estimates (Not Executed)
- **Full Zenodo media:** `33` speaker video archives (`s1..s20, s22..s34`, `~13.6 GB` total) + `audio_25k.zip` (`2.43 GiB`) = **`~16.0 GB` total** (or `~0.4 GB/speaker` selectively).
- **Recommended next-stage encoder candidates (external, NOT downloaded):**
  - Audio-only speech: frozen `wav2vec2-base` / `HuBERT-base` (Apache-2.0 / MIT, ~`360 MB`, fast CPU/GPU feature extraction for 1,600–3,200 3s clips).
  - Video-only lip-reading: frozen `AV-HuBERT` visual branch or `ResNet18-3D` / mouth-ROI lip encoder (check licensing & GRID pretraining exposure carefully — note many public lip-reading checkpoints were trained ON GRID!).
- **Compute estimate (if later authorized):** extracting features for 20 fit + 3 dev + 10 eval speakers' `200+` blocks (`~3,000–4,000` clips): `< 0.5` A6000 GPU-h; MLP training (matching A3-10B-U): `< 1` CPU core-h.

## 3. Exact Blockers Before Any GRID Training Stage
1. **`s21` video archive missing** on Zenodo (already excluded from `20/3/10` split; documented).
2. **Speech/lip-reading pretrained encoder licensing & GRID-exposure check** required before selecting/downloading audio-only and video-only encoders (local VGGSound/SlowFast are general-domain and likely weak on command/color words).
3. **`letter` match-rate skew in `q0`** (`0.0788` vs `0.0388` chance `0.040`) — add letter-match balance or probe control before final GRID protocol freeze.
4. **Separate explicit authorization** required before any GRID audio/video or model checkpoint download.

**STOP after A3-11A.** No audio/video downloads, checkpoints, installs, feature extraction, training, outcome scoring, or redesign.
