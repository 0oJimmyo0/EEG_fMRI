# A3-9F Low-Budget Interaction Acquisition — Scientific Report
**Date:** 2026-12-28  
**Starting HEAD:** `7e9a8d31595041dccfe375c65beafa0bc764a3d5`  
**Frozen protocol:** `A3_9F_FROZEN_PROTOCOL.json` SHA-256 `8da8d4e17b4a6bd472c3423fcfdf1f08fc6fdffc298941f75201b0ea3f41af30` (commit `5c57627` before outcomes)  
**Status:** `A3_9F_TRAINING_VERIFIED`; `A3_9F_ANALYSIS_VERIFIED`; `A3_9F_VERIFY_VERIFIED`

## 1. Frozen low-budget support construction
- Reused exact A3-9D 1,700-block inventory, A3-9E standardization/weights/fixed roles; budgets k=[0, 1, 2, 5, 10, 20, 50, 100, 170], directions up/down, targets C/T, seeds ['42', '1027', '3407', '67', '666']; 3 independently randomized nested orderings per seed/direction derived from SHA-256 streams separate from model seeds; k=170 seed-specific assignments preserved exactly; k=0 endpoints exact; 270 support specs (220 unique hashes), endpoint parity all exact (60/60 assignment endpoints).
- Unweighted q exact across all specs (max gap `0.0e+00`); explicit weighted-q conflicts `240/270`, max abs gap `9.709e-05`. Attribute coverage ranges: shapes `[0, 10]`, colors `[0, 10]`, textures `[0, 10]`; max distinguishing-vs-complement TV shape/color/texture `0.903/0.802/0.806`. All exact Boolean identifying-block recovery, unchanged additive bounds, inventory/slot balance, and nuisance exact balance checks passed; LOBO lookup material flags total `0` (max abs balanced-accuracy deviation `0.0295`, max NLL gain `2.30e-05`).

## 2. Training and frozen primary inference
- 420 new FUSE2 fixed-20-epoch runs (no selection/calibration/tuning; epochs 1,2,5,10,20 recorded; CPU sum `3983.7` s) plus 40 reused verified A3-9E ordinary endpoint runs; existing swapped-head q=1 runs reported separately. All run/support hashes verified.
- **H1 (M(170)-M(1)):** estimate `+0.42335`, 95% CI `[+0.40954, +0.43715]`, t(9)=`+69.382`, raw p `6.7808e-14`, Holm-3 p `2.0342e-13` → **REJECT H0** at .05; exact sign-flip p `0.00097656`; LOSO mean range `[+0.4211, +0.4281]`, LOSO Holm p range `[1.4649e-13, 7.5869e-12]`; seed range `[+0.1965, +0.2227]`; assignment range `[+0.2113, +0.2120]`.
- **H2 (M(20)-M(1)):** estimate `+0.17202`, 95% CI `[+0.16141, +0.18263]`, t(9)=`+36.679`, raw p `2.0619e-11`, Holm-3 p `4.1237e-11` → **REJECT H0** at .05; exact sign-flip p `0.00097656`; LOSO mean range `[+0.1697, +0.1751]`, LOSO Holm p range `[8.0936e-11, 7.9243e-10]`; seed range `[+0.0772, +0.0919]`; assignment range `[+0.0832, +0.0878]`.
- **H3 (normalized trapezoidal AUC color - texture over log2(k), k=1..170):** estimate `-0.08567`, 95% CI `[-0.14959, -0.02175]`, t(9)=`-3.032`, raw p `0.014202`, Holm-3 p `0.014202` → **REJECT H0** at .05; exact sign-flip p `0.019531`; LOSO mean range `[-0.1083, -0.0721]`, LOSO Holm p range `[0.00044851, 0.032812]`; seed range `[-0.0683, +0.0074]`; assignment range `[-0.0449, -0.0403]`.

M(k) means k=0: 0.5315, k=1: 0.5412, k=2: 0.5531, k=5: 0.5861, k=10: 0.6408, k=20: 0.7132, k=50: 0.8328, k=100: 0.9224, k=170: 0.9645. Trapezoidal AUC means: color `0.66061`, texture `0.74629`.

## 3. Curves, threshold crossings, coverage and controls
- Full q-response/state curves: `A3_9F_Q_RESPONSE_CURVES.md/.csv` and `A3_9F_CURVE_SUMMARY.csv`; primary/AUC tables: `A3_9F_PRIMARY_CONTRASTS.md`; threshold crossings and represented/unrepresented shapes: `A3_9F_THRESHOLD_COVERAGE_TABLES.md`, CSVs `A3_9F_THRESHOLD_CROSSINGS.csv` and `A3_9F_COVERAGE_TABLE.csv`. Threshold and coverage findings are descriptive; no interpolation/forced monotonicity.
- Reverse endpoint q=1 baseline reported separately in `A3_9F_PRIMARY_CONTRASTS.md`: reused ordinary FUSE2 q=1 runs and existing A3-9E swapped-head runs are not pooled into main curves.
- Independent verification: `10/10` checks true, errors `0`, support specs/metrics independently reconstructed, endpoint forward parity max logit diff `0.00e+00`, representative training replays `3`; see `A3_9F_INDEPENDENT_VERIFICATION_REPORT.md` and `receipts/A3_9F_VERIFY_RECEIPT.json`.

## 4. Discrepancies and limitations
- Width policy: no new architectures, backbone training, downloads/installs, sealed access or historical modification; cached features only; CPU-only (CUDA unavailable, GPU 0).
- Construction maintains unweighted q exactly but shape-equal weights yield explicit weighted-q conflicts on most low-budget supports (max gap above), not hidden; low-k distinguishing-block coverage is incomplete and attribute imbalance can be large (TV up to ~0.90), so represented vs unrepresented shape accuracies have unequal denominators and limited coverage.
- Primary inference spans only 10 shape clusters (df=9); cached CoMM assets are historically exposed; all threshold/coverage/direction/target/assignment/seed findings outside frozen H1/H2/H3 are descriptive; no causal, publication verdict, literature review, redesign, ICME or Paper B claim. Pre-final implementation fixes are preserved in `A3_9F_FAILURE_LOG.md`.
- **STOP after A3-9F.**
