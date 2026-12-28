# A3-9C Controls, Identities and Discrepancies
**Status:** `A3_9C_ANALYSIS_VERIFIED` / `A3_9C_VERIFY_VERIFIED`
## 1. Identity verification and specification discrepancy
- Raw state means `m_es=mean(s|state)` and `DE=(m10+m11-m00-m01)/2`, `DS=(m01+m11-m00-m10)/2`, `DES=m11-m10-m01+m00`, with uniform fully crossed states p=1/4: exact algebra gives `UE-US=(m10-m01)/4=(DE_raw-DS_raw)/4`. Observed max abs residual `5.551e-16` over all runs (tolerance `1e-09`) — **raw /4 identity holds**.
- The requested identity `UE-US=(DE-DS)/2` **does not hold for raw-logit state means**: observed max abs residual `0.665` (fails by exact factor 2); it holds for centered half-logit state means `m_half=m_raw/2`, max residual `5.551e-16`. This is recorded as a specification discrepancy; both raw and half-scaled state effects are saved in the receipt.
## 2. ADD2 additive control
- 70 ADD2 runs (2 designs × 7 q × 5 seeds, fixed budget epoch20): `UE` range [-0.002504, -0.000684] — **UE<=0 pass**; max |DE_raw|=3.565e-09, max |DS_raw|=4.299e-09, max |DES_raw|=8.526e-09 (tolerance 0.0001) — **DE=DS=DES=0 within tolerance pass**; 0/70 violations. Half-scaled max effects also <=4.3e-9.
## 3. Speaker positive control (FUSE2 predicting S, q=0.5 training supports, fixed 20-epoch protocol)
| Design | Seed | Dev U_S | Dev NLL_S | Dev AUROC_S | Dev Acc_S | Dev BalAcc_S | Select U_S | Assess U_S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| unrestricted_intensity_slot_sentence | 42 | -0.1075 | 0.8006 | 0.5169 | 0.5243 | 0.5243 | -0.1413 | -0.0950 |
| unrestricted_intensity_slot_sentence | 1027 | -0.0938 | 0.7869 | 0.4941 | 0.4948 | 0.4948 | -0.1097 | -0.0747 |
| unrestricted_intensity_slot_sentence | 3407 | -0.0858 | 0.7789 | 0.5230 | 0.5130 | 0.5130 | -0.1272 | -0.1347 |
| unrestricted_intensity_slot_sentence | 67 | -0.0829 | 0.7760 | 0.5039 | 0.5052 | 0.5052 | -0.0933 | -0.0856 |
| unrestricted_intensity_slot_sentence | 666 | -0.0887 | 0.7818 | 0.5245 | 0.5208 | 0.5208 | -0.0872 | -0.0788 |
| xx_slot_sentence | 42 | -0.0509 | 0.7441 | 0.5469 | 0.5140 | 0.5140 | -0.0698 | -0.0903 |
| xx_slot_sentence | 1027 | -0.0738 | 0.7670 | 0.5242 | 0.5119 | 0.5119 | -0.1171 | -0.0833 |
| xx_slot_sentence | 3407 | -0.1173 | 0.8104 | 0.5156 | 0.5194 | 0.5194 | -0.1516 | -0.0899 |
| xx_slot_sentence | 67 | -0.0779 | 0.7711 | 0.5043 | 0.5140 | 0.5140 | -0.1290 | -0.0857 |
| xx_slot_sentence | 666 | -0.0980 | 0.7912 | 0.5005 | 0.5000 | 0.5000 | -0.0845 | -0.0611 |

**Discrepancy/control finding:** the speaker positive control is **not positive**: dev U_S mean is negative (-0.0917 primary, -0.0836 sensitivity), AUROC_S is near chance (.5125/.5183), and accuracy_S ~.512; training overfits and returns overconfident raw logits. It fails to demonstrate speaker-mismatch learnability under the fixed 20-epoch budget; do not interpret as evidence of speaker-rule success.
## 4. Fixed-budget overfitting / secondary separation
- Fixed-budget FUSE2 at epoch 20 has tiny train losses and strongly overconfident/overfit development logits: primary-design UE(q=.5) = -0.9112 (seed range [-0.9635,-0.8355]), AUROC_E ~0.648; ADD2 is near chance with tiny logits (train loss ~0.697).
- Secondary continuation to epoch 100 with historical A3-8D source-select selection chooses epoch 2 for FUSE2 in all design/q cells (primary raw UE 0.0226–0.0246; calibrated UE 0.0267–0.0283; AUROC_E ~0.648); ADD2 selects epochs ~40–66 and tiny-logit temperatures hit the logT=3 upper bound (T≈20.0855); secondary is descriptive and separate from fixed-budget primary inference. No post-hoc tuning.
## 5. Other discrepancies / limitations
- Primary fixed-budget H1/H2/H3 all fail Holm-3: H1 0.00357 (p .489, Holm .979); H2 0.00758 (p .286, Holm .859); H3 -0.9112 (p≈1, Holm 1; opposite-significant). H1/H2 seed ranges straddle zero; H3 negative in every seed and LOO range [-.951,-.843].
- Sensitivity descriptive contrasts all non-significant (H1 .0221 p .409; H2 -.0031 p .586; H3 -.6369 p 1).
- Small G=14 evaluation speakers and dyadic/shared-speaker block dependence; jackknife t reference is approximate; rows/blocks/seeds are not treated as independent population units; no row/block/seed iid inference.
- Cached CREMA-D features historically exposed; no causal/model-learnability/publication claim. All non-primary comparisons descriptive; no post-hoc tuning.
- Parallel training receipt race: one process log observed 149/150 runs briefly while another wrote final receipt; final training receipt has 150/150 complete runs and artifact hashes independently verified. No run/artifact lost.
