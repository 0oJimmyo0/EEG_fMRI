# A3-8C Matched Quartet Construction and Certification

**Status:** `A3_8C_CONSTRUCTION_VERIFIED`  
**Receipt:** `receipts/A3_8C_CONSTRUCTION_RECEIPT.json`  
**Protocol freeze:** `A3_8C_FROZEN_PROTOCOL.json` (`95ff042a1da14eedf21fd4c794c5c33786e4c3cf968152427522f2cb3c8b93f5`)  
**Outcome-blind:** yes — built from cached manifest/feature metadata before loading/scoring any checkpoint.

## 1. Construction rule

For each speaker-disjoint role, clip pool is the role-local intersection of `video_clip_id` and `audio_source_clip_id` sets. A same-speaker 2×2 quartet consists of:

- `V1, A1` from congruent emotion `e`, `V2, A2` from official opposite emotion `HAP ↔ {SAD,FEA,DIS,ANG}`;
- all four source clip IDs distinct; all four same speaker; no NEU; official contradictions only;
- four Cartesian pair rows in fixed order: `(V1,A1)` congruent, `(V1,A2)` ironic, `(V2,A1)` ironic, `(V2,A2)` congruent;
- diagonals congruent with labels `e ∈ {HAP,NEG}`, off-diagonals label `6` (irony).

**Deterministic selection (no outcome information, no adaptive relaxation):** per speaker/group, sort clips by `(sentence,intensity,clip_id)` and pair `cs[:m]` with `cs[len-m:]` (`m=floor(n/2)`). Build HAP pairs and per-negative-emotion pairs; `q=min(HAP pairs, total negative pairs)`; assign HAP pairs to eligible negative pairs by minimum global negative-emotion count with deterministic tie-break `(e + round + global_index)%4`; orientation alternates by `(local_index + global_index)%2`. Variants: `primary` groups by speaker; `sentence` by speaker+sentence; `intensity` by speaker+intensity token.

**Explicit weights:**

- Primary: `weight_speaker_equal = 1/(4 * n_speakers_role * n_quartets_of_speaker)`. Total weight per speaker is `1/n_speakers`; quartets equal within speaker; rows equal within quartet; each quartet has two positive/two negative rows. Total weight per role = 1.
- Sensitivity: `weight_neg_equal = 1/(4 * n_present_neg_emotions * n_quartets_of_neg_emotion)`, renormalized within speaker to `1/n_speakers` for speaker-aware sensitivity.

## 2. Counts, coverage and reuse

| Role | Primary quartets / rows | Speakers | Per-speaker range | Negative counts SAD/FEA/DIS/ANG | Sentence variant Q / speakers | Intensity variant Q / speakers |
|---|---:|---:|---:|---|---:|---:|
| source_train | 256 / 1,024 | 43 | 4–7 | 64/64/63/65 | 42 / 42 | 194 / 43 |
| source_select | 56 / 224 | 10 | 4–7 | 14/14/14/14 | 10 / 10 | 42 / 10 |
| source_assess | 59 / 236 | 10 | 5–7 | 14/15/15/15 | 10 / 10 | 45 / 10 |
| development_assess | 79 / 316 | 14 | 3–7 | 20/20/20/19 | 13 / 13 | 62 / 14 |

- **Clip reuse (primary):** zero in every role (`4Q` unique clips). Every selected clip appears in exactly two rows, once congruent and once ironic, with equal weights.
- **Sentence variant:** all four clips share the same sentence; in development all 13 feasible quartets are sentence `IEO`, one per 13/14 speakers (limited sentence coverage; no relaxation).
- **Intensity-token variant:** all four clips share the same intensity token; in development all 62 quartets use token `XX` (unspecified token); **non-XX** same-intensity quartets are `0` feasible in every role, so no non-XX matched claim is possible.
- Primary match-rate audit (development): same-speaker 1.0/1.0 (congruent/ironic), same-recording 0.0/0.0, same-sentence 0.0/0.006, same-intensity 0.494/0.494 — metadata match cues are label-balanced except near-zero same-sentence rates; speaker and recording are fixed within every quartet.

## 3. Exact mathematical certificates

1. **Unimodal exact chance.** Each clip appears once under each binary label with equal weight and identical cached modality feature. Any function of video alone or audio alone gives equal score to the two opposite-label rows; therefore AUROC = 0.5, Bayes accuracy = 0.5, balanced accuracy = 0.5, and the minimum achievable NLL is `ln 2` (attained by constant p=0.5; clip-varying symmetric scores give larger NLL).
2. **Binary additive maximum accuracy 75%.** For additive `s(V,A)=f(V)+g(A)`, the 2×2 cross identity `s11 + s22 = s12 + s21` makes four strict sign inequalities impossible; at most three of four pairs can be correctly classified strictly, so maximum accuracy = 3/4 = 75%.
3. **Binary additive minimum NLL `ln 2`.** Each quartet has two diagonal (y=0) and two off-diagonal (y=1) pairs; on one clip-disjoint quartet the additive BCE objective is convex, and the all-zero clip-score point has zero gradient with mean loss `(4 ln2)/4 = ln2`, hence global minimum `ln 2`. Since selected clips are disjoint across quartets, the global minimum decomposes and is also `ln 2`.
4. **Zero additive mixed-logit contrasts.** For additive class logits `z_k(V,A)=u_k(V)+w_k(A)`, `C_k(q)=z_k(V1,A2)+z_k(V2,A1)-z_k(V1,A1)-z_k(V2,A2) ≡ 0` for every class. For binary additive `s=f(V)+g(A)`, `C_bin(q) ≡ 0`.
5. **Seven-class additive feasibility.** Explicit witness per clip: add `a=6` to the clip's emotion class and `b=(6+ln3)/2=3.549306144334055` to class `6`, zero elsewhere. Congruent pair: winning emotion score `12` vs class-6 `2b=6+ln3≈7.099`, margin `4.901`; off-diagonal pair: class-6 `7.099` vs each emotion score `6`, margin `ln3≈1.099`. Exact 7-class argmax matches every quartet label with strict margins.
6. **Nonlinear collapse behavior.** Identity `softmax(z)_6 = sigmoid(z6 - logsumexp(z0..5))` holds exactly. On the witness, probability-sum `p6` is `≤0.00738` for congruent rows and `≥0.59881` for ironic rows (perfect threshold separation), and hard argmax is exact. Linear collapse `z6 - mean(z0..5)=5.098612...` (for `a=6,b=(6+ln3)/2`) is identical on congruent/ironic witness rows, giving zero contrast and chance separation/NLL `ln2`; linear collapse cannot recover the XOR decision.

All certificates and constraints were independently reconstructed from the source manifest by `a3_8c_verify.py` with zero production imports.
