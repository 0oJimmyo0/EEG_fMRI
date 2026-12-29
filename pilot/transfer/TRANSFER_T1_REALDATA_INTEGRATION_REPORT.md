# T1-R real-data integration report

**Status:** integrity/preparation only. No T1 scientific prediction, hyperparameter selection, development evaluation or locked-test read occurred.

## Revision reconciliation

At the start, the isolated local T1-P revision was `122310c26cecd2bfd41632b3f3b399e2ee72c743`; draft PR #3 was at `92500fd89f80c38af05d2c2f175a7167c30fc2ae`. Both trees were identical, with common ancestor `85cec5b2b77a33c682c8f6bb3d4de833e271431b`, but their commit histories diverged. The local revision was preserved as backup branch `codex/t0-transfer-local-122310c`. T1-R changes were reapplied on top of remote `codex/t0-transfer` at `92500fd89f80c38af05d2c2f175a7167c30fc2ae`; the delivery commit and updated remote head are reported in the completion record.

## Access boundary and cache contract

The loader validates the historical P0 role-manifest digest (`dc542c4f…9bc120`), deterministic participant-fold assignment, P0 feature-verification/feature-identity/code-seal receipts, cache registry records, source-context binding and authorized roots before opening a signal/cache array. It rejects any role other than training, resolves paths within registered roots, rejects traversal and symlink escape, verifies hashes and duplicate identities, and uses NumPy `allow_pickle=False`. The five base families are required for every authorized scan; F3/F7/F8 are compositions, not new caches.

The authorized integrity pass found the expected cohort shape: 12 training participants, 15 scans, 567 aligned rows per scan, five base feature families, and 64 release-direct ROI targets. Feature dimensions are band power 520, covariance 1,404, CBraMod pretrained/random 800 each, and LaBraM 800; targets are 567×64. All inspected arrays were numeric, finite and frame aligned. The common evaluation indices are exactly 33–533 inclusive (501 frames). Trigger spacing, source-frame order and registered ROI order checks passed. Private identifiers, paths, individual cache hashes and manifests remain under `.work` and are not in this report or Git.

This is a successful integrity/provenance check of the authorized training caches, not proof that target prediction is scientifically valid. The historical registry supplies feature identity, checkpoint/source provenance, preprocessing and paired source-context linkage. No original cache file was changed and no feature family was regenerated.

## Changes implemented

- Added fail-closed training-only manifest/cache loader and private run manifest binding the pinned dataset revision, source context, cache hashes, model/feature family, shapes, frame order, ROI order, fold assignment and preprocessing provenance.
- Added complete-scan prediction archiving (lossless numeric NPZ, JSON sidecar, no pickle), atomic writes, exact endpoint coverage, immutable fold completion and resume identity checks.
- Added independent archive replay for filtering, outer-training normalization, scan metrics, participant aggregation, primary/secondary screens and alpha/gamma/conventional-family selection evidence.
- Added native-Q0 ±30-TR controls, macro-level relative improvement `G`, exact endpoint checks, 12-participant/15-scan synthetic multi-scan integration, and fail-closed T1-E launcher/resource ledger.
- Kept all real-data predictive fitting disabled. The launcher requires a fresh GO receipt and a separate private authorization matching current source/config digests.

## Protocol clarifications

The frozen primary contrast remains pretrained CBraMod versus band power, identity versus 0.05-Hz target. Only the predefined F7 fusion screens (Q0/Q0.05) and direct-vs-native-then-filter screen (Q0.05) are positive secondary screens; other family/cutoff results remain descriptive. The macro-level screening ratio is used for thresholds; average participant-wise relative changes are descriptive. The historical P0/S1 results are unchanged.

## Remaining gates

The representative real-dimension synthetic-target parity profile completed and is documented separately. The earlier complete-grid profile exceeded the 30-minute T1-R profiling bound and was stopped without a complete profile record; total runtime extrapolation therefore remains uncertain and the evidence does not support the proposed eight-CPU-hour cap. The final ACCRE batch probe confirmed isolated package origins, pinned Himalaya source, empty CUDA visibility and one-thread BLAS/OpenMP. The `check_vm` warning persists at shell initialization but was nonfatal in the tested batch. These limits prevent a GO recommendation for T1-E.
