# P6-B1 Full Feature Cache Verification Report

Status: **PASS — decision `FULL_CACHE_VERIFICATION_PASS`**. Tasks: full 15 training-role scan caches for six 19ch primary families, supporting global/native variants and separate historical 26ch bridge C1/C2/F1/F2; extraction target-free; independently verified before full-matrix fitting. Checks: 1830; failures: 0.

## Extraction and cache completeness

- Jobs audited: conventional (C1/C2 19ch + 26ch bridge), f1f2 (CBraMod/LaBraM 19ch + 26ch bridge), m1 (UBM 19ch ordered/global), m2 (Brain-OF native); 15 scans × 15 variants; 60 cache files / 316,064,280 B. Every cache file hash/bytes/metadata matched extraction receipts; support frames 33–533 (501 frames); all arrays float32 finite with frozen dimensions; no unexpected files; extraction target-free and development/locked-test access false.
- Deterministic repeats: all scan/family repeats within frozen tolerances; aggregate max abs diff `0`; per-job maxima: conventional=0, f1f2=0, m1=0, m2=0.
- Independent historical 26ch parity recomputed from cached support rows vs bound historical caches on all 15 scans:
  - C1: max abs diff `1.91e-06`, failing elements 0.
  - C2 covariance: max abs diff `0`, failing elements 0; first 520 columns equal C1 cache.
  - F1: max abs diff `0`, failing elements 0.
  - F2: max abs diff `2.38e-06`, failing elements 0.
- Source/checkpoint/loaded-state/environment identities matched the full pre-access freeze: CBraMod, LaBraM (including f02 fingerprint), UBM, Brain-OF; synthetic adapter checks PASS; no precision switch; no downloads or shared-env edits.
- Resource accounting at cache verification: full extraction jobs CPU `0.3550` core-h, GPU `0.1889` GPU-h; cumulative incl smoke `0.5962` CPU core-h / `0.2855` GPU-h; private storage `316,343,248` B; within caps: `True`.
- Full pre-access freeze SHA-256 `9db8403e8d51e7dda174b3ea3e732129733452ea4d4681537cff438ed873c249`; config SHA-256 `dac7aff7f8cedd6f83179c22afea812b41244ee72402c37817695ea522c25859`. Full matrix fitting remains contingent on this PASS.
