# ICME-R12 Freeze Amendment V1

**Created:** 2026-12-23T15:24:41Z (before any R12E retrospective execution).

- Original freeze manifest `R12_PROTOCOL_FREEZE_MANIFEST.json` remains byte-unchanged.
- Sole change: `r12_retrospective.py` read-only private roots are resolved relative to the authorized worktree instead of literal path strings (privacy hygiene; no literal private path in public code).
- Original script SHA-256: `2c6da440682c16dc4d32297bbde34e382df4dc722c88fccda221b4fd2f82d204`; amended SHA-256: `4003f8db59ddb5304bc93294d0478581e4b2d823f1642bcb0356eaac5eb3a8a8`.
- No readout, diagnostic, control, seed, scenario, metric, threshold or decision rule changed. The R12C synthetic execution used unchanged frozen files (verified by hash); R12E was not executed before this amendment.
