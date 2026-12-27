# A3-6 Versioned Protocol Erratum — Balanced Historical Layer Definition

**Status:** `A3_6_PROTOCOL_ERRATUM_VERIFIED`  
**Date:** 2026-12-26  
**Preserved historical artifact (unmodified):** [A3_6_FROZEN_PROTOCOL.json](A3_6_FROZEN_PROTOCOL.json) SHA-256 `6b6b20bfdf43c3350f4a65c28a9e3a900e6781b49992d7f40462901156f8af69`.

## Inconsistency identified
The frozen protocol's `nondegeneracy.layers.balanced_historical_subset` text combined two conditions:
`full3`, `multimodal_dependent`, and sorted global counts `(3,3,3)`, while also naming the historical A3-1 balanced subset of **`1680` labeled maps / `10` orbits** (A3-1 counted all balanced maps, including 12 pure row-only/col-only balanced maps that are excluded by `multimodal_dependent`: `1680 - 12 = 1668`, `10 - 1 = 9` orbits).

This was a definitional inconsistency with a known historical count, not an outcome-driven protocol change. It does not affect the primary nondegenerate universe (`full3 AND multimodal_dependent` = `18138` labeled maps / `70` orbits), exact matching keys, reversal/tie definitions, suite criteria, or any primary conclusion.

## Correction (used in final tables/receipt)
Both quantities are reported separately with exact definitions:
- **`balanced_historical_subset`** = all functions with sorted global counts `(3,3,3)` (historically A3-1): **`10` orbits / `1680` labeled functions** (cross-checks A3-1 exactly).
- **`balanced_multimodal`** = balanced `(3,3,3)` **and** multimodal-dependent: **`9` orbits / `1668` labeled functions**.

The frozen protocol file is retained byte-identically; the Gate 3 receipt and public orbit table report both layers explicitly. Gate 4 independently reconstructs both counts. No matching criterion, tolerance, family definition, outcome, or recommendation was relaxed or changed.
