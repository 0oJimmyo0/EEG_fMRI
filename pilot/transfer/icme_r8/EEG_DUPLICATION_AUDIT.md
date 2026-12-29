# ICME-R8 EEG Duplication Audit — ds002739

**Decision:** Source-level duplication of complete decoded EEG recordings is established for `ds002739_pilot_B` and `ds002739_pilot_C` (run-01 and run-02). Both aliases are quarantined and cannot serve as independent participants. `pilot_A` is distinct. No additional participants substituted.

## Pre-download metadata audit

- Official commit `f71dbc400bbbfb803e5330ec8673ef77e5909fb7`: 225/226 blob/object inventory, **48 EEG_data objects**, **48 unique MD5s**, duplicate MD5 groups = [], duplicate size groups = 2 (the two pilot_B/C session pairs). Authoritative full release bytes: all objects **45,422,963,916 B**, all 48 EEG_data **37,788,650,378 B**, all BOLD **7,367,261,279 B**, all T1maps **255,424,653 B**, selected three pilots EEG+T1 **4,775,772,471 B**. No additional signal was downloaded before this audit.

- Existing R7 prefix/suffix audit found pilot_B/C compressed streams identical after the 128-byte MAT header in the first 32 MiB and identical last 4 MiB; headers differed only at five timestamp bytes [64,66,67,69,70]; full decompressed prefixes were identical. Behavioral event MAT/TSV files differ between B and C.

- R7 acquisition code/URL/local mapping/range/parser audit: alias-only public receipt; ranges start 0 and size−4 MiB; sizes expected; parser offset consistent (128-byte header, offset 128 miCOMPRESSED tag, zlib stream at 136). No alias/range/offset mistake explains the duplication.

## Complete-file proof (R8 bounded acquisition)

- All 6 complete EEG_data files acquired (plus 3 T1maps) with verified sizes/MD5/SHA-256/ETags; total R8 payload **4,775,772,471 B** (<6 GB cap). Two independent MAT v5 parsers (scipy.io.loadmat and custom zlib/tag parser) agree on top-level variables, dimensions, classes, nested fields and decoded `Y` hashes for all six files.

| Alias | Run | Rows×samples | Excludedchannels(1-based candidate) | Decoded Y SHA-256 | Complete-file SHA-256 |
|---|---|---|---|---|---|
| ds002739_pilot_A | 01 | 63×1601780 | [57] | `698521c0023faded…` | `f319c141903b9a02…` |
| ds002739_pilot_A | 02 | 63×1619740 | [57] | `33a115f63d91eed7…` | `cba8983e0c3e84be…` |
| ds002739_pilot_B | 01 | 64×1600000 | [] | `a2b7ab7b76414231…` | `d7d3dbd0524694e9…` |
| ds002739_pilot_B | 02 | 64×1600780 | [] | `5485991eb57a1ffe…` | `712d7478114f4377…` |
| ds002739_pilot_C | 01 | 64×1600000 | [] | `a2b7ab7b76414231…` | `450073023b632c98…` |
| ds002739_pilot_C | 02 | 64×1600780 | [] | `5485991eb57a1ffe…` | `70c84c61d469b51e…` |

- Complete compressed bytes after byte 128 are **identical** for pilot_B vs pilot_C in both sessions (byte sizes 792,268,492 and 792,685,917); differences exist only in the 128-byte MATLAB header timestamp. Decoded Y hashes are identical for both runs (duplicates groups: [["ds002739_pilot_B_run-01", "ds002739_pilot_C_run-01"], ["ds002739_pilot_B_run-02", "ds002739_pilot_C_run-02"]]).
- **Conclusion:** distinct compressed MD5/SHA-256 hashes do not imply distinct decoded signals. The two aliases share complete identical EEG_data signal content for both sessions. Quarantine both as independent participants; preserve event alignment per session; no silent averaging across duplicate participants. Full-cohort dedup audit required before any untouched cohort use.

