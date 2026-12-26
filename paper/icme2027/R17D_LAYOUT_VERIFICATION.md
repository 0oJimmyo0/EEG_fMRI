# ICME-R17D Layout & Template Verification

- **Class:** official unmodified SPS `ieeeconf.cls` V1.1 (`77950d4b…`), `\documentclass[10pt,doubleanonymous]{ieeeconf}`.
- **Clean build:** unpacked from tracked ZIP (`76058c01…`) into fresh `build_sps/`.
- **Float ordering:** Figures 1, 2, and 3 moved **before** Conclusion and References, near their respective Results subsections (RQ1, RQ2, RQ3).
- **Table readability:** Table 2 no longer repeats per-seed strings already shown in Fig. 1C; **zero `\resizebox`** anywhere.
- **Anonymous wording:** official SPS class emits `"Anonymous submission / Author names and affiliations withheld for review"` and `pdfauthor={Author names withheld for review}` (minor wording difference vs `"Anonymous ICME Submission"` preserved without modifying distributed class internals).
