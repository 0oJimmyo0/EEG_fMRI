# ICME-R17A-R Official Template Compliance Matrix

| Requirement | Official ICME 2027 Rule | Current `R17A-R` Status | Evidence / Blocker |
|---|---|---|---|
| Document class | Official SPS `ieeeconf.cls` (`\documentclass[10pt,doubleanonymous]{ieeeconf}`) from `https://bit.ly/SPSpapertemplate` → Overleaf `xdqvgfmfghwj` | **UNRESOLVED (Access Blocker)** | Unauthenticated `/download` returns HTTP 404; Overleaf template `.zip` requires interactive browser download. `IEEEtran.cls` (`da751920…`) is used **solely as an interim build harness** — NOT claimed as SPS template compliance. |
| Line numbering | Automatic via SPS `doubleanonymous` | **UNRESOLVED** | Pending local placement of authentic SPS `ieeeconf.cls`. |
| Anonymous visible text & PDF metadata | "Anonymous ICME Submission"; no author/affiliation/funding | **PASS** | Visible author block and `pdfinfo` Author both set to `Anonymous ICME Submission`. |
| Page count & size | Max 6 pages incl. references, US Letter (`612 × 792 pts`) | **PASS** | 6 pages max verified cleanly after compile (`pdfinfo`). |
| Abstract length | ~100–150 words | **PASS** | Rewritten abstract is ~142 words (checked programmatically). |
| Native table typography | No text-shrinking `\resizebox` | **PASS** | ALL `\resizebox` removed from Tables 1, 2, and 3; native `\footnotesize` used. |
| Fonts & Type 3 | Embedded fonts, zero Type 3 | **PASS** | Verified via `pdffonts`. |
| AI-use disclosure | Unnumbered disclosure before References | **PASS** | Present and anonymized. |

**Action required before final conference submission:** Download the official SPS `ieeeconf.cls` ZIP via an interactive browser from `https://www.overleaf.com/latex/templates/ieee-signal-processing-society-conference-and-workshop-template/xdqvgfmfghwj`, place `ieeeconf.cls` into `paper/icme2027/`, switch line 1 to `\documentclass[10pt,doubleanonymous]{ieeeconf}`, and re-compile.
