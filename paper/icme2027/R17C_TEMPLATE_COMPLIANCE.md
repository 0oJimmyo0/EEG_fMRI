# ICME-R17C Official SPS Template Compliance Matrix

| Requirement | Official Rule | Status | Evidence |
|---|---|---|---|
| Official class file | SPS `ieeeconf.cls` V1.1 unmodified | **PASS** | `SHA-256: 77950d4bb10945d218da497a94db5c880545ee5f0d9358f1cf0fbeac2d74ddc8` from tracked ZIP `76058c01…` |
| Review mode & line numbers | `\documentclass[10pt,doubleanonymous]{ieeeconf}` | **PASS** | Confirmed line numbers `1..339` rendered in margin across all 5 pages |
| Anonymity (visible & PDF metadata) | Double-anonymous | **PASS (minor wording note)** | Class emits `"Anonymous submission / Author names and affiliations withheld for review"` and `pdfauthor={Author names withheld for review}` (ICME phrasing requests `"Anonymous ICME Submission"`; class left unmodified per policy) |
| Paper size & page limit | US Letter, ≤ 6 pages incl. refs | **PASS** | `612 x 792 pts (letter)`, **5 pages** |
| Abstract length | ~100–150 words | **PASS** | **139 words** |
| Native typography | No `\resizebox`, 10-pt body | **PASS** | Zero `\resizebox`, official class margins/fonts preserved |
| Fonts & Type 3 | Embedded fonts, zero Type 3 | **PASS** | `ZERO TYPE 3 FONTS!` verified via `pdffonts` |
| AI-use disclosure | Unnumbered section before refs | **PASS** | Present and anonymized |
