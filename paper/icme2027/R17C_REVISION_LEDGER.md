# ICME-R17C Revision Ledger (Mapping All R17B Findings)

| R17B ID | Finding | Disposition | Evidence / Change in `main.tex` |
|---|---|---|---|
| **P0-1** | $V_{u,r}$ defined over "nine" participants (invalid for `ds002725`) | **RESOLVED** | Sec. III-A now states "nine eligible training participants for ds007216 and ds003768, and six for ds002725." |
| **P0-2** | Migrate from interim `IEEEtran.cls` to official SPS `ieeeconf.cls` | **RESOLVED** | Migrated to unmodified `\documentclass[10pt,doubleanonymous]{ieeeconf}` (V1.1, `77950d4b…`) cleanly unpacked from tracked ZIP (`76058c01…`). |
| **P1-1** | Table 2 hides per-seed preferences | **RESOLVED** | Table 2 now lists explicit per-seed strings (`s42: N6/N3/N3; 1024: N3/N3/N3; 3407: N3/N3/N6`) for both `alloc_only` and `joint` nested conditions. |
| **P1-2** | Synthetic benchmark underspecified in main text | **RESOLVED** | Sec. IV now specifies ds007216 EEG feature geometry, planted linear teachers, 3 distinct settings, identical 4-criteria usefulness gate, and exact verified denominators (`120 -> 9 -> 6` orig., `120 -> 20 -> 11` offset removed, `120 -> 27 -> 16, 17 disag.` pred. centered; max regret `5.75%`). |
| **P1-3** | Exact denominator missing for "no readout prefers `N9`" | **RESOLVED** | Sec. V-A cites `0/30` ($F_1$) and `0/120` (all 4 reps × 5 readouts × 2 conds × 3 seeds). |
| **P1-4** | Table 3 negative controls lack explicit "unadjusted" label | **RESOLVED** | Table 3 caption explicitly states controls are unadjusted diagnostics distinct from Holm-adjusted secondary families. |
| **P1-5** | Circular-shift confound caveat & `CV-1SE` saturation | **RESOLVED** | Added explicit statement that circular shifts preserve energy/intercept/autocorrelation spectrum and cannot rule out slow drift/artifacts; verified `CV-1SE` saturation at `alpha_norm=1e5` (`-0.00170, -0.00256, -0.00168`). |
| **P2-1** | BibTeX lower-cases acronyms | **RESOLVED** | Protected `{CBraMod}`, `{LaBraM}`, `{EEG}`, `{fMRI}`, `{BCI}`, `{NeuroBOLT}`, `{Scikit-learn}` in `references.bib`. |
| **P2-2** | Define `TR`, `DiFuMo-64`, exact `p_sf` floors | **RESOLVED** | Defined `TR`/`DiFuMo-64` on first mention; exact two-sided minimum `p_sf`: `2/8192` ($n=13$), `2/4096` ($n=12$), `2/32=0.0625` ($n=5$). |
| **P2-3** | Fig. 2 shared `n=13` dependence note | **RESOLVED** | Added explicitly to Fig. 2 caption. |
| **Open** | Only `n=3` design seeds; conditional `n=13` ds007216 cohort; weak real-data usefulness | **ACKNOWLEDGED (Limitations)** | Stated transparently in Sec. VI without overclaiming. |
