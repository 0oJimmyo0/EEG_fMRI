# ICME-R2B-R4 E1 — Missing / Incompatible Cells

- **C2 conventional bundle absent in P2/P3/P4-B0/P5** — C2 only exists in P6 stages; do not impute/pool
- **F2 LaBraM and random_cbramod absent in P3** — P3 only band_power and pretrained_cbramod
- **M1 UBM and M2 Brain-OF absent in P2/P3/P4-B0/P5** — M1/M2 only P6-B1/P6-D
- **B360, N6 absent in P3; B360 and N6 absent in P5** — distinct stage grids; complete grids not available cross-stage
- **P4-B0 only B360 120-frame support 26ch bridge A/C N3/N9** — not comparable with 501-frame B360 P6-B1
- **P5 private predictions/targets unavailable (locked test EXPOSED)** — public-safe aggregate only; no participant-level reanalysis
- **P6-C random controls only F1/F2 five seeds; no M1/M2 random encoders** — random-control J defined only F1/F2
- **F3 EEGPT and F4 REVE blocked** — no condition cells; preserved blockers
- **P2/P3/P4-B0/P5 26ch historical bridge vs P6-B1 19ch primary/global/PCA and 26ch bridge** — contracts kept separate; never pooled
- **E4 matched temporal blocks only B720 C1/C2/F1/F2 arms A/C** — new exploratory condition family; not cross-budget

No missing cell was imputed, pooled across contracts, or silently dropped from CONSOLIDATED_RESULTS.csv (record_type=missing_cell).
