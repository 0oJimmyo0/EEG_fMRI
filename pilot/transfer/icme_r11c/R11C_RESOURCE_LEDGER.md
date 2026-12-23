# ICME-R11C Resource Ledger

**Caps:** additional payload ≤10 GB; private storage ≤40 GB; CPU ≤50 core-hours; ≤8 workers; RAM ≤48 GB; GPU 0.

- **Additional payload:** `177,081,517 B` (~0.177 GB) = one selective screening acquisition (`ds002725_screen_01`: full ClassicalMusic EDF + 6 sidecars + 16 KB partial BOLD header). No other participant EDF/BOLD/T1w acquired.
- **Incremental private storage:** full private R11B+R11C root `1,911,086,180 B` (~1.91 GB), including R11B existing ~1.66 GB + R11C acquisition/caches/receipts (~0.25 GB); below 40 GB cap.
- **CPU:** ~0.05 core-hours conservative (wrapper equivalence check ~85 s wall/76 s user on existing Pilot A payload; one participant screen ~89 s wall/79 s user; independent reproduction 1.4 s wall; verification <10 s); below 50 core-hours.
- **Workers:** 1 CPU worker for screening/reproduction; no concurrent R11 jobs modified.
- **RAM:** <2 GB observed; GPU 0.
- **Failed attempts preserved:** R11C Repair001 acquisition selector pre-download fix (original script archived); historical R11B failed V1 alignment preserved; no participant QC failure repaired or substituted.
- **Decision:** no cohort qualified; explicit STOP after ICME-R11C.
