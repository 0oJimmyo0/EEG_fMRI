# ICME-R15A Six-Page Figure & Table Plan (IEEE ICME 2027 Main Track)

**Target:** 6 pages total (content + figures/tables; references per ICME 2027 CFP). No manuscript prose included.

| Item | Content | Exact Source File(s) | Est. Page Budget |
|---|---|---|---:|
| **Table 1** | Four-dataset design & exposure inventory (`NeuroBOLT`, `ds007216`, `ds003768`, `ds002725`, plus `R12H/R12I` synthetic geometry; no pooling; `68` active-design / `78` total project cohort qualifier) | `pilot/transfer/icme_r15a/FOUR_DATASET_EVIDENCE_MATRIX.csv` | 0.45 p |
| **Table 2** | Real-data absolute usefulness & null baseline comparison (complete enumeration; zero/trainmean NMSE, model NMSE, `r`, deployable `R2`) | `pilot/transfer/icme_r15a/REAL_DATA_USEFULNESS_INVENTORY.csv`, `R10_ABSOLUTE_PERFORMANCE.csv`, `47f8bbe:.../R13D_FINAL_REPORT.md` | 0.40 p |
| **Table 3** | Prospective/retrospective readout contrasts (`I`, `A-C`, `J_F1/J_F2`, `D`, `c_D`, real zero regret) + synthetic stringent usefulness (`orig 9/6/6`, `P_offset 20/11/11`, `Pc 27/16/17`) | `pilot/transfer/icme_r15a/HEADLINE_RESULTS.csv`, `R12I_V_SUMMARY.json` | 0.50 p |
| **Fig. 1** | Readout-dependent reversal & `rho` sweep on `ds007216` (`A` vs `C` vs fixed-df `rho`) | `pilot/transfer/icme_r11/R11_FIG_readout_sweep.png` (`R11_SWEEP_INTERACTIONS.csv`) | 0.45 p |
| **Fig. 2** | Energy vs alignment decomposition & temporal-shift controls (`shift30/60`, eval-only shifts, participant-specific offsets) | `pilot/transfer/icme_r11/R11_FIG_decomposition.png`, `R11_FIG_temporal_controls.png` | 0.50 p |
| **Fig. 3** | Participant-offset mechanism (`D_mean_err`, `fs^2`, `c_D`) across `ds003768`/`ds002725` + synthetic `orig` vs `P_offset` vs `P_c` transitions (`120` cells; `6` orig stringent reversals) | `47f8bbe:.../r14b3_curvature_specificity_and_attribution.json`, `pilot/transfer/icme_r12i_v/R12I_V_120_CELL_REPLAY.csv` | 0.55 p |
| **Text budget** | Intro/Problem (`0.8 p`), Methods/Protocol (`1.1 p`), Real & Synthetic Results (`0.7 p`), Limitations/Conclusion (`0.55 p`) | Consolidated claims from `CLAIM_EVIDENCE_MATRIX.md` & `REVIEWER_RISK_REGISTER.md` | 3.15 p |
| **Total** | **3 Tables + 3 Figures + concise text** | **Fits cleanly inside 6.00 pages** | **6.00 p** |
