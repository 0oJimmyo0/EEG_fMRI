# ICME-R11E Plan — Literature-Driven Independent Dataset Recovery

**Authorization:** explicit ICME-R11E prompt on branch `codex/t0-transfer-r11b`, starting HEAD `8fdff2ca35aba89ab5a8147ae96bb3812f54fa69`; preserve R11B/C/D NO-GO decisions/exposures; additive protocols only; explicit STOP after R11E.

**Final outcome (complete):** `NO ADDITIONAL DATASET QUALIFIED; STOP AFTER ICME-R11E`; see `R11E_FINAL_REPORT.md`, `R11E_TASK_PROGRESS.json`, `R11E_RESOURCE_LEDGER.md` and final independent receipt. Task1 verified source audit; Task2 ds002158 both pilots failed frozen gates; Task3 ds003768 no single arm passed all exposed pilots; Task4 ds002725 raw EDF retains artifacts/no double-correction recovery; Task5 no tier triggered/zero cohort caches.

## Tasks
1. **Task 1 source audit:** complete/verified (`R11E_TASK1_SOURCE_AUDIT.*`); official NeuroSync-Bench code/config/timing/candidate definitions unavailable; source pipeline and historical differences recorded before any new signal execution.
2. **Task 2 ds002158 priority recovery:** reconcile TR1.28 vs historical TR2.0; audit raw VHDR/VMRK R128, continuous EEG timing/reference, raw-vs-BOLD run pairing; verify fMRIPrep normalized BOLD derivatives/transforms/confounds availability despite missing T1; never use response-epoched EEG for 16-s histories; freeze source-backed continuous protocol and acquire only two deterministic pilots after metadata + synthetic gates.
3. **Task 3 ds003768 recovery:** reuse three exposed P7A1A pilots; compare source-derived NeuroSync-style AAS21/OBS3/ICA against historical P7 processing; separate preprocessing quality from diagnostic defects; predefine alternative resting runs (no outcome selection); preserve exposed status.
4. **Task 4 ds002725 provenance audit:** reuse R11B/C pilots and caches; determine actual distributed EDF artifact state from original paper/provider docs/software/signal diagnostics; test double-correction vs raw-EEG hypothesis with frozen artifact/neural criteria; no further participant acquisition unless source-supported recovery established.
5. **Task 5 conditional cohort preparation:** automatic only through passing technical gates. Pre-freeze evidence tiers:
   - **Tier A:** original ≥20 eligible, 10 training-core + ≥10 untouched evaluation, full common B360 N3/N6/N9 contract.
   - **Tier B:** smaller independent cohort with justified participant-disjoint evaluation, common B360 N3/N6/N9, C1/C2/F1 and readout comparisons.
   - **Tier C:** explicitly exploratory restricted mechanism evidence with justified scope/uncertainty.
   Never relax timing/artifact/neural/participant-separation/leakage controls. Prepare private verified caches/frozen manifests only; no scientific outcome inspection/model fitting.

## Resources (R11E)
Cumulative additional payload ≤35 GB; incremental private storage ≤65 GB; CPU ≤180 core-hours; max 8 concurrent CPU workers; RAM ≤48 GB; GPU 0. Reuse existing payloads/isolated environments; no author contact/restricted access/new credentials; no additional NeuroBOLT/NATVIEW/ds006040/ds002739/unrelated ACM MM.
