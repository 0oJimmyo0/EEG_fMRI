# ICME-R11F Task 2 — ds003768 Run-2 Six-Participant Screen Report

**Decision:** **`STOP_NO_GO_TASK2_SCREEN`** — neither synthetic-qualified arm passed ≥3/6; Task 3 continuation not triggered; no remaining 24-participant payload acquired; no cohort caches/manifests/roles prepared; **explicit STOP after ICME-R11F**.

## Frozen screen and synthetic qualification
- Protocol/config/scripts frozen before new signal access (`R11F_TECHNICAL_PROTOCOL_V1.md`, `R11F_FROZEN_CONFIG.json`, `R11F_FREEZE_MANIFEST.json`). Selection: 30 unexposed participants from ds003768 v1.0.13 (3 prior P7A1A exposed pilot participants excluded completely), rest **run-2** only, deterministic `SHA256("icme-r11f-screen|20261223|"+participant_id)` order; first six aliases `ds003768_run2_01..06` screened; remaining 24 aliases `07..30` frozen continuation order **not acquired**.
- Pre-payload synthetic qualification (`R11F_SYNTHETIC_QUALIFICATION_RESULTS.json`, seeds 7101/7102):
  - **OBS3+ICA:** existing neural-retention gate **FAIL** (broadband slopes 0.5871/0.6463, alpha slopes 0.2566/0.3431; synthetic support B360 also failed 69/95 frames, artifact gates pass). Preserved, not relaxed; OBS3 cannot count toward progression/tier qualification under frozen rule and remains reported separately as requested.
  - **SSP2+ICA:** **PASS** both seeds (broadband 0.9988/0.9948, alpha 1.0241/1.0231; all artifact/timing/channel/support gates pass). Synthetic-qualified sensitivity pipeline.
- Exact allowlist request six screen: **58 objects / 1,677,616,016 B**; acquisition PASS exact size/MD5/SHA-256 (39.1 s). All six spatial cores PASS (motion, direct mean-EPI→MNI registration, full DiFuMo-64 LS verified, resting motion+trend nuisance rank27; T1w/fieldmap geometry checked; no SDC because released fieldmap is EchoNumber-2 only; no slice-timing interpolation; disclosed).

## Per-participant screen results (alias-only)
| Alias | OBS3+ICA real gates | OBS3 failures | SSP2+ICA real gates | SSP2 failures | Spatial core |
|---|---|---|---|---|---|
| ds003768_run2_01 | FAIL | BCG INPS 3.900<4.0 (ratio 0.131 pass) | FAIL | BCG ratio 0.357>0.30 (INPS 5.447 pass) | PASS |
| ds003768_run2_02 | **PASS** | — | **PASS** | — | PASS |
| ds003768_run2_03 | FAIL | BCG INPS 2.636<4.0; support 96<120 | FAIL | channel_neural: cleaned standard19/common20 bad Fp1,Fp2 | PASS |
| ds003768_run2_04 | **PASS** | — | FAIL | support 110<120 | PASS |
| ds003768_run2_05 | FAIL | BCG INPS 2.691<4.0; support 66<120 | FAIL | support 94<120 | PASS |
| ds003768_run2_06 | **PASS** | — | **PASS** | — | PASS |

- **OBS3+ICA real-data passes:** 3/6 aliases 02,04,06 (synthetic neural-retention gate failed → qualified progression count **0/6**).
- **SSP2+ICA real-data passes:** 2/6 aliases 02,06 (synthetic-qualified; qualified progression count **2/6 <3**).
- **Common real passing cohort:** 2/6 aliases 02,06; **common synthetic-qualified passing cohort:** 0/6 (OBS3 not synthetic-qualified). No participant-specific pipeline selection.
- **Yield uncertainty (Wilson 95% CI; technical only):** OBS3 real pass fraction 0.50 [0.188, 0.812], projected 30 total point 15.0 [7.5, 22.5], but synthetic-disqualified; SSP2 pass fraction 0.333 [0.097, 0.700], projected 30 total point 10.0 [4.3, 18.8]. Under frozen progression rule neither synthetic-qualified arm reaches 3/6.
- **Boundary:** Task3 remaining-24 acquisition/processing/caches/roles not triggered; no scientific outcomes/representation extraction/prediction; no threshold relaxation. See `R11F_TASK2_SCREEN_RESULTS.json`, `R11F_FINAL_REPORT.md`, `R11F_RESOURCE_LEDGER.md`.
