# P7-A2-R — Updated Support and Resource Arithmetic

Stage: **P7-A2-R** (preparation only; no real data/payload/container/model). This record updates the support arithmetic for selected Protocol V2 AAS `(32,32)` and reports P7-A2-R resource use. Historical P7-A2-P `(4,4)` arithmetic and records remain unchanged and preserved.

## 1. Corrected interior, 16-s history and support formulas

Official MNE AAS `(before, after)` leaves corrected interior TRs `n ∈ [before, n_tr−after)`; leading/trailing `before`/`after` TRs are uncorrected/detrended-only and invalid for support. A valid target frame also requires a full 16-s pre-trigger history inside the corrected interior and its frame interval inside the recording. For nominal TR spacing:

```
first_valid_trigger_index = before + ceil(16 / TR)
last_valid_trigger_index  = V - after - 1
max_possible_support_frames = V - before - after - ceil(16 / TR)
min_saved_volumes_for_S501 = 501 + before + after + ceil(16 / TR)
```

At TR=1.94 s, `ceil(16/1.94)=9` frames. Verified against brute-force actual trigger sample arithmetic for V=661:

| Window | Interior TRs at V=661 | first/last valid index | max support at V=661 | min V for S=501 | slack vs S=501 |
|---|---:|---:|---:|---:|---:|
| (4,4) historical | 653 | 13 / 656 | 644 | 518 | 143 |
| (8,8) | 645 | 17 / 652 | 636 | 526 | 135 |
| (12,12) | 637 | 21 / 648 | 628 | 534 | 127 |
| (16,16) | 629 | 25 / 644 | 620 | 542 | 119 |
| (24,24) | 613 | 33 / 636 | 604 | 558 | 103 |
| **(32,32) selected V2** | **597** | **41 / 628** | **588** | **574** | **87** |

**Protocol V2 result:** selected `(32,32)` leaves at most **588** potential valid frames at expected V=661 (~1141 s) and **87 frames (~169 s, 2.8 min) slack** above S=501 (~972 s). Minimum saved BOLD volumes required for S=501 rises from **518** to **574**. Expected 661 saved volumes (after first five removed; 666 acquired) still exceeds 574 by 87 volumes, but any real-data trigger alignment/dummy discrepancy, sustained contamination or support shortfall must trigger STOP; support is not relaxed (S=501 fixed). A single contaminated interval can split contiguous support; actual support must be computed from real trigger times/frames in a future authorized technical pilot; nominal formula is not a guarantee for real data.

### Duration-matched sensitivity arithmetic (secondary, never primary)

P7-A2-P statistical design defined a secondary duration-matched sensitivity (historical TR=2.1 s durations N3/N6/N9=1008/504/336 s → integer equal-budget solution B_dm=1566 frames, N3/N6/N9=522/261/174, support **S_dm=560**). Under historical `(4,4)`: min V = `560+4+4+9 = 577` (P7-A2-P result preserved). Under selected Protocol V2 `(32,32)`: min V = `560+32+32+9 = **633**`, and max support at V=661 is `661-64-9 = 588`, leaving only **28 frames (~54 s) slack** for S_dm=560 if the duration-matched sensitivity were ever requested (not primary). Primary Design A remains observation-count B1440/N3,N6,N9=480/240/160, S=501, V2 min V **574**, max support **588**, slack **87**. Duration-matched is not authorized/used in P7-A2-R and must not silently replace primary S=501/B1440; any future use requires its own predeclared justification and STOP if support <560.

## 2. P7-A2-R resource accounting (conservative)

| Resource | Cap | P7-A2-R use (conservative) | Status |
|---|---:|---:|---|
| CPU | ≤32 CPU-hours including failures/verification | **<1 CPU-hour** measured single-thread scripts: development 140 s, held-out 41.6 s, analytical audit <1 min, verification <1 min, plus exploration/repairs/iterations; conservative accounting **<2 CPU-hours** including failed attempts | Within cap |
| GPU | 0 | 0 | Within cap |
| RAM | ≤32 GB | peak far below (synthetic arrays <1 GB; held-out native fixture ~1–2 GB peak); no container | Within cap |
| New storage | ≤5 GB | <20 MB repository deliverables + ~1 MB scratch; task-local environments reused from P7-A2-P; no new container/images | Within cap |
| Public source/metadata downloads | ≤500 MB | public Crossref/OpenAlex/API metadata only (<2 MB); no papers/repos downloaded in this task; prior P7-A2-P local env reused | Within cap |
| Neural payload / private historical data | 0 | 0 | No access/application/DUA/payload/credentials submitted |
| Container downloads | 0 | 0 | fMRIPrep 23.0.1 metadata only; not downloaded/executed |
| Checkpoints / model extraction / fitting / scoring | 0 | 0 | None |
| Shared environment / ACM MM changes | 0 | 0 | None; task-local PYTHONPATH only |

Failed/iterative attempts included (development fixes, analytical audit reruns) are counted conservatively. Historical P7-A2-P storage/CPU cap concerns and fMRIPrep/SDC/FreeSurfer/license blockers remain independently unresolved and are not changed by this task.

## 3. Independent readiness separation

Synthetic support arithmetic is verified, but **P7-A2-E is not ready**: EBRAINS restricted access/DUA/selective download/exposure/license confirmation, FreeSurfer license, revised resource caps/measurement and fMRIPrep/SDC/slice-timing/dummy decisions remain unresolved. Updated support slack for `(32,32)` is smaller than v1; any future technical pilot must explicitly re-approve the 87-frame nominal slack and stop on any real-data support shortfall.
