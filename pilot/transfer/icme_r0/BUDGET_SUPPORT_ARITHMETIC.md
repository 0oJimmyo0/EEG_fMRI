# ICME-R0 — Budget and Contiguous-Support Arithmetic

Status: arithmetic/metadata feasibility only. No payload, preprocessing execution, model fitting/scoring or new acquisition was performed in ICME-R0. All historical artifacts and decisions are preserved. This document recomputes support using **actual correction windows**, explicitly distinguishing (a) raw EEG requiring our selected Protocol V2 gradient AAS `(32,32)` (64-TR edge loss) from (b) distributed author-preprocessed EEG requiring no own AAS edge loss, and from (c) the historical P7-A1a/P7-R0 `(4,4)` arithmetic (8-TR edge loss). Do **not** assume historical 4+4 edge arithmetic applies to 32+32 correction.

## 1. Fixed allocation arithmetic

| Budget B (total paired observations per condition) | N=3 frames/participant | N=6 frames/participant | N=9 frames/participant | Exact equality |
|---:|---:|---:|---:|---|
| **1440** (historical primary) | **480** | **240** | **160** | 3×480 = 6×240 = 9×160 = 1440 |
| **720** | **240** | **120** | **80** | 3×240 = 6×120 = 9×80 = 720 |
| **360** (supporting bridge only) | **120** | **60** | **40** | 3×120 = 6×60 = 9×40 = 360 |

- N3:N6:N9 ratio is exactly 6:3:2; N3:N9 = 3:1. No fractional rounding.
- Historical P6-B1/P5 primary evaluation-support contract: **S = 501 contiguous valid frames** per eligible participant/scan (evaluation on all 501; allocation placement common-quantile within support positions; no concatenation across runs, gaps, sessions or participants).
- Target frame contract: 16-s pre-trigger EEG history `[t−16 s, t)` at 200 Hz (3,200 samples; historical inclusive 3,201-sample epoch mean-centering retained where features require it); no frame may consume future samples. A valid target frame requires its full 16-s history inside the corrected interior.
- Participant design: >=20 eligible participants = 10 training-core participants + >=10 untouched evaluation participants; roles frozen metadata-only/deterministically before outcomes; no outcome-based selection/replacement.

## 2. Support formula and correction windows

For a run with `V` saved BOLD volumes / 1:1 aligned volume triggers, TR = `t_r` seconds, gradient correction edge window `(before, after)` TRs, and required 16-s pre-trigger history:

```
H(t_r)                    = ceil(16 / t_r)
first_valid_trigger_index = before + H(t_r)
last_valid_trigger_index  = V - after - 1
max_support_frames        = V - before - after - H(t_r)
min_V_for_support(S)      = S + before + after + H(t_r)
slack_for_S               = V - min_V_for_support(S)
```

- **Protocol V2 selected gradient AAS `(32,32)` (P7-A2-R)**: `before=after=32`, total edge loss **64 TRs**. Applied prospectively to raw EEG datasets that would be processed by our pipeline (Charité, ATR, ds003768; ds006040 raw evaluation only under restriction overrides).
- **Distributed author-preprocessed EEG (MULTI-CLARID ds005795)**: gradient/BCG/CWL correction already performed by authors (BrainVision Analyzer 2.3); **no own AAS edge loss (0,0)** if the distributed preprocessed release is used. Raw EEG is available only on request; if raw were obtained and our AAS `(32,32)` applied, edge loss would be 64 TRs. Do not silently claim raw reproducibility from distributed preprocessed EEG.
- **Historical `(4,4)` arithmetic**: 8 TR edge loss, preserved as historical reference only (P7-A1a/P7-R0); it is not the selected P7-A2-R protocol.
- **NeuroBOLT reference**: existing frozen release support is **501 frames (support indices 33..533 within 567 release frames/scan)** under the historical release/preprocessing contract. It is not re-derived by applying AAS to the release; it is the reference contract for P1–P6.
- `H(t_r)` values: TR 0.8 s → 20; TR 1.94 s → 9; TR 2.0 s → 8; TR 2.1 s → 8; TR 2.5 s → 7. (Use exact ceiling; e.g., `ceil(16/1.94)=ceil(8.247)=9`, `ceil(16/0.8)=20`, `ceil(16/2.1)=ceil(7.619)=8`, `ceil(16/2.5)=ceil(6.4)=7`.)
- Nominal `max_support_frames` assumes saved volumes and triggers align 1:1 with no extra dummy/trigger discrepancy. Actual support must be computed from real trigger times/frames and contamination rules in any future authorized payload gate; nominal arithmetic is an upper bound only.

### 2.1 Minimum saved volumes for S=501 by correction window

| TR (s) | H(t_r) | (4,4) min V | (8,8) | (12,12) | (16,16) | (24,24) | **(32,32) min V** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.94 (Charité) | 9 | 518 | 526 | 534 | 542 | 558 | **574** |
| 2.0 (MULTI-CLARID, ds006040) | 8 | 517 | 525 | 533 | 541 | 557 | **573** |
| 2.1 (NeuroBOLT ref, ds003768) | 8 | 517 | 525 | 533 | 541 | 557 | **573** |
| 0.8 (ATR Prisma) | 20 | 529 | 537 | 545 | 553 | 569 | **585** |
| 2.5 (ATR Verio) | 7 | 516 | 524 | 532 | 540 | 556 | **572** |

Example Charité V=661, TR 1.94 s: under `(32,32)` first valid index `32+9=41`, last valid `661-32-1=628`, max support `661-32-32-9=588`, min V for S=501 `501+64+9=574`, slack `661-574=87` (~169 s). Historical `(4,4)` gave max 644 / min V 518 / slack 143. First/last valid indices at V=661: `(4,4)` 13/656; `(32,32)` 41/628.

## 3. Per-dataset recomputed support and budget feasibility

Status format: `FIT(+k)` means `max_support = L + k`; `FAIL(-k)` means `max_support = L - k` (short by k frames). For datasets with preprocessed and raw/AAS tracks, both are shown. `N/A` = not applicable to that track.

### 3.1 NeuroBOLT reference (existing trigger: TR 2.1 s, 567 release frames; frozen 501-frame support 33..533)

| Track | max support | B1440 N3/N6/N9 | B720 N3/N6/N9 | B360 N3/N6/N9 | S=501 |
|---|---:|---|---|---|---|
| Existing frozen release contract | **501** (support 33..533 of 567) | FIT(+21)/FIT(+261)/FIT(+341) | FIT(+261)/FIT(+381)/FIT(+421) | FIT(+381)/FIT(+441)/FIT(+461) | **Met** (501/501; min V 567 = 66 boundary + 501) |
| Protocol V2 AAS (not applied to reference) | N/A | N/A | N/A | N/A | Not re-derived |

### 3.2 Charité EBRAINS 50 (raw; TR 1.94 s; V=661 saved, 666 acquired first 5 removed; H=9; AAS `(32,32)` edge=64)

| Track | max support | B1440 N3/N6/N9 | B720 N3/N6/N9 | B360 N3/N6/N9 | S=501 |
|---|---:|---|---|---|---|
| **Raw + Protocol V2 AAS `(32,32)`** | **588** | FIT(+108)/FIT(+348)/FIT(+428) | FIT(+348)/FIT(+468)/FIT(+508) | FIT(+468)/FIT(+528)/FIT(+548) | **FIT** min V 574, slack 87 |
| Historical `(4,4)` reference only | 644 | FIT(+164)/FIT(+404)/FIT(+484) | FIT(+404)/FIT(+524)/FIT(+564) | FIT(+524)/FIT(+584)/FIT(+604) | FIT min V 518, slack 143 |

- **Duration-matched sensitivity (secondary only):** TR 1.94 s ≠ historical 2.1 s. Exact observation-count B1440 N3=480 frames spans 480×1.94=931.2 s (vs historical 1008 s). Duration-matched 1008 s needs ~520 frames (not 480); equal-budget integer design `B_dm=1566` with N3/N6/N9=522/261/174 and proposed `S_dm=560` has min V under `(32,32)` = 560+64+9 = **633** (V=661 slack 28); N3=522 fits 588. This is a changed estimand/budget/support and not primary.

### 3.3 MULTI-CLARID ds005795 (TR 2.0 s; V=300 expected saved volumes/Scanner Scan Start events; H=8)

| Track | max support | B1440 N3/N6/N9 | B720 N3/N6/N9 | B360 N3/N6/N9 | S=501 |
|---|---:|---|---|---|---|
| **Distributed author-preprocessed EEG (edge=0; preferred metadata track)** | **292** (300−8; assumes 1:1 trigger/volume alignment) | **FAIL(-188)** / FIT(+52) / FIT(+132) | FIT(+52) / FIT(+172) / FIT(+212) | FIT(+172) / FIT(+232) / FIT(+252) | **FAIL** min V 509 > V 300 (short 209) |
| Raw-on-request + Protocol V2 AAS `(32,32)` (not available publicly by default) | **228** (300−64−8) | FAIL(-252) / **FAIL(-12)** / FIT(+68) | **FAIL(-12)** / FIT(+108) / FIT(+148) | FIT(+108) / FIT(+168) / FIT(+188) | **FAIL** min V 573 > V 300 (short 273) |
| Historical `(4,4)` reference only | 284 | FAIL(-196) / FIT(+44) / FIT(+124) | FIT(+44) / FIT(+164) / FIT(+204) | FIT(+164) / FIT(+224) / FIT(+244) | FAIL min V 517 |

- **Recomputation impact:** P7-R0 used historical 4+4 (max 284). Under distributed preprocessed track no own AAS edge applies, so metadata max becomes **292** (B720 N3=240 slack 52; B360 all fit; B1440 N6=240/N9=160 fit arith; B1440 N3=480 and S501 fail). If raw obtained and AAS `(32,32)` applied, max drops to **228**, making B1440 N6=240 and B720 N3=240 fail (short 12) and leaving only B1440 N9=160, B720 N6/N9, B360 all. Real support could be lower due trigger/volume parity/dummy/QC; not verified.
- Real-data eligibility: **UNVERIFIED** (no payload, no technical pilot); 34/34 metadata file presence only; 14 attrition slots above 20; see `MULTICLARID_TECHNICAL_PREREQUISITES.md`.

### 3.4 ds003768 (raw; TR 2.1 s; V=286 per rest run; H=8; AAS `(32,32)` edge=64)

| Track | max support | B1440 N3/N6/N9 | B720 N3/N6/N9 | B360 N3/N6/N9 | S=501 |
|---|---:|---|---|---|---|
| **Raw + Protocol V2 AAS `(32,32)`** | **214** | **FAIL(-266)** / **FAIL(-26)** / FIT(+54) | **FAIL(-26)** / FIT(+94) / FIT(+134) | FIT(+94) / FIT(+154) / FIT(+174) | **FAIL** min V 573 > 286 (short 287) |
| Historical `(4,4)` reference only | 270 | FAIL(-210) / FIT(+30) / FIT(+110) | FIT(+30) / FIT(+150) / FIT(+190) | FIT(+150) / FIT(+210) / FIT(+234) | FAIL min V 517 |

- **Recomputation impact:** P7-R0 used historical max 270 (B1440 N6 and B720 N3 metadata-fit). Under `(32,32)` max is **214**, so B1440 N6=240 and B720 N3=240 fail (short 26); only B1440 N9=160, B720 N6=120/N9=80, B360 all fit metadata. Realized P7-A1a pilot contiguous support was 115 / 0 / 238 (all <240; supports also lower than nominal max); 3 pilots exposed and `TECHNICAL_NO_GO`; remaining 30 nominal untouched unverified.

### 3.5 ATR CWL 39 (raw; Prisma TR 0.8 s V=694, H=20; Verio TR 2.5 s V=222, H=7; AAS `(32,32)` edge=64)

| Scanner/track | max support | B1440 N3/N6/N9 | B720 N3/N6/N9 | B360 N3/N6/N9 | S=501 |
|---|---:|---|---|---|---|
| **Prisma raw + AAS `(32,32)`** | **610** | FIT(+130)/FIT(+370)/FIT(+450) | FIT(+370)/FIT(+490)/FIT(+530) | FIT(+490)/FIT(+550)/FIT(+570) | **FIT** min V 585, slack 109 |
| **Verio raw + AAS `(32,32)`** | **151** | **FAIL(-329)** / FAIL(-89) / **FAIL(-9)** | FAIL(-89) / FIT(+31) / FIT(+71) | FIT(+31) / FIT(+91) / FIT(+111) | **FAIL** min V 572 > 222 |
| Prisma historical `(4,4)` reference | 666 | FIT(+186)/FIT(+426)/FIT(+506) | FIT(+426)/FIT(+546)/FIT(+586) | FIT(+546)/FIT(+606)/FIT(+626) | FIT min V 529, slack 165 |
| Verio historical `(4,4)` reference | 207 | FAIL(-273)/FAIL(-33) / **FIT(+47)** | FAIL(-33) / FIT(+87) / FIT(+127) | FIT(+87) / FIT(+147) / FIT(+171) | FAIL min V 516 |

- **Recomputation impact:** Prisma remains fully metadata-feasible for all budgets/N and S=501 under `(32,32)` (max 610/slack 109). Verio max drops 207→151: B1440 N9=160 flips from historical FIT(+47) to **FAIL(-9)**; Verio only supports B720 N6/N9 and B360 N3/N6/N9. Exact observation-count vs duration-matched: Prisma 480 frames at TR 0.8 s = 384 s (not 1008 s); duration-matched 1008 s needs 1260 frames (>694) so **fails**. Also exact number of participants with a Prisma resting run is unverified; >=20 eligibility not established without repository access.

### 3.6 NATVIEW (excluded; preserve P4-B1/P4-R)

- Provider preprocessed 250 Hz; 288 provider-processed BOLD volumes/session TR 2.1 s (nominal 286 in P7-R0 matrix), but frozen 26-ch mapping failed 0/40 sessions and only 3/40 sessions reach >=120 frames (122, 124, 216; 216-frame session timing-invalid duplicate R128), i.e. 2/37 timing-valid >=120; P4-R longest continuous span ~163 frames. Frozen eligibility **0/22**. No new arithmetic or qualification; **EXCLUDED**, do not reopen/rerun.

### 3.7 ds006040 (exposure-restricted NO-GO; raw evaluation AAS `(32,32)` for completeness)

| Track | max support | B1440 N3/N6/N9 | B720 N3/N6/N9 | B360 N3/N6/N9 | S=501 |
|---|---:|---|---|---|---|
| Raw + AAS `(32,32)` (restriction overrides) | **118** | FAIL(-362)/FAIL(-122)/**FAIL(-42)** | FAIL(-122)/**FAIL(-2)**/FIT(+38) | **FAIL(-2)**/FIT(+58)/FIT(+78) | FAIL min V 573 > 190 |
| Historical `(4,4)` reference only | 174 | FAIL(-306)/FAIL(-66)/**FIT(+14)** | FAIL(-66)/**FIT(+54)**/FIT(+94) | **FIT(+54)**/FIT(+114)/FIT(+134) | FAIL min V 517 |

- **Recomputation impact:** Under `(32,32)` max 118 vs 174 historical; B1440 N9=160, B720 N6=120, B360 N3=120 flip from historical fit to fail. In all cases P4-S0 **NO-GO** and exposure/sealed restrictions override arithmetic: 16/28 ACM MM exposed, 12 sealed/unavailable, cannot establish >=20 eligible/>=10 untouched; trigger/duration conflicts unresolved.

## 4. Duration-matched vs exact observation-count checks

Exact B1440/N3 allocation=480 frames; historical TR 2.1 s wall-clock = 1008 s. For different TR:

| TR (s) | 480 frames duration (s) | Frames needed for 1008 s | Fits V? |
|---:|---:|---:|---|
| 1.94 (Charité V=661) | 931.2 s | 519.59 → 520 frames (or B_dm=1566 N3=522) | **Yes** (520 ≤588 max support; S_dm=560 minV633 slack28) |
| 2.0 (MULTI-CLARID V=300) | 960 s | 504 frames | **No** (504 >292 pre /228 AAS; also 480 N3 fails) |
| 2.1 (NeuroBOLT/ds003768) | 1008 s | 480 frames | NeuroBOLT reference yes (501 support); ds003768 no (480>214) |
| 0.8 (ATR Prisma V=694) | 384 s | 1260 frames | **No** (1260 >610; >694 total) |
| 2.5 (ATR Verio V=222) | 1200 s | 403.2 → 404 frames | **No** (404 >151) |

- Observation-count replication and duration-matched replication are distinct estimands; do not conflate them. Exact observation-count preserves number of supervised frames but changes wall-clock duration/autocorrelation/effective sample size when TR differs. Duration-matched changes total observation count/support; any use must be explicitly predeclared as secondary/sensitivity, never silently substituted for primary B1440/N3=480.
- N6 B1440=240 requires same per-participant support as N3 B720=240; an N6-vs-N9 B1440 contrast is a different participant-allocation estimand and cannot silently replace missing N3 B1440=480.

## 5. Contamination, contiguity and metadata-vs-eligibility cautions

- `max_support_frames` is a nominal upper bound before any signal QC/contamination. It is not evidence of real-data eligibility.
- The frozen P7-A1a/P7-R0 contamination rule: an isolated direct EEG outlier propagates to a HRF-positive contaminated block (~6 frames at TR 2.1 s) and can break contiguous support; P7-R0 documented ~14-frame exclusion per isolated outlier (`c + ceil(16/TR)`); multiple mid-run outliers can split/reduce longest contiguous support. Actual support must be computed from realized triggers/frames and predeclared contamination/QC rules; no interpolation/substitution/concatenation.
- P7-A1a ds003768 realized contiguous support 115/0/238 vs nominal 270 (historical 4+4) shows the gap between nominal arithmetic and real eligibility; P7-A2-E/P7-A2-R Charité Protocol V2 `(32,32)` has smaller nominal slack (87 frames primary S=501; 28 frames for S_dm=560) and must STOP on any real support shortfall or sustained contamination.
- P7-A2-R combined AAS+`ssp_rank2` BCG neural-preservation is **INSUFFICIENT_EVIDENCE** due data-dependent projector refitting; any raw-EEG dataset requiring combined gradient+BCG preprocessing must not claim BCG neural preservation until the fixed-projector repair/reanalysis is completed under separate authorization.
- **Separation:** metadata feasibility in `DATASET_FEASIBILITY_MATRIX.csv` is not verified real-data eligibility. Only NeuroBOLT existing training-role caches are verified; ds003768 is verified `TECHNICAL_NO_GO` for its 3 exposed pilots; NATVIEW is verified infeasible; ds006040 is restricted/NO-GO; MULTI-CLARID/Charité/ATR have **zero** payload-verified eligible participants.
