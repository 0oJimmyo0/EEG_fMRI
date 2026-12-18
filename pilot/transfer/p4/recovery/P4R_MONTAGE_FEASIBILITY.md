# P4-R — Common Montage Feasibility (Metadata and Official Model Semantics Only)

Status: **no defensible fixed montage reaches the required 20 eligible
participants** on the acquired NATVIEW rest runs. Recommendation below is
based solely on physiological coverage, official CBraMod/LaBraM compatibility
and metadata feasibility; no BOLD associations, prediction scores or outcomes
were inspected. No channels were fabricated, renamed, zero-filled,
interpolated or progressively removed until a gate passed.

## 1. Actual channel availability

- `.set` `chanlocs` labels and order exactly match `channels.tsv` in **40/40**
  sessions; all sidecars report units `uV`, sampling 250 Hz; the `.set`
  participant sets have 45–61 channels.
- Official `eeg/BC-MR-64-X52.bvef` (pinned NATVIEW repository commit
  `a7ac63d…`) has 66 names = GND, REF, ECG, EOGL, EOGU + **61 EEG positions**.
  **FT9 and FT10 are absent from the physical cap**; they are universally absent
  from all 40 acquired sessions and all 61-channel-cap unions.
- All other frozen-26/standard-19 labels exist in the cap. Additional missing
  labels are **preprocessing-related bad-channel omissions** from
  `pop_clean_rawdata`, not universal cap absences:
  - Frozen 26: FT9/FT10 absent in 40/40; other session missing counts: Cz 10,
    T8 9, Fz 6, O2 5, F4 4, Fp1 4, Fp2 4, P8 4, T7 3, C4 2, F8 2, O1 2,
    C3 1, P7 1, Pz 1, Oz 1, Fpz 2, Tp9 1, Tp10 1, F3 1.
  - Standard 10–20 19: complete in **15/40 sessions**; missing-session counts:
    Cz 10, T8 9, Fz 6, O2 5, F4 4, Fp1 4, Fp2 4, P8 4, T7 3, C4 2, F8 2,
    O1 2, C3 1, P7 1, Pz 1, F3 1.
  - Standard 10–20 + Oz: complete in **15/40 sessions** (Oz missing in 1);
    missing counts add Oz 1.
- Participant-level availability distinguishes two quantities:
  - **Any single complete run:** frozen 26 = **0/22** participants; standard
    10–20 19 = **12/22**; standard 10–20 + Oz = **12/22** (lexically first
    eligible session: 10 participants in session 1, 2 in session 2; 3
    participants have two complete sessions, 9 have one).
  - **Channel present in the union of a participant's runs:** standard 10–20
    19 = **15/22** participants (and 20+Oz also 15/22; Oz is present somewhere
    for all 15). The gap 15 vs 12 arises because some participants miss
    different standard-19 electrodes in different sessions; a single run must
    still be complete (protocol requires one deterministic rest run, no
    concatenation/imputation). Participant-level union missing standard-19
    channel counts: Cz 3, Fp1 2, Fp2 2, T8 2, F4 1, C3 1, P7 1, Pz 1, T7 1.

## 2. Official encoder channel semantics

| Model | Channel identity / positional embedding | Variable channel behavior | Consequence for reduced montage |
|---|---|---|---|
| **CBraMod** (`b9e9610…`, checkpoint `0792cb80…`) | No per-electrode identity embedding or `input_chans` argument. `PatchEmbedding.positional_encoding` is a grouped `Conv2d` weight `(200,1,19,7)` applied along channel/time axes; CrissCross attention mixes channel and time axes. | Mechanically accepts arbitrary channel count `(B,C,T,P)`; official quick example uses 22 channels; 19 also fits the architecture. Channel order is a learned sequence/positional axis, not a named-electrode lookup. | A reduced/reordered montage is a **new feature definition**; existing 26-channel pooled features cannot be sliced/converted. Fresh frozen extraction in canonical order is required. |
| **LaBraM** (`c431221…`, checkpoint `7c505838…`) | Learned electrode positional embeddings `pos_embed` shape `(1,129,200)` selected by explicit `input_chans=[0]+[standard_1020.index(ch)+1 ...]`; `time_embed` shape `(1,16,200)`. | Any subset of named channels in `standard_1020` (136 unique labels) with valid index ≤128 is supported by index selection; candidate montages max index = **83**, all labels present. Tensor channel order must match `input_chans` exactly. | Cannot reuse 26-channel pooled features; reduced montage requires fresh forward extraction using canonical order and corresponding `input_chans`; pooling/attention mixes tokens across channels. |

No model forward or NATVIEW feature extraction was run in P4-R; these facts
were verified from pinned official source files and checkpoint tensor metadata.

## 3. Candidate montage evaluation

Prespecified candidates (chosen before eligibility counts; no performance
selection):

| Candidate | Channels | Sessions complete | Participants with any single complete run | Participants with all channels in session-union | Required ≥20? |
|---|---:|---:|---:|---:|---|
| Frozen 26 reference (original P0/P3 contract) | 26 | 0/40 | 0/22 | 0/22 (FT9/FT10 absent from cap) | **No** |
| **Standard 10–20 19-channel** (Fp1,Fp2,F7,F3,Fz,F4,F8,T7,C3,Cz,C4,T8,P7,P3,Pz,P4,P8,O1,O2) | 19 | 15/40 | **12/22** | 15/22 | **No** |
| Standard 10–20 19 + Oz | 20 | 15/40 | 12/22 | 15/22 | **No** |

## 4. Recommendation and limitation

- **Recommended fixed montage if any future approved protocol needs one:**
  standard 10–20 **19-channel** canonical order above. Rationale: physiological
  coverage of frontal/temporal/central/parietal/occipital regions; all labels
  are supported by both official models (LaBraM indices valid ≤128; CBraMod
  architecture accepts 19 channels); no fabricated/renamed channels; no
  performance/outcome basis. The 19+Oz candidate adds no participant or session
  eligibility and no essential missing region, so it is not preferred.
- **Hard feasibility finding:** even the recommended montage leaves only
  **12/22** participants with a complete single run (15/22 in session union),
  below the frozen minimum **20 eligible participants / 10 evaluation
  participants**. The frozen 26-channel contract has 0/22 because FT9/FT10
  are physically absent from the NATVIEW cap. No fixed common montage in this
  acquired release can support the required participant count without
  progressively deleting electrodes or fabricating/interpolating missing
  data, which P4-R explicitly forbids. Therefore the montage gate is
  **INFEASIBLE** independently of the timing/temporal-support blockers.
