# P7-A2-P — Proposed Separately Authorizable P7-A2-E Protocol (Exactly Three Technical Pilots; NOT AUTHORIZED)

Status: **proposal only; NOT AUTHORIZED; no EBRAINS access/application/DUA, payload, container, real-data processing, model extraction/fitting/scoring, GPU or replication is authorized by this document.** P7-A2-P ends with STOP. This protocol becomes eligible for researcher review **only after** the P7-A2-P blockers are resolved: (i) EBRAINS restricted-access/DUA/license/exposure Gate 0 approval and selective 3-participant download confirmation; (ii) versioned methodological remediation (e.g., gradient AAS window/support/edge re-qualification on fresh independent held-out synthetic fixtures, with BCG overlap/real-data preservation gates); (iii) resource/FreeSurfer license/revised caps approval and public metadata/SDC/slice-timing/dummy decision tree. Any change to the frozen v1 config after held-out failure must be a fresh pre-access version (**Protocol/Config v2**), independently reviewed; no silent self-amendment.

## 1. Objective and scope

**Goal:** technically qualify the prospective EEG–fMRI preprocessing, synchronization/dummy alignment, channel/QC, support/attrition, fMRI preprocessing/SDC feasibility and target-path semantics on **exactly three deterministic metadata-selected Charité technical-pilot participants** (`10.25493/rsfp-ps6`), without scientific model fitting, EEG foundation-model extraction, real DiMo-64 target time-series statistical analysis, EEG–BOLD association or outcome access. The three pilots are technical-pilot **exposed** and permanently ineligible for untouched external evaluation; they are withheld from primary training/eval roles. Stop after P7-A2-E; a GO is technical only and does not authorize scientific replication.

**Not in scope:** scientific Ridge fitting/scoring, model/representation extraction (C1/C2/CBraMod/LaBraM/M1/M2), checkpoints, GPU, shared-environment/ACM MM modifications, full 50-participant acquisition, dwMRI/derivatives acquisition, fallback dataset work, historical/frozen artifact modification, private historical data/outcome access. Target extraction is limited to technical target-path/geometry/coverage qualification if explicitly included and authorized; no EEG–BOLD association or model outcome scoring.

## 2. Prerequisites / Gate 0 (must pass before any payload)

1. Researcher/EBRAINS account/DUA/Terms acceptance and restricted-access approval for `10.25493/rsfp-ps6`; confirmation that selective per-participant download is available (or approved alternative with revised cap; if only full dataset >cap → STOP); CC BY-SA compliance/institutional legal review; no credentials shared with agent.
2. Exposure/independence confirmation: no prior exposure of selected pilots in this track/ACM MM; no overlap with NeuroBOLT exposed/development/locked partitions; documented pretraining-overlap classifications accepted (CBraMod TUEG-only NO_DOCUMENTED_OVERLAP; LaBraM ~20 datasets NO_DOCUMENTED_OVERLAP with self-collected caveat; UBM UNKNOWN_INSUFFICIENT_DISCLOSURE if M1 considered; external pretraining claims require matched random encoders).
3. Fresh pre-access freeze of Protocol/Config v2 (including any gradient AAS remediation verified on fresh independent held-out synthetic fixtures) hashes, role/allowlist rules, thresholds, failure semantics, resource caps, cleanup/DUA plan; independent pre-access verification.
4. Researcher approval of revised caps or a measured staging phase (see §6; original 40 GB/150 CPU-h not assumed sufficient); FreeSurfer license available for task-local isolated container; pinned fMRIPrep image digest/license/measurement procedure approved; SDC/slice-timing/dummy decision tree predeclared pending payload metadata.
5. Read-only quota/workspace check; no unrelated jobs/worktrees/ACM MM touched; task-local private root outside Git prepared.

## 3. Technical-pilot selection, payload allowlist and roles

- **Deterministic selection:** from pinned EBRAINS dataset manifest's provider participant list, sort/order by `SHA-256("p7a2p-pilot|20261221|" + participant_id)` ascending; select first **3 distinct participants**; one resting-state run each (verify single rest run; if multiple, deterministic metadata-only rule frozen before access—no signal/outcome selection). No participant identifiers/private paths/checksums in public artifacts; public codes pilot_A/B/C.
- **Reserve/replacement:** next 3 in same hash order are reserve pilots. Replacement only for predeclared protocol/asset acquisition failure (missing/unallowlisted file, checksum/size mismatch, absent resting run, corrupted/unreadable file) before any methodological evaluation; failed pilots remain exposed/excluded; methodological/QC/artifact/support failure triggers STOP, not replacement/tuning; max 3 reserves; if exhausted STOP.
- **Allowlist:** exactly 3 pilot participants × resting-run raw EEG `.eeg/.vhdr/.vmrk` (+ channels/electrodes/events/physio sidecars present under EEG/func/anat/fmap dirs), resting BOLD `.nii.gz/.json`, T1w `.nii.gz/.json`, fieldmap `.nii/.json` files (all needed for BIDS/SDC decision), plus minimal dataset-root metadata (README/CHANGES/dataset_description/task JSONs as needed; participants.tsv handled private, identifiers not committed). Exclude dwMRI, derivatives, simulations, eye-tracking, other 47 participants, full cohort. Freeze exact path/suffix/checksum expectations after authorized manifest access; verify sizes/checksums before/after transfer.
- **Payload cap:** proposed ≤8,000,000,000 B decimal (inferred ~3.2–3.9 GB for 3 pilots); if manifest indicates larger/full archive → STOP/request new cap. No unapproved payload.
- **Pilot exposure:** all pilots/reserves acquiring files are technical-pilot exposed, permanently ineligible for untouched evaluation, withheld from primary training/eval; they may only be used for technical qualification, not scientific outcomes.

## 4. Technical procedures and acceptance criteria (to be frozen in pre-access v2 config)

### 4.1 Pre-payload synthetic qualification (mandatory before real processing)

- Run frozen Protocol/Config v2 synthetic qualification on **fresh independent held-out fixtures** not used in P7-A2-P v1 qualification; require PASS on alignment/five-dummy/sync error cases (including H1/H2 ambiguity STOP), resampling, gradient residual & symmetric neural preservation, EOG SSP, channel QC, QRS/refractory, contamination/support arithmetic, and BCG method hard gates plus overlap/adverse reporting. No real data touched until synthetic independent verification PASS.
- Report any adverse cases/limitations; synthetic pass is necessary not sufficient; method selection not solely synthetic (source fidelity, no CWL availability, feasibility, real-data gates, overlap-risk review, independent verification).
- If gradient Protocol v2 changes AAS window (e.g., `(8,8)`), verify updated edge/support formula (`max=V−16−ceil(16/TR)=636` for V661 TR1.94; min V for S=501 is 526) and re-verify all support arithmetic/tests; if default `(4,4)` retained, the known neural distortion blocker remains and P7-A2-E cannot be considered ready without explicit researcher acceptance of a blocked method (not recommended).

### 4.2 Payload/raw/synchronization acceptance gates

- Exact allowlist size/checksum PASS before/after; no unapproved files; public-safety clean.
- Raw EEG: exact 61 scalp EEG + 2 ECG + 1 EOG expected names/order from payload headers verified; 5000 Hz sampling (vendor header + file size); INT_16/float format, 0.5 µV resolution/units, all values finite; reference FCz; 250 Hz hardware low-pass; record raw per-channel std/RMS/median (aggregate public; private detail outside Git); exact required-19 names present; no interpolation/re-reference.
- **ECG selection:** two ECG channels; predeclare deterministic selection rule based on payload header labels/metadata (e.g., primary ECG channel identified by header/comment/quality metadata, not by outcome); record both; verify QRS detection on selected ECG. If labels ambiguous/no standard names, STOP.
- **Trigger/synchronization:** extract trigger/events from payload marker/event files; apply five-dummy alignment resolver H0–H3; require unique mapping with independent sidecar/timestamp evidence for any count-degenerate H1/H2; verify trigger count vs actual saved BOLD NIfTI volume count, TR 1.94 s, unique/increasing/in-bounds markers, median TR error ≤2 ms, raw jitter ≤2 samples, clock drift ≤100 ppm & cumulative ≤50 ms, non-linear residual ≤2.5 ms, 200-Hz mapping residual ≤2.5 ms; verify whether BIDS BOLD has 661 post-removal volumes or 666 saturation-included volumes and apply matching dummy decision; if multiple plausible mappings/dummy provenance unresolved → STOP.
- **fMRI geometry/fieldmap:** BOLD/T1w/fieldmap NIfTI header/affine/qform/sform/zooms/TR/shape/finite values; fieldmap sequence/phase/B0/units/BIDS validity; record whether SDC is justified; do not invent fieldmap/SDC.

### 4.3 EEG preprocessing/QC/support acceptance gates (frozen pipeline once, no post-outcome tuning)

- Gradient AAS with frozen v2 window: gradient template residual matched ≤0.10; synthetic neural preservation gates already passed; real gradient-locked template diagnostic reported; corrected interior crop excludes uncorrected edges; resample 5000→200 official MNE; trigger remapping residual ≤2.5 ms.
- QRS/ECG: official MNE find_ecg_events + refractory dedup 0.25 s; ≥2 retained beats; retained average pulse 40–160 BPM; report detected/retained/dropped, RR stats, any boundary/duplicate anomalies.
- BCG: frozen selected method (`ssp_rank2` provisional if v2 retains it after real-data gate design; or v2-selected candidate); no tuning after real data; matched-domain template residual ≤0.30, INPS ≥4.0; full-window diagnostic reported; required-19 all finite/nonflatline; real neural-preservation proxies predeclared in v2 (e.g., spectral alpha-band retention/contrast, non-cardiac temporal variance retention, overlap-risk warning) with explicit STOP thresholds; if any gate fails → STOP, report; do not relax thresholds or switch rank/method.
- EOG SSP frozen parameters; synthetic pass already verified; real EOG correlation/attenuation diagnostics reported; no average reference.
- Channel QC raw+bcorrected: required-19 all present/nonbad/nonfinite-free/flatline-free; RMS outlier rule; no interpolation; raw cause documented; no post-outcome participant replacement (technical pilot failure → STOP/reserve only for asset issues).
- Bad-interval/contamination/support: official nilearn SPM HRF TR1.94 + MNE 1–15 Hz FIR + median+6IQR + causal conv + 16-s window overlap; require **all three pilot runs have ≥501 contiguous valid frames and total ≥501** under Design A S=501 (or v2 predeclared support if changed; no silent reduction). Report longest contiguous/total valid, exclusions by reason, edge/history arithmetic; if any pilot <S → STOP.
- Cohort attrition projection: three pilots are not cohort eligibility evidence; report binomial uncertainty and require full 47-participant pre-outcome eligibility QC at a later cohort gate before scientific execution; pilot gate does not claim cohort feasibility.

### 4.4 fMRI preprocessing / target-path technical qualification gates

- Pin fMRIPrep 23.0.1 container digest `sha256:88c8f2...` (or approved exact digest); isolated task-local root; FreeSurfer license supplied; measure downloaded/SIF/rootfs/TemplateFlow sizes, CPU, peak RAM, workdir/output bytes on the three pilot dataset; run with frozen settings (one subject/container instance, `--output-spaces MNI152NLin2009cAsym:res-2` or frozen equivalent, `--fs-license-file`, `--work-dir`/`--clean-workdir`, `--resource-monitor`, `--dummy-scans` per verified BIDS state, slice-timing decision per verified SliceTiming metadata, SDC decision tree per verified fieldmap metadata; no invented SDC/STC). If `--fs-no-reconall` not sufficient for registration/DiMo-64 volume target, STOP/review resources; do not silently simplify.
- Motion correction/registration/confounds/BOLD/T1w QC outputs finite/valid; report motion/registration metrics and fieldmap/SDC decision; no EEG–BOLD association/scientific scoring.
- Target-path/atlas geometry qualification only if explicitly authorized: verify ordered DiFuMo-64 atlas version/hash/label order/affine/coverage/confounds on pilot BOLD; no real target statistical analysis/outcome access; any real ROI time-series extraction limited to technical coverage checks, predeclared, no model fitting.
- Measure actual resources/failed attempts/cleanup bytes; independent verification required.

## 5. Resource caps proposed for P7-A2-E (require explicit researcher approval; NOT AUTHORIZED)

| Resource | Proposed cap | Notes / actual measurement required |
|---|---:|---|
| Participants/runs | exactly 3 technical pilots (max 3 reserves asset-failure only), 1 rest run each | technical-exposed; no outcome access |
| EBRAINS payload | ≤8,000,000,000 B decimal selective 3-pilot resting subset | inferred ~3.2–3.9 GB; full archive >cap → STOP |
| Source/container/dependency transfer | ≤15,000,000,000 B decimal | Docker Hub registry 3.68 GB compressed/full; uncompressed SIF/rootfs + TemplateFlow + staging unknown; measure |
| Peak new private storage | ≤100,000,000,000 B decimal | conservative; original 40 GB not assumed sufficient; measure/stop |
| CPU | ≤300 core-hours including container conversion/TemplateFlow/all failed attempts/verification | FAQ ~8–16 CPU-h/subject typical no-surface; original 150 not assumed sufficient; measure/stop |
| RAM | ≤30 GB total; fMRIPrep single-subject ≤8 GB recommended | 32 GB host cap; one subject/container instance; no parallel subjects |
| GPU / checkpoints / model extraction | 0 / 0 / 0 | technical qualification only |
| Shared env / ACM MM | 0 changes | isolated task-local root only |
| Cleanup/DUA | preserve raw/private receipts/outputs until independent verification; then secure deletion per DUA/institution schedule with logged bytes; remove temporary workdirs/container staging only after verification | researcher data controller obligations; no deletion of frozen/historical artifacts |

If actual measurement exceeds proposed caps or selective access unavailable, STOP and request revised authorization; no partial silent cap relaxation.

## 6. Deliverables, independent verification and STOP conditions

If separately authorized, public-safe deliverables under `pilot/transfer/p7/p7a2e/`: fresh frozen Protocol/Config v2 + pre-access freeze; Gate 0 access/DUA/license/exposure/allowlist receipts; payload checksum/raw/trigger/dummy/synchronization/fMRI geometry/SDC audit; fresh held-out synthetic qualification before real data; real pilot EEG/BCG/QC/support/attrition report; fMRIPrep/target-path/resource/cleanup report; resource ledger including failed attempts; independent verifier script/receipt (fresh recomputation of hashes, synthetic, arithmetic, decisions, public safety); bounded readiness decision; future scientific proposal (not execution). STOP after P7-A2-E.

**STOP conditions (any triggers immediate stop/report, no self-amendment):** Gate 0 access/DUA/license/exposure/CRC failure; selective download unavailable/full archive exceeds cap; allowlist/checksum mismatch; any unresolved channel/unit/sampling/ECG-label issue; trigger/dummy/5-volume alignment or H1/H2 ambiguity unresolved; any pilot required-19 flatline/missing/nonfinite; any pilot support <S=501 (or v2 frozen S); fresh synthetic or real artifact/neural-preservation gate failure; any post-payload parameter/method/threshold change without fresh authorization; container/license unavailable or caps exceeded; unresolved SDC/slice-timing/dummy ambiguity; any outcome/BOLD association/model fitting/scoring/private data access; public-safety/privacy violation; any conflict with historical decisions/exposure restrictions.

**Authorization statement:** P7-A2-E is **NOT AUTHORIZED**. Only the researcher can resolve access/DUA/license/exposure, methodological protocol v2, resource caps and cleanup/retention decisions and then explicitly authorize P7-A2-E. Until then, no EBRAINS application/payload/container/real data may be accessed. STOP after P7-A2-P.
