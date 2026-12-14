# Dataset selection decision

> **Historical decision record.** The semantic BrainFLORA-first choice below records MM-1.1R and remains valid for its semantic task. It was superseded as the future primary direction by the v2 simultaneous-physiology planning decision (D-015). See `REVISED_DATASET_PORTFOLIO.md`. Do not treat this historical record as the current dataset authorization.

## MM-1.1R supersession log (2026-12-13)

The rankings and provisional synchronized-cohort selections below are historical MM-1.1 decisions. MM-1.1R changes the research decision: NeuroSync-Bench remains related work and novelty context, but is removed from the required experimental implementation registry because an official runnable evaluator/artifact set was not located. Its reported scientific findings are not declared invalid; we will neither wait for a code release nor reconstruct its benchmark.

The primary candidate is now BrainFLORA’s source-backed semantic Brain-to-image retrieval protocol with THINGS-EEG2, THINGS-fMRI and THINGS-Images as separate stimulus-aligned cohorts. This does not establish simultaneous same-state alignment. CineBrain remains conditional for physiological alignment after run-level timing, CIFTI layout and participant split review. Previous recommendations ds003768/ds006040/ds007216 are not carried forward merely because NeuroSync used them; ds002739, ds002725 and NATVIEW are deferred unless independently justified. See [MM-1.1R decision](MM_1_1R_BENCHMARK_REPLACEMENT.md) and [revised portfolio](REVISED_DATASET_PORTFOLIO.md).

This is a documentation-level decision, not authorization to download data/weights, preprocess, or run experiments. MM-1.1R status is PARTIAL.

## MM-1.1R supersession log (2026-12-13)

The rankings and provisional synchronized-cohort selections below are historical MM-1.1 decisions. MM-1.1R changes the research decision: NeuroSync-Bench remains related work and novelty context, but is removed from the required experimental implementation registry because an official runnable evaluator/artifact set was not located. Its reported scientific findings are not declared invalid; we will neither wait for a code release nor reconstruct its benchmark.

The primary candidate is now BrainFLORA’s source-backed semantic Brain-to-image retrieval protocol with THINGS-EEG2, THINGS-fMRI and THINGS-Images as separate stimulus-aligned cohorts. This does not establish simultaneous same-state alignment. CineBrain remains conditional for physiological alignment after run-level timing, CIFTI layout and participant split review. Previous recommendations ds003768/ds006040/ds007216 are not carried forward merely because NeuroSync used them; ds002739, ds002725 and NATVIEW are deferred unless independently justified. See [MM-1.1R decision](MM_1_1R_BENCHMARK_REPLACEMENT.md) and [revised portfolio](REVISED_DATASET_PORTFOLIO.md).

This is a documentation-level decision, not authorization to download data/weights, preprocess, or run experiments. MM-1.1R status is PARTIAL.

## Decision rule

Apply hard eligibility gates before weighted scoring. A primary synchronized cohort must have: (a) public research access and license identified, (b) simultaneous acquisition in source documentation, (c) continuous EEG/BOLD or documented model-ready representation, (d) a source-supported timing relation, (e) feasible artifact/derivative handling, and (f) plausible input compatibility for at least one EEG and one fMRI encoder. “Pass” here means it remains eligible for the next metadata/run-manifest gate; it does not mean preprocessing or inference is approved or completed.

Hard-gate outcome:

- **Provisional eligible:** ds003768, ds006040 and ds007216. Published NeuroSync run audits establish simultaneous recordings and marker-based timing at the aggregate benchmark level. Exact source versions and run-level clock validity still need checking.
- **Conditional/defer:** ds002158, ds002336, ds002725, ds002739, NATVIEW, NeuroBOLT and CineBrain. Each has a defined use, but material run-level timing, artifact, source access, native representation or evaluation-size issue remains.
- **Not primary:** ds006033 because the source has only three participants and the benchmark paper reports a 10-volume-period discrepancy; CineBrain has six participants even though its timing/media value is high.

## Weighted ranking

Provisional weights are exactly the requested 25/25/15/15/10/10. Scores are 0–5; higher values reflect evidence and feasibility. A low score is not a scientific quality judgment. Unknown values are not awarded favorable scores. Since license, current revision, and source-level manifests differ, the accessibility score reflects public-source availability and preprocessing readiness in inspected documentation, not permission to download every derivative for every use.

| Dataset | Literature (25) | Model fit (25) | Access / readiness (15) | Timing (15) | Independent N (10) | Multimedia / controls (10) | Weighted /100 | Main reason |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ds006040 | 5 | 4 | 3 | 5 | 4 | 5 | **87** | Broad direct benchmark use, marker-timed runs, attention/imagery/rest and rich task metadata; raw MR EEG cleaning required. |
| ds007216 | 5 | 4 | 3 | 5 | 4 | 5 | **87** | Direct benchmark, marker timing, multi-session attention/rest and experience sampling; counts/version differ across metadata sources. |
| ds003768 | 5 | 4 | 3 | 5 | 4 | 4 | **85** | Most direct strong benchmark anchor among these; larger sleep/rest run corpus, marker timing, scored sleep state; substantial MR artifact processing. |
| ds002158 | 5 | 3 | 3 | 4 | 3 | 3 | **73** | Direct benchmark and marker timing, but selected cohort has shorter runs and channel/accession details need audit. |
| ds002336 | 5 | 3 | 3 | 4 | 2 | 4 | **73** | Direct benchmark with event markers and neurofeedback; few participants/short runs, exclusions and derivative provenance are complex. |
| ds002725 | 5 | 3 | 3 | 2 | 4 | 5 | **73** | Music and affect annotations are useful, but marker-volume mismatch undermines exact timing claims. |
| NATVIEW | 3 | 3 | 3 | 4 | 3 | 5 | **67** | Independent naturalistic source with physiology/eye tracking; exact usable paired run count, data inventory and processing are not yet pinned. |
| NeuroBOLT rest | 5 | 3 | 4 | 4 | 3 | 2 | **74** | Strong translation baselines and clean public derivative, but small cohort is reused by several papers and has 64 ROI rather than native UBM input. |
| ds006033 | 5 | 3 | 3 | 1 | 1 | 3 | **60** | Direct benchmark but N=3 and offset ambiguity. |
| ds002739 | 5 | 2 | 3 | 1 | 4 | 2 | **59** | Direct benchmark, but stimulus clock and no confound regression in published pipeline weaken timing and shortcut controls. |
| CineBrain | 2 | 4 | 2 | 3 | 1 | 5 | **57** | Strong naturalistic multimedia and advertised CIFTI; only six subjects, release/license/axis/clock details not pinned. |

### Sensitivity analysis

Increasing literature coverage and native-model fit to 30% each and reducing access, timing, cohort and multimedia to 10/10/5/5 leaves ds006040/ds007216/ds003768 as the top tier; ds006040 and ds007216 remain slightly ahead under current scores. Increasing timing and preprocessing/access to 25% each while literature/model compatibility drop to 15% each also preserves those three as top tier, with ds003768 favored for the first reproduction because its benchmark paper gives the strongest run-level count and timing detail. For a UBM-centered sensitivity (model compatibility 40%, access/readiness 20%, timing 10%, cohort 10%, multimedia 10%, literature 10%), CineBrain rises on modality coverage but remains ineligible as confirmation due N=6 and unresolved CIFTI axes. Thus portfolio roles remain stable; exact ordering among ds006040/ds007216/ds003768 is not robust enough to justify a single “winner.”

## Recommended staged portfolio

1. **First benchmark-reproduction dataset: ds003768.** Reproduce the published NeuroSync retrieval slice/protocol only after its author code and versioned source manifest are located. The cohort gives 33 participants and 250 included runs in NeuroSync and has explicit EEG volume markers. Its sleep/rest conditions also test whether representations carry state information. If the official implementation remains unavailable, reproduce only the documented protocol as a project implementation and label it a protocol reimplementation, not an exact reproduction.
2. **First UBM compatibility dataset: CineBrain as an input smoke candidate; ds003768 as the adequately sized backup.** CineBrain’s author card points to CIFTI fMRI and the paper reports simultaneous EEG at 1 kHz, TR=0.8 s and synchronized TR logs. First verify actual CIFTI axes, 91k fs_LR order, delay conventions, access/license and EEG locations. If any fail, stop and use ds003768 only after a documented fMRIPrep-to-fs_LR conversion plan. CineBrain cannot be confirmatory at N=6.
3. **Main method-development dataset: ds006040.** It combines attention, imagery, rest and checkerboard conditions, a 28-person cohort, marker-timed NeuroSync inclusion and public EEG/fMRI/DWI metadata. It supports same-run retrieval and condition-specific/stimulus controls while offering more interpretive downstream outcomes than a single rest cohort. Run-level trigger exceptions and source counts must pass qualification.
4. **Independent confirmatory dataset: ds007216.** It is a distinct OpenNeuro acquisition/site with 24 participants, attention/rest runs and online experience sampling. Keep all participants out of method selection. Resolve its v1.0.0 NeuroSync snapshot versus current v1.1.0 descriptor and prove no duplicate source participants or known pretrained overlap.
5. **Independent unimodal EEG: LEMON for generic resting-state views; THINGS-EEG only for a separate stimulus-aligned view study.** LEMON has 215 released resting EEG records of about 16 minutes each (rough gross total 57 h) and a separate, non-simultaneous MRI component. Brain-OF pretraining explicitly includes 144 LEMON EEG participants, so LEMON cannot be called independent for Brain-OF evaluation; overlap with LaBraM/CBraMod remains unknown. THINGS-EEG has 50 participants and rich visual stimulus logs but is EEG-only and stimulus-aligned, not paired physiology. Compare participant/source records before claiming non-overlap with selected cohorts.
6. **Optional expansion:** NATVIEW for naturalistic external validation and physiology nuisance controls; ds002725 for affective music if synchronization is repaired; ds002158 for additional short-run decision replication; NeuroBOLT for direct translation baselines only; ds002739 as protocol replication with timing caveats. Do not expand to all at once.

## Fallback portfolio

If the UBM CIFTI path or CineBrain licensing/availability fails, drop the native fMRI claim for this phase and use **ds003768 + ds006040 + ds007216** for a conventional EEG-foundation/ROI alignment benchmark after provenance gates. If NeuroSync source code is still unavailable, implement only a transparent protocol reimplementation after study-plan approval and state that the official result is a paper-level comparator. If any selected cohort’s timing fails run-level checking, use ds002158 or ds002336 only as a clearly labeled secondary replication after its own marker and short-run audit; keep ds003768 as the benchmark anchor when possible. NATVIEW can replace ds007216 only if a complete 22-person usable-run manifest, clock relation, consent/license, and preprocessing chain are independently verified.

## Resource/storage planning (not measured)

No data were downloaded and no throughput was measured. Source-level raw and derivative byte totals remain **unknown** for the proposed paired cohorts. NeuroSync reports its entire harmonized eight-dataset, five-atlas benchmark arrays occupy **16 GB**; that aggregate is not a per-accession raw download size. The NeuroBOLT hosted card reports 1.36 GB total for its shared derivative repository. A third-party EEGDash listing reports 86.6 GB for ds003768 but is not treated as official or pinned and is not used as a verified estimate. For LEMON, the official EEG download page gives approximate per-subject archive sizes: 215×250 MB raw ≈53.8 GB and 215×55 MB preprocessed ≈11.8 GB; these arithmetic estimates apply only to its EEG archive set and exclude MRI and temporary extraction copies. THINGS-EEG total size was not verified.

Planning calculations for ds003768 use NeuroSync’s 12,496 K=2 same-run query count only as a rough window-count proxy; it is not asserted to equal the final model cache rows.

| Cache representation | Calculation | Approximate size |
|---|---|---:|
| One 768-d pooled fp16 embedding/window | 12,496 × 768 × 2 bytes | 19.2 MB |
| 16 retained 768-d tokens/window | 12,496 × 16 × 768 × 2 | 307.1 MB |
| LaBraM-like 16×200 fp16 sequence/window | 12,496 × 16 × 200 × 2 | 80.0 MB |
| 12 layerwise 16×200 fp16 sequences | 80.0 MB × 12 | 960.0 MB |

These estimates omit indices, manifests, duplicate training windows, optimizer/checkpoint state and compression. One A6000 (48 GB) is **plausibly sufficient** for frozen feature extraction with small/medium released encoders and batched ROI inputs, but no memory or runtime claim has been measured. UBM fMRI tokenization on 91k grayordinates and the large foundation model checkpoints needs a future one-window memory smoke before scale. fMRIPrep CPU/RAM/scratch needs are unmeasured and likely dominate preprocessing/storage. EEG gradient/BCG correction and ICA need run-level CPU/RAM and provenance checks. No GPU-hours are authorized by this document.

## Protocol comparison boundary

Do not numerically compare NeuroSync same-run AUROC, NeuroBOLT/UnEBOLT scan-level Pearson correlations, MARBLE correlation/FC measures, or CineBrain video reconstruction scores as if they share an outcome. They differ in targets, splits, candidates, windows, training data and metrics. Use them as motivation and task-specific baselines only; future comparisons need a matched cohort and predeclared common protocol.
