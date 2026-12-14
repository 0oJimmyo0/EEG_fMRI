# ACM MM progress tracker

Updated 2026-12-14 after MM-2A.2 acquisition and CPU recording inspection. **Stage boundary:** stop here; MM-2B remains unauthorized.

| Stage | Objective / authorized scope | Status | Verified deliverables / source pins | Unresolved / next action | Resources |
|---|---|---|---|---|---|
| MM-1.0/F0 | Recovery, skills and isolated documentation | VERIFIED | Prior recovery records and local documentation commits preserved | Remote backup not performed | 0 GPUh |
| MM-1.1 | Historical NeuroSync-informed dataset qualification | PARTIAL, preserved | Original findings retained; rationale superseded | Do not repeat unless exact claim needed | 0 |
| MM-1.1R | Benchmark replacement and direction qualification | PARTIAL | BrainFLORA/CineBrain/Brain-OF/UBM qualification documents | Native model/data compatibility incomplete | 0 |
| MM-1.1F/F1 | BrainFLORA official reproduction preflight | PARTIAL | Version, metric, split, acquisition and evaluator contracts; no evaluator run | F2 remains paused; no weights/signals from BrainFLORA acquired | 0 |
| MM-0 v2 | Repositioning and publication scope | VERIFIED for bounded documentation; overlap review PARTIAL | Four RQs, claim ownership and literature novelty documents | ICME/ICML overlap still requires review before method work | 0 |
| MM-1 v2 | Targeted source-driven literature and novelty | PARTIAL | Source/paper registry, novelty matrix, controls and diagnostic plan | Novelty remains provisional; no experiment executed | 0 |
| MM-2A.1 | Dataset/source/input/access feasibility | PARTIAL | NATVIEW provider and model contracts; exact private allowlist | Native fMRI route and exact timing not qualified | 0 |
| MM-2R | Resolve scoped authorization and provider access | VERIFIED for repository amendment and registration attestation | Additive MM-2A.2 exception in `AGENTS.md`; researcher confirmed NITRC/INDI registration and noncommercial academic use; no extra IRB/supervisor requirement invented | Scope expired at completion; no expansion | 0 GPUh |
| MM-2A.2 | Acquire and CPU-inspect one approved NATVIEW run | PARTIAL overall; acquisition PASS | Fresh private receipt; 17 exact files / 129,120,194 bytes; local hashes; EEG/BOLD metadata and boundary/timing inspection | 286 R128 markers vs 288 volumes; physio metadata inconsistent; NIfTI qform/sform code conflicts with MNI filename/grid; no qualified native fMRI input | 129,120,194 bytes transferred; 0 GPUh; no Slurm |
| MM-2B | Two single-input native forward smoke tests | NOT STARTED / NOT AUTHORIZED | Proposal in `MM_2B_NATIVE_INFERENCE_PROPOSAL.md` | First resolve spatial transform and marker-to-volume map; then separately authorize exact atlases/checkpoints/environment and one bounded run | Proposed <=0.25 GPUh later, not an allocation |
| MM-3 data/evaluation infrastructure | Pinned processing, timing, splits, cache and leakage audit | NOT STARTED | Roadmap only | Requires MM-2B and separate stage approval | Planning only |
| MM-4 baselines | Published and conventional baselines | NOT STARTED | Baseline registry only | Freeze only after native pathway verified | Planning only |
| MM-5 diagnosis | RQ1/RQ2 controlled diagnosis | NOT STARTED | Diagnostic plan only | Requires verified pair and frozen baselines | Planning only |
| MM-6 method | One justified predictive-view intervention | NOT STARTED | No architecture approved | Requires reproducible residual after conventional controls and overlap review | Planning only |
| MM-7/MM-8 | Publication evidence and manuscript | NOT STARTED | Complete future roadmap in master plan | Expansion is evidence-driven and separately authorized; do not mistake smoke tests for paper evidence | Planning only |

## Standing publication-quality rule

Start with the smallest qualified development setup, but expand participants, datasets, backbones, calibration draws, unpaired data, validation and functional tasks when verified findings show they answer a scientific or reviewer question. For each proposed expansion, name the claim, estimate cost and request bounded authorization. Provisional storage/GPU envelopes guide efficient development; they do not permanently constrain the final evidence. The current one-run approval remains unchanged and is complete.

## Current stopping point

Do not download weights, run model inference, extract atlases, acquire other participants/datasets, preprocess beyond this recorded CPU inspection, train, use GPU/Slurm, access locked data, change ICME/ICML, or push. The next proposal is limited to resolving the documented spatial-reference and volume-timing issues, then preparing a distinct MM-2B authorization request.
