# ACM MM progress tracker

Updated 2026-12-14 after MM-2D. **Stage boundary:** stop here; MM-2B remains unauthorized.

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
| MM-2A.2 | Acquire and CPU-inspect one approved NATVIEW run | PARTIAL overall; acquisition/integrity PASS | 17 exact files / 129,120,194 bytes; MM-2D rehashed 17/17; actual EEG/BOLD metadata and original EEGLAB event provenance inspected | Retained 288-event sequence maps ordinally to 288 volumes; run-specific `ndvols` remains conditional. MNI152 3-mm registration provenance supported, but qform/sform codes conflict; exact template/atlas verification remains open | 129,120,194 bytes transferred historically; 0 new bytes MM-2D; 0 GPUh; no Slurm |
| MM-2D | Resolve timeline/spatial provenance and qualify efficient fMRI anchor | PARTIAL (scope deviation recorded) | Official NATVIEW/CCS source traced; 288 `urevent` R128 events mapped ordinally; event reconstruction residual <1e-9 s; 358.168-s longest EEG interval; 11 synthetic QA tests pass; tested window arithmetic gives 11/1 Brain-JEPA starts/disjoint and 226/13 SwiFT starts/disjoint; model comparison | No run-specific trim log/template overlay; Brain-JEPA atlas/checkpoint terms unresolved. SwiFT needs substantial spatial conversion. One 52,998,337-byte SwiFT checkpoint Git blob was inadvertently fetched in a no-checkout clone, not opened/deserialized; disposable clone removed. No model is native-verified. | 0 new neural data; SwiFT blob fetched in pack (actual transferred bytes unknown), temporary clone removed; 0 GPUh; no Slurm |
| MM-2B | Two single-input native forward smoke tests | NOT STARTED / NOT AUTHORIZED | Updated conditional proposal in `MM_2B_NATIVE_INFERENCE_PROPOSAL.md` | Requires exact 450 atlas/template allowlist, source-compatible extraction, run-specific trim confirmation or bounded uncertainty acceptance, CBraMod channel contract, checkpoint provenance/terms, isolated environment plan and separate approval | Proposed <=0.25 GPUh later, not an allocation |
| MM-3 data/evaluation infrastructure | Pinned processing, timing, splits, cache and leakage audit | NOT STARTED | Roadmap only | Requires MM-2B and separate stage approval | Planning only |
| MM-4 baselines | Published and conventional baselines | NOT STARTED | Baseline registry only | Freeze only after native pathway verified | Planning only |
| MM-5 diagnosis | RQ1/RQ2 controlled diagnosis | NOT STARTED | Diagnostic plan only | Requires verified pair and frozen baselines | Planning only |
| MM-6 method | One justified predictive-view intervention | NOT STARTED | No architecture approved | Requires reproducible residual after conventional controls and overlap review | Planning only |
| MM-7/MM-8 | Publication evidence and manuscript | NOT STARTED | Complete future roadmap in master plan | Expansion is evidence-driven and separately authorized; do not mistake smoke tests for paper evidence | Planning only |

## Standing publication-quality rule

Start with the smallest qualified development setup, but expand participants, datasets, backbones, calibration draws, unpaired data, validation and functional tasks when verified findings show they answer a scientific or reviewer question. For each proposed expansion, name the claim, estimate cost and request bounded authorization. Provisional storage/GPU envelopes guide efficient development; they do not permanently constrain the final evidence. The current one-run approval remains unchanged and is complete.

## Current stopping point

Do not download weights, atlas/template payloads, run model inference, extract atlases, acquire other participants/datasets, train, use GPU/Slurm, access locked data, change ICME/ICML, or push. MM-2D is complete. The next bounded task, if approved, is to verify public checkpoint/template/atlas metadata and prepare exact asset allowlists and a separate MM-2B request. If those checks show no defensible native path, revise the model/data choice rather than weakening the input contract.
