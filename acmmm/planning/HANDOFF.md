# ACM MM NeuroPlatonic handoff

**Updated:** 2026-12-14 after MM-2D. **Current status:** MM-2D PARTIAL; stop here. MM-2B is NOT AUTHORIZED.

## Objective and publication standard

Study pair-efficient alignment of independently pretrained EEG/fMRI foundation representations under temporal-observability mismatch. Preserve publication-quality evidence as the goal. Start resource-efficiently with one qualified dataset/model pair and strong controls, but expand participants, datasets, conditions, backbones, calibration draws, unpaired data, validation or multimedia/functional tasks when verified findings show what additional claim or reviewer concern needs evidence. Estimate cost and request bounded separate authorization. Smoke tests are not publication-grade results; provisional budgets do not cap the eventual evidence. The current one-recording inspection permission does not expand.

RQ1: transferable independent representation geometry. RQ2: physiological delay and nominal/effective context. RQ3: pair-efficient predictive views. RQ4: participant/acquisition/backbone/functional generalization. NeuroPlatonic architecture remains unapproved.

## Current verified evidence

- The same technical-development NATVIEW Inscapes recording remains the only signal source. MM-2D rehashed the exact existing 17 files against the private receipt: 17/17 match, total 129,120,194 bytes. The mode-600 receipt and 89,908-byte per-event timeline remain outside Git. No new neural signal, atlas or template was acquired. A 52,998,337-byte SwiFT checkpoint blob was inadvertently fetched into a no-checkout source clone; it was not opened or deserialized, and the disposable clone was removed. Actual packed transfer bytes are unknown; see `MM_2D_VERIFICATION_REPORT.md`.
- EEG: 60 channels, 250 Hz, 159,867 samples, 639.468 s stored, average reference. MNE reports SI volts while the provider sidecar says µV; unit conversion must occur once. Ten removed-time boundaries total 18.12 s; longest uninterrupted interval 358.168 s. Source preprocessing recipe is known, per-run processing log is not.
- Event timeline: 288 original `urevent` R128 markers are regular at 2.1 s and match the 288 retained BOLD volumes ordinally. 286 are linked to retained EEG samples; two marker times lie inside removed intervals. Restoring preceding boundary durations reconstructs 1,906 linked original events with residual <1e-9 s. This is a source-consistent retained sequence mapping; run-specific `ndvols`/dummy-volume history remains uncertain. Never subtract five from this matched sequence and never infer lag by signal similarity.
- fMRI: 61×73×61×288 float32, 3-mm grid, TR 2.1 s, finite data. The path suffix is `mni152.3mm`; pinned CCS source uses an MNI152 3-mm reference and applies standard-space warp. Both qform/sform codes nevertheless declare scanner-anatomical coordinates. Exact template vintage, per-run warp log, overlay and atlas order remain unverified. Original header was not changed; no atlas extracted.
- Brain-JEPA: 450 ordered Tian-S3-50 + Schaefer-400, 160-frame example. The private time map permits 11 possible starts but at most one disjoint 336-s-bin context; this is not a retrieval benchmark. SwiFT: official 96³×20 volumetric input; at most 13 disjoint 42-s windows across the ten continuous EEG intervals (eight in the longest interval), before margins. NATVIEW requires a substantial unverified 3-mm→2-mm reference/mask/normalization bridge. No model is native-verified. Keep Brain-JEPA as the conditional low-dimensional single-forward candidate; SwiFT remains a conditional shorter-context option without measured efficiency advantage.
- CBraMod: 200-Hz, 200-sample patches; future path requires anti-aliased 250→200-Hz resampling, explicit volts→µV handling, and checkpoint-specific channel-layout verification.

## Source pins

- NATVIEW official preprocessing `a7ac63d526e13817e1031e8a910cc58b46a18ae7`.
- CBraMod `b9e961003214326972c567eff390e75b0287e32a`.
- Brain-JEPA `b1dfa93eb331d1e70476446b06fc8a1ac3c92345`.
- SwiFT `0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c`.
- Root repository/worktree branch: nested `eeg-fmri`; `.work/acmmm-mm11`; `codex/acmmm-mm11`.

## Repository, permissions and history

MM-2D worktree began at local governance commit `b721d0d2e7fd2469b11d342b5256083c8cce9da7`. Earlier local acquisition documentation commit: `ae94d11692306b0891e0330a9decb611af9d606c`; prior recording checkpoint `04af59fe44491a68593314957578a06d2de75a27`. The verified MM-2D documentation and synthetic QA are locally committed as `1506e88d90f8376a918df7716d97e5b071fb1222`; no push. A handoff-only follow-up commit records this checkpoint.

MM-0 PASS; MM-1 PARTIAL. The MM-2A.2 acquisition scope expired. MM-2D was separately authorized for read-only access to the exact already acquired 17 files, CPU timing/spatial QA and public source metadata; it expires at stage completion. The SwiFT checkpoint clone incident is a recorded scope deviation; no other checkpoint was acquired and none was opened/deserialized. No additional signals, atlas/reference payload, inference, alignment, training, GPU or Slurm occurred. No ICME/ICML changes or locked-data access. Five locked NeuroBOLT test participants remain inaccessible. No independent review agent was used. Skills were read manually from repository-local files; automatic activation is not claimed.

## Relevant files

- `planning/RECORDING_TIMING_CONTRACT.md`
- `planning/NATIVE_RECORDING_INSPECTION.md`
- `planning/NATIVE_EEG_MODEL_CONTRACT.md`
- `planning/NATIVE_FMRI_MODEL_CONTRACT.md`
- `planning/NATIVE_FMRI_TEMPORAL_CONTRACT.md`
- `planning/MODEL_DATASET_COMPATIBILITY.md`
- `planning/DIAGNOSTIC_EXPERIMENT_PLAN.md`
- `planning/MM_2B_NATIVE_INFERENCE_PROPOSAL.md`
- `planning/PROGRESS_TRACKER.md`, `DECISION_LOG.md`, `SOURCE_REGISTRY.md`, `MASTER_RESEARCH_PLAN.md`
- `audits/MM_2D_VERIFICATION_REPORT.md`
- Synthetic-only QA: `qa/recording_contract.py`, `tests/test_recording_contract.py`

## Exact next task

If approved, perform a metadata-only checkpoint/atlas/template provenance check and prepare exact public asset allowlists plus a fresh scope-specific proposal for one batch-one CBraMod and one Brain-JEPA forward. No data/checkpoint/atlas/template acquisition or inference is currently authorized. Resolve before MM-2B: (1) exact standard-template grid/header semantics and atlas mapping; (2) Brain-JEPA gradient/ROI asset and checkpoint terms/hash; (3) CBraMod checkpoint-specific electrode layout; (4) whether the source-consistent sequence map's residual dummy-volume uncertainty is accepted for one isolated forward. If any fails, revise the model/data pairing; do not weaken input contracts.

The proposed run, if later approved, is a single EEG 30×200-points input and one Brain-JEPA `[1,450,160]` context from corresponding physical-time support, explicitly treated as a technical single-context smoke, not matched-feature alignment or retrieval. Proposed later cap <=0.25 aggregate A6000 GPU-hours, subject to bounded new authorization. No model result exists.

## Mandatory stopping point and skills

Stop at MM-2D. Do not acquire any further signals, checkpoint, atlas/template, install a large model environment, run inference/alignment/training, use GPU/Slurm, access locked data, alter ICME/ICML, or push. Any next code must use source-driven development, then fresh verification-before-completion; debug failures with systematic-debugging. Read `.agents/skills/source-driven-development/SKILL.md`, `.agents/skills/verification-before-completion/SKILL.md`, `.agents/skills/systematic-debugging/SKILL.md` and applicable repository policies before work.
