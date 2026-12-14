# ACM MM NeuroPlatonic handoff

**Updated:** 2026-12-14 after MM-2F CPU spatial work. **Repository:** nested `eeg-fmri` worktree, branch `codex/acmmm-mm11`; starting revision for this handoff update: `9b3bae137c33541838ffcf2f3250f22e16c3a7b3`. All commits described here are local and unpushed.

## Scientific objective and evidence standard

Study pair-efficient alignment of independently pretrained EEG/fMRI representations under temporal-observability mismatch (RQ1 geometry, RQ2 physiological delay/context, RQ3 predictive views under limited paired supervision, RQ4 generalization/function). No NeuroPlatonic architecture is approved. Early work is deliberately small to find a valid path quickly; a technical smoke is not publication-grade evidence. When verified findings justify a scientific claim or answer a reviewer concern, propose the smallest adequate expansion in participants, independent datasets, model families, supervision budgets, functional/multimedia tasks and statistical analysis, with a cost estimate and separate bounded authorization. The resource envelopes are planning estimates, not permanent final-paper limits.

## Verified stage state

- MM-0: PASS. MM-1: PARTIAL, accepted for bounded feasibility investigation. Historical NeuroSync qualification is preserved but excluded from mandatory reproduction.
- MM-2A: exactly 17 NATVIEW files, 129,120,194 bytes, previously acquired under its expired one-run scope. They were not re-downloaded in MM-2F. This single recording has been inspected and cannot be described as untouched confirmation.
- MM-2D: PARTIAL. Source-consistent ordinal scanner-event mapping exists; run-specific dummy-volume handling remains unresolved. MNI152 3-mm source identity is supported by the pinned NATVIEW/CCS template and exact source-grid affine, but the original qform/sform codes are scanner-anatomical. Do not edit headers or infer lag from model similarity.
- MM-2B-E: one frozen CBraMod forward was verified with a project-specific input adaptation; this result is frozen, not rerun in MM-2F. It does not establish complete native EEG preprocessing equivalence.
- MM-2F spatial: nine exact public spatial assets (242,634,642 payload bytes) were acquired from the pinned allowlist. The CCS-to-TemplateFlow path was applied; target-space visual coverage and atlas occupancy were checked; the ordered 450×288 float32 ROI matrix was independently replayed exactly after float32 serialization. Atlas overlaps were retained independently. This is a source-backed spatial adaptation, not original Brain-JEPA preprocessing.
- MM-2F independent Brain-JEPA forward: BLOCKED. No Brain-JEPA checkpoint, gradient map, or original normalization statistics were acquired; no fMRI model weights were loaded and no fMRI forward was run. Brain-JEPA author issue #18 remains open, with no permission or normalization-statistics response. Meta's code/loader license does not grant rights to the original author checkpoint or gradient file.
- Gate B synchronized alignment: BLOCKED by unresolved run-specific dummy-volume/time-origin convention. No cross-modal similarity, alignment, retrieval or lag optimization occurred.

## Exact private evidence and scope

All identities, participant-level filenames, source hashes, receipts, numerical arrays, and derived volumes remain under approved private ACCRE storage and outside Git. The public-safe asset manifest `MM_2F_spatial_assets.json` is intentionally frozen unchanged because its digest is bound to the private asset receipt. The current private CPU receipt is bound to code revision `9b3bae137c33541838ffcf2f3250f22e16c3a7b3`, all nine assets and the already-verified 17-file package. Private ROI matrix shape is 450×288, float32, all finite/nonconstant, with metadata recording label order and preprocessing. No new neural data or checkpoint bytes were transferred. At final `du -sh`, `mm2f-work` used about 1.3 GB and the separate asset folder about 290 MB including its private receipt; combined use is about 1.59 GB, below the 10 GB cap. GPU use is 0 hours.

The previous MM-2F permission expires at stage completion. Do not treat this as continuing authorization to read files, acquire assets or run models. No changes were made to ICME/ICML permissions or guards; all five locked NeuroBOLT test participants remain inaccessible. The earlier SwiFT source-pack checkpoint fetch/deviation and the MM-2B sidecar minimization lapse remain preserved in their historical audits.

## Brain-JEPA source/use status

- Original source pin: `Eric-LRL/Brain-JEPA` `b1dfa93eb331d1e70476446b06fc8a1ac3c92345`.
- Maintained Meta model wrapper/loader pin: `facebookresearch/neuroai` `feb4a95409e7e3510bfc09f9be607d40a1662d40`.
- The Meta contract documents `[B,450,N]`, Tian-S3 1–50 then Schaefer 1–400, 16-frame patches, ROI-major 768-D tokens, and mean-padding to a multiple of 16. Original training/downstream use includes 160 frames and pretraining frequency 0.4535147 Hz.
- The exact checkpoint is `jepa-ep300.pth.tar`, Drive ID `1LL3gM-i5SLDWCFyvj71M3peLeU6V2qMR`, Meta-listed size 1,513,861,285 bytes. The pinned loader uses `weights_only=True` and validates target-encoder key coverage, but no provider SHA-256 is published. Neither fact settles legal use or provider identity.
- The original downstream normalization uses population robust scaling, whole-recording z-scoring and resampling to pretraining frequency. The required population statistic archive is absent. The Meta NeuralBench per-recording detrend/z-score path at 1 Hz is an adaptation, not original normalization.
- The gradient-position file is a separate 450×30 public source asset without a verified license. Its numerical contents were not acquired or used.

## Exact next work package

1. Request or obtain authoritative Brain-JEPA maintainer clarification (not yet sent): noncommercial academic use and restrictions for both checkpoint and gradient CSV; provider-authenticated checkpoint digest/identity; and original normalization-statistic location, identity and use terms.
2. If the reply authorizes the assets, prepare one consolidated exact asset allowlist/receipt revision and verify the source/data/license/integrity gates. If not, do not use these artifacts. If original normalization remains unavailable, request a separate explicit decision for a scientifically named adaptation before any fMRI inference.
3. Do not rerun spatial extraction or CBraMod unnecessarily. Do not proceed to native inference until a fresh scope is explicitly authorized and all dependent gates pass. Independent inference is not a paired experiment.
4. Keep Gate B blocked until authoritative run-specific dummy-volume and physical-time correspondence are resolved. No cross-modal similarity, retrieval, or lag search before then.

## Required practices and stopping point

The repository-local skills `source-driven-development`, `verification-before-completion`, and `systematic-debugging` were read and manually applied; automatic activation is not claimed. Preserve the source-fidelity, fresh-receipt, data privacy, license, cluster and locked-data gates. No remote push. Current stage stops after MM-2F's actual CPU spatial qualification and explicit model inference blocker. Do not launch another broad survey; next useful work is the specific author/use-statistics clarification above. Publication-quality evidence remains the target, and future scope expansion must answer a defined scientific or reviewer question.
