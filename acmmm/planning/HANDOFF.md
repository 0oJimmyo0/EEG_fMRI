# ACM MM NeuroPlatonic handoff

## Current checkpoint — MM-3A (2026-12-14, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`; latest pre-documentation code commit `8980817b5e1b53fe566ed0dd6c4867c4f7982843`. The researcher-approved private manifest SHA-256 remains `b9a84567b8f4f621d7018b18ce938f3a79b7c223c65aa2837df5339dc3258a68`. Only the 51 development-role objects (382,041,187 bytes) were acquired and verified; reserved payloads are absent and denied.

CPU-only per-run timing/montage checks found only two of four development roles eligible for paired CBraMod comparisons: DEV-0 and DEV-1. DEV-2 lacks required canonical CBraMod channels. DEV-3 lacks required channels and has a +98-sample retained-event/urevent residual. The exact common C0/C5 20-frame full-support candidate set and disjoint rule are frozen in `../audits/MM_3A_PRE_SCORE_PROTOCOL_FREEZE.md`; galleries are K=13 and K=8, descriptive only. A 74-second HRF-history support would leave K=6 and K=4, below the frozen K=8 floor, so that branch is not run. The new source-backed spatial bridge passes four synthetic checks but has not been run on actual BOLD. No real transform, feature extraction, inference, scientific score or GPU/Slurm job has occurred. Full ACM MM tests previously passed 65 cases; rerun after the new spatial tests before the next checkpoint.

Fresh private CPU receipt ID `d3ae82a8-4fc8-401e-b6d2-83e41c83a3ad` binds commit `8980817b5e1b53fe566ed0dd6c4867c4f7982843`; it is invalidated by the documentation edits being made now and must be renewed before further signal reads. No GPU receipt exists. Resource ceilings remain 2 GB total transfer, 5 GB added working storage, 0.5 A6000 GPU-hours, <=8 CPU cores, <=4 aggregate CPU-job hours and <=32 allocated CPU-core-hours. MM-2T remains PARTIAL / Decision B; report C0 and C5 separately and never select from scores. Batch-two SwiFT remains unqualified. Do not access reserved roles, download assets/checkpoints, train, implement NeuroPlatonic, modify ICME/ICML, access locked data, or push remotely.

**Next action:** finish per-run spatial/450-ROI and SwiFT input QA for DEV-1 using only the existing nine spatial assets and accepted source adaptation; reuse DEV-0 artifacts only after identity checks. Then issue a fresh exact feature-extraction/inference receipt. Keep all participant-level manifests, paths, candidate indices and arrays private. Stop if spatial identity or resource gates fail.

## Historical recovery checkpoint — MM-2T (2026-12-14)

The checkpoint below is historical; the current MM-3A checkpoint is above.

This block supersedes older “current stopping point” text below. Correct worktree is nested `eeg-fmri/.work/acmmm-mm11`, branch `codex/acmmm-mm11`, current pre-documentation commit `487581777609fbbf5e5c6dc2b96a9e64df45ecc0`. MM-2T is **PARTIAL / timing decision B**: two source-supported indexing conventions (C0/C5) remain. The exact run’s raw volume count and CCS drop invocation are unavailable. The existing 17-file package was re-identified (17/17, 129,120,194 bytes); no new signal/checkpoint payloads, inference, paired metrics, GPU jobs or Slurm jobs occurred.

The paper reports dropping five initial volumes, while the pinned CCS entrypoint passes `numDropping=0`. Do not choose a convention using similarity or retrieval. The proposed later sensitivity contract reports C0 (`BOLD j ↔ observed R128 j`) and C5 (`BOLD j ↔ observed R128 j+5`, observed events only), excludes unmatched/gap-crossing supports, and keeps physical synchronization separate from physiological delay. Existing-run support arithmetic gives no more than 13 disjoint 42-second full-SwiFT contexts; this is a technical gallery estimate, not a scientific result. See `../audits/MM_2T_VERIFICATION_REPORT.md` and `RECORDING_TIMING_CONTRACT.md`.

The public metadata-only cohort inventory supports a proposed six-person MM-3A feasibility package: existing inspected development participant + three new development participants + two reserved evaluation participants. The private exact allowlist holds 85 objects, 636,217,505 bytes, SHA-256 `b9a84567b8f4f621d7018b18ce938f3a79b7c223c65aa2837df5339dc3258a68`; do not expose participant IDs or private paths. No MM-3A authorization or transfer is active. The request is in `MM_3A_STAGE_REQUEST.md`: 2 GB transfer cap, 5 GB additional storage cap, 0.5 A6000 GPU-hours, and 8 CPU cores/4 elapsed hours. Obtain one consolidated approval and fresh receipts before transfer or signal access.

Next action: review/approve or revise the exact MM-3A request. Until approval, do not transfer additional participant data, read reserved evaluation signals, extract features, calculate paired metrics, or run GPU jobs. Preserve all ICME/ICML permissions and locked NeuroBOLT protections. MM-2G CBraMod/SwiFT independent qualifications remain as accepted; no novel NeuroPlatonic method is approved. The publication-quality expansion principle remains active for later scientifically justified and separately authorized scope.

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

## Latest checkpoint — MM-2G (2026-12-14; supersedes the MM-2F current-stage paragraph above)

The researcher authorized a separate bounded MM-2G SwiFT qualification; that stage is now complete and its authorization has expired. The authorized implementation revision was `39f9c4ae3b6b4084bf7c5f3784c722a0831c6bb5`, branch `codex/acmmm-mm11`; no remote push. The scoped MM-2G audit/planning documentation commit is `a431fee` (`Record verified SwiFT fMRI qualification`). The MM-2G implementation, source/checkpoint, input, inference and output identities are captured in fresh private receipts. Public result: `../audits/MM_2G_VERIFICATION_REPORT.md`.

**Result:** one batch-one frozen forward using pinned official SwiFT source and exact contrastive checkpoint passed strict load, tensorwise backbone equality, finite/nonconstant output, and same-input repeatability. Output is `[1,288,2,2,2,20]` float32. It is a documented 3-mm-to-2-mm spatial/input adaptation, not exact native preprocessing. The model has full attention over its 20-frame temporal context. A batch-two comparison failed the frozen numerical tolerance and is unqualified; do not widen the tolerance or use batch two. PyTorch 2.12.1 was used instead of upstream's 2.0.1; no independent golden output fixture was available. CBraMod remains a prior, frozen, input-adapted EEG result. Together these are independent modality qualifications only.

**Gate B remains BLOCKED** by unknown run-specific dummy-volume/time-origin convention. Do not perform paired similarity, retrieval, alignment, lag optimization, training, or final evaluation. No further signals, assets, or checkpoints are authorized. All five locked NeuroBOLT participants and ICME/ICML protections remain unchanged.

Resource totals for MM-2G: 54,309,305 new bytes (one checkpoint and two minimal pinned dependency wheels), 279,333,758-byte private workspace, 218 aggregate CPU job seconds, 150 Slurm elapsed A6000 allocation seconds (0.0417 GPU-hours), conservative receipt cap accounting of 0.2764/0.5 GPU-hours, and zero new signal bytes. The single inspected participant is development-only, not independent confirmation.

**Exact next proposed package:** MM-2T, a bounded timing-provenance resolution using existing private evidence and authoritative NATVIEW/CCS source or provider clarification. First establish a fresh scope/receipt before reading the existing signals or communicating externally. If timing is resolved, submit a separate paired-experiment proposal with frozen preprocessing and candidate construction. For publication-quality claims, expand participants, data, backbones and functional/multimedia outcomes only when verified findings identify the scientific/reviewer need; estimate cost and request bounded approval. Early resource budgets do not cap the final ACM MM evidence.


## Current checkpoint — MM-3A authorization (2026-12-14)

Researcher approved MM-3A. The exact manifest is unchanged: 85 objects, 636,217,505 bytes, SHA-256 `b9a84567b8f4f621d7018b18ce938f3a79b7c223c65aa2837df5339dc3258a68`. Initial operational subset: 51 development objects (382,041,187 bytes); do not acquire or inspect reserved evaluation payloads before development protocol/cache freeze and progression gate. Current worktree is `.work/acmmm-mm11`, branch `codex/acmmm-mm11`, pre-scope-commit HEAD `9a96da7373351009a148ff25f13dc2016183804c`. MM-2T remains PARTIAL / Decision B. Report C0 and C5 separately; do not call either verified synchronization. MM-3A limits: 2,000,000,000 transfer bytes, 5,000,000,000 working-storage bytes, 0.5 A6000 GPU-hours, 8 CPU cores/4 elapsed hours/32 CPU-core-hours. No new model/checkpoint, dataset, training, method implementation, locked data, or ICME/ICML changes. Generate fresh receipts before transfer or any signal access; check current resource account before jobs.
