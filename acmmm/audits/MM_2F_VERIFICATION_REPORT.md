# MM-2F independent fMRI spatial qualification and inference gate

**Final status: PARTIAL.** CPU spatial qualification and ordered ROI extraction are VERIFIED under the scoped MM-2F authorization. Independent Brain-JEPA model inference is BLOCKED. Synchronized EEG–fMRI evaluation remains BLOCKED. This report does not claim a model representation or a cross-modal result.

## 1. Repository, authorization and preserved boundaries

- Correct repository root: nested `eeg-fmri`; worktree: `.work/acmmm-mm11`; branch `codex/acmmm-mm11`; latest implementation revision verified before documentation changes: `9b3bae137c33541838ffcf2f3250f22e16c3a7b3`.
- The MM-2F scope is the additive repository-owner/researcher authorization in `AGENTS.md`: only the previously acquired 17-file NATVIEW run, the exact nine public spatial assets, CPU spatial QA/ROI extraction and conditional single-model work. The private fresh receipt binds the current code revision, the pre-existing data identity, nine asset identities, operation and zero-GPU budget. Checkpoint and gradient mapping are explicitly false/not authorized in that receipt.
- No policy guard, ICME or ICML permission, baseline-fidelity rule or locked-data restriction was changed. The five locked NeuroBOLT participants remained inaccessible. No remote push occurred.
- The three required local skills were reread and manually applied: source-driven-development, verification-before-completion and systematic-debugging. Automatic activation is not claimed.
- Site shell initialization emits an ACCRE Lmod `check_vm` error in this login context. It was not bypassed. The approved CPU `batch` jobs used the previously validated private toolchain, and no shared environment or Lmod file was changed.

## 2. Actual assets and storage

- The exact nine-object public spatial allowlist was acquired, totaling **242,634,642 bytes**. Each object passed expected-size and local SHA-256 comparison against the private transfer receipt. Provider identities remain the manifest's Git blob SHA-1 or S3 ETag/MD5; those are not represented as provider-authenticated SHA-256 signatures.
- The old 17-file NATVIEW package was read under this scope and verified from its existing private identity receipt; **zero additional participant signal bytes** were transferred. No additional run, dataset, stimulus, model checkpoint or gradient map was acquired.
- Private asset directory permissions and derived ROI/metadata/receipt files were mode `0700`/`0600` as appropriate. The identity-bearing manifests, signal mappings and arrays remain outside Git.
- Final `du -sh` measured about 1.3 GB for `mm2f-work` and 290 MB for the separate spatial-asset directory including its private transfer receipt (about 1.59 GB combined), below the 10,000,000,000-byte working-storage cap. The sum of the nine downloaded source payloads is exactly 242,634,642 bytes, below the 2,000,000,000-byte transfer ceiling.
- The frozen machine-readable asset JSON was not rewritten because its exact digest is bound to the private acquisition receipt. The companion Markdown and this report record that acquisition and verification completed.

## 3. Source-space and target-space qualification

The source BOLD is a continuous float32 4-D NIfTI, shape `61×73×61×288`, 3-mm voxel spacing, TR approximately 2.1 seconds, LAS orientation, all stored values finite, and matching qform/sform affine matrices. Both qform and sform coordinate codes are scanner-anatomical. The actual grid and affine match the pinned CCS `MNI152_T1_3mm.nii.gz` reference exactly. The pinned NATVIEW/CCS volume preprocessing source uses that MNI152 reference in its standard-space `applywarp` path and names products `.mni152.${res_std}mm`. This is source-derived spatial provenance, not a per-run warp log.

The independent TemplateFlow NLin6 reference was checked; its `res-03` entity is a resolution index and the file's actual spacing is 0.5 mm, so it was not misused as a 3-mm grid. The approved NLin6→NLin2009cAsym transform was applied to the BOLD time series with time-axis handling and to Schaefer labels with `genericLabel`. Tian S3 was already on the target grid. The original NIfTI header was not edited. Mean BOLD coverage was visually inspected over the NLin2009cAsym target anatomy and had plausible gross brain coverage. This does not prove subject-specific registration or recover the original warp; that limitation remains explicit.

Post-acquisition source review found a descriptive error in the frozen machine-readable manifest: A2's `purpose` called `res-03` a 3-mm file, whereas its inspected header is 0.5 mm. It was used only for identity comparison and not as a 3-mm processing grid. The JSON was left unchanged because its exact hash is bound to the private acquisition receipt; the public Markdown asset manifest now records the erratum and explicitly prohibits reuse without a corrected new revision. This metadata error did not change the acquired allowlist or the actual processing grids.

## 4. ROI extraction and independent verification

- Official source order: Tian S3 subcortex 1–50 followed by Schaefer-400 17-network cortex 1–400. Source issue #15 confirms subcortical rows first; ordered public label tables verified the numeric parcel names.
- Target-space brain mask applied. All 50 Tian and 400 Schaefer labels have nonempty in-mask support. Tian parcel counts ranged 42–364; Schaefer counts 55–1,038 before mask intersection. Every parcel remained nonempty after masking.
- The atlas maps overlap at **149 target voxels** (16 Schaefer and 14 Tian labels affected). Those voxels were retained independently in each atlas's parcel membership rather than arbitrarily reassigned. This is a declared spatial extraction adaptation.
- The saved private output is `[450,288]`, float32, all finite and all 450 ROI rows nonconstant; BOLD's 288-volume axis and TR were preserved. No original Brain-JEPA normalization or temporal resampling was applied.
- A separate CPU replay matched the stored float32 matrix exactly after serialization (`float32_exact_equal=True`); the pre-cast float64 maximum absolute difference was about `1.11×10⁻⁵`, with pre-cast RMSE about `1.05×10⁻⁶`. This verifies the implementation/artifact path, not the underlying scientific appropriateness of the checkpoint's missing normalization.
- Visual target-space overlay: mean BOLD contour and reference anatomy show plausible gross overlap and coverage. No original header was changed, and visual QA is not represented as a quantitative registration test.

## 5. Brain-JEPA use and inference gate

The author repository at `b1dfa93eb331d1e70476446b06fc8a1ac3c92345` has no declared license. Current public [issue #18](https://github.com/Eric-LRL/Brain-JEPA/issues/18) remains open without a maintainer answer to the posted question about academic use and the normalization statistics. The exact author checkpoint, `jepa-ep300.pth.tar` (Meta-listed Drive object, 1,513,861,285 bytes), has no provider-authenticated cryptographic digest documented by the loader. The 450×30 gradient mapping is also from the source repo without verified use terms. Neither file was downloaded, and no serialized checkpoint was deserialized.

The pinned Meta loader uses `torch.load(..., weights_only=True)`, checks exact expected byte size, loads the target encoder and validates missing/unexpected keys. Those controls do not establish rights or cryptographic provider identity. Meta's model documentation says its authors' downstream recipe needs population robust-scaling stats, recording-wide z-scoring and resampling to 0.4535147 Hz; those original stats were not among the authorized assets and are unavailable. Its separate NeuralBench per-run detrend/z-score at 1 Hz is an adaptation.

**Result:** no Brain-JEPA import, checkpoint load, forward pass, output tensor, memory profile or runtime was produced. Do not infer numerical results. Smallest dependency to clear: author-confirmed use terms for both checkpoint and gradient file, authoritative checkpoint identity/integrity information, and the exact original normalization statistics and use terms. If original statistics are unavailable, a substitute normalization requires a separately reviewed and authorized adaptation contract before inference.

## 6. Temporal and synchronized evaluation gate

At NATVIEW TR 2.1 s, 160 BOLD frames represent 336 s of frame-bin support (333.9 s between first and last frame onset). The 288-volume run can support one fMRI-only 160-frame context, not two disjoint original-context candidates. Meta's variable-length adapter permits shorter inputs, pads to a 16-frame multiple and emits ROI-major tokens, but all tokens retain context-wide model dependencies; shorter contexts are adaptation, not local instantaneous representations. No context comparison was executed.

The source-consistent ordinal relationship of 288 original scanner events to 288 retained BOLD volumes remains conditional because run-specific initial dummy-volume removal is unresolved. No EEG/fMRI similarity, retrieval, alignment or physiological lag search was performed.

## 7. Verification commands and debugging record

- Fresh `git status --short --branch` and `git diff --check` run before report/documentation update; worktree was clean at the verified source revision.
- `python -m unittest acmmm.tests.test_mm2f_roi acmmm.tests.test_mm2f_assets -v`: 12 tests passed in the existing private ANTs environment.
- `python -m unittest acmmm.tests.test_mm2f_nifti -v`: 5 tests passed in the existing private nibabel environment.
- Independent asset verification: all nine manifest-ID-prefixed local files matched their expected sizes and private SHA-256 receipt.
- Private ROI verification: output hash matched metadata; metadata receipt digest matched the current private scope receipt; restrictive file modes confirmed.
- Two initial auxiliary asset checks failed due to checker assumptions: the first expected a filename field absent from the receipt schema; the second mapped raw source basenames instead of the downloader's ID-prefixed local names. After inspecting both manifest and receipt schemas, the corrected per-ID check passed all nine. The default shell Python lacked `pytest` and `nibabel`; the proper already-existing private environments and standard-library `unittest` were used instead. No dependency was installed in response to those tooling errors.
- Earlier extraction attempt failed on inter-atlas overlap. Root cause was overlap in the source label maps. The test and implementation were corrected to preserve both atlas memberships and apply the target mask. A later independent replay exposed float64/float32 comparison differences; verification was corrected to compare the required serialized float32 artifact exactly, and the final replay passed. These failures and the final decision are preserved in private job logs and source tests.
- No GPU or Slurm GPU job ran; CPU `batch` jobs performed the approved transform/extraction/replay. No checkpoint inference or training ran.

## 8. Final stage classification and next action

| Gate | Status |
|---|---|
| Nine public spatial assets acquired and verified | PASS |
| NATVIEW source-space spatial route | PASS WITH DOCUMENTED ADAPTATION; subject-warp limitation retained |
| Ordered 450-ROI CPU extraction / replay | PASS for implementation and artifact identity |
| Original Brain-JEPA input preprocessing fidelity | PARTIAL; original normalization unavailable |
| Brain-JEPA independent model forward | BLOCKED on terms, identity and normalization |
| Synchronized EEG–fMRI alignment | BLOCKED on dummy-volume/time origin |
| MM-2F overall | PARTIAL |

Next step is a targeted, not broad, author clarification request: rights for checkpoint and gradient mapping; provider-verifiable checkpoint digest and target-encoder identity; and original normalization-statistics location/terms. No communication has been sent. Do not repeat downloads, ROI extraction, CBraMod inference, or dataset surveys. Any later inference requires a fresh explicit stage authorization and receipt.
