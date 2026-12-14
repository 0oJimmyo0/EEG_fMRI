# MM-2D verification report

**Date:** 2026-12-14
**Status:** PARTIAL — the timing sequence is reconstructed and MNI registration provenance is materially improved, but exact per-run dummy-volume lineage, template/header semantics, atlas mapping and native encoder compatibility remain unresolved. Stop before MM-2B.

## Scope, authority and repository

- Worktree: `codex/acmmm-mm11`, starting HEAD `b721d0d2e7fd2469b11d342b5256083c8cce9da7`; nested repository `eeg-fmri/.work/acmmm-mm11`.
- The additive MM-2D authorization is in `AGENTS.md`: CPU reads of only the exact previously acquired 17 NATVIEW files; zero signal/checkpoint/atlas/template acquisition; <=1 GB temporary storage; no inference, alignment, training, GPU or Slurm. No guard was altered.
- Read repository-local `source-driven-development`, `verification-before-completion`, and `systematic-debugging` skill files, plus `AGENTS.md`, `BASELINE_FIDELITY_GATE.md`, and `SELF_AUDIT_PROTOCOL.md`. Instructions were applied manually; no automatic activation or independent agent is claimed.
- Existing private receipt verified 17/17 file sizes and local SHA-256 values; total 129,120,194 bytes. Receipt and row mapping remain private (mode 0600). No signal acquisition occurred in MM-2D. A source-clone deviation concerning one SwiFT checkpoint is recorded below.
- Existing five locked NeuroBOLT participants, ICME/ICML permissions and audit gates were not accessed or modified.

## Evidence and conclusions

### Timing

The original EEGLAB `urevent` provenance contains 288 `R128` events spaced by 2.1 s, matching the 288 output BOLD volumes ordinally. 286 events are linked to samples in the processed EEG; two fall inside removed EEG intervals (ordinal 0 and 201). For 1,906 retained event links, restoring preceding EEGLAB boundary durations reconstructs original event time with maximum floating-point residual 1.14e-13 s. This establishes a reproducible original-time map for retained samples and a source-consistent retained-volume sequence.

The NATVIEW paper reports five initial fMRI volumes discarded, and the CCS preprocessing script accepts `ndvols` and drops that number. The approved run files do not include its exact invocation/log or per-volume onset schedule. Thus run-specific dummy-volume handling is **not verified**. Do not subtract five from the 288 marker sequence that matches the 288 retained volumes. Scanner synchronization and physiological delay remain separate; no lag was estimated/applied.

Ten removed EEG intervals total 18.12 s. The longest continuous segment is 358.168 s, correcting the earlier 356.86-s value. Actual private mapping arithmetic, requiring each entire volume-bin context to remain inside one continuous EEG interval, yields:

- Brain-JEPA 160-frame, 336-s-bin context: 11 valid starts, at most one disjoint context.
- SwiFT 20-frame, 42-s-bin context: 226 valid starts, at most 13 disjoint contexts across all separate intervals (eight within the longest interval).

These are metadata-derived upper bounds before filtering, resampling, edge, lag or other protocol margins. The 13 SwiFT windows are clustered within one participant/run, not independent participant evidence.

### Spatial provenance

The actual volume is 61×73×61×288 float32, 3-mm voxels, TR 2.1 s, all 78,230,304 values finite. qform and sform matrices match, but both codes are 1 (scanner-anatomical). The exact derivative suffix is `.mni152.3mm.nii.gz`; pinned official NATVIEW CCS code at `a7ac63d526e13817e1031e8a910cc58b46a18ae7` uses `MNI152_T1_${res_std}mm.nii.gz` as `applywarp` reference and emits `.mni152.${res_std}mm` output. This supports MNI152 3-mm transform lineage beyond filename/dimensions alone. The exact template vintage, run-specific warp log and anatomical overlay are unavailable. Do not edit the original NIfTI header or extract atlases before exact grid/coordinate validation.

### Model contracts

- CBraMod source `b9e961003214326972c567eff390e75b0287e32a`: one-second 200-Hz patches, channel/spatial ordering matters. NATVIEW requires anti-aliased 250→200-Hz conversion and one-time unit conversion (MNE volts vs provider µV). Exact checkpoint-specific channel arrangement still needs validation.
- Brain-JEPA source `b1dfa93eb331d1e70476446b06fc8a1ac3c92345`: ordered Tian-S3-50 + Schaefer-400, 160-frame context. This run can support at most one disjoint full-context input. Atlas/reference assets and exact checkpoint license/checksum remain unverified.
- SwiFT source `0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c`: official 96³×20 volumetric pathway, source README names the contrastive HCP/ABCD/UKB checkpoint. A Git-tree object is 52,998,337 bytes; root repo license is Apache-2.0. That checkpoint blob was inadvertently fetched in a source pack and removed with its disposable clone, without opening/deserialization. NATVIEW conversion requires exact 2-mm reference, brain mask and matched normalization; no measured efficiency advantage.
- No model is native-verified. No checkpoint was opened, checked out or deserialized; no forward inference was run. One checkpoint blob was acquired as part of a clone, as documented below.

## Tests and implementation verification

New pure CPU QA helpers are in `acmmm/qa/recording_contract.py`. Synthetic tests cover explicit dummy-volume handling, missing/irregular triggers, removed EEGLAB gaps, full-frame support and cross-boundary window rejection, disjoint candidate counts, NIfTI standard-space code plus affine, and explicit units. The same tested window routine was applied to the private timeline, yielding 11 Brain-JEPA starts/1 disjoint context and 226 SwiFT starts/13 disjoint contexts. Fresh command:

```text
python3 -m unittest acmmm.tests.test_recording_contract -v
Ran 11 tests — OK
```

Failure/debug log:

1. Initial trigger-mapping synthetic test failed because the mapper returned trigger ordinal 0 after dropping the five explicitly declared dummy triggers. Root cause was an index offset applied to the mapped retained sequence. The helper was corrected to preserve the retained volume index while recording the original trigger index; the regression test now verifies both.
2. A private timeline equality assertion used bit-exact floating-point zero and failed with residual 1.1368683772161603e-13 s. The root cause was floating-point arithmetic, not an event mismatch; verification uses a declared 1e-9-s comparison and records the actual residual.
3. One read-only private JSON query used a mistyped storage directory and failed before opening a file. Correct path was used; no file/data changed.
4. The new candidate-window test initially expected windows from onset span alone and failed because the contract correctly includes a full TR bin for the last frame. The fixture expectation was corrected; the implementation and full-support boundary rule were retained. All 11 tests then passed.

The prior MNE event-table discrepancy is resolved by inspecting the approved EEGLAB `urevent` fields; this did not create signal continuity across removed boundaries. No large dependency was installed. NIfTI metadata was read using existing CPU tools; no extra reference data were fetched.

## Residual blockers and next action

1. Run-specific preprocessing record for `ndvols` and scanner dummy-volume relationship is absent. Accept the source-consistent ordinal sequence for a future single forward only after an explicit protocol decision, or obtain an exact provider record if available through public metadata.
2. Exact MNI template vintage and NIfTI header semantic correction/QA require approved exact reference metadata and potentially a reference product; none was acquired.
3. Brain-JEPA needs exact ordered 450-region atlas/gradient construction; a Schaefer network summary is not a substitute. Checkpoint file metadata identify a public author Drive artifact, but license/checksum need direct authoritative verification before acquisition.
4. CBraMod checkpoint montage contract must be reconciled with the 60-channel acquisition. Public HF metadata lists the checkpoint, SHA-256 and Apache-2.0, but the artifact was not acquired.
5. SwiFT provides more short-context candidates in principle but requires a larger unverified spatial conversion; it is not selected as the default anchor.

Recommendation: **decision C** — keep this recording; before MM-2B, authorize a narrow public-metadata and exact atlas/template allowlist check, settle the source-consistent event-map uncertainty, then submit a separate two-forward request. If the model's required spatial/channel contract cannot be verified, revise the encoder pair rather than forcing a conversion. A later retrieval/claim test needs more than this one technical-development participant and may justify evidence-driven expansion after a promising verified milestone.

## Scope and resource audit

### Checkpoint source-clone deviation

A no-checkout clone of official SwiFT source unexpectedly contained the repository's `pretrained_models/contrastive_pretrained.ckpt` Git blob in its local pack. The tree records a 52,998,337-byte blob. The checkpoint was not checked out, opened, hashed as a file, or deserialized. After detecting it, the disposable `/tmp` clone was removed; the shell verified that the exact directory was a temporary clone of the official remote before removal. The exact compressed pack transfer bytes attributable to the checkpoint cannot be recovered from the clone's aggregate pack. No other model artifact was acquired. This breached MM-2D's zero-checkpoint-acquisition limit and is why the stage status is PARTIAL even though the payload copy was removed. Do not repeat ordinary full Git clones of repositories that track model assets; use a blob-filtered/source-only route and verify the filter before clone.

| Resource/action | MM-2D use |
|---|---:|
| Additional neural-signal bytes | 0 |
| Checkpoint artifact | 52,998,337-byte Git blob was fetched in a source pack; no checkout/load; temporary clone removed; compressed transferred bytes unknown |
| Atlas/template/transform payload bytes | 0 |
| GPU-hours | 0 |
| Slurm jobs | 0 |
| Model inference/training/alignment | None |
| Temporary public source clones | NATVIEW ~40 MB retained; SwiFT ~93 MB removed; peak combined footprint ~133 MB, under 1-GB cap |
| New private timeline artifact | ~90 KB, mode 0600 |
| Push / ICME / ICML changes | None |

Historical MM-2A.2 acquisition remains 129,120,194 bytes and is not counted as MM-2D acquisition. The 1-GB temporary ceiling was respected.
