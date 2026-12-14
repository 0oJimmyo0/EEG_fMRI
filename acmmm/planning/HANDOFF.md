# ACM MM handoff — NeuroPlatonic

**Updated:** 2026-12-14 after MM-2A.2. **Current stage status:** MM-2A.2 is PARTIAL overall: exact-scope acquisition and local integrity checks passed; CPU recording inspection found unresolved fMRI spatial identity and EEG-to-volume timing. Stop at this boundary. MM-2B is not authorized.

## Research objective and publication standard

Study pair-efficient alignment of independently pretrained EEG and fMRI foundation representations under physiological temporal-observability mismatch. RQ1 asks whether transferable geometry exists; RQ2 tests lag/effective-support effects; RQ3 tests predictive temporal views under limited paired supervision; RQ4 asks about participant, acquisition, backbone and functional generalization. The NeuroPlatonic architecture remains unapproved.

Use a resource-efficient development sequence, not a reduced publication standard. Begin with one qualified dataset and model pair, frozen backbones and strong conventional baselines. After every verified milestone, consider whether additional datasets, participants, conditions, backbones, calibration draws, unpaired data or functional tasks are required to support a claim or answer a reviewer concern. Name the evidence sought, estimate cost, and request bounded stage authorization. Provisional storage/GPU envelopes are not permanent caps. This principle does not expand the completed one-run permission.

## Current dataset and recording findings

NATVIEW was used for one technical-development Inscapes recording. The private selected recording identity, exact object keys, hashes, signal values, detailed timing rows, and absolute storage path are outside Git in restricted mode-600/700 records. Do not copy them into public documentation. Seventeen allowlisted objects were acquired, 129,120,194 bytes total; all exact expected lengths and local SHA-256 checks passed. Local hashes establish subsequent identity, not independent provider authenticity. No archive extraction or extra asset acquisition occurred.

CPU inspection found a readable 60-channel EEG recording sampled at 250 Hz and a readable 288-volume NIfTI BOLD product with 2.1-second TR. EEG contains boundary annotations, so its full duration is not continuously valid. R128 marker count differs from BOLD volume count; available trigger-physio sidecars are internally inconsistent and dummy-volume correspondence is unknown. Same-session/task correspondence is supported, but an exact scanner clock to volume map is not. The NIfTI spatial transform codes conflict with the MNI-labelled grid metadata. No atlas extraction, model inference, alignment or retrieval occurred.

Compatibility remains conditional/blocked:

- EEG: CBraMod is a conditional candidate after verified resampling/channel treatment and exclusion of annotated gaps. LaBraM requires its own documented filtering/rate/channel path. No checkpoint or inference was used.
- fMRI: Brain-JEPA requires a verified Schaefer-400 plus Tian-S3-50 spatial/ROI extraction and order; both transform identity and exact timing are unresolved. Its long context yields at most one full context within the longest boundary-free EEG interval, so this run cannot support a multi-candidate full-context retrieval test. BrainLM is not a drop-in temporal solution. Brain-OF/UBM remain conditional; UBM needs its native fs_LR/CIFTI pathway.
- No model is “native verified.” See `MM_2A_RECORDING_VERIFICATION.md`, `NATIVE_FMRI_MODEL_CONTRACT.md`, `NATIVE_FMRI_TEMPORAL_CONTRACT.md`, and `MODEL_DATASET_COMPATIBILITY.md`.

## Repository state and local commits

- Repository: nested `eeg-fmri`; active worktree: `.work/acmmm-mm11`; branch `codex/acmmm-mm11`.
- The MM-2A.2 documentation started from local HEAD `e08b287ae1be8bcaa5210a7494cacd23f423019b`. Confirm `git status`, branch and worktree list before continuing.
- The one-run scope amendment was additive in root `AGENTS.md`; it expired at MM-2A.2 completion. ICME/ICML protections, five locked NeuroBOLT test participants, source-fidelity rules and executable guards were not changed by this stage.
- All prior MM-0/MM-1, BrainFLORA, MM-2A and MM-2R commits remain local/unpushed. MM-2A.2 acquisition/recording documentation is committed as `ae94d11692306b0891e0330a9decb611af9d606c` (`Record NATVIEW acquisition and recording qualification`), local only and unpushed. Do not push.
- Other worktrees, main, ICME and ICML artifacts were not changed.

## Skills and verification

Read `.agents/skills/source-driven-development/SKILL.md`, `.agents/skills/verification-before-completion/SKILL.md`, `.agents/skills/systematic-debugging/SKILL.md`, and `skills-lock.json`. Instructions were applied manually; do not claim automatic activation. No independent review agent was used.

## Permissions and restrictions

Researcher confirmed NITRC/INDI registration and noncommercial academic research use. Researcher also stated there is no IRB concern; repository policy did not establish a separate supervisor approval requirement. This completed the external provider requirement for the bounded scope. The amendment authorized only the exact private 17-object allowlist for one development recording, with CPU inspection, zero GPU, no checkpoint, no model inference/training, no Slurm, no additional participant/dataset, and a 20 GB transfer/50 GB storage ceiling. The scope is now complete/expired. No further signal acquisition is authorized here.

The five locked NeuroBOLT evaluation participants and artifacts remain inaccessible. Do not modify ICME or ICML experimental permissions, audit gates, or unrelated data. No BrainFLORA F2 execution is authorized. No model checkpoint was downloaded.

## Historical risks to retain

- Random-CBraMod cache dispatch defect invalidated the historical approximately -0.030 result; corrected P0 development was approximately 0.2599.
- LaBraM tested-path source parity did not prove historical cache parity; replay exceeded tolerance.
- Prior structured masking and LeJEPA adaptations did not beat strong conventional controls; those were prediction/probe studies, not this alignment task.
- BrainFLORA beta vectors are not native continuous fMRI foundation inputs.
- The initial HTTPS transfer command omitted its URL and transferred zero bytes; this was logged privately, diagnosed, corrected, and followed by a successful exact-object GET smoke and complete verification. Do not hide this operational correction.

## Exact next task and mandatory stop

Prepare a narrow MM-2A.2 follow-up feasibility resolution for **only**: (1) authoritative spatial-transform provenance or a verified valid transformation into the Brain-JEPA atlas space, and (2) an independently supported EEG-marker-to-BOLD-volume timing map including dummy-volume handling. Use source metadata and existing acquired files; do not estimate lag by maximizing cross-modal similarity. If resolution requires additional data or products, request bounded authorization before acquisition.

Only after these issues are resolved should a separate MM-2B request propose one minimal CBraMod-or-LaBraM and Brain-JEPA native forward pass, with exact checkpoint identity, atlas construction, timing support and environment. Do not execute MM-2B without approval. Stop now: no more data, no checkpoints, no environment installation, no inference, no alignment, no training, no GPU/Slurm, no locked data, and no push.

## Progress statuses

- MM-0: PASS.
- MM-1: PARTIAL, accepted for bounded feasibility.
- MM-2A.1: PARTIAL; actual recording opened, but native model/data pathways remain unresolved.
- MM-2R: repository scope and provider access condition resolved for the one-run stage.
- MM-2A.2: PARTIAL overall; acquisition PASS, recording/timing/native-fMRI qualification incomplete.
- MM-2B onward: NOT STARTED / NOT AUTHORIZED.
