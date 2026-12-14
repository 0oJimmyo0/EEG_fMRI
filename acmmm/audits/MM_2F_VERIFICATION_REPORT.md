# MM-2F verification report

**Status at preparation:** IN PROGRESS / PARTIAL. This report records the exact current gate state; it does not claim data acquisition, spatial QA, ROI extraction, or fMRI inference has occurred.

## Repository and policy

- Nested repository: `eeg-fmri/.work/acmmm-mm11`; branch `codex/acmmm-mm11`; MM-2F scope/manifest documentation commit `db0d7467dc8e4dfc81983112e0d6987aee000bf7`.
- Outer `main` and other worktrees were not modified. MM-2F adds a separate scoped authorization in `AGENTS.md`, `pilot/BASELINE_FIDELITY_GATE.md`, and `pilot/SELF_AUDIT_PROTOCOL.md`. No executable guard, ICME/ICML permission, or locked-data rule was changed.
- The three repository-local skills were read and manually applied. Automatic skill activation is not claimed.
- The earlier MM-2D receipt is expired. A fresh MM-2F receipt must bind the committed public manifest, the prior private 17-file receipt identity, current worktree revision, storage destination, exact operation and budgets before any transfer or signal read.

## Exact public source and asset checks

- Brain-JEPA pin: `b1dfa93eb331d1e70476446b06fc8a1ac3c92345`; Meta NeuralBench pin: `feb4a95409e7e3510bfc09f9be607d40a1662d40`.
- NATVIEW/CCS pin: `a7ac63d526e13817e1031e8a910cc58b46a18ae7`; the actual CCS script uses `MNI152_T1_${res_std}mm.nii.gz` as the `applywarp` reference and writes `.mni152.${res_std}mm` derivatives. This supports a standard-space lineage but does not establish the exact run warp or resolve NIfTI code semantics by itself.
- Exact nine-file spatial allowlist is `planning/MM_2F_spatial_assets.json`; total expected transfer is 242,634,642 bytes. Public Git blob sizes/identities and TemplateFlow S3 metadata were recorded in the manifest. No payload is recorded as acquired at this point.
- Brain-JEPA issue #18 remains open and asks whether academic use is permitted and requests the training normalization statistics. The original repository declares no license. Meta's code license does not grant checkpoint rights. The 450-row gradient mapping is also excluded pending source asset-use terms. Do not download or deserialize the checkpoint or gradient CSV.
- Brain-JEPA source order is Tian subcortex first, then Schaefer cortex; the maintainer's issue #15 comment confirms only the Tian-first direction. Exact integer label mapping and 450-row positional identity still require direct verification from licensed official atlas/label products.

## ACCRE and execution prerequisites

- Read-only checks ran on `gw02.vm.accre.vu`. `accre_storage` reports group storage at 24.0 TiB used, 25.5 TiB quota and 25.9 TiB hard limit. The approved project destination is private (mode 0700) and writable; filesystem capacity is not used as a substitute for group quota.
- Outbound HTTPS utilities are present. `module spider` lists ANTs 2.6.5, FSL 6.0.7.20 and nibabel 5.2.0. However, `module load ants/2.6.5` fails on the gateway while evaluating site default `StdEnvACCRE/2023.lua`: `check_vm` is undefined. No module guard was edited and no package was installed. Validate the documented toolchain through an approved CPU compute-node job; if it also fails, stop and use the ACCRE support route rather than bypassing Lmod.
- Existing Python has NumPy, SciPy, PyTorch and MNE but no nibabel, nilearn, TemplateFlow or ANTs Python package. No signal was read in MM-2F before a fresh receipt.
- A narrowly scoped exact-allowlist HTTPS acquisition utility was added for the nine public assets. Its six synthetic unit checks passed: valid exact manifest, added-ID rejection, total mismatch rejection, unapproved-host rejection, Git blob identity, and S3 content identity. `compileall` and `git diff --check` passed. The utility refuses dirty/stale revision receipts and any destination inside a registered Git worktree. It has not yet been run against a real transfer.

## Current result and next gate

No MM-2F assets, signals, checkpoints or model outputs have been downloaded or generated yet. GPU use is zero. The next operation is: finalize and validate the public-safe exact manifest; commit scoped documentation; issue the fresh private receipt anchored to the previous acquisition receipt; revalidate all nine provider identities; then acquire only the nine public assets. After that, CPU spatial QA may proceed if an approved ANTs/nibabel toolchain is available. Independent Brain-JEPA inference remains blocked by checkpoint-use terms, gradient-map terms, provider integrity, original normalization provenance and the dependent spatial/ROI checks. Synchronized Gate B remains blocked by unknown run-specific dummy-volume history.

## Verification sources

- [NATVIEW/CCS pinned processing source](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI/blob/a7ac63d526e13817e1031e8a910cc58b46a18ae7/fmri/preprocessing/ccs_bids_05_funcpreproc_vol.sh)
- [Brain-JEPA issue #18](https://github.com/Eric-LRL/Brain-JEPA/issues/18)
- [Brain-JEPA issue #15](https://github.com/Eric-LRL/Brain-JEPA/issues/15)
- [CBIG Schaefer MNI atlas documentation](https://github.com/ThomasYeoLab/CBIG/blob/634f676630929a71297852d01dd92a287103e861/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI/README.md)
- [ACCRE Python and Slurm environment guidance](https://help.accre.vanderbilt.edu/index.php?title=Python_on_the_ACCRE_cluster)
- [Python `urllib.request`](https://docs.python.org/3/library/urllib.request.html) and [`hashlib`](https://docs.python.org/3/library/hashlib.html) references for the standard-library HTTPS and digest APIs.
