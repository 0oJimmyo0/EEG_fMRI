# A2-L L0 Preflight and Official Code-Use/License Audit Report

**Date:** 2026-12-20  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit` (base HEAD `432deae85739cdc5f1d8ba812ab110353625435a`; live HEAD and clean tracked status verified at startup)  
**Preflight Public Receipt:** `acmmm/paper_a/receipts/A2L_L0_PREFLIGHT_BLOCKED_RECEIPT.json` SHA-256 `d8468eec6b70533f2cdfdb2e8c6e184078d4e435c366eba25feed32124500242`  
**Private Preflight Receipt:** `acmmm-data/paper_a-a2l/preflight_v1/a2l_l0_license_preflight_private_v1.json` SHA-256 `55069683372960efa2a196cff44a665c6916045a9ebb327607afb85d66eb57c7`; private scope preflight SHA-256 `23e51afb6ecc2a7112e48fdb723dff03ae7145e91dbab62141e2c7d89b56a606`; static preflight only.  
**Status:** **`A2L_L0_BLOCKED_UNRESOLVED_OFFICIAL_CODE_LICENSE_STOP_BEFORE_NEW_EXECUTION`**  
**Decision:** **`STOPPED_AT_L0_BEFORE_NEW_EXECUTION_DUE_TO_UNRESOLVED_OFFICIAL_CODE_LICENSE`**

## 1. L0 Gate and Scope of This Stopped Preflight

The A2-L authorization states: **"Resolve official code-use/license requirements before new execution; stop if unresolved."** The official implementation is `https://github.com/GeWu-Lab/LSMI_Estimator/tree/13e4db2e033a3721d5ea7c0e31c540b3445a5532` (pinned commit `13e4db2e033a3721d5ea7c0e31c540b3445a5532`). This A2-L run performed only a static, read-only L0 preflight/license audit of the locally pinned official repository, existing public provenance/receipts, and worktree status, and **stopped at L0 before any new official LSMI execution**. No official LSMI module was imported or executed; no code/config was modified; no pre-score freeze was issued; L1 synthetic qualification, L2 36-fit real-data grid, and L3 closeout were **not started**.

## 2. Official Repository License Audit Evidence

The locally pinned repository at `acmmm-data/til-refs/LSMI_Estimator` was verified at exact commit `13e4db2e033a3721d5ea7c0e31c540b3445a5532` with clean tracked status and all tracked file hashes recorded. Its complete tracked tree has exactly nine files:

- `README.md` (`abe6acd718ffc048673b9bb6a519caf01b019c1ab751c2fa58241cb2717a2f9b`, 5,462 B)
- `requirements.txt` (`9d0a4137e02fb61c5f240c8c62e6e4efafd8a6ba72b7590285f5cbfc7f69093c`, 68 B)
- `main_lsmi.py` (`74218e5dffc6d1978ba1d267e7eb748da94e8f11e41cc05f9a22be3a20549431`, 9,437 B)
- `entropy_estimation.py` (`c82de686a2d75a5546f1b92032edb7dbf61afe255a676252a6e6f0a8c2a3576b`, 1,820 B)
- `utils.py` (`6dd7065cce443f325637b1419e5d03d92c646c650d0ec76b72ffd13328392ad4`, 3,573 B)
- `gaussian_data.py` (`3431a08807a0d755fc9b65c26e493485a275b0c86e5e5f421aad509cbf0d3f5e`, 2,570 B)
- `cfgs/train.yaml` (`d254d1909325599bfa2e8fdfabc745b7b3e54112533d2a67c99de647825a7861`, 497 B)
- `figure/figure_1.jpg` (`3b8e539c7436f1413264ec36814f24d889ec6fc8378927a2ce9f93da8e3f83e2`, 61,380 B)
- `figure/figure_2.jpg` (`d73629f7538505325e32204e2334e41de1f88444165a3ab3bf8f89ae7b23000f`, 67,059 B)

Static audit results in the public preflight receipt:

- **No license-like file exists** in the tracked tree (`LICENSE`, `LICENCE`, `COPYING`, `NOTICE`, `COPYRIGHT`, etc.: none; tracked license-like paths `[]`).
- **No license/copyright/use-grant/terms-of-use statement was found** by case-insensitive search across all tracked text files (`license`, `licence`, `apache`, `bsd`, `gpl`, `lgpl`, `mit`, `mpl`, `creative commons`, `terms of use`, `copyright`, `all rights reserved`, `permission is hereby`): **0 matches**.
- `README.md` section headings are only title, Method, Getting Started (Requirements/Running the Demo/Data Preparation), Citation, Acknowledgement, Contact; there is **no License/Licence/Use Terms section**.
- Commit metadata for the pin is author `Theq Yang <782586256@qq.com>`, date `Thu Jun 5 18:19:39 2025 +0800`, subject `Update README.md`, empty body; no license/use grant in commit metadata.

Existing preserved public records independently agree and were hash-verified by this preflight:

- `A1Q_REFERENCE_PROVENANCE.md` SHA-256 `c9b83a8ced9f79c8311ecb9553dc6817438742e56a50cb1e7bb0c262ab7c9686`: **"No license file in clone; README/citation attributes repository to GeWu-Lab/ICML 2025 authors; license terms unresolved."**
- `A1Q_FINAL_VERIFICATION_RECEIPT.json` SHA-256 `2c889cd52075a813cb5b7f1870775d197c7c6d72b7781313a29be631d2640031` blocker: **"LSMI pinned clone has no GitHub license file; repo-attributed terms unresolved; import-only hydra decorator stub disclosed."**
- `A2P_FINAL_HANDOFF.md` SHA-256 `87127c773c7f5031dbdee4d76a13161f19ec8b0d0b36b3a7bf4b4b34f04fb4e2`: **"LSMI license/use terms unresolved (repo-attributed only; confirm before real-data application)."**

## 3. License Resolution Determination and Stop Rationale

**License resolution status:** `UNRESOLVED_NO_LICENSE_GRANT_OR_USE_TERMS_IN_PINNED_OFFICIAL_REPOSITORY_AND_NO_AUTHOR_RESEARCHER_LICENSE_RESOLUTION_SUPPLIED`.

A public GitHub repository without an explicit license file/grant does not by itself grant permission to use, copy, modify, or distribute the code; the repository attributes authorship/citation but provides no license terms. Publication/citation of the associated ICML 2025 paper is not a code license. The A2-L prompt supplies no author/copyright-holder permission, license text, or institutional legal determination resolving LSMI code-use terms, and the repository has none at the pinned commit. Existing A1-Q/A2-P records already flagged this as unresolved and required confirmation before real-data application. Therefore the L0 gate fails closed:

- `license_gate_passed = false`
- `stop_triggered = true`
- **No new LSMI code execution was performed.**
- **No pre-score freeze was issued** (the A2-P proposed grid was only acknowledged as reference: D `32/128/512`, hidden `16/64`, weight decay `0/0.01`, seeds `0/1/2`, checkpoint epochs `5/10/20/30`, maximum `36` real-data trajectories; status `ACKNOWLEDGED_REFERENCE_ONLY_NOT_FROZEN_DUE_TO_LICENSE_GATE_BLOCKER`). The no-information discriminator baseline and all L1/L2 settings were not implemented/frozen because the gate stopped at license resolution before new execution.

## 4. Non-Execution and Resource Accounting

| Item | Count / Status |
|---|---|
| Official LSMI code imports or executions | `0` |
| L0 pre-score freeze issued | `false` (withheld at license gate) |
| L1 synthetic qualification runs | `0` (not started) |
| L2 real-data training trajectories | `0` of `36` (not started) |
| L2 checkpoint forwards / assessment-role scoring | `0` / `0` |
| A1-E1A private feature files read | `0` |
| Confirmation access bytes | `0` |
| Downloads / new packages / backbone-training GPU-hours | `0` / `0` / `0.0` |
| GPU-hours (L0 preflight) | `0.0` |
| Static preflight attempts counted | `1` completed preflight audit only |
| Preflight CPU / wall | `0.050253 s` self + `0.038680 s` child (`2.47e-5` core-hours), wall `0.209587 s` |

No datasets, features, checkpoints, packages, benchmark payloads, or confirmation artifacts were read or written beyond the public-safe reports/receipts, the private static preflight/scope/attempt JSON/log under `acmmm-data/paper_a-a2l/` (`< 1 MB`, within `2 GiB` cap), and governance updates. Historical A1-E1C and A2-P receipts/artifacts were hash-verified unchanged; **Gate I remains `GATE_I_DESCRIPTIVE_SCREENING_NOT_MET`** and **Gate D `gate_d_scientifically_established=false`**.

## 5. Required Resolution Before Any A2-L Execution

Obtain and record explicit written license/use terms or permission from the LSMI Estimator authors/copyright holders (or an institutional legal determination) permitting use of the pinned official source at commit `13e4db2e033a3721d5ea7c0e31c540b3445a5532` for the planned synthetic qualification and bounded real-data research qualification. Record the resolution and evidence in public-safe provenance without storing credentials/private data, obtain fresh explicit researcher approval, and restart A2-L from a fresh L0 scope/pre-score freeze. **Do not import or execute official LSMI code, freeze/run L1 synthetic paths, train/select/score the L2 36-fit grid, or score previously exposed assessment roles until that license gate passes.**
