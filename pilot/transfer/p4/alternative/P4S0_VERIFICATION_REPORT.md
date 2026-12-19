# P4-S0 — Verification Report

Status: **P4-S0 verification complete; metadata/source-only static/source/
manifest/link/privacy/authorization checks performed on the P4-S0 deliverables
and public-safe repository changes. No dataset payload was acquired or opened;
no experiment, extraction, fitting or outcome scoring occurred. Scientific
decision: NO-GO; STOP after P4-S0.** This report was verified against the
official/provider sources and read-only committed ACM MM docs listed in
[P4S0_SOURCE_MAP.md](P4S0_SOURCE_MAP.md); it records checks, findings and the
precise limits of what metadata can establish.

## 1. Starting state and authorization boundary

- **Starting verified HEAD/branch:** `codex/t0-transfer` at R0 commit
  `a0faa51a2303009bf512be8d457e079b0d68ecbd`; local HEAD equaled
  `origin/codex/t0-transfer` and draft PR #3 head before edits. Worktree clean
  at start (only intended P4-S0 docs/registry changes after work).
- **ACM MM read-only baseline:** branch `codex/acmmm-mm11` committed HEAD
  `8e389b131a54d1b996174d75cfb52b0702a81b1f`. Only committed git objects were
  inspected read-only (`git grep`/`git show`); no ACM worktree file was edited
  or opened, no private ACM data/cache/outcome/sealed manifest was inspected,
  and no uncommitted ACM worktree changes were relied on.
- **Authorization:** P4-S0 was explicitly authorized for metadata/source
  qualification only (updated in `CURRENT_STAGE.md` before inspection, with
  tiered startup-reading/explicit-transition clarification in `AGENTS.md`).
  No dataset acquisition/download (including no "dry-run" downloader), no raw
  signal/BOLD/derivative TSV opening, no GPU/Slurm job, no feature/target
  extraction, role assignment, fitting, outcome scoring, new checkpoints,
  NeuroBOLT development/locked access, ACM MM modification, shared-environment
  change or active-job interference occurred. P4-B1/P4-R receipts, NATVIEW
  verdict and R0-preserved artifacts were not modified.

## 2. Source and manifest verification (independent recomputation)

| Check | Method / evidence | Result |
|---|---|---|
| ds006040 pinned identity/version | OpenNeuro GraphQL snapshot query and pinned GitHub tree; root docs fetched at commit `70db5b19189043462a46772e814d70d252e8844d` | **VERIFIED:** tag 1.0.2, commit matches, DOI `10.18112/openneuro.ds006040.v1.0.2`, CC0, 28 released participant dirs; one recruited ID absent. |
| Provider manifest accounting | Recomputed directly from saved metadata-only GraphQL response (no payload): counts, unique names, size sums, per-class breakdown; local metadata response SHA-256 `221c5efc…15b9df` | **VERIFIED / FLAGGED:** 24,942 records, 24,929 unique filenames, 13 duplicate records (all non-rest DWI outputs); per-record size sum **729,766,797,903 B** vs snapshot-level declared **185,217,929,633 B** (does not reconcile; treated as unreliable). Rest subset 2,072 files / 125,345,344,631 B. |
| Provider object HEAD checks | HEAD-only HTTP requests to five versioned provider objects (root README, raw rest BOLD JSON, derivative `EOON` qrsrm EEG `.set`/`.fdt`, derivative MNI preproc BOLD); no body requested | **VERIFIED:** all HTTP 200; `Content-Length` equal to manifest sizes (698, 2,860, 16,500,056, 502,579,200, 56,139,167 B). ETags treated as metadata only, not cryptographic checksums. |
| Rest metadata consistency | All rest JSON metadata sidecars inspected in memory (raw EEG 112, raw BOLD 56, derivative EEG 168, derivative preproc/brain-mask/confounds metadata pairs); no signal/NIfTI/TSV payload | **VERIFIED:** consistent sidecar values `5000 Hz`, `EEGChannelCount=63`, `ECGChannelCount=1`, `EEGReference=FCz`, `PowerLineFrequency=60`, raw/deriv `TR=2.0`, `EchoTime=0.025`, `SliceThickness=3.5`, derivative `SliceTimingCorrected=True`, `StartTime=0.965/0.966`, `DelayTime≈0.0175–0.0225`, `SkullStripped=False`. No rest `channels.tsv`, `events.tsv`, `scans.tsv` or `participants.tsv` exists. |
| Source inconsistencies | Independent inspection of pinned official README/paper/repo/manifests | **VERIFIED as recorded:** paper table 61 cortical electrodes vs methods/README/sidecars 63 cortical (+1 ECG); paper "every 4 seconds" trigger text vs TR 2.0 s; paper/README 360 s rest vs README 190 TR=380 s; paper different QC subsets (26/21/19) and README 7 present-subject exclusions; provider manifest sum mismatch; ds003768 sidecar 250 Hz/30 EEG+EOG+ECG vs README 5000 Hz/32-channel and no derivatives dir. |
| Technical eligibility from metadata | Cross-check classification against all inspected records | **VERIFIED as `UNKNOWN`:** rest 19-channel montage/order, units/finite signal, rest trigger↔volume parity, dummy-volume provenance, strict timing/residual, preprocessing edges, ≥120 contiguous valid frames, BOLD geometry/affine/mask/finite values/DiFuMo-64 coverage. Exact B1440/N3 **FAILED** arithmetically (480×2.0 s=960 s vs nominal 360–380 s). No eligibility PASS claimed. |
| ds003768 bounded comparison | Pinned snapshot 1.0.13 commit `a3b1ccbc…` tree/docs/sidecars only; no acquisition | **VERIFIED bounded:** 33 participants, 66 rest EEG/BOLD triplets, 189 sleep recordings, no derivatives dir, TR 2.1 s sidecar rest recording 600 s; 250 vs 5000 Hz README conflict; not a drop-in alternative and not selected. |
| Official source/checkpoint lineage | Pinned MoonBrainLab repo HEAD `1f751e0…` files, official paper DOI/PMCID, inherited P4-A/P4-R pinned NeuroBOLT/CBraMod/LaBraM references | **VERIFIED:** `fMRIb_preprocessing_EEG_fMRI_data_insert_TR.m` implements FASTR gradient/QRS/median PAS/ECG exclusion; `run_fmriprep.sh` uses fMRIPrep-23.0.1; paper reports 0.5–100 Hz etc.; no model training/load/extraction. |

## 3. Cross-project exposure and authorization verification

| Check | Evidence / limitation | Result |
|---|---|---|
| Read-only ACM MM committed audit | `git grep`/`git show` on committed objects at `8e389b1…` only; committed docs list 8 development + 8 prospective qualification ds006040 active-task participants and 12 sealed; private caches/outcomes/sealed manifests not opened | **VERIFIED:** prior exposure of **16/28** participants established in committed documentation; remaining **12** recorded sealed/unavailable. Rest-file exposure beyond committed docs **UNKNOWN**; no exposed participant claimed untouched. |
| Minimum gate consequence | ≥20 eligible / ≥10 untouched evaluation required; exposed 16 fail untouched claim, sealed 12 require separate authorization/fresh audit and their eligibility is unknown | **FAILED under current authorization:** no authorized verified ≥20 eligible / ≥10 untouched evaluation pool; independence gate cannot be met now. |
| ACM MM scope/worktree isolation | Read-only scope check against `docs/CROSS_PROJECT_BOUNDARY.md`; no writes/execution in ACM worktree; concurrent untouched worktree changes not relied upon | **VERIFIED:** no ACM file modified, no private ACM data accessed, no cross-project claim/data reuse. |
| NATVIEW/P4-B1/P4-R preservation | No edits to `pilot/transfer/p4/*`, `pilot/transfer/p4/recovery/*`, or historical receipts/configs/results; no NATVIEW rerun | **VERIFIED:** original `BLOCKED_ELIGIBILITY_GATE` and `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY` preserved; reviewer qualifications recorded without modifying receipts. |
| Repository change scope | Intended public-safe files only: 8 P4-S0 deliverables + `p4s0_verify.py` under `pilot/transfer/p4/alternative/`; `CURRENT_STAGE.md`, `AGENTS.md`, `MEMORY.md`, `pilot/transfer/TRANSFER_PROGRESS.md`, `docs/{EVIDENCE_REGISTRY,SCRIPT_REGISTRY,RESEARCH_HISTORY}.md`; no historical scripts/configs/tests/results/receipts modified; no payload files in tree | **VERIFIED by `git diff --name-status`/status before commit; no historical artifact modified.** |

## 4. Protocol compatibility and reviewer-qualification checks

- **Preserved frozen design:** `B_ext=360`, `N=3` 120 frames / `N=9` 40 frames,
  12-block `AG(2,3)` BIBD, 10 training-core + 12 evaluation target, min 20
  eligible / 10 untouched evaluation, 10 leave-one-core-out universes, 960
  unique units, primary Arm A selected-alpha, C-fixed `rho=0.01`, common-
  reference NMSE and unchanged confirmatory thresholds (`I<0`, `|I|≥0.01`,
  ≥75% negative, 95% CI upper<0); no lowering, fabrication, imputation or
  concatenation; no new checkpoints; C-fixed absolute df 3.6 at B360 vs 14.4 at
  B1440 caveat retained.
- **Explicit deviations documented:** TR 2.0 s vs 2.1 s (120 frames 240 vs
  252 s), 5000-Hz/FASTR+PAS/FCz lineage, changed standard-10–20 19-channel
  montage with fresh features and mandatory matched NeuroBOLT discovery bridge
  before external outcome scoring even with contiguous support; no target/
  feature/outcome execution in P4-S0.
- **P4-R reviewer qualifications recorded verbatim in** 
  [P4S0_PROPOSED_PROTOCOL.md](P4S0_PROPOSED_PROTOCOL.md) §6 and
  [P4S0_SCIENTIFIC_DECISION.md](P4S0_SCIENTIFIC_DECISION.md) §3: boundary
  reconstruction inconsistency does not prove physical EEG–BOLD misalignment;
  3.358-s NATVIEW-derived margin is not independent proof of complete
  resampling-edge safety; whole-recording and block-local resampling grids may
  differ; montage infeasibility applies only to the three tested candidates;
  changed montage requires matched discovery bridge even with contiguous
  support; original NATVIEW NO-GO preserved and no rerun.
- **Authorization stop:** `CURRENT_STAGE.md` records P4-S0 COMPLETE / NO-GO /
  STOP; no acquisition or experiment authorized; P4S0 scientific decision links
  the conditional minimal acquisition/protocol/resource proposals only.

## 5. Deliverable static verification evidence

Commands run on the final public-safe files before commit:

- `python3 -m py_compile pilot/transfer/p4/alternative/p4s0_verify.py` — PASS
  (exit 0).
- `python3 pilot/transfer/p4/alternative/p4s0_verify.py` — **P4-S0 VERIFY PASS**
  (standard-library static verifier; 6 checks, 8 deliverables, internal links
  resolved, allowlist/Q0/Q1 arithmetic verified, no payload-like or unexpected
  files in `alternative/`, privacy/signed-URL scan clean, `CURRENT_STAGE.md`
  stop record verified). Verifier performs no network/dataset/feature/fitting
  access.
- `git diff --check` — no whitespace errors; `git status --short` — only intended
  public-safe documentation/registry/verifier files modified/added, no private/
  payload files tracked. `.work/p4s0_meta/` metadata cache is ignored by
  `.gitignore` and not committed.
- Independent manual link/privacy review: all relative Markdown links resolve;
  no participant-level numeric identifiers, private manifests, raw signals,
  predictions, credentials, signed provider URLs or checkpoints appear in the
  P4-S0 deliverables; no dataset payload extensions exist under
  `pilot/transfer/p4/alternative/`.

## 6. Verification conclusion and residual limits

P4-S0 verification passes for **what it is authorized to establish**:
pinned-source metadata/source qualification, exact provider-manifest
accounting, bounded ds003768 comparison, read-only cross-project exposure
audit, compatibility/contract documentation, conditional minimal acquisition/
resource proposals, and a justified **NO-GO** decision with authorization stop.
It does **not** establish actual ds006040 technical eligibility, does not grant
access to/sealed ACM MM participants, does not prove physical synchronization
or misalignment, does not create an external validation result and does not
alter the preserved P4-B1/P4-R NATVIEW verdicts. Next action is to stop and
await separate explicit reviewer authorization.
