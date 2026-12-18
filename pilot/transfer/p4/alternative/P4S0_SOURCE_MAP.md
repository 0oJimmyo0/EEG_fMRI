# P4-S0 — Source Map and Provenance

Status: **metadata/source inspection only; no dataset payloads acquired.**
This map records every official/provider/read-only source consulted in P4-S0,
its pinned revision, and the public-safe facts used in the qualification and
proposal documents. Local copies of public documentation/metadata caches remain
under the ignored `.work/` area and are not committed; only hashes and aggregate
facts are recorded here.

## 1. Official data and publication sources

| Source | Pinned identity / location | Inspected material | Public-safe SHA-256 of inspected file |
|---|---|---|---|
| OpenNeuro ds006040 release | Snapshot **1.0.2**; Git commit `70db5b19189043462a46772e814d70d252e8844d`; DOI `10.18112/openneuro.ds006040.v1.0.2`; CC0 | Root `README` (698 B), `README_dataset.txt` (7,654 B), `dataset_description.json` (2,328 B), `CHANGES` (282 B), `datacite.yml` (2,504 B); provider manifest and per-step metadata | README `68d90880…ba1ba`; README_dataset `3ec595ad…258e66`; dataset_description `7728770f…a03a`; CHANGES `51ec6a0b…b299`; datacite `4f6bca5d…be62` |
| OpenNeuro ds006040 provider manifest | GraphQL snapshot `1.0.2`, 24,942 file records / 24,929 unique names; local metadata response SHA-256 `221c5efc78e78bcef0d31d03df5672a3598a2a0b0ebabe9ad7275dd10015b9df`; Git tree response `d85ba578c64f51c2f419a65a786f1be7eea103e59fd946cdd0892b31c1ef171d` | Paths, sizes, versioned object URLs; no object body requests. HEAD-style requests to five representative versioned objects returned HTTP 200 and matching `Content-Length` (root README, raw rest BOLD JSON, derivative rest `qrsrm` EEG `.set`/`.fdt`, derivative MNI preproc BOLD) | Manifest/tree hashes above (metadata only; not committed) |
| Data paper | Cha et al., *Sustained Attention Task (gradCPT) Dataset using simultaneous EEG-fMRI and DTI*, *Scientific Data* 13, 573 (2026), DOI `10.1038/s41597-026-06616-6`, PMID `41771931`, PMCID `PMC13066628` | Open-access full text (BioC JSON from NCBI/PMC; 167 passages) for participants, task timing, EEG/fMRI parameters, preprocessing narrative and quality-control statements | DOI/PMCID/passage extraction; no local PDF committed |
| MoonBrainLab preprocessing/code repository | `https://github.com/MoonBrainLab/GradCPT-Simultaneous-EEG-fMRI-DTI-Data`, default branch HEAD `1f751e0d1a0154bf64a5951156a49a78453028d6` | `README.md` (1,905 B), `scripts/eeg/fMRIb_preprocessing_EEG_fMRI_data_insert_TR.m` (6,417 B), `scripts/fmri/run_fmriprep.sh` (675 B), `scripts/fmri/gradCPT fMRI Preprocessing Pipeline` (1,123 B), task script `experiement_code folder/ CPT_withinSubject1_v2.m` (42,983 B) | README `e12f6708…7254b`; EEG script `6bd2dead…c4290`; fMRIPrep script `ef6dd967…46c6`; pipeline note `667b0b1d…6d819`; task script `fb7aab2e…84bd` |
| Official NeuroBOLT target extractor | `soupeeli/NeuroBOLT` commit `b51b966516a9b0c0a87e6ee6a7b997101a443394` (retained from P4-A source map) | `making_difumo.py`: nilearn DiFuMo-64 2-mm maps, `NiftiMapsMasker(detrend=True, standardize=True, standardize_confounds=True)`, motion confounds, global-signal columns dropped | Pinned reference inherited from `pilot/transfer/p4/P4_SOURCE_MAP.md`; no new payload |
| Official model checkpoints/source | CBraMod `b9e961003214326972c567eff390e75b0287e32a` checkpoint `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`; LaBraM `c431221e6cfd23dbfa9950e0180682fb322b0548` checkpoint `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c` | P4-R official channel-semantics findings; no model load/forward/extraction in P4-S0 | Inherited from `pilot/transfer/p4/P4B_SOURCE_AUDIT.md` / `P4R_SOURCE_MAP.md` |

## 2. Pinned metadata inspected for ds006040

- **All rest JSON sidecars inspected in memory only** from the pinned commit:
  raw rest `_eeg.json` (112 files: four EEG conditions ×28 participants), raw
  rest `_bold.json` (56 files: EO/EC ×28), derivative rest `_eeg.json` (168
  files), derivative `desc-preproc_bold.json`, brain-mask JSON and confounds
  JSON metadata. No `.fdt`, `.set`, `.nii.gz`, confounds `.tsv` or demographic
  table body was downloaded or opened.
- **Aggregate results:** all 112 raw rest EEG JSONs report `5000` Hz, 63 EEG +
  1 ECG, `FCz`, 60 Hz, `SoftwareFilters=n/a`; all 56 raw rest BOLD JSONs report
  `RepetitionTime=2.0`, `EchoTime=0.025`, `SliceThickness=3.5`,
  `MagneticFieldStrength=3`, `AcquisitionMatrixPE=64`; all derivative EEG JSONs
  duplicate raw sidecars; derivative preproc BOLD JSONs report `TR=2.0`,
  `SliceTimingCorrected=True`, `StartTime=0.965/0.966`, `DelayTime≈0.0175–0.0225`,
  `SkullStripped=False`.
- **No rest `channels.tsv`, `events.tsv`, `scans.tsv` or `participants.tsv`** is
  present in the provider manifest for any of the 28 participants.
- `README_dataset.txt` trigger table lists only checkerboard and gradCPT
  triggers. Paper text reports a "4 seconds" TR trigger statement conflicting
  with TR=2.0 s; paper equipment table lists 61 cortical electrodes while
  methods/README/sidecars list 63 EEG channels (+1 ECG). These are recorded
  source inconsistencies, not resolved by metadata alone.

## 3. Bounded ds003768 comparison source

- Pinned snapshot **1.0.13**, commit `a3b1ccbc491ab764618bda8611311eb710ebbe38`,
  DOI `10.18112/openneuro.ds003768.v1.0.13`, CC0.
- Tree manifest local metadata hash `216491913a5693e8b0ac0b04f83f4c600c2497f33b3ec29f3b285053eca61af3`
  (1,980 entries; no `derivatives/` directory). Root `README` hash
  `2096932f…3e016`, `dataset_description.json` hash `272c3136…8754`, `CHANGES`
  hash `05a1163d…2eba`.
- Counts: 33 participants; 66 rest EEG `.vhdr/.vmrk/.eeg` triplets (2 per
  participant) and 66 rest BOLD files; 189 sleep EEG/BOLD recordings across 31
  participants; sleep-stage TSVs under `sourcedata/`; no processed derivatives.
- `task-rest_eeg.json` reports 250 Hz, 30 EEG +1 EOG +1 ECG, `RecordingDuration=600`
  s, FCz; README instead describes 5000 Hz/32-channel acquisition. This
  unresolved inconsistency is one reason ds003768 is bounded metadata context
  only, not a drop-in alternative.

## 4. Read-only ACM MM documentation consulted for exposure audit

Committed branch `codex/acmmm-mm11` HEAD
`8e389b131a54d1b996174d75cfb52b0702a81b1f` was inspected read-only via
`git show`/`git grep` on committed objects only. No ACM worktree file, private
cache, outcome, uncommitted change or sealed manifest was accessed or modified.

| Committed path at `8e389b1…` | Relevant public-safe facts used |
|---|---|
| `acmmm/audits/MM_5BO_EXECUTION_REPORT.md` | ds006040 v1.0.2 pinned reference; 2 development participants active-task GRAD/IMGRAD pilot; 26 participants described as untouched at that stage |
| `acmmm/audits/MM_5C_EXECUTION_REPORT.md` | 8 development participants total active-task GRAD/IMGRAD; 20 participants described untouched at that stage |
| `acmmm/audits/MM_5D_PROSPECTIVE_PROTOCOL_FREEZE.md` | 8 dev → 8 qualification participants active-task; 12 participants explicitly recorded as sealed/untouched |
| `acmmm/audits/MM_5D_EXECUTION_REPORT.md` | 8 additional qualification participants active-task; one GRAD run excluded for `n_tp=188 != 190`; remaining 12 recorded sealed |
| `acmmm/audits/NC_0_EXECUTION_REPORT.md`, `NC_0_IMPLEMENTATION_FIDELITY_AUDIT.md` | Reuse of existing 8 development participants' active-task behavioral/EEG derivatives; no new participant exposure |
| `acmmm/planning/DATASET_REGISTRY.md`, `DECISION_LOG.md` (D-070/D-071/D-081), `DATA_STORAGE_LEDGER.md`, `HANDOFF.md`, `PROGRESS_TRACKER.md` | Consolidated exposure/receipt facts: 16 acquired/exposed active-task participants, 12 recorded sealed; all 28 nominal release participants |
| `MEMORY.md`, `ROOT` scope docs referenced by `docs/CROSS_PROJECT_BOUNDARY.md` | ACM current scope is independent TIL track; no ICME evidence transfer, no permission to open reserved/sealed data |

No ACM private subject-level manifest, raw/derivative array, feature cache,
prediction, outcome or sealed split was opened. Public-safe aggregate exposure
and required authorization consequences are recorded in
[P4S0_INDEPENDENCE_AUDIT.md](P4S0_INDEPENDENCE_AUDIT.md).

## 5. Inherited verified contracts (not re-executed)

- P4-A/P4-B1/P4-R frozen design and contract sources remain authoritative for
  the central representation × allocation question:
  [P4_PROPOSED_PROTOCOL.md](../P4_PROPOSED_PROTOCOL.md),
  [P4_STATISTICAL_ANALYSIS_PLAN.md](../P4_STATISTICAL_ANALYSIS_PLAN.md),
  [P4B_CONFIG.json](../P4B_CONFIG.json),
  [P4R_PROPOSED_PROTOCOL.md](../recovery/P4R_PROPOSED_PROTOCOL.md),
  [P4R_SOURCE_MAP.md](../recovery/P4R_SOURCE_MAP.md),
  [P4R_MONTAGE_FEASIBILITY.md](../recovery/P4R_MONTAGE_FEASIBILITY.md),
  [P4R_TEMPORAL_SUPPORT_FEASIBILITY.md](../recovery/P4R_TEMPORAL_SUPPORT_FEASIBILITY.md).
- P4-R reviewer qualifications are preserved and carried forward in
  [P4S0_PROPOSED_PROTOCOL.md](P4S0_PROPOSED_PROTOCOL.md) and
  [P4S0_VERIFICATION_REPORT.md](P4S0_VERIFICATION_REPORT.md). NATVIEW's
  original P4-B1 `BLOCKED_ELIGIBILITY_GATE` and P4-R
  `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY` are preserved unchanged; no NATVIEW
  rerun or dataset acquisition occurred in P4-S0.

## 6. Privacy and scope declaration

- No dataset payloads (`.set`, `.fdt`, NIfTI, TSV data tables, EDF/BrainVision
  recordings, archives), participant-level records, raw signals, predictions,
  private manifests, credentials or checkpoints were acquired, committed or
  placed in the repository worktree.
- All network access was read-only documentation/metadata/HEAD inspection of
  public provider/official sources; exchange with ACM MM was read-only
  committed git objects. No GPU/Slurm job, training, feature/target extraction,
  role assignment, fitting or outcome scoring was performed.
- P4-S0 authorization and stop boundary are in `CURRENT_STAGE.md`; the stage
  decision is in [P4S0_SCIENTIFIC_DECISION.md](P4S0_SCIENTIFIC_DECISION.md).
