# CMJ-0P Independent Verification Report

**Stage:** CMJ-0P technical preparation and implementation-fidelity audit  
**Verification target:** public-safe deliverables under `acmmm/paper_b/cmj0p/`, source-provenance manifest, HMC metadata invariants, official source pins/static contracts, and synthetic SIGReg behavior.  
**Scope:** no physiological recordings or checkpoints read; no training, real-data scoring, sealed-partition access, or production adaptation module imported.

---

## 1. Independent verification harness

**Harness:** `acmmm/paper_b/cmj0p/verify_cmj0p.py` (stdlib + optional `torch`/official LeJEPA for the synthetic probe only; does not import `acmmm` production code or any adaptation implementation). It performs **59 checks** covering:
- Required public-safe deliverable existence (6 files); manifest schema, HMC v1.1 DOI/license, zero recording/annotation downloads.
- Official HMC metadata file byte/hash equality against the manifest; `RECORDS` count 151/unique 151 and exact v1.1 absences `SN014`, `SN064`, `SN135`; demographics `85 M / 66 F` and `53.9 (15.4)`; quickcheck 8-channel label order.
- Exact pinned URLs/commit SHAs for LeJEPA, Tent, SAR, EATA, READ, ATTA; every selected source/license file's byte size and SHA-256 against the manifest and transient cache; source counts/bytes.
- Static SIGReg source contract tokens in pinned official files: linear `[0,t_max]` grid, trapezoid weights with endpoint half-weights, Gaussian window `phi=exp(-t²/2)`, sample-axis cos/sin means, squared error + sin², `N*world_size` scaling, Gaussian projection draw, L2-normalized columns, `global_step` increment, `no_grad` projection sampling, `x@A` call, mean-over-slices reduction.
- No forbidden raw/checkpoint suffixes (`.edf`, `.npz`, `.npy`, `.pth`, `.pt`, etc.) anywhere in `acmmm/paper_b/cmj0p/`.
- Required HMC contract tokens (`10.13026/t79q-fr32`, CC BY 4.0, 151, 256 Hz, exclusions, channel names, `90 + 20 + 20 + 21`) and audit tokens (pinned commits, papers/DOIs, license flags, epoch).
- Synthetic official LeJEPA CPU probe (fixed seeds): EppsPulley shape/finite values; SlicingUnivariateTest backward with finite nonzero `x.grad`; exact repeatability of slice loss for two fresh modules at `global_step=0`; `global_step` increments to 1 after one forward.

### Independent replay requirement
This harness is independent of any later CM-JEPA-TTA implementation. Future implementation stages must add separate independent replay/fixture checks (see `CMJ_0P_IMPLEMENTATION_READINESS_REPORT.md` §5) that import no production adaptation code and compare objective/gradient/normalization/reset behavior against the pinned official implementations and approved protocol.

---

## 2. Fresh commands and observed results

### 2.1 Repository state (start recovery)
Command:
```bash
git status --short --branch && git rev-parse HEAD && git branch --show-current && git remote -v && git log -1 --oneline --decorate
git ls-remote origin refs/heads/codex/acmmm-robust-fusion
git status --porcelain=v1 && git diff --stat HEAD
```
Observed:
- Branch `codex/acmmm-robust-fusion`; clean worktree at start (`## codex/acmmm-robust-fusion...origin/codex/acmmm-robust-fusion`).
- Local and remote HEAD both **`74c38ea343bd9b32e861be5b2eaf27b34fe54a3b`**; commit subject `docs(cmst0v): record exact support bounds, ambiguity witnesses, replay, and final conclusion`.
- Origin `https://0oJimmyo0@github.com/0oJimmyo0/EEG_fMRI.git`.
- Task 0 planning-record milestone committed/pushed as `a59200103d16c45ae538f28904b44792e93e63d5` (local = remote verified).

### 2.2 Independent harness run (final state)
Command:
```bash
/usr/bin/time -v python3 acmmm/paper_b/cmj0p/verify_cmj0p.py --with-sigreg-probe
```
Observed:
- Exit code `0`; **`status: VERIFIED`**, **`failure_count: 0`**, **`check_count: 59`**.
- Final-state verification run: wall `2.42 s`, user `3.17 s`, sys `0.43 s` (CPU `3.60 s = 0.0010 CPU-core-hours`), peak RSS `607,840 KB`.
- SIGReg probe: `epps_mean=1.2323580980300903`, `slice_loss=0.693378210067749`, `grad_norm=0.5391055345535278`, `global_step=1` on fixed CPU tensors; finite/nonzero gradient to embeddings and deterministic step seeding passed.
- Manifest totals: HMC metadata `12,011 B`; selected reference source/license files `407,249 B`; physiological recordings downloaded `0`; checkpoint downloads `0`.
- Note: an earlier pre-report harness execution returned exit 1 only because the verification report and resource receipt had not yet been created (2 missing-deliverable checks); those deliverables were then written and the fresh final-state run above passed all 59 checks. No source/document verification check failed in that pre-report run.

### 2.3 Source pins and static audit evidence
- `git ls-remote <repo> HEAD` retrieved and recorded: LeJEPA `c293d291ca87cd4fddee9d3fffe4e914c7272052`, Tent `e9e926a668d85244c66a6d5c006efbd2b82e83e8`, SAR `20f6e24b17525f34503510afccedc0629b67b7c4`, EATA `f739b3668cc7617e9b9f1979c1a358497a3472c3`, READ `2f11912fe6959535928ba5754ce4d5a2cb2661b7`, ATTA `adb3b4aeb1b12ed648d2177f619204112c362182`.
- Official HMC page `https://physionet.org/content/hmc-sleep-staging/1.1/` retrieved; metadata files downloaded and hashed: `RECORDS` (3,171 B), `Subjects_info_aggregated.txt` (163 B), `HMCdatabase_quickcheck.xml` (8,677 B); total 12,011 B.
- ATTA IJCAI-2024 identity independently cross-checked via Crossref DOI `10.24963/ijcai.2024/650` (title/authors/venue) and official `ziyujia/ATTA` README.
- LeJEPA arXiv v3 metadata (`2511.08544`, submitted 2025-11-11/revised 2025-11-14) and official repo/package import verified; full audit details in `CMJ_0P_OFFICIAL_REFERENCE_IMPLEMENTATION_AUDIT.md`.

### 2.4 Files and git hygiene
Commands:
```bash
git diff --check
python3 -m json.tool acmmm/paper_b/cmj0p/CMJ_0P_SOURCE_PROVENANCE_MANIFEST.json >/dev/null
python3 -m json.tool acmmm/paper_b/cmj0p/CMJ_0P_RESOURCE_CONSUMPTION_RECEIPT.json >/dev/null
git status --short --branch
```
Expected/observed: no whitespace errors, both JSON files parse, no forbidden raw artifacts in stage directory, only public-safe docs/manifest/script/receipt staged for commit.

---

## 3. Verification conclusion and limitations

- **Within CMJ-0P authorization scope:** repository/context recovery, HMC technical contract, official reference implementation audit (including ATTA resolution and SIGReg deep-dive), provenance manifest, readiness report, independent verification harness, and resource receipt are complete and consistently verified (`59/59` checks pass; fresh final run).
- **What was not executed:** no real HMC recordings/headers/labels were accessed; no training, adaptation run, model inference, checkpoint download, or empirical scoring was performed; no production adaptation objective was implemented. Tent/SAR/EATA/READ/ATTA and SIGReg full training were verified by pinned source inspection/static checks (SIGReg additionally by a tiny official-code CPU synthetic probe), not by running their official training pipelines (which is out of CMJ-0P scope).
- **Open technical gates remain explicitly recorded:** HMC data-access header/unit/annotation/subject-uniqueness checks (§6 of readiness report), license provenance gaps, dependency/environment gaps, ATTA external-code reproducibility gap, and researcher-only protocol/methodology decisions. These are not silently resolved by this verification.

**Fresh verification receipt:** `status=VERIFIED`, `failure_count=0`, `check_count=59`.
