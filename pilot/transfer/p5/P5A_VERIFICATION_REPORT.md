# P5-A — Verification Report

Status: **P5-A preparation/read-only audit verification complete; no locked or
development NeuroBOLT data, no ds006040 payload, no ACM MM private/sealed data
accessed; no execution, extraction, role release, fitting or scoring.** This
report records the static, source-claim, protocol-compatibility, exposure,
authorization and numerical verification performed for P5-A and preserves P4-S0
NO-GO and all prior receipts. The stage decision is in
[P5A_SCIENTIFIC_DECISION.md](P5A_SCIENTIFIC_DECISION.md).

## 1. Starting state and authorization boundary

- **Starting verified commit:** `6caa52f7842ea94cab95b9e2896034e0ed773e93` on
  `codex/t0-transfer`, draft PR #3, with local HEAD matching live remote
  `refs/heads/codex/t0-transfer` and `refs/pull/3/head` before P5-A edits.
- **Authorized P5-A scope (recorded in `CURRENT_STAGE.md` before inspection):**
  lightweight CPU read-only inspection of committed documentation/authorized
  training-role metadata, read-only committed ACM MM docs, static/numerical
  verification and public-safe P5-A deliverables under `pilot/transfer/p5/`;
  preparation only, no execution.
- **Boundary checks:** P4-S0 accepted NO-GO and preserved; no locked/development
  NeuroBOLT signal/feature/target/prediction/outcome/private-manifest access;
  no dataset acquisition/download; no feature/target extraction; no role
  release; no fitting or outcome scoring; no GPU/Slurm jobs; no new checkpoints;
  no ACM MM/main/shared-environment/existing-private-run/historical-artifact
  modification; no 12 sealed ds006040 participants released/inspected/accessed.
  P4-S0/R0 historical docs/scripts/configs/tests/receipts/results remained
  preserved; `PROJECT_SCOPE.md` and `docs/CROSS_PROJECT_BOUNDARY.md` scope were
  followed unchanged.

## 2. Source-claim and numerical verification

| Check | Independent verification | Result |
|---|---|---|
| Role provenance | Cross-checked `pilot/p0/prepare.py`, `pilot/p0/guard.py`, `DATASET_QA_REPORT.md`, `PRIMARY_COHORT_BASELINE_REPORT.md`, `TRANSFER_SOURCE_MANIFEST.json`, `TRANSFER_DATA_FEASIBILITY.md`; release revision `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`, official code `b51b966516a9b0c0a87e6ee6a7b997101a443394`, P0 role manifest SHA-256 `dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120` | **VERIFIED:** immutable participant-disjoint roles 12 training/15 scans, 5 development/6 scans, 5 locked-test/8 scans; P0 guard rejects non-train/dev reads; exact private identifiers/manifests not opened/committed |
| Development exposure | Cross-checked committed `ICME_PILOT_REPORT`, `BASELINE_*_REPORT` (NeuroBOLT/UnEBOLT/CBraMod/scaling), `PRIMARY_COHORT_BASELINE_REPORT`, `BASELINE_FIDELITY_AUDIT_REPORT`, `F0_2_LABRAM_CACHE_REPORT`, `RESEARCH_HISTORY` | **VERIFIED:** five development participants/six scans were repeatedly exposed/evaluated and audited; cannot serve as untouched confirmation or new selection data |
| Locked-test exposure | Repository-wide committed doc/results search for access flags/statements; cross-checked P0 guard/prepare, F0.2/F1a, P1–P3/P4-B0/T1/D1/P4-S0 reports | **VERIFIED (documented history):** no committed/authorized report, receipt, flag or result shows locked-test signal/feature/target/prediction/outcome/private-manifest access; all relevant flags false; guard fails closed. **Residual limitation recorded:** unlogged private access cannot be proven absent from Git docs; lock remains enforced and requires fresh authorization/receipt |
| Feature/target reproducibility | Cross-checked `P4B_SOURCE_AUDIT.md`, `DATASET_QA_REPORT`, `PRIMARY_COHORT_BASELINE_REPORT`, `F0_2_LABRAM_CACHE_REPORT`, P0/P3 configs/source docs | **VERIFIED (contract):** exact 26-channel/200 Hz/16-s/0.5-Hz upstream contract, 520-d band power ordering, 800-d official CBraMod (`b9e9610…`, checkpoint `0792cb80…`), pinned P0 correction-v2 caveat, official LaBraM F0.2 parity on 21 permitted scans; release-direct 64-ROI targets, 567 frames/scan, 501 support frames 33–533, TR 2.1 s; paper-native exact reproduction remains partial/blocked and is not mixed in |
| Internal design arithmetic | Independent Python arithmetic checks | **VERIFIED:** four P0/P3 universes cover 12 discovery participants (9 fit per universe); 4×12 draws×2 N×2 budgets =192 allocated datasets; 2 families×2 arms → **768** outer fits; Arm A 3 inner folds → **1,152** inner partitions; BIBD 12 blocks size3: each participant4×, each pair1×; B1440 N3 480 / N9 160, B720 N3 240 / N9 80; exact budgets 1440/720; common-reference variance from 9-universe training scans only; C-fixed df 14.4 (B1440) / 7.2 (B720) outer |
| Exact-test resolution | Independent enumeration `2^5=32` sign patterns and probability arithmetic | **VERIFIED:** one-sided minimum p=1/32=0.03125 (requires all 5 negative); two-sided minimum p=2/32=0.0625 (unattainable α=.05 two-sided at n=5); 4/5 negative cannot reach one-sided α=.05 (p≥2/32=.0625); bootstrap unique resamples `C(9,5)=126` (discrete/coarse); no adequate-power claim |
| Planning-power proxy | Reproduced paired-t/noncentral-t calculation with P3 participant SD proxy `.037518604369116595` at n=5, df=4 | **VERIFIED as planning proxy only:** two-sided `tcrit=2.7764`, 80%-power MDD≈.0631; one-sided `tcrit=2.1318`, MDD≈.0510; two-sided power at .01/.02/.03/.04/.05≈.075/.153/.281/.444/.614; expected two-sided 95% t-CI full width≈.0932; no adequate-power/population claim |
| P5-B resource arithmetic | Independent recalc from committed single-scan sizes/F1a metadata, P3 archive reference, D1 rate | **VERIFIED (estimates):** 8×(5,516,104+38,640,000+154,284)=**354,483,104 B**; 3×15×501=22,545 rows/197 s≈114.4 rows/s; 8×567×3=13,608 rows≈119 s compute; proposed caps ≤1 GB transfer, ≤5 GiB storage, ≤8 CPU-core-h, ≤0.5 A6000 GPU-h, 0 new checkpoints/training; conditional P4-S0 numbers preserved (Q0 644/466,843,377 B; Q1 224/16,190,249,905 B; optional ECON +16,201,233,574 B) |
| ds006040 external-role/continuing-need audit | Read-only committed ACM MM HEAD `8e389b131a54d1b996174d75cfb52b0702a81b1f` docs (`MEMORY.md`, `DECISION_LOG.md`, `MM_5BO/5C/5D`, `TIL_0A/0B`, `TIL_1H_TASK_PLAN.md`, `DATASET_REGISTRY.md`, `HANDOFF.md`, `PROGRESS_TRACKER.md`) | **VERIFIED (committed docs only):** 16/28 exposed =8 active-task development +8 prospective qualification; 12 sealed; deterministic/nonrandom ID-order selection (MM-5D preflight explicitly deterministic ascending IDs); run-level technical exclusion documented (`n_tp=188 != 190`); current TIL-1H active scope uses HAC, no committed active protocol/decision establishes continuing need for 12 sealed; absence of need is not release, policy preserves sealed split; no private/sealed manifest opened |
| Strategy comparison | Cross-checked A/B/C rows against P5-A audit, P4-S0 docs, P1–P3/P4-B0 resource/evidence docs | **VERIFIED:** Strategy A recommended as next executable P5-B bounded internal locked-test confirmation; B remains conditional/non-executable now; C fallback/transparent narrowing; exact P5-B authorization requirements listed |

## 3. Cross-project and authorization boundary verification

- **P4-S0 NO-GO preserved:** no ds006040/ds003768 payload acquisition; no
  provider network calls needed in P5-A; P4-S0 qualification/proposal docs,
  NATVIEW P4-B1/P4-R verdicts/receipts and R0 artifacts untouched. Conditional
  ds006040 design and P4-S0 verification-limitation record are documentation
  only and do not change authorization.
- **ACM MM boundary:** only committed objects at HEAD
  `8e389b1…` read via read-only git commands; no ACM worktree file edited or
  opened, no private ACM data/cache/outcome/sealed manifest accessed; no
  cross-project claim/data reuse; concurrent worktree changes not relied upon.
- **Locked/development boundary:** P5-A did not access locked/development
  NeuroBOLT signals, features, targets, predictions, outcomes or private
  manifests; no role release, extraction, fitting, scoring, GPU/Slurm or new
  checkpoints; no active jobs/shared environments/existing private runs
  modified.
- **Repository scope:** public-safe P5-A deliverables under `pilot/transfer/p5/`
  plus scoped updates to `CURRENT_STAGE.md`, `MEMORY.md`,
  `pilot/transfer/TRANSFER_PROGRESS.md`, `docs/EVIDENCE_REGISTRY.md`,
  `docs/SCRIPT_REGISTRY.md`, `docs/RESEARCH_HISTORY.md`; `PROJECT_SCOPE.md`
  and `docs/CROSS_PROJECT_BOUNDARY.md` unchanged; no historical scripts/
  configs/tests/results/receipts modified.

## 4. P4-S0 verification limitation (explicit)

`pilot/transfer/p4/alternative/p4s0_verify.py` performs static documentation
consistency checks: it verifies the eight P4-S0 files exist, internal links
resolve, hardcoded arithmetic constants copied into the source (Q0/Q1 byte
sums, object counts, combined totals) are self-consistent, privacy/signed-URL
scan is clean, and `CURRENT_STAGE.md` contains a stop record. It does **not**
independently fetch or verify the OpenNeuro provider manifest, validate source
document/paper truth against remote originals, verify object SHA-256 hashes, or
establish actual ds006040 technical eligibility (chanlocs, triggers/volume
parity, dummy provenance, timing/edges, contiguous support, BOLD geometry/ROI
targets). Its passing check must not be cited as empirical dataset
qualification.

**Additional source-level and empirical verification required before any future
ds006040 acquisition/qualification:** (1) independent fresh provider API/snapshot
query re-fetch and reconciliation of version/tag/commit/DOI/license, file count,
unique names, duplicates, per-object sizes and snapshot-level size discrepancy;
(2) independent source-document/source-code/paper hash verification at pinned
revisions, not copied constants; (3) freshly generated per-object allowlist
manifest with exact sizes, HEAD/version checks and local SHA-256 after retrieval
(ETags not cryptographic checksums); (4) new non-hardcoded verifier/readiness
receipt binding that manifest; (5) actual payload-level technical qualification
on separately authorized Q0/Q1 objects: `.set`/`.fdt` chanlocs/channel order,
units/finite signal, actual events/trigger spacing/count↔BOLD volume parity,
dummy/start-volume provenance, strict boundary-residual timing, re-derived
5000-Hz→200-Hz resampling/filter edge margin and contiguous ≥120-frame support;
(6) BOLD affine/qform/sform/volume count/geometry/mask/finite ROI values,
DiFuMo-64 label/order digest, motion-confound handling; (7) fresh cross-project
exposure/role authorization and independent audit of 12 sealed release/roles;
(8) fresh atlas/environment/checkpoint and matched 19-channel discovery-bridge
receipts before any external outcome scoring. No such payload or verification is
authorized/performed in P5-A.

## 5. Deliverable static verification evidence

Commands run on final public-safe P5-A files before commit:

- `python3 -B -m py_compile pilot/transfer/p5/p5a_verify.py` — PASS.
- `python3 -B pilot/transfer/p5/p5a_verify.py` — **P5-A VERIFY PASS**
  (standard-library static verifier; 8 deliverables present, internal links
  resolved, no payload-like/extra files in `pilot/transfer/p5/`, required
  protocol/SAP/exposure/authorization text and arithmetic checks verified,
  privacy/signed-URL scan clean, `CURRENT_STAGE.md` P5-A stop record verified).
  The verifier performs no network, locked/development data, fitting or scoring
  access.
- `git diff --check` — no whitespace errors; `git status --short` — only
  intended public-safe P5-A documentation/verifier/registry/CURRENT_STAGE/MEMORY/
  progress changes, no payload/private files tracked. No historical script/
  config/test/result/receipt modified; P4-S0/ACM MM/relevant preserved artifacts
  untouched.

## 6. Verification conclusion

P5-A verification passes for preparation/read-only audit scope: role/exposure
provenance, locked-test non-access in committed history (with stated limitation),
feature/target contract reproducibility, five-participant exact-test/power/
bootstrap limitations, internal protocol/SAP compatibility, ds006040 conditional
role feasibility and continuing-need audit, P4-S0 verification limitation, and
strategy comparison. It does **not** execute confirmation, release locked or
development data, access ds006040 payloads/sealed participants, establish
external validation, or make an adequate-power/publication-readiness claim.
Next action: stop after P5-A; await separate explicit P5-B authorization.
