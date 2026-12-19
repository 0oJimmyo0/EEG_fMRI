# D1 Verification Report

Status: D1-A verification complete (PASS). D1-B scientific results not yet
present in this report; it will be updated at each verified milestone.

## 1. Skill application and evidence

- Installed skills read and applied from `../../.agents/skills/` relative to
  worktree `.work/t0-transfer`:
  - `source-driven-development`: inspected pinned official CBraMod
    (`b9e961003214326972c567eff390e75b0287e32a`), UnEBOLT
    (`09a382897b85820854ddd4e47a1f851fa43d32d9`), LaBraM checkpoint, NeuroBOLT
    release metadata and T1/UnEBOLT/CBraMod historical implementations before
    implementation; documented every deviation in `D1_SOURCE_MAP.md`.
  - `systematic-debugging`: technical fidelity failures were reproduced,
    root-caused and repaired (see `D1_REPAIR_LEDGER.md` R1–R12), not treated
    as scientific negatives. Confirmed repairs were regression-tested.
  - `verification-before-completion`: evidence below was obtained by actual
    commands/jobs; no success is inferred from execution alone.
- Repository rules read: `AGENTS.md`, `pilot/SELF_AUDIT_PROTOCOL.md`,
  `pilot/BASELINE_FIDELITY_GATE.md`, `FAST_TRACK.md` (toolchain/agent rules and
  execution gates); D0 audits reviewed. Private data, credentials, checkpoints
  and identifiers are excluded from public documents.

## 2. Concrete verification commands and observed results

All commands ran in worktree `.work/t0-transfer` or main root as shown, using
the lexical environment interpreter `.work/env/neurobolt-replication/bin/python`
after sourcing `.work/env/local.sh`.

1. Regression suite:
   `python -m unittest discover -s pilot/transfer/d1 -p 'test_d1.py' -v`
   → **Ran 9 tests in 1.733s — OK**. Covers support frames 33–533, outer/inner
   fold disjointness/coverage, centered waveform starts, LR warmup/cosine
   endpoints, schedule horizon with truncated outer refit, participant-macro
   NMSE definition, matched head initialization/frozen masks, batch row
   gather, per-arm cumulative selection paths.
2. Syntax/compile check:
   `python -m py_compile pilot/transfer/d1/*.py` → exit 0.
3. Data protocol fidelity: job `15401380` group data → **229/229 checks
   passed**, including exact 12-participant/15-scan training split, no
   development/locked-test access, outer/inner no-leakage and coverage,
   waveform/token hashes and shapes, release-direct target identity.
4. CBraMod fidelity: job `15401380` group cbra on CUDA → **15/15 passed**
   (CPU partial 14/14); 209 loaded checkpoint tensors equal pinned checkpoint;
   matched head weights; trainable masks and optimizer groups; forward `(B,64)`;
   reload diff 0; synthetic recovery `0.7736 → 0.3393`; real-subset finite
   gradients/updates; CUDA A6000.
5. U1 UnEBOLT fidelity: job `15401380` group u1 on CUDA → **8/8 passed**
   (CPU partial 7/7); 219 initialized tensors equal filtered LaBraM checkpoint;
   channel order; 427/428 trainable tensors grouped by official decay; forward
   `(B,64)`; reload diff 0; real-subset official engine 35 updates, finite
   loss `1.0537 → 0.9935`, parameter delta `1.5258`.
6. Classical arm archive replay after per-seed replay repair:
   `python pilot/transfer/d1/replay.py --arms B0,B1,B2 ...`
   → replayed 3 archives; missing `[]`; all archive metric/fold checks
   passed (3/3 archives); B0 `0.9297152687`, B1 `0.9296060585`,
   B2 `0.9578044251`; B1 vs B2 relative improvement `0.0294406` (10/12
   participants, strong-positive screen true).
7. Readiness receipt generated with bound SHA-256 hashes:
   `pilot/transfer/d1/D1_READINESS_RECEIPT.json`; 16 code/config/sbatch files
   hashed; fold canonical SHA-256
   `b5c66b5dc4afc90544c7a5721843f6f9a0a95beee81efec712e2a264a919d28e`;
   waveform manifest sha256
   `82cdd791cbfa7bbb3371ec50ac635b0f549dcf12ea5c9d7a810d521f38d8ef30`;
   token manifest sha256
   `a9652a884669bbbe1410ff5cf0219e6fde37581894be3c689b0b19c8639ebed3`.
8. Official architecture/source inspection: pinned source map in
   `D1_SOURCE_MAP.md`; no unpinned upstream modifications for D1.

## 3. Job and resource ledger at gate

| Job | State | Key result | Resource accounting |
|---|---|---|---|
| 15401349 | FAILED technical | Python path shadowing | 8 CPU, 1 A6000, 12 s |
| 15401351 | CANCELLED technical | Superseded after path repair | 8 CPU, 1 A6000, 23 s |
| 15401353 | COMPLETED | 3 token models ×15 scans in 197 s | 8 CPU, 1 A6000, ~5.1 GiB |
| 15401365 | FAILED technical | C2/C4 CUDA device indexing bug | 8 CPU, 1 A6000, 46 s |
| 15401374 | FAILED technical | U1 schedule-horizon assertion | 8 CPU, 1 A6000, 48 s |
| 15401380 | COMPLETED | All D1-A fidelity checks pass; 68 s | 8 CPU, 32G, 1 A6000, 1 h allocation, MaxRSS 2.78 GiB |

Unrelated running jobs (not touched): CPU jobs `15399117` and `15400913`.
CPU classical fitting and waveform cache used project venv inline (no GPU).

## 4. Validity and limitations

- Code/config/checkpoint/data/fold bindings are frozen in the readiness
  receipt; any subsequent modification invalidates the receipt.
- D1-B has not yet been run at the time of this D1-A verification report;
  scientific claims are deferred until all arms complete and replay passes.
- Technical fidelity confirms correct implementation and optimization paths,
  not scientific sufficiency. C1 vs B1 is not a pure pooling contrast; token
  scale asymmetry is intentionally preserved and documented.
- Public docs contain only aggregate/redacted evidence; private predictions,
  participant identifiers, raw logs and checkpoints remain in the private D1
  namespace.

## 5. Immediate next actions

1. Update `pilot/transfer/TRANSFER_PROGRESS.md` with D1-A completion, exact
   evidence and launch/queue state; commit public-safe D1-A artifacts.
2. Launch D1-B arms under `D1_RESOURCE_PROFILE.md` (C3/C4 on two A6000 slots,
   C1/C2 and U1 as slots permit); monitor, collect logs, verify exact fold/seed
   coverage, run independent `replay.py`, then write results/execution/scientific
   decision reports and update this report.
