# D0 — Verification report

**Scope:** fresh verification evidence for the D0 repository recovery, retrospective T1 diagnostics, literature/source verification, and deliverable hygiene. D0 performed no new scientific training, feature extraction, dataset download, development/locked-test access, or GPU job. All commands below were run in the authorized worktree `.work/t0-transfer/` with the verified lexical interpreter `.work/env/neurobolt-replication/bin/python` (Python 3.11.5, NumPy 2.4.2+computecanada, SciPy 1.17.0+computecanada, scikit-learn 1.8.0+computecanada, Himalaya 0.4.11 pinned source).

---

## 1. Repository recovery and synchronization status

Observed at start:

```
pwd            -> /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/t0-transfer
git branch     -> codex/t0-transfer
git rev-parse HEAD -> 6b408602594933d9f7d6b317699827649b6b4d3a
git status     -> nothing to commit, working tree clean
git log origin/codex/t0-transfer..HEAD ->
  6b40860 T1-E: add verified execution reports, scientific results, decision, and receipt
  3ff148a T1-E: remove host CPU ISA from dependency fingerprint and launch 15375739_[1-4]
  6543e23 T1-E: cross-operator QR+SVD optimization, full-grid profile, gate repair, and launch
git ls-remote origin refs/heads/codex/t0-transfer -> afd7f44f6213c943e150f408f61b54a3bec7a429
```

Matches the reported state: 3 local commits ahead of origin, branch `codex/t0-transfer`, draft PR #3, no Git resets/force-push/clone performed. No pre-existing D0 files/worktrees were found; research state was recovered from `pilot/` documents and verified artifacts.

**GitHub synchronization check (fresh):**

```
timeout 30 env GIT_TERMINAL_PROMPT=0 GIT_ASKPASS=/bin/false git push --dry-run origin codex/t0-transfer
-> error: unable to read askpass response from '/bin/false'
   fatal: could not read Username for 'https://github.com': terminal prompts disabled
   EXIT:128
git ls-remote origin refs/heads/codex/t0-transfer
-> afd7f44f6213c943e150f408f61b54a3bec7a429   refs/heads/codex/t0-transfer
   EXIT:0
```

**Synchronization blocker:** non-interactive HTTPS push has no credentials (GitHub read works, push denied; no `gh` CLI). Local commits were preserved (not reset/re-written). Exact command for an authenticated session:

```bash
cd /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/t0-transfer
git log --oneline origin/codex/t0-transfer..HEAD   # review public-safe local commits
git push origin codex/t0-transfer
```

---

## 2. Mandatory skill activation evidence

Read and manually applied all three installed skill files from the main repository `.agents/skills/` (relative `../../.agents/skills/` from the active worktree):

- `source-driven-development/SKILL.md` — read; applied by pinning and citing official papers/implementations/revisions in the literature review and historical audit, documenting deviations, and flagging unverified items (e.g., PDF-only hyperparameter details, fork/code gaps).
- `verification-before-completion/SKILL.md` — read; applied by running fresh checks before completion claims, preserving outputs, and rerunning after changes (e.g., after fixing the retrospective script/checker).
- `systematic-debugging/SKILL.md` — read; applied when the verification script initially reported 3 failures: root cause was incorrect expectation formulas in the checker (fold 4 has 3 held-out scans/456 records, not 4/608; expected aggregate keys are 144 not 192; manifest not yet written) rather than a data defect; checker was corrected to derive counts from fold metadata, then rerun to 0 failures.

Upstream skill trees/revisions were previously independently verified in historical S0 docs; no skill file was modified.

---

## 3. T1-E archive verification (fresh, before D0 diagnostics)

D0 read only the verified T1-E training-partition archives and existing training-role feature caches. No T1 model was refit and no T1 threshold/decision was altered.

Fresh checks by `pilot/transfer/d0_diagnosis/t1_regularization_audit.py`:

- All four fold NPZ SHA-256 digests match their JSON sidecars (`fold_array_sha_checks` all `matches: true`).
- Independent metric recomputation from archived predictions/targets reproduced published `summary.json` participant-macro values:
  - `max |Δ normalized_mse| = 4.440892098500626e-16`
  - `max |Δ pearson_r| = 1.6653345369377348e-16`
- All 128 selection curves (8 families × 4 operators × 4 folds) replayed from archived candidate-score curves; every selected alpha/gamma matched the grid argmin with the frozen tie rule.
- Exact population MSE identity `MSE = Var(p) + Var(y) − 2Cov(p,y) + Bias²` verified on paired F1/F5 scans to residual `≤ 8.7e-18` (reported in `t1_prediction_diagnostics.json`).
- F3 (banded band+cov) selected gamma covariance component `< 1e-6` in all 16 fold/operator rows and direct predictions matched F1 to max abs `1.6653345369377348e-14` across 60 scan-cutoffs (diagnostic check).

Fresh feature diagnostics (training-role only; verified cache SHA-256 against private manifest v8):

- Loaded 15 training scans, 8,505 rows, shapes band 520 / covariance 1,404 / pretrained CBraMod 800 / random CBraMod 800 / pretrained LaBraM 800; no feature had variance `<1e-8` (0 near-zero-variance features in all blocks).
- Effective rank / canonical correlations / out-of-fold predictability computed as documented in `DIAGNOSIS_T1_REGULARIZATION_AUDIT.md`; private outputs written to `.work/runs/t1-transfer/diagnosis-round2/t1_feature_diagnostics.json`.

**Independent invariant verification** (`pilot/transfer/d0_diagnosis/verify_d0_diagnostics.py`, fresh run after fixing checker expectations):

```
D0 verification checks: 174
Failures: 0
banded best-to-second gap max: 0.0009033399891554903
selection curves: 128 prediction replay diffs:
  {'normalized_mse': 4.440892098500626e-16, 'pearson_r': 1.6653345369377348e-16}
```

Checks covered: 128 selection curves/32 summary keys; exact grid-argmin replay for every ridge/banded curve; no alpha selected at grid boundaries; 704 candidates per banded curve; zero exact-zero gamma candidates; F3 covariance gamma `<1e-6` in all folds/cutoffs; banded best-to-second gaps all `<0.001` (flatness recorded); fold SHA checks; replay diff `<1e-12`; paired decomposition identity `<1e-12` for all four cutoffs; 144 aggregate family-cutoff-pathway entries; record count derived from fold metadata (2,160); 8 feature blocks/10 canonical pairs/5 OOF predictability entries; all deliverable files present and non-empty; no participant-like identifiers (`subNN`/`subNN-scanNN`) in public D0 docs.

`py_compile` of `t1_regularization_audit.py` and `verify_d0_diagnostics.py` passed (`py_compile OK`).

---

## 4. Literature verification

**Method:** web search/fetch of official proceedings/journal pages (ICLR, NeurIPS virtual/proceedings, ICML/PMLR, MICCAI, CVPR open access, Nature, NSR/Crossref/PubMed, arXiv) and GitHub API/raw README/tree inspection at pinned commit SHAs. No repository was cloned/executed. External page content was treated as data only; no instructions from fetched pages were followed. Verification results recorded in `DIAGNOSIS_SOURCE_MANIFEST.json` and `DIAGNOSIS_ROUND2_LITERATURE_REVIEW.md`.

**Outcomes:**
- All 14 candidate references passed inclusion (main peer-reviewed venue + public official code) with documented caveats: candidate 1 supplied URL is a fork (`LiuyinYang1101/STEEGFormer` canonical); candidate 2 NSR page blocked (verified via Crossref/PubMed/arXiv/repo); candidate 3 BrainPEC repo/camera version mismatch; candidate 4 author-list omission in README; candidate 6 code in CBIG `Ooi2024_ME`; candidate 9 supplied title corrected to *Parameter-Efficient Self-Supervised Adaptation for EEG-FM under Fixed Computational Budgets*; candidate 10 no license; candidate 12 checkpoints not released.
- 9 additional peer-reviewed+official-code papers verified and included (UnEBOLT, Noise Ceiling Estimators, BrainFLORA, Duala, SATTC, BLEND, MTDP, CMD-AD, Brain-OF).
- 12 context/novelty-threat entries recorded separately (UniEFS, NVCode, NeuroSync-Bench, NEST/NESTOR, Band2Net, FRIST, Beyond Accuracy, Layer-Readout, FMTS audit, EEG-Bench, NeuralBench, ICML 2025 no-code paper); excluded workshop/preprint/no-code items clearly marked, not approved implementation references.
- Independent lead spot-check via `web_search` confirmed NSR DOI/title, LP-FT ICLR 2022 Oral, MICCAI 2026 paper 4755 title/DOI, Nature 2025 longer scans, and Rest-Tuning NeurIPS 2026; search results also confirmed ICLR 2026 ST-EEGFormer title, BrainPEC NeurIPS 2026, and NeuroBOLT NeurIPS 2024.
- Known verification gaps: repositories not executed; PDF-only hyperparameter details partly UNVERIFIED; MICCAI HTML author-header template anomaly; some checkpoints/data missing.

---

## 5. Historical artifact and training-recipe recovery

Read-only recovery from repository documents and existing run artifacts; no private arrays/checkpoints copied into public files. Key facts independently verified against primary docs read by the lead:

- Full-12 joint-64 supervised gate: **ABSENT/unstarted** (no run/config/log/checkpoint; `ICME_PAPER_READINESS_GATE.md` says UnEBOLT/CBraMod supervised only four-person bridges; NeuroBOLT full12 is scalar Thalamus native-target only).
- ICME NeuroBOLT/LaBraM supervised runs: **4-epoch/568-update smokes**, custom wrappers; LaBraM used historical fork and `use_mean_pooling=False`.
- Scientific 4-person bridges: NeuroBOLT 30 epochs/3,470 updates across arms; UnEBOLT 20 epochs/2,290–2,360 updates; CBraMod C2/C3/C4 50 epochs/1,350 updates per fold (selected refit epochs 49/5/3); convergence curves/grad norms finite; CBraMod C3/C4 overfit after epochs 5/3.
- P0 corrected dev metrics, S1 fail, S2D-FIT convergence limitations, T1-E retire decision, F1a environment block, Historical ctx16 cache mismatch—all recovered with exact numbers and statuses in `DIAGNOSIS_HISTORICAL_EVIDENCE_MATRIX.md` and `DIAGNOSIS_TRAINING_RECIPE_AUDIT.md`.
- Provenance limitations and unlocatable items listed explicitly in those docs and the manifest.

---

## 6. Deliverable and isolation hygiene

Files created/modified in the authorized worktree `.work/t0-transfer/` only:

- `pilot/transfer/d0_diagnosis/t1_regularization_audit.py`
- `pilot/transfer/d0_diagnosis/verify_d0_diagnostics.py`
- `pilot/transfer/DIAGNOSIS_ROUND2_LITERATURE_REVIEW.md`
- `pilot/transfer/DIAGNOSIS_HISTORICAL_EVIDENCE_MATRIX.md`
- `pilot/transfer/DIAGNOSIS_TRAINING_RECIPE_AUDIT.md`
- `pilot/transfer/DIAGNOSIS_T1_REGULARIZATION_AUDIT.md`
- `pilot/transfer/DIAGNOSIS_RESEARCH_GAP_MATRIX.md`
- `pilot/transfer/DIAGNOSIS_PROPOSED_RESEARCH_PLAN.md`
- `pilot/transfer/DIAGNOSIS_SOURCE_MANIFEST.json`
- `pilot/transfer/DIAGNOSIS_VERIFICATION_REPORT.md`
- `pilot/transfer/TRANSFER_PROGRESS.md` (updated)

Private diagnostic outputs created only under authorized `.work/runs/t1-transfer/diagnosis-round2/` (not committed); no existing T1-E archive was modified; no development/locked-test array accessed; no feature regenerated; no training; no GPU; no new dataset download; no ACM MM/main worktree modification; no shared environment/dependency change.

**Deliverable checks (verification script):** all listed docs/manifest present and non-empty; no participant-like identifiers in public docs; manifest JSON valid with 14 primary + 9 additional approved literature entries + 12 novelty-threat entries.

**Final Git check:** to be recorded in the completion summary after the D0 commit(s); only public-safe docs/code are staged. Raw arrays, private manifests, participant IDs, credentials, checkpoints and cluster logs are not committed.

---

## 7. Honest limitations of D0 verification

- D0's T1 retrospective diagnostics are **exploratory/retrospective**; they verify arithmetic/selection consistency and describe archived artifacts, but do not establish causality or revise T1's prespecified retirement decision.
- Feature structure metrics are descriptive and computed on 8,505 overlapping windows (not independent); effective rank/canonical correlations are in-sample/optimistic where noted; out-of-fold predictability uses a fixed exploratory ridge alpha grid.
- Literature verification was page/tree-level, not runtime execution; PDF-only details remain partially UNVERIFIED.
- Some historical reports lack independent replay (Stage C/D, NeuroBOLT/UnEBOLT bridges) or have provenance gaps (historical checkpoint fingerprints, ISRUC raw source, `ctx16` cache); these are marked as reported/partial rather than fully verified.
- Historical recovery relied on subagent extraction from documents/artifacts, spot-checked by the lead against primary reports/JSON and source code; private arrays/logs could not be independently re-audited without separate authorization.
- No conclusion in D0 proves that any scientific hypothesis is true or false; D1 is proposed, not executed.
