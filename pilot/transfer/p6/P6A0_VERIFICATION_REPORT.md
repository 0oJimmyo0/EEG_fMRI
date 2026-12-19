# P6-A0 — Verification Report

Status: **verification of P6-A0 source-metadata audit, deliverable consistency, arithmetic, protocol consistency, public-safety and scope compliance PASS (static/document-level verification; not runtime qualification of new models).** Audit date: 2026-12-19. Starting verified commit: `c225517189b3901b3d6e78391f6ccfcc714c32ad` on `codex/t0-transfer` (draft PR #3), worktree `.work/t0-transfer`. STOP after P6-A0.

## 1. Verification scope and independence

- **Fresh, non-inferential checks performed in this session:** local repository state/HEAD/remote/PR/worktree check; read-only re-computation of all ten external-feedback numerical checks from committed P5-B1/P4-B0 results and aggregate counts from the accepted P5-B0 `run_04` fit manifest; fresh JSON parsing/schema/keyword/public-safety verification of the P6-A0 deliverables via standard-library `pilot/transfer/p6/p6a0_verify.py`; independent Python arithmetic checks for alpha grids, dimensions/cache sizes, decomposition identities and resource arithmetic; read-only source/license/Hub/repository/paper metadata retrieval (no runtime execution of new models); file inventory and public-safety scan.
- **Explicitly outside P6-A0 scope:** no feature extraction, model inference, training, Ridge fitting, target decoding/scoring, dataset payload acquisition, checkpoint download, GPU/Slurm job, shared-environment modification, development-role access or exposed locked-test access was executed. No new model is claimed runtime-qualified; P6-A0 establishes source-level feasibility only and records unresolved gates for future authorization.
- **Verifier limitation:** `p6a0_verify.py` checks deliverable presence, JSON schemas, key arithmetic/public P5-B1/P4-B0 values, required metadata/URL fields, overlap labels, protocol keyword consistency and privacy patterns; it does not independently fetch URLs or serve as a truth oracle for every source claim. Source claims were separately checked against primary URLs/APIs during the audit and recorded with revisions/access dates in `P6A0_SOURCE_MANIFEST.json`; publication/status details remain time-sensitive.

## 2. Repository state and preservation checks

| Check | Evidence / result | Status |
|---|---|---|
| Starting local HEAD/branch | `git rev-parse HEAD` = `c225517189b3901b3d6e78391f6ccfcc714c32ad`; branch `codex/t0-transfer`; worktree `.work/t0-transfer`; clean at audit start | PASS |
| Live remote branch and PR #3 head at audit start | `git ls-remote origin refs/heads/codex/t0-transfer refs/pull/3/head` both = `c225517189b3901b3d6e78391f6ccfcc714c32ad` | PASS |
| P5-B1 preservation | No file under `pilot/transfer/p5/` was edited; P5-B1 configs, code hashes, public results, private artifacts, exposure record and consumed one-shot state remain untouched | PASS |
| P4/P3/P2/P1 preservation | No historical P4/P3/P2/P1 code/config/result/receipt edited | PASS |
| Exposed/development boundary | P5-B1 classification `INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED` and locked-test partition **EXPOSED** preserved; development partition closed; no development/exposed-test payload read in P6-A0; P4-S0 NO-GO and ACM MM isolation preserved | PASS |
| Scope of P6-A0 file changes | Only new public-safe deliverables under `pilot/transfer/p6/` plus permitted current-state/registry documentation updates (`CURRENT_STAGE.md`, `MEMORY.md`, `pilot/transfer/TRANSFER_PROGRESS.md`, `docs/EVIDENCE_REGISTRY.md`, `docs/SCRIPT_REGISTRY.md`, `docs/RESEARCH_HISTORY.md`) are modified/added; no source/dataset/checkpoint/binary/private artifacts changed | PASS |

## 3. External-feedback numerical verification

All ten observations were independently checked against actual committed source/results files as detailed in `P6A0_EXTERNAL_FEEDBACK_AUDIT.md`; exact source paths and statuses are recorded there.

| Verification | Fresh outcome | Status |
|---|---|---|
| Primary interaction / participant mean | Stored `primary.interaction = -0.02318298013940363`; recomputed mean of five stored participant interactions equals same value (difference `0.0`) | PASS |
| Five-of-five negative participant interactions | All five stored participant values `< 0`; `negative_participant_count = 5` | PASS |
| Exact sign-flip enumeration | Rational enumeration of all 32 sign patterns gives one-sided `1/32 = 0.03125`, two-sided `2/32 = 0.0625`; matches `p5b0_statistics.py::exact_sign_flip` and P5-B1 results | PASS |
| Aggregate ranking reversal | Primary N3 and N9 aggregate rankings both `pretrained_cbramod`; no primary aggregate reversal; participant strict reversals `1/5`, universe-draw strict reversals `20/48`; C-fixed B720 control has aggregate reversal (nuance recorded) | PASS WITH NUANCE |
| Pearson r vs common-reference NMSE | BP `r` higher than PT in all four primary condition cells while BP NMSE higher/worse in all four; secondary-only caveat recorded | PASS |
| Per-universe interactions | Stored/recomputed exact values match approximate external values (`-0.041815480632820874`, `-0.0014162343697038818`, `-0.0498125689365885`, `+0.00031236338149850387`); overlap/non-independent note preserved | PASS |
| Upper-alpha boundary frequency | `BP_N3` Arm A upper `alpha=1000` in `16/48` B1440 configs and `22/48` B720 configs; `0/48` BP_N9 B1440; `0/384` lower-boundary Arm A hits; public max/mean/min summary consistent | PASS WITH PRECISION |
| Fixed-complexity magnitude vs selected-alpha | B1440 C-fixed `-0.12887721719797268` vs Arm A `-0.02318298013940363` (5.559×); B720 `-0.08016929150074018` vs `-0.050119370154905196` (1.600×); controls separate from primary | PASS |
| P4-B0 B360 attenuation | B360 C-fixed `-0.005155327536705047` (8/12 negative, screen fail) vs selected-alpha `-0.03874953708458547` (10/12, pass); fixed-df 3.6 vs 14.4 caveat documented | PASS WITH CAVEAT |
| Tie-break wording correction | Historical wording `lowest normalized alpha (stronger regularization)` confirmed in `p5b0_fitting.py` (and historical P3/P4 fitting metadata); corrected prospective wording states lower alpha = weaker L2 penalty/less shrinkage; exact-tie audit found **0/384** outer mean-curve ties and **0/1,152** inner-fold ties; no numerical consequence in accepted `run_04`/P5-B1 | PASS |

## 4. Deliverable, source-manifest and protocol-consistency checks

| Area | Fresh verification evidence | Status |
|---|---|---|
| Required P6-A0 documents | All 12 required `P6A0_*.md` documents present and non-trivial; two required machine-readable JSONs present and parseable; `p6a0_verify.py` static verifier present; no large/binary/private payload files in p6 directory | PASS |
| Source manifest | Schema `eeg-fmri.p6a0.source-manifest.v1`; starting commit, target cohorts, six model sources, required literature entries, primary URLs/revisions/checkpoint hashes/license/status fields present; CBraMod/REVE/Brain-OF/UBM LFS/SHA values match recorded metadata; EEGPT checkpoint bytes/SHA-256/license explicitly UNVERIFIED | PASS |
| Model qualification matrix | Schema `eeg-fmri.p6a0.model-qualification-matrix.v1`; exactly 8 candidate rows `C1,C2,F1,F2,F3,F4,M1,M2`; all required model fields present; seeds `[11,23,47,89,137]`; exact 19-channel order; historical support 33–533/501/567/200Hz/26ch; source-level decisions do not claim runtime qualification | PASS |
| Overlap audit | Overlap labels only allowed vocabulary; no `CONFIRMED_OVERLAP`; UBM all three targets `UNKNOWN_INSUFFICIENT_DISCLOSURE`; CBraMod/LaBraM/EEGPT/REVE/Brain-OF targets `NO_DOCUMENTED_OVERLAP`; caveat that no-documented ≠ proof of absence; source evidence/reasons present | PASS |
| Harmonization consistency | Exact 19 channel names in order present in doc/matrix; historical pre-trigger/epoch-centered 3201-sample contract and 16-s interval preserved; UBM two contiguous 8-s halves, EEGPT 256Hz-resampling/fallback, REVE 4D positions, LaBraM standard_1020 mapping, CBraMod 16×1s, Brain-OF 19×3200→950 tokens; dimensions/caches consistent; no extra context/causal replacement rule explicit | PASS |
| Conventional baseline consistency | Historical band power implementation/dims (520/380); covariance log-Euclidean LedoitWolf/matrix log/λ floor/upper triangle sqrt2 vs Riemannian affine-invariant tangent space explicitly distinguished; proposed combined dims 1924/1140; fold-local reference/scaler/PCA/training-only constraints and baseline-fairness sensitivities specified | PASS |
| Random-control consistency | Proposed seeds/five runs per architecture; matching contract covers architecture/preprocessing/tokenizer/position/output/pooling/dim/precision/readout; learned components/complications for CBraMod/LaBraM/REVE/EEGPT documented; fully random vs partially pretrained distinguished; participant-level seed aggregation/no n inflation; two-/four-architecture resource estimates present | PASS |
| Readout protocol | Extended grid `logspace(-7,5,13)` contains historical 11-point grid; boundary reporting tiers; corrected tie wording/rule; grouped inner validation/training-only standardization; numeric verification checks; PCA controls fitted only on allocated training observations inside inner folds and outer refits, no unallocated discovery leakage; no retrospective P5-B1 changes | PASS |
| Mechanistic plan | Both exact decomposition identities present with common-reference normalization closure; aggregation matching primary estimand; spectra/PR/effective rank/condition number; achieved df/boundary; covariance/subspace similarity and no unmatched CKA; autocorrelation/ESS assumptions; universe variability; three normalization-intervention arms with EEG-only/transductive labels and no BOLD access; no arbitrary 70% threshold; zero-variance handling explicit | PASS |
| Arithmetic checks | 15×501=7,515; support 33–533 count 501; 19ch dims 380/760/1140 and 26ch 520/1404/1924; alpha grid 13 points with all 11 historical points; per-model cache byte arithmetic matches; decomposition identities verified on random/zero-pred/constant-target arrays with max closure residual `4.44e-16` | PASS |
| Resource/environment audit | Refreshed quota/df/worktree sizes recorded (home 49.0/186.3 GiB; project group 24.2/25.5 TiB quota with ~1.3 TiB headroom at report time; global df not treated as quota); existing Python/torch/CUDA/packages audited read-only; isolated-env needs for UBM/Brain-OF (and recommended for REVE/EEGPT) documented; batch_gpu/120 A6000 TRES/no active jobs/no login GPU/no P6-A0 GPU job recorded; minimum/preferred/two-arch/four-arch/19ch package estimates tabulated | PASS |
| Roadmap/stop consistency | P6-A1/P6-B0/P6-B1/P6-C/P6-D/P7 stages defined; essential/conditional/optional/excluded inventory explicit; technical gates and technical-failure-vs-negative-finding rule; contradictory results retained; fMRI foundation latent prediction/privileged teacher deferred; P6-A1 authorization scope/caps marked **not authorized**; explicit STOP after P6-A0 | PASS |
| Public-safety/privacy scan | P6 deliverable files contain no `subNN-scanNN`-style participant/scan identifiers, no private absolute paths/home paths, no credentials/private keys/tokens, no raw arrays/checkpoints/private manifests; only public aggregate counts/hashes/source URLs; files all small text | PASS |

## 5. Fresh commands and results (final working-tree run)

- `python3 -m py_compile pilot/transfer/p6/p6a0_verify.py` → exit `0`.
- `python3 pilot/transfer/p6/p6a0_verify.py` → `P6-A0 static verification: checks=609, failures=0` (fresh run after this report is present; counts are printed by the script on the final working tree).
- JSON parse checks of `P6A0_SOURCE_MANIFEST.json` and `P6A0_MODEL_QUALIFICATION_MATRIX.json` → valid, no trailing/parse errors.
- Mathematical identity check on synthetic random/zero-prediction/constant-target series: primary and diagnostic decompositions match raw MSE to `≤4.44e-16`.
- Source metadata retrieval: primary paper/proceedings/arXiv/OpenAlex/GitHub/HF/OpenNeuro metadata checked on 2026-12-19; exact revisions/Hub SHAs/checkpoint bytes/LFS OIDs/license/access status recorded in `P6A0_SOURCE_MANIFEST.json`; no repository cloned into worktree, no checkpoint payload downloaded, no dataset payload accessed.
- Scope preservation commands: `git diff --name-only` confirms no modifications to historical P5/P4/P3/P2/P1 code/config/results/receipts; only new `pilot/transfer/p6/` files and permitted state/registry documentation updates; no shared environment modifications (`pip install`/conda/env edits), no GPU/Slurm submissions, no checkpoint or dataset payload acquisition occurred.
- Final commit/push and live remote branch/PR-head verification are performed after this working-tree verification and recorded in the final handoff; the commit includes only public-safe P6-A0 deliverables and state/registry updates.

## 6. Residual limitations and blockers carried forward

1. **No new model runtime qualification:** CBraMod/LaBraM new 19ch adapters and all REVE/EEGPT/Brain-OF/UBM paths remain source-level/pending P6-A1.
2. **EEGPT official checkpoint metadata unresolved:** Figshare file bytes/SHA-256/license not verified; third-party HF mirror not accepted as official. P6-A1 must resolve or mark technically unqualified.
3. **REVE license/access review pending:** custom responsible-use license/no-redistribution/privacy terms must be accepted/reviewed before weight use; isolated environment with `transformers==4.56.2` needed.
4. **UBM/Brain-OF isolated environments and license:** Python ≥3.12/neuroai stack (UBM) and Python 3.14/PyTorch 2.10 (Brain-OF) not present in current verified envs; CC BY-NC 4.0 weight terms require acceptance/review.
5. **Harmonization conditionals:** UBM 19-channel MNI305 coordinate source and two-8s window runtime; EEGPT 256Hz/16-s (or predeclared fallback) memory/preprocessing; Brain-OF dataset-specific preprocessing vs common-release support; all need P6-A1 freeze/qualification.
6. **Overlap disclosure limitations:** UBM released checkpoint subset/records not fully public (`UNKNOWN_INSUFFICIENT_DISCLOSURE`); Brain-OF dataset-count discrepancy (37 vs ~40 vs 51 entries); other models have `NO_DOCUMENTED_OVERLAP` but record/subject-level absence is not proven. No `CONFIRMED_OVERLAP` was found.
7. **Resource estimates:** new-model GPU time/memory/cache figures are planning estimates; P6-A1 must profile actual batches/scans and recheck dynamic A6000 availability/quota before full P6-B1/C/D resources. Group quota is ~94.9% of quota at snapshot with ~1.3 TiB headroom.
8. **Scientific limits preserved:** P6-A0 makes no new scientific claim, no universal novelty claim, no independent external validation claim; P5-B1 remains bounded internal confirmation on five now-exposed participants; P4-S0 NO-GO and ACM MM isolation remain preserved.
