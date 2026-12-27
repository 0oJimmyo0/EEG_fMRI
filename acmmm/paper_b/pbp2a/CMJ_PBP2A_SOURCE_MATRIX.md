# PB-P2A Source and Baseline Correspondence Matrix

**Scope:** WEAR real-data feasibility, development cohort `sbj_1..sbj_17` only; CPU-only; no downloads, installations, GPUs, backbone/JEPA training, external datasets, or `sbj_0`/sealed access. All official pins below were reused from verified local snapshots or PB-N3A/PB-N3B metadata; no new source download was performed.

| Reference / local artifact | Pin / provenance | Use in PB-P2A | Limits / distinctions |
|---|---|---|---|
| WEAR official repository | `https://github.com/mariusbock/wear` @ `65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba` | Official WEAR development feature/annotation semantics and temporal grid inherited through verified PB-N3A/B records (`PB-N3A_DATA_QUALIFICATION_REPORT.md`, `PB-N3B_DATA_VERIFICATION_SUMMARY.json`) | Processed features only; raw video/inertial acquisition not performed. I3D internal receptive field/optical-flow support and upstream normalization fit remain `UNVERIFIED`. |
| WEAR development cache | private verified pbn3a/pbn3b read-only caches | 17 participants × inertial(600)/visual(2048) features + annotation split; hashes verified in Gate0 | Original caches untouched; no `sbj_0`/test/validation/unacquired files accessed. |
| Platonic Reasoning | `https://github.com/galilai-group/platonic-reasoning` @ `214d2d8e9025b4cea17d89783381f972a8bfdb9d` | Official relative-trace ridge convention for arm A (`g=0.001`, centered anchor rows by unpaired feature means, affine intercept) | Local pinned snapshot reused; no Platonic training. |
| DSA | `https://github.com/mitchellostrow/DSA` @ `9cb5d770f42d8a8d6b0905c5f8feb59a6d7bd451` | Reference context for orthogonal/commutator operator alignment | No DSA optimization or extra tuning performed in PB-P2A. |
| lfmap | `https://github.com/marc0git/lfmap` @ `9371aa3e92859c690869d48a1a5a75ae96c17f9e` | Pinned reference context | No lfmap training; functional-map commutativity formulation implemented from frozen PB-P0/P1B math. |
| SOBI | Belouchrani et al., IEEE TSP 45(2):434–444, 1997, DOI `10.1109/78.554307` | Second-order joint-diagonalization basis for arm L using corrected PB-P1B-R convention `W=Py^{-1} Vy_matched diag(sign) Vx^T Px` | SOBI-style adaptation with frozen H={1,2,4,8}, deterministic Jacobi max100 sweeps, one-anchor whitened signs, min-cost signature assignment; not full official SOBI/fastDSA. |
| PB-P1B-R corrected core | public local snapshots `pbp1b_core.py` (`284340da...`), `pbp1b_erratum_v1.py` (`f9d53e35...`), `pbp0p1/pbp_core.py` (`3bc264d9...`) | Reused verified alignment solver, canonical Procrustes, Platonic ridge, deterministic Jacobi and corrected SOBI convention | Protocol and code hashes pinned in `CMJ_PBP2A_PROTOCOL_FROZEN.json`. |
| PB-P0/P1/P1B-R reports/decisions | frozen public records up to commit `d9aa024...` | Mathematical conventions, tolerance conventions and historical preservation | PB-P1B-R public-byte discrepancy reconciled additively by `CMJ_PBP2A_PBP1BR_BYTE_RECONCILIATION.json`; historical files unchanged. |

## Frozen PB-P2A method correspondence

- **A**: official Platonic relative-trace ridge `g=0.001` on anchors (unpaired feature-mean centering, affine intercept).
- **B**: matched-preprocessing anchor ridge `gamma=0.001`, no intercept.
- **C**: deterministic orthogonal Procrustes with canonical nullspace completion.
- **D/E/F/G**: anchor+commutator alignment with single-step, powered, direct h=2, and direct H={1,2,4,8} operators estimated by normalized-loss ridge `rho=0.001` on unpaired modality pools only.
- **H**: within-participant independently shuffled temporal operators (seeded RNG key `[8302,seed,rotation,modality_id,participant_slot]`), refit G.
- **I**: random-basis Haar orthogonal conjugations of G operators (key `[8304,...]`).
- **L**: corrected SOBI whitening/signs/inverse-whitening on standardized/PCA16 unpaired trajectories, with assignment and anchor sign resolution shared across directions.
- **GS**: global independent training-row shuffle across pooled unpaired participants, restore trajectory lengths, refit G (key `[8303,...]`).
- **SC**: same G solver with unpaired empirical zero-lag covariance replacing temporal operators; after component standardization covariance≈I, commutator trivial, anchor-only degeneracy reported.
- **High-pair B diagnostic**: matched ridge `gamma=0.001` on up to 2048 synchronized anchors at 1s grid (separate diagnostic ceiling only; never used for tuning or primary arm comparisons).
- **Sensitivity grids at m=16 only**: G lambda `{0.01,0.1,1,10,100}` and B matched ridge gamma `{1e-5,0.001,0.1,1,10}`; descriptive only.

## Claims / non-claims

- PB-P2A is a CPU-only development-cohort feasibility study on existing processed WEAR features. It is not a real-time, causal, wearable-support, energy-saving, deployment, or confirmatory-significance claim.
- Window-end availability follows the inherited official temporal-grid convention while the I3D internal receptive-field/flow support and normalization fit scope remain explicitly unverified.
- All negative outcomes, convergence limitations, overfitting/instability risks under repeated development reuse, and overlapping training-pool dependencies are reported descriptively.

## Implementation erratum retained

- Initial frozen `pbp2a_preprocess.py` (SHA `bad08444...`, preserved unchanged and still pinned by the frozen protocol) contained a scale-sentinel mask implementation bug that accidentally left feature index 0 at scale 1.0. Independent verification attempt 1 (job `15544539`) detected this before closeout; no tolerance was relaxed and no methodology changed. Corrected `pbp2a_preprocess_v2.py` (SHA `e7dd1add...`) implements the frozen declared standardization rule exactly; all 17 rotations were rescored (job `15544580`). Original attempt outputs/logs and the failed verifier receipt are preserved (`CMJ_PBP2A_ERRATUM_V1.json`, `CMJ_PBP2A_INDEPENDENT_VERIFICATION_ATTEMPT1_FAILED_RECEIPT.json`).
