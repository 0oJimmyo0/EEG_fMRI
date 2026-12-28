# A3-10A Recommended Executable Contract (Not Executed)

**Status:** Recommendation only; requires separate explicit approval and a fresh pre-outcome committed freeze before any model training or scoring. Do not relax any control below without a new versioned protocol and audit.

## Scope and conditions
- CPU-only; CoMM pin `f1fc87f889892ac6d61ee31659e0f1c46c249d58`; seeds `[42,1027,3407,67,666]`; directions {up, down}; alpha {0.01, 0.10}; k {1, 10, 170}; three assignment streams; targets {color_diff, texture_diff}; paired across targets.
- Primary grid: 2×2×3×5×3×2 = 360 FUSE2 runs. Recommended matched additive control: 360 ADD2 runs on identical schedules/supports (same grid) using exact additive-bound checks; keep primary FUSE2 analysis separate from control arm.
- Reuse the frozen A3-10A private inventories/schedules and A3-9E standardization byte-identically. Do not regenerate supports or refit standardization; verify all private manifests hashes and public protocol hash before launch.

## Fixed training/evaluation contract
- Model/trainer: exact `a3_8b_core.ArmModel` FUSE2/ADD2 (82,370/74,244 params), AdamW lr 0.001 wd 1e-4, single-thread deterministic CPU, per-seed initialization/seed conventions from A3-9E/A3-9F; fixed 20 epochs; no validation selection/early stopping/calibration/tuning.
- Schedule/loss exactly as A3-10A frozen protocol: 170 updates/epoch × (160 background rows + 16 distinguishing rows); repeat distinguishing rows 170/17/1 for k=1/10/170; background endpoint fixed by direction; stream-local weighted mean normalization with explicit `(1-alpha)*background_loss+alpha*distinguishing_loss`; no cross-stream minibatch weight normalization; same deterministic epoch schedule each epoch; record stream/row mass/state checks at runtime and fail closed on drift.
- Evaluation: fixed A3-9D/A3-8G evaluation role (171 blocks, 5,472 rows, shape-equal weights, half-credit ties), identical metrics to A3-9E/A3-9F (intended/alternative U/AUROC/accuracy, four-state means DC/DT/DCT, state/agreement/conflict accuracy, identities, additive bounds). No sealed/test data, no evaluation selection. Predeclare primary contrasts for support diversity k and loss mass alpha (and interaction) with shape-level paired analysis across 10 shapes (df=9), explicit multiplicity and sign-flip/LOSO sensitivity, before outcomes; all secondary analyses descriptive.
- Controls/verification: ADD2 additive-bound checks, fixed-role and standardization hashes, schedule/mass certificates, exact training replay of representative runs, independent zero-production-import verifier, deterministic synthetic batching checks, tamper sentinels. Preserve failures and all historical artifacts unchanged.

## Resource caps / stop
- Estimate based on measured A3-9F/A3-9E: FUSE2 360 runs ×20 epochs = 7,200 epochs ≈ 1.10 CPU core-h measured (conservative 1.5); both arms 720 runs = 14,400 epochs ≈ 2.2 CPU core-h (recommended cap 4.0 CPU core-h). GPU 0; private storage estimate ~0.7 GiB FUSE2-only or ~1.4 GiB both arms storing five primary epoch states per run; recommended cap 3.0 GiB; no downloads/installs/backbone/sealed; no new datasets/architectures.
- **STOP after the authorized endpoint**; no manuscript, ICME, Paper B, or follow-on stage without separate explicit approval. Historical failures/limitations preserved.
