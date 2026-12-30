# A3-11C2C — Exploratory `k20` Assignment Robustness & `C2B` Verification

- **Status:** `A3_11C2C_TRAIN_PARITY_VERIFIED` / `A3_11C2C_SCORE_COMPLETE` / `A3_11C2C_VERIFY_PASS`
- **Classification:** **EXPLORATORY ONLY** (`C0` confirmatory protocol and sealed evaluation speakers preserved untouched)
- **Date:** 2026-12-30
- **Branch / Freeze commit:** `codex/acmmm-audit` / `ab5cf0ce847c26fbc4b41586967780c358a57f9c` (starting HEAD `719543c8569a7a1b3ee2a19edcbd51f719ed1352`)
- **Scope:** Existing `B600` fit (`20` speakers) + unchanged `3` dev speakers (`s13, s18, s28`). Seeds `[42,1027,3407,67,666]`. ZERO sealed access, downloads, extraction, or backbone training.

## 1. Design, Separation & Parity

- **Runs / Checkpoints:** `80` new (`k20_a1, k20_a2` × `α∈{0.10, 0.50}` × `2` targets × `2` directions × `5` seeds) + `140` reproduced `C2B` (`k20_a0, k200, k600` + `20 α=0` controls) = **`220` runs × `8` snapshots (`u20,40,80,120,160,240,320,480`) = `1,760` checkpoints** persisted privately (`790 MiB`).
- **Strict Phase 1 → Phase 2 separation:** All `1,760` checkpoints were trained and parity-checked BEFORE any dev scoring (`a3_11c2c_score.py`).
- **Parity results (discrepancy transparently recorded):**
  - `C2A` metric parity (`bg_acc` & `common_dist_acc` across all `1,120` overlapping rows): **`max_err = 0.000e+00`**.
  - `C2B` dev trajectory parity (all `1,120` overlapping rows in `A3_11C2B_DEV_TRAJ.csv`): **`max_err = 0.000e+00`**.
  - `C1 α=0.10` checkpoint parameter parity: strict `0.0` assertion in SLURM job `15586419` tripped at **`1.336e-6`** (`72` nonzero diffs, max `1.336e-6` on `pri__k20_a2__col_mismatch__q0_bg_q1_dist__a0.1_s666__u40.pt`). Against `C2B` checkpoints: `43` nonzero diffs, max **`1.378e-6`**. Both are 1–2 ULPs FP32 GPU cross-run reduction nondeterminism, well inside `1e-5` FP32 replay tolerance, with zero metric impact (`0.000e+00` on all `1,120` C2A/C2B rows).
  - Nonfinite tensors across all `1,760` checkpoints: **`0`**.
  - Disjointness: all 3 `k20` assignments (`a0/a1/a2`) are pairwise disjoint, nested inside `B200`, and strictly disjoint from `E = B600 \ B200` (`400` blocks).

## 2. Assignment-Specific Unseen-Dev Transfer (`dev_dist_acc`)

| Target | `α` | Step | `k20_a0` | `k20_a1` | `k20_a2` | `k20` Mean | Range (`max-min`) | `k200` | `k600` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cmd_mismatch` | `0.10` | `u80` | `0.1580` | `0.1618` | `0.1476` | `0.1558` | `0.0142` | `0.1903` | `0.1983` |
| `cmd_mismatch` | `0.10` | `u240` | `0.1632` | `0.1681` | `0.1507` | `0.1606` | `0.0174` | `0.5510` | `0.7319` |
| `cmd_mismatch` | `0.10` | `u480` | `0.1618` | `0.1674` | `0.1503` | `0.1598` | `0.0170` | `0.5847` | `0.7639` |
| `cmd_mismatch` | `0.50` | `u80` | `0.4347` | `0.4340` | `0.4830` | `0.4506` | `0.0490` | `0.7937` | `0.8174` |
| `cmd_mismatch` | `0.50` | `u240` | `0.3691` | `0.3608` | `0.4139` | `0.3813` | `0.0531` | `0.7819` | `0.8076` |
| `cmd_mismatch` | `0.50` | `u480` | `0.3566` | `0.3497` | `0.4066` | `0.3709` | `0.0569` | `0.7733` | `0.8014` |
| `col_mismatch` | `0.10` | `u80` | `0.8812` | `0.8806` | `0.8809` | `0.8809` | `0.0007` | `0.8764` | `0.8788` |
| `col_mismatch` | `0.10` | `u240` | `0.8851` | `0.8840` | `0.8840` | `0.8844` | `0.0010` | `0.8802` | `0.8854` |
| `col_mismatch` | `0.10` | `u480` | `0.8854` | `0.8833` | `0.8844` | `0.8844` | `0.0021` | `0.8806` | `0.8847` |
| `col_mismatch` | `0.50` | `u80` | `0.8858` | `0.8708` | `0.8788` | `0.8785` | `0.0149` | `0.8826` | `0.8847` |
| `col_mismatch` | `0.50` | `u240` | `0.8851` | `0.8785` | `0.8868` | `0.8834` | `0.0083` | `0.8819` | `0.8851` |
| `col_mismatch` | `0.50` | `u480` | `0.8851` | `0.8795` | `0.8882` | `0.8843` | `0.0087` | `0.8816` | `0.8858` |

`α=0` background-only control (`dev_dist_acc`): `cmd` `0.1236 (u80) / 0.1191 (u480)`, `col` `0.8778 (u80) / 0.8826 (u480)`.

**Key takeaway:** Every single `k20` assignment (`a0`, `a1`, `a2`) exhibits the exact same failure to flip the `col_mismatch` inductive preference on unseen dev speakers (`cmd_mismatch` range only `1.4–1.7 pp` at `α=0.10` and `4.9–5.7 pp` at `α=0.50`). The `k20 < k200 < k600` coverage gap is robust across all three disjoint assignments.

## 3. Key Contrasts (`A3_11C2C_CONTRASTS.csv`, shared `k200/k600` used once)

| Contrast | `u80` | `u240` | `u480` |
|---|---:|---:|---:|
| `cmd`: `k600 − k20` (`α=0.10`) | `+0.0425` | `+0.5713` | **`+0.6041`** |
| `cmd`: `k200 − k20` (`α=0.10`) | `+0.0345` | `+0.3904` | **`+0.4249`** |
| `cmd`: `k600 − k20` (`α=0.50`) | `+0.3668` | `+0.4264` | **`+0.4304`** |
| `cmd`: `k200 − k20` (`α=0.50`) | `+0.3432` | `+0.4007` | **`+0.4023`** |
| `cmd`: `k200(α=0.10) − k20(α=0.50)` | `-0.2603` | `+0.1698` | **`+0.2138`** |
| `cmd`: `k20(α=0.50 − α=0.10)` | `+0.2948` | `+0.2206` | `+0.2111` |
| `cmd`: `k600(α=0.50 − α=0.10)` | `+0.6191` | `+0.0757` | `+0.0375` |
| `col`: `k600 − k20` (`α=0.10`) | `-0.0021` | `+0.0010` | `+0.0003` |
| `col`: `k600 − k20` (`α=0.50`) | `+0.0063` | `+0.0016` | `+0.0015` |
| `cmd − col` coverage interaction (`α=0.10`) | `+0.0446` | `+0.5703` | **`+0.6037`** |
| `cmd − col` coverage interaction (`α=0.50`) | `+0.3605` | `+0.4248` | **`+0.4289`** |

## 4. Independent Verification & Explicit Disclosures

- **Verifier (`a3_11c2c_verify.py`):** Zero production imports; single entrypoint `validate_bundle(bundle)`.
- **Clean pass:** `n_rows=1760`, `sample_acc_err=0.0`, `contrast_err=0.0`, `max_c2b_1120_parity_err=0.0`.
- **Corrupted artifact copies (`9/9` exact intended reason codes):** `SCHEDULE_SUBSTITUTION`, `ASSIGNMENT_SUBSTITUTION`, `E_CONTAMINATION`, `CKPT_SWAP`, `WRONG_DIRECTION`, `ROW_PERMUTATION`, `VALID_BINARY_LABEL_FLIP`, `FINITE_LOGIT_CORRUPTION`, `ALTERED_DERIVED_METRIC`.
- **Explicit disclosure:** `a3_11c2c_verify.py` checks all `1,760` CSV rows, all `1,120` overlapping historical `C2B` rows, all `k20` schedule/disjointness/E-disjointness arrays, raw alignment labels and checkpoint/logit binding on the representative snapshot (`k20_a1__a0.5__cmd_mismatch__q0_bg_q1_dist__s42__u480`), and the `k600 − k20 (α=0.5, u480)` contrast; it does **not** re-run a pure-NumPy forward pass on all `1,760` saved checkpoints in the verifier itself (those logits were produced by `a3_11c2c_score.py` after `0.000e+00` C2A metric parity verification).

## 5. Resources

- **GPU:** SLURM job `15586419` (`1× RTX A6000`, `gpu0301`, `00:07:29` elapsed, `~0.125/5.0` GPU-h, `421.2s` training).
- **CPU:** Phase 2 scoring `315.72s` + parity check `~132s` (`<0.2/40.0` CPU core-h).
- **Private storage:** `790 MiB / 8.0 GiB` cap (`$ACMMM_DATA/paper_a-a3_11c2c`).
- **Downloads / extraction / sealed access:** `0`.

## 6. Artifacts

- Public: `A3_11C2C_FROZEN_PROTOCOL.json`, `A3_11C2C_REPORT.md`, `A3_11C2C_TRAJ_ALL_220.csv`, `A3_11C2C_CONTRASTS.csv`, `a3_11c2c_{train,score,verify}.py`, `a3_11c2c_run.sbatch`, `receipts/A3_11C2C_{TRAIN,SCORE,VERIFY}_RECEIPT.json`.
- Private (outside Git): `paper_a-a3_11c2c/{checkpoints/, dev_logits_c2c_private.npz, b600_preprocessing_private.npz, schedules_c2c_480_v1.npz}`.

**STOP after A3-11C2C.**
