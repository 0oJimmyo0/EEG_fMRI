# A3-5 Scientific Report — Independent Method Generalization (MSCR)

**Status:** `A3_5_COMPLETE_VERIFIED_STOP_AFTER_A3_5`  
**Final classification (frozen decision tree):** **`MIXED_OR_INCONCLUSIVE`**  
**Branch / Starting HEAD / Frozen Protocol:** `codex/acmmm-audit` / `9bfe01141e5940da679ff3b5ef366f4a6ba7472a` / `2fa30119cedd8489ad5714cb8eef0a2b332c23172aa39707f148e16b312bbbcd`  
**Frozen protocol:** [A3_5_FROZEN_PROTOCOL.json](A3_5_FROZEN_PROTOCOL.json) · **Receipt:** [A3_5_FROZEN_PROTOCOL_RECEIPT.json](receipts/A3_5_FROZEN_PROTOCOL_RECEIPT.json)  
**Gate evidence:** Gate 0 [ADDENDUM](A3_5_GATE0_ADDENDUM.md) / [receipt](receipts/A3_5_GATE0_AUDIT_RECEIPT.json) · Gate 1 [SOURCE-FIDELITY MATRIX](A3_5_SOURCE_FIDELITY_MATRIX.md) / [receipt](receipts/A3_5_GATE1_FIDELITY_RECEIPT.json) · Gate 2 [PREP](receipts/A3_5_GATE2_PREP_RECEIPT.json) · Gate 3 [RESULTS](receipts/A3_5_GATE3_RESULTS_RECEIPT.json) / [AGGREGATE CSV](A3_5_AGGREGATE_TABLE.csv) · Gate 4 [VERIFY](receipts/A3_5_GATE4_VERIFY_RECEIPT.json) · [RESOURCES](receipts/A3_5_RESOURCE_ACCOUNTING_RECEIPT.json)  
**Compute & Storage:** conservative **`6.2156 / 12.0` A6000 GPU-h** (5 allocations: 2 canceled first-attempt shards `00:53:25` each + 2 completed shards `02:10:37`/`02:11:59` + `00:03:30` verifier; max 2 concurrent); **`24.95 / 60.0` CPU core-h** (allocated + CPU-only); **`0.086 / 6.0` GiB** new storage; `0` dataset downloads; `0` package installs; reference transfer `12,087,889` apparent bytes (≤30 MiB cap).

---

## 1. Gate 0 — Preflight & Independent A3-4R Verification

- Preflight: clean tracked worktree, local = remote = expected HEAD `6a700684…`, branch `codex/acmmm-audit`.
- Independent zero-production-import reconstruction from saved logits/manifests/features:
  - A3-4 `420` outputs: `0` non-converged temp fits; all `B_full` primary CIs/TOST, per-mapping, LOMO and LOSO statistics exact (`max_err = 0.0`); `raw M_B=-0.0035` (TOST `p_bonf=0.00872`), `cal M_B=-0.0006` (`6.42e-8`), `cal D_arch=+0.0124 [+0.0047,+0.0200]`.
  - A3-4 confusion-channel probes/matrices exact (`0.0`), predicted gaps `+0.00714/+0.00732/+0.00868` vs oracle `+0.30805` (BFGS tolerance `1.5e-7`).
  - A3-4R Gate 2 (`90` CREMA-D + `120` CoMM) and Gate 3 (`200` noise) statistics reconstructed exactly; actual CoMM `val_sel`/`val_cal` image overlap `= 0`; fit/val overlap `= 0`; self-pairs `= 0`; recomputed `(n_vs,n_vc)` matches saved files; all 50 Gate-3 probe predictions re-fit (`acc` exact, gaps within `1.3e-8`).
- Seven real tamper injections on temporary copies were rejected (logits, temp, scalar, weights, split, manifest overlap, probes/verdict); temporary copies deleted; all historical artifact hashes unchanged.
- **A3-2R vs A3-4R clean `D_arch` explanation:** A3-2R `all_10` = `+0.2290` vs A3-4R `sigma=0` 5-pool A3-4-architecture = `+0.2956`. Reconstructed components: seed cohort `all_10→orig5` `-0.0100`, init averaging `-0.0121`, residual `+0.0888` explained by documented A3-2R vs A3-4/A3-4R implementation differences: LayerNorm on encoder outputs in A3-4/A3-4R (absent in A3-2R), A3-2R `wd` grid `{1e-4,0.01}` (selected `0.01` in `54/80` CoMM `B8190` runs) vs A3-4R fixed `wd=1e-4`, and one-init/isolated batch-generator vs two-init/default RNG. Both audits agree on strong positive clean CoMM `D_arch`.

## 2. Gate 1 — MSCR Source & Fidelity Qualification

- **Pinned reference:** `chenxinyu991-collab/MSCR` commit **`bba18bae0090819062a30e8b9517f2a141ca41f5`**; paper **arXiv:2610.24395v2** (NeurIPS 2026). License: **no root-level LICENSE file**; only bundled third-party licenses; read-only private clone; no official source copied into the public repo.
- **Source-fidelity matrix:** [A3_5_SOURCE_FIDELITY_MATRIX.md](A3_5_SOURCE_FIDELITY_MATRIX.md).
- Exact official semantics implemented and parity-verified (`15/15` checks):
  - task loss `CE(joint)+CE(u1)+CE(u2)` (matched across all arms);
  - anti-dominance JSD smooth-max (`τ=10`); synergy hinge `relu(m+CE(joint)−CE(0.5(u1+u2)))` with detached reference; detached proficiency gate `σ(κ(min(l1,l2)−τ))`;
  - gradient routing verified: FSR-only gradients to encoders `0.0`, unimodal heads `0.0`, fusion `>0`; task gradients all groups `>0`;
  - parity: JSD `0.0`; primitive loss `0.0`; permuted operator `1.19e-7`; gradient `0.0`; 3 AdamW steps `0.0`; zero-penalty vs Vanilla loss/grad/step `0.0`; finite-diff `3.5e-10`; inference deterministic & joint-only.
- Documented discrepancies resolved before freeze: paper Table 6 (gated, `λdom=0.02`, `λsyn=0.03`, `gate_tau=1.5`) vs released CREMA-D config (gate disabled, `λsyn=0.05`, `gate_tau=1.2`) → **paper gated formulation used**; MCR parent losses **excluded** (paper Appendix D "MSCR-only"); activation interval adapted to benchmark schedule **inclusive `[1,20]`** (official paper `[10,30]`, config `[3,12]`); fusion adapted to benchmark CONCAT + auxiliary unimodal heads. Full disclosure in matrix.

## 3. Gate 2 — Frozen Protocol & Preparations

- **Domains:** CoMM `perm_no_self` `B1026`/`B8190`, mappings `M0_contig`/`M1_strided`, tasks A/B, `SEEDS=[42,1027,3407,67,666]` → pools `seed42..seed4042`, image-disjoint `val_sel`/`val_cal` (A3-4R design); CREMA-D Protocol R `B_full`, mappings `G0/G1/G2`, tasks A/B, existing speaker roles, same 5 seeds.
- **Five architecture-matched arms:** `VANILLA`, `MSCR_FULL`, `MSCR_DOM_ONLY`, `MSCR_SYN_ONLY`, `INTACT_L2`. Shared encoders `512→64→64 GELU` + LayerNorm, CONCAT fusion `128→64 GELU→3`, auxiliary unimodal heads `64→3`; matched supervision (`CE joint+u1+u2`), AdamW `lr∈{1e-3,3e-3}`, `wd=1e-4`, batch 256, max 100 epochs, patience 20, matched candidate order/initialization/minibatch order; independent shuffle generator.
- **Tuning opportunities:** regularized arms each 2 lr × 7 penalty candidates = 14 fits/cell (MSCR multiplier grid `{0.25,0.5,1,2,4,8,16}`, L2 grid `{1e-5,1e-4,1e-3,1e-2,0.1,1,10}`); Vanilla 2 lr × 1 = 2 fits/cell.
- **Prepared:** `10` CoMM splits verified image-disjoint (`max_actual_overlap=0`), all CREMA-D role speaker overlaps `0`, 15 manifests verified. Protocol frozen **before** outcomes; total planned `350` cells.
- **Analysis audit note (systematic debug):** initial Gate 3 analysis had a CREMA-D speaker-NLL cache key missing `task`, which produced exact-zero `D_method`; root cause identified, key fixed, analysis rerun from saved artifacts before any commit/report. No change to protocol or training.

## 4. Gate 3 — Selectivity Evaluation

**Primary family:** CoMM `B1026` raw NLL, `MSCR_FULL` vs `VANILLA`, paired generation-pool t (`n=5, df=4`), Bonferroni `M=2`, TOST margin `±0.01` nats. `G_t = NLL(VANILLA)_t − NLL(METHOD)_t`, `D_method = G_B − G_A`.

| Primary contrast | Mean [Bonf 95% CI] | `p_two_bonf` | TOST `p_bonf` |
|---|---:|---:|---:|
| `G_A` | `+0.0022 [-0.0005,+0.0049]` | `0.0948` | `0.00056` (equiv. within ±0.01) |
| **`G_B`** | **`-0.0059 [-0.0324,+0.0207]`** | **`0.9677`** | `0.6153` |
| **`D_method`** | **`-0.0081 [-0.0345,+0.0184]`** | **`0.6926`** | `0.8108` |

**Secondary families:**
- **CoMM `B8190` raw `MSCR_FULL` (`M=2`):** `G_A -0.0961 [-0.2734,+0.0813]` (`p=0.263`), `G_B -0.0230 [-0.0921,+0.0461]` (`p=0.619`), `D_method +0.0731 [-0.0453,+0.1914]` (`p=0.194`) — no gain.
- **Component ablations CoMM `B1026` raw (`M=4`):** `MSCR_DOM_ONLY` `G_A +0.0001`, `G_B +0.0006`, `D +0.0005` (all TOST-equivalent within ±0.01; `p` `0.760/0.106/0.154`); `MSCR_SYN_ONLY` `G_A +0.0021` (`p=0.149`), `G_B -0.0062` (`p=1.0`), `D -0.0084` (`p=1.0`). Both components negligible on primary domain.
- **CREMA-D `B_full` `MSCR_FULL` (`n=14` speakers, `df=13`, `M=4`):**
  - raw NLL: `G_A +0.0012 [+0.0009,+0.0016]` (`p_bonf=6.0e-7`), `G_B +0.0014 [+0.0009,+0.0019]` (`p_bonf=1.1e-5`), **`D_method +0.0002 [-0.0004,+0.0008]` (`p=1.0`, TOST equivalent within ±0.01)** — tiny non-selective raw gain (≈`0.1%` accuracy change, not selective).
  - calibrated NLL: `G_A +0.0001`, `G_B +0.0001` (`p=0.154/0.524`), `D -0.00003` (`p=1.0`) — vanishes after calibration.
- **Direct generic logit-L2 comparison (`MSCR_FULL` vs `INTACT_L2`, `H_B=NLL(L2)_B−NLL(MSCR)_B`, `H_D=D_MSCR−D_L2`):**
  - CoMM `B1026` (`M=2`): **`H_B = -0.1055 [-0.2021,-0.0089]` (`p_bonf=0.0377`)** and **`H_D = -0.0870 [-0.1722,-0.0017]` (`p_bonf=0.0469`)** — L2 significantly **better than MSCR_FULL** on CoMM `Task_B` NLL and selectivity. `INTACT_L2` vs Vanilla point estimates `G_A +0.0207`, `G_B +0.0996`, `D +0.0789` (all `p_bonf≈0.055–0.079`, not Bonferroni-significant).
  - CoMM `B8190`: `H_A = -0.1603` (`p=0.0227`, L2 better Task A), `H_B=-0.0886` (`p=0.071`); L2 `G_A/G_B ≈ +0.064/+0.066` vs MSCR negative.
  - CREMA-D raw: `H_B=-0.0141` (`p=0.320`); L2 raw `G≈+0.0155` but calibrated `-0.0018`; L2 conditional recovery `.249` vs MSCR `.124` on `Task_B`.
- **Aggregate metrics** (mean over 5 seeds × mappings; full table [A3_5_AGGREGATE_TABLE.csv](A3_5_AGGREGATE_TABLE.csv)):

| Domain / Budget / Task | Arm | raw NLL | cal NLL | Acc | ECE | Cond. rec. |
|---|---|---:|---:|---:|---:|---:|
| CoMM `B1026` Task_A | VANILLA / MSCR_FULL / L2 | `.6763 / .6741 / .6556` | `.6379 / .6378 / .6297` | `71.8 / 71.8 / 72.9%` | `.071 / .070 / .070` | `.526 / .528 / .551` |
| CoMM `B1026` Task_B | VANILLA / MSCR_FULL / L2 | `.6893 / .6951 / .5896` | `.5870 / .5920 / .5748` | `74.8 / 74.5 / 76.9%` | `.100 / .101 / .062` | `.430 / .434 / .495` |
| CoMM `B8190` Task_A | VANILLA / MSCR_FULL / L2 | `.3057 / .4018 / .2415` | `.2480 / .2362 / .2270` | `93.1 / 93.3 / 93.5%` | `.045 / .054 / .037` | `.900 / .896 / .901` |
| CoMM `B8190` Task_B | VANILLA / MSCR_FULL / L2 | `.2873 / .3103 / .2216` | `.2132 / .2080 / .2180` | `93.8 / 93.5 / 93.7%` | `.042 / .047 / .035` | `.858 / .851 / .871` |
| CREMA-D `B_full` Task_A | VANILLA / MSCR_FULL / L2 | `1.0034 / 1.0021 / .9821` | `.9626 / .9625 / .9660` | `54.7 / 54.6 / 55.1%` | `.092 / .090 / .074` | `.322 / .326 / .347` |
| CREMA-D `B_full` Task_B | VANILLA / MSCR_FULL / L2 | `.9969 / .9954 / .9813` | `.9615 / .9614 / .9633` | `53.0 / 53.0 / 54.7%` | `.100 / .097 / .076` | `.123 / .124 / .249` |

- **Diagnostics:** mean eval gate `0.054` (CoMM) / `0.070` (CREMA-D); mean perturbation sensitivities `s1,s2 ≈ 0.28/0.27` (CoMM) and `0.088/0.061` (CREMA-D); MSCR tasks kept active `[1,20]`; conditional recovery nearly identical Vanilla vs MSCR except component/L2 differences above. `MSCR_DOM_ONLY` mirrors Vanilla; `MSCR_SYN_ONLY` mirrors `MSCR_FULL`.
- **Boundary saturation (frozen grid limitation):** MSCR arms selected maximum multiplier `16` in **`50/70` (FULL), `44/70` (DOM), `49/70` (SYN)** cells; **CREMA-D `29–30/30` cells per MSCR arm hit multiplier `16`** (CoMM `21/40` FULL, `21/40` SYN, `14/40` DOM). `INTACT_L2` had `0/70` upper-boundary hits (2/70 lower). Thus the frozen MSCR scale grid was under-scaled for this benchmark; **no adaptive grid expansion was performed after outcomes** (protocol frozen).
- **Verdict (frozen decision tree, branch 5):** `mscr_gb_pos=FALSE`, `mscr_d_pos=FALSE`, `mscr_ga_pos=FALSE`, `l2_gb_pos=FALSE` (L2 vs Vanilla `p_bonf=0.055`), `hb_pos=FALSE` (H_B negative) → **`MIXED_OR_INCONCLUSIVE`**. There is **no evidence of selective interaction gain**; MSCR yields negligible/non-selective effects on CoMM and only a tiny calibrated-vanishing raw gain on CREMA-D; the generic intact logit-L2 control has larger favorable point estimates and significantly outperforms `MSCR_FULL` on CoMM `Task_B` and selectivity (`p_bonf=0.038/0.047`).

## 5. Gate 4 — Independent Verification & Verdict

- **Zero-production-import verifier `a3_5_verify.py`:** **`A3_5_GATE4_VERIFIED` (13/13 checks)** on CPU/GPU:
  - `350/350` cells present, metadata in frozen grids, `0` unexpected files;
  - all raw/cal metrics reconstructed exact (`max_err=0.0`); strict recalibration exact (`temp_err=0.0`, `cal_err=0.0`);
  - actual CoMM image overlap `= 0`;
  - all primary/secondary statistics, CIs, TOST, verdict reconstructed (`stat_max_err=1.73e-13`), verdict `MIXED_OR_INCONCLUSIVE`;
  - all `70/70` seed42 weights forward logits/unimodal logits exact (`max_err=0.0`), MSCR diagnostics reconstructed (`1.19e-7`);
  - **8 representative full fits replayed from scratch** across both domains/arms (CoMM `B1026` M0 Task_A Vanilla + Task_B all 4 regularized arms; CREMA-D G0 `B_full` Task_A Vanilla + Task_B MSCR_FULL/INTACT_L2): lr/pen/epoch selection exact, `val_nll`/logits/cal-temp/raw-NLL errors **`0.0`**;
  - **6 real artifact corruption tests** on temporary copies (logits, temp, scalar, weights, split overlap, verdict) all rejected; temp copies deleted.
- **Comparison with prior SynIB evidence:** Prior A3-3A/3B/A3-4R found random-mask SynIB Gaussian-KL produced large **generic regularization** gains on CoMM (matched/beaten by intact Gaussian-KL and logit-L2), with no masking-specific or Task-B-selective benefit; CREMA-D attenuated replication and equivalence of masked vs intact. A3-5 extends this to MSCR: frozen primary and secondary results show **no selective interaction gain** on CoMM; on CREMA-D only a tiny non-selective raw NLL gain that disappears after calibration and is not selective; generic intact logit-L2 is at least competitive and significantly better than MSCR on CoMM `Task_B`/selectivity. Causal mechanism claims are limited to these ablations (no general claim against MSCR with larger penalties, MCR parent losses, or end-to-end backbones).
- **Limitations:** MSCR multiplier grid saturated at upper bound (especially CREMA-D) → MSCR effect may be under-estimated; `n=5` CoMM pools (`df=4`) low power; synthetic Task A/B relabeling; frozen encoder features; MCR prior-work component excluded by design; irregular official configs/license documented; no adaptive post-outcome grid expansion.

**Explicit STOP after A3-5.** No new datasets, backbone training, sealed evaluation, manuscript preparation, ICME, or Paper B work executed.
