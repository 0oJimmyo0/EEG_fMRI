# A3-6R Scientific Report — Implementation, Underutilization and Performance Recovery Audit

**Status:** `A3_6R_COMPLETE_VERIFIED_STOP_AFTER_A3_6R`  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `9e0355ce697157584deb79f492e7617014f01fbd`  
**Frozen protocol SHA-256:** `831ea090946e4f7c89b42d75bd9ac521d23382443bf042fa840cf0f30459842a`  
**Pre-outcome analysis addendum SHA-256:** `698436a8f4e3bb0147f9762873a4f0974585908938bab993a45ae823b9adb4a6`  
**Receipts:** `receipts/A3_6R_FROZEN_PROTOCOL_RECEIPT.json`, `A3_6R_ANALYSIS_ADDENDUM_RECEIPT.json`, `A3_6R_GATE0_AUDIT_RECEIPT.json`, `A3_6R_GATE1_FIDELITY_RECEIPT.json`, `A3_6R_GATE2_DIAGNOSTICS_RECEIPT.json`, `A3_6R_GATE2_CHECKPOINT_RECEIPT.json`, `A3_6R_GATE3_RECOVERY_RECEIPT.json`, `A3_6R_GATE4_NOISE_RECEIPT.json`, `A3_6R_GATE5_VERIFY_RECEIPT.json`.  
**Gate reports:** [Gate 0](A3_6R_GATE0_AUDIT_REPORT.md) · [Gate 2](A3_6R_GATE2_DIAGNOSTICS_REPORT.md) · [Gate 3](A3_6R_GATE3_RECOVERY_REPORT.md) · [Gate 4](A3_6R_GATE4_NOISE_REPORT.md) · [Aggregate tables](A3_6R_AGGREGATE_TABLES.md)

**Label:** all new A3-6R work is a bounded sensitivity/mechanistic audit of exposed historical A3-4R/A3-5 outcomes; historical artifacts are preserved unmodified.

---

## 1. Gate 0 — Independent implementation audit

`A3_6R_GATE0_VERIFIED` (14/14 checks; see [Gate 0 report](A3_6R_GATE0_AUDIT_REPORT.md)). A3-5 (350 cells) and A3-4/A3-4R (420 + 90 + 120 + 200 files) reconstructed with exact label/index alignment, split disjointness (`max_img_overlap=0`), strict temperature refit (`max_err = 9.26e-8` A3-5; `4.22e-6` A3-4 historical tolerance), exact metrics/statistics/verdicts, and historical cache-key correction verified. **No material implementation defects found**; Gate 0 audit script-side fixes (job classification, historical temperature tolerance) are preserved in the receipt/log.

## 2. Gate 1 — Frozen protocol and pre-training fidelity

- Protocol frozen before any new outcomes (`831ea090…`), all arms/grids/budgets/contrasts/inference/multiplicity/decision criteria/resource caps specified; pre-outcome addendum (`698436…`) fixed exact contrast directions, F9 12-contrast resolution, decision precedence, and Gate 4 cell-count factor correction.
- Fidelity verified `A3_6R_GATE1_FIDELITY_VERIFIED` (7/7): official MSCR pin preserved (`bba18bae…`); official loss parity for ungated/released/extended configs `0.0`; **zero-penalty parity** for all six new/control arms (`0.0` loss/grad/AdamW-step); gradient routing exact (fusion-only L2 zero encoder/unimodal gradients; intact L2 reaches encoders); schedule boundaries verified (released epochs 3–12, ext/ungated 1–20, L2 fusion EP 1–20/ALL all epochs).

## 3. Gate 2 — Actual utilization diagnostics

`A3_6R_GATE2_DIAGNOSTICS_VERIFIED` (full detail in [Gate 2 report](A3_6R_GATE2_DIAGNOSTICS_REPORT.md)):

- **Exact replay parity:** 20 plain + 20 instrumented replays vs historical A3-5, max metric/logit error **`0.0`**; 200 penalty-response runs with historical-scale parity `20/20` max error **`0.0`**; 16 batch variants; FSR gradient outside fusion exactly `0.0`.
- **Gate/hinge utilization:** mean training gate `~0.026` CoMM / `~0.033` CREMA-D all epochs (`~0.025` / `~0.051` at selected checkpoints); gate >0.5 in `<1–2%` of examples; hinge active fraction `~0.36` CoMM / `~0.57` CREMA-D selected. Dominance gradient norm relative to task is tiny (`~0.002–0.003` selected; `~0.0014–0.0073` all epochs); synergy ratio `~0.007–0.026` selected. Dominance gradients oppose task gradients (selected cosine `−0.147` CoMM, `−0.616` CREMA-D); synergy gradients align positively (`+0.217` / `+0.198`).
- **Penalty response:** CoMM validation NLL edges down only slightly at scale 16–64 (`Task_B 0.6004→0.5954/0.6009`); CREMA-D validation NLL flat (`1.0417→1.0370`, `1.0487→1.0407` at 64) with **epoch 1 selected 100%** and extreme penalties (`64` for EXT, `16` ungated, `0.25` released). Batch order/size sensitivity is large (raw NLL delta `−0.124..+0.160`); per-batch gradient CV high (dominance `1.14`, synergy `2.11`).
- **Checkpoint vs training separation:** checkpoint diagnostics on clean features (`vs/vc/ev`) show stable low gates (CoMM `0.063/0.068/0.071`; CREMA-D `0.073/0.064/0.067`) and moderate hinge activity (`0.205/0.241/0.244`; `0.455/0.437/0.455`) — underutilization is training-time, not an evaluation-checkpoint artifact.
- **Preserved CPU failure:** an initial CPU re-derivation of non-seed42 checkpoints failed numerical replay parity (`max_err=14.17`) due CPU-vs-GPU float trajectory divergence; preserved as `A3_6R_GATE2_CHECKPOINT_CPU_ATTEMPT_FAILED_RECEIPT.json`. GPU rerun verified all 20 checkpoints with **max logit error `0.0`** (`A3_6R_GATE2_CHECKPOINT_VERIFIED`).

## 4. Gate 3 — Controlled recovery

`A3_6R_GATE3_RECOVERY_VERIFIED` (full tables in [Gate 3 report](A3_6R_GATE3_RECOVERY_REPORT.md)): 350/350 new cells; 210 historical files reused; restricted-first-7 selection reproduces historical `MSCR_FULL` **exactly** (`70/70`, `max_logits_diff=0.0`); selection grids exact; 70 family contrasts reconstructed with `0.0` error.

Key results:

- **CoMM B1026 raw:** no recovery for any arm; all primary contrasts non-significant (`MSCR_EXT R_NLL_B −0.0055 [−0.056,+0.045]`; `MSCR_UNGATED +0.0010 [−0.020,+0.022]`; `MSCR_RELEASED +0.0033`; all L2 routing contrasts ns). CoMM B8190 secondary likewise null.
- **CREMA-D raw:** tiny Task_B NLL improvement for `MSCR_EXT` (`R_NLL_B +0.0037 [0.0021,0.0053]`, p_bonf `5.71e-05`) and `MSCR_UNGATED` (`+0.0058 [0.0017,0.0100]`, p_bonf `0.0051`). Selectivity contrasts (`R_D`) are non-significant (`EXT +0.0002`; `UNGATED −0.0053`), and G_B/D-vs-VANILLA selectivity `D` is null (`EXT +0.0004`).
- **Calibration fragility:** the CREMA-D raw gains vanish on calibrated NLL (`EXT R_NLL_B cal +0.0002 [−0.0005,+0.0009]`, p=1; `UNGATED cal −0.0014`, p=0.317); all F8 calibrated contrasts are TOST-equivalent within ±0.01.
- **Grid limitation:** `MSCR_EXT` still selects upper-grid scales `≥32` in 70% CoMM B1026 cells, 20–60% CoMM B8190, and 100% CREMA-D (`pen=64` 15/15 both tasks); `UNGATED` selects `16` 15/15 and `RELEASED` `0.25` 15/15 on CREMA-D; all CREMA-D MSCR/VANILLA arms select epoch 1 in 100% of cells (lr `1e-3`), `L2_FUSION_ALL` CREMA-D Task_B median epoch 2.0. Full-grid gain is tiny, within the ±0.01 margin, and calibration-fragile.
- **Routing/schedule:** no significant effect in any of 10 F5 contrasts (all p_bonf ≥0.0996); not TOST-equivalent (wide CoMM CIs).

## 5. Gate 4 — Noise sensitivity audit

`A3_6R_GATE4_NOISE_VERIFIED` (full detail in [Gate 4 report](A3_6R_GATE4_NOISE_REPORT.md)): 24 historical replay cells exact (`max_logits_diff=0.0`, `max_raw_nll_diff=0.0`, 0 epoch/lr/label mismatches); 360 new cells verified; 160 exact noise-semantics hashes regenerated with 0 mismatches; σ=0 invariance exact (`0.0`); 96 checkpoints verified (`max_err=7.63e-6`).

- **Attenuation persists in every condition** (raw NLL, seed-level df=4): HIST `D_arch(σ=0)=+0.2956 [0.212,0.379]`, `σ1 +0.1695`, `σ2 +0.0307`, slope σ{0,1,2} `−0.1325 [−0.180,−0.085]` (full 5-σ historical slope `−0.1388`, drop `−0.2649`); OCC_SHARED slope `−0.1237`; IMG_SHARED `−0.1494` (σ2 `−0.0031`); STDVAR `−0.1254` (σ2 `+0.0448`).
- **Variance standardization** does not significantly change slope or σ=2 `D_arch` (`STDVAR−OCC_SHARED Δslope −0.0017` p=1, TOST p=0.021 equivalent; `ΔD(σ2) −0.0035` p=1): historical marginal variance inflation is not a significant driver.
- **Occurrence- vs image-level semantics:** no significance (IMG−OCC `ΔD(σ2) −0.0514` p=0.123; `Δslope −0.0257` p=0.123), though point estimates suggest somewhat faster σ=2 attenuation and larger accuracy drop for image-level shared noise.
- **Optimization under noise:** accuracy falls monotonically (`σ0 mean 0.894 → σ1 0.783 → σ2 0.599`); at σ=2 epoch-1 selection is 40–100% and train–validation NLL gaps rise to `~0.20–0.42` vs `~0.09–0.14` clean, documenting concurrent convergence degradation.

## 6. Gate 5 — Independent verification

`A3_6R_GATE5_VERIFIED` (6/6 checks; zero-production-import verifier `a3_6r_verify.py`): protocol/addendum/Gate 0/Gate 1 hash chain; all official pins preserved (`MSCR bba18bae…`, `SynIB 3f3d3b86…`, `CoMM f1fc87f8…`, `PID a4d9eef8…`); Gate 2 parity/mismatches `0`; Gate 3 labels `0` errors, temp refit `6.04e-8`, metric `2.22e-16`, 70 contrast stats `0.0` err, 84 checkpoint forwards `7.15e-6`; Gate 4 labels/metrics/selection exact, summaries/families `0.0` err, 96 checkpoint forwards `7.63e-6`, probe mismatches `0`; tamper tests rejected. Receipt: `receipts/A3_6R_GATE5_VERIFY_RECEIPT.json`.

## 7. Separate verdicts

| Dimension | Verdict | Evidence / qualification |
|---|---|---|
| Implementation defects | **NO_IMPLEMENTATION_DEFECT** | Gate 0 14/14, Gate 1 7/7, Gate 5 verified; exact parities (plain/replay/response `0.0`, Gate 4 replay `0.0`, r7 `0.0`) |
| Gate underutilization | **GATE_UNDERUTILIZATION_RECOVERS** (formal) | Only CREMA-D Task_B raw NLL: UNGATED vs HIST `+0.0058` p_bonf=0.0051; CoMM B1026 null; selectivity `R_D −0.0053` ns; vanishes on calibration |
| Grid limitation | **GRID_LIMITATION_RECOVERS** (formal) | Only CREMA-D Task_B raw NLL: EXT vs HIST `+0.0037` p_bonf=5.7e-05; CoMM null; selectivity `R_D +0.0002` ns; TOST-equivalent within ±0.01; vanishes on calibration; upper scales 32/64 selected very often |
| Schedule/routing effects | **NO_SIGNIFICANT_ROUTING_SCHEDULE_EFFECT** | all 10 F5 contrasts ns (p_bonf ≥0.0996); not proven equivalent (wide CIs) |
| Calibration | **CALIBRATION_EXPLAINS_RAW_GAIN** | all significant raw CREMA-D recovery contrasts non-significant/negative on cal NLL; F8 cal contrasts TOST-equivalent ±0.01 |
| Optimization degradation | **OPTIMIZATION_DEGRADATION_DOCUMENTED** | CREMA-D MSCR/VANILLA epoch 1 in 100% (extreme penalty collapse 15/15); L2_ALL median epoch 2; Gate 4 σ=2 epoch-1 40–100%, enlarged train–val gaps |
| Remaining representation attenuation | **ATTENUATION_PERSISTS** | HIST/OCC SHARED D_arch(0)>0 CI lower>0 and negative slope CI upper<0; IMG and STDVAR also negative; `VARIANCE_INFLATION_CONTRIBUTES=false`; `IMAGE_SEMANTICS_DIFFER=false` |
| Residual uncertainty | **EXPLICITLY BOUNDED** | Small unit counts (CoMM df=4, CREMA-D df=13); tiny raw effects near margin; no significance-as-equivalence; non-significant IMG−OCC contrast has wide CI and directional trend; Gate 3 per-epoch train/val curves not persisted for new training fits (covered in Gate 2/4) |

## 8. Compute, storage and scope accounting

- **Resources:** 7 A6000 Slurm jobs completed `ExitCode 0:0` (2 Gate 2 shards `13:41/8:55`, 2 Gate 3 shards `2:32:44/2:33:17`, 1 Gate 2 checkpoint `1:09`, 2 Gate 4 shards `6:57/7:37`): **5.74 A6000 GPU-h** (cap 16), max **2 concurrent GPUs**, **~11.8 CPU core-h** (cap 60), private stage **402 MiB** `du -sh` / 216 MiB apparent (cap 6 GiB). CPU-only analysis/verifier runs included; no downloads, installs, backbone training, sealed access, force-push, or private artifacts in Git.
- **Artifacts:** `a3_6r_gate0_audit.py`, `a3_6r_gate1_fidelity.py`, `a3_6r_core.py`, `a3_6r_common.py`, `a3_6r_gate2.py`, `a3_6r_gate2_ckpt.py`, `a3_6r_gate3.py`, `a3_6r_gate4.py`, `a3_6r_analyze.py`, `a3_6r_tables.py`, `a3_6r_verify.py`; frozen protocol + addendum; receipts; reports; aggregate tables; private outputs under `acmmm-data/paper_a-a3_6r/`.
- **Stop:** explicit STOP after A3-6R for researcher review. No manuscript, ICME, or Paper B work; historical A3-4/A3-4R/A3-5 artifacts untouched.
