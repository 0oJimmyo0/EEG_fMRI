# A3-5 Gate 0 Addendum — Preflight & Independent A3-4R Verification Completion

**Status:** `A3_5_GATE0_VERIFIED` (8/8 checks)  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `6a7006848264e342649d7f8b349fb9460524be4a` (local = remote; tracked tree clean)  
**Script (zero production imports):** [a3_5_gate0_verify.py](a3_5_gate0_verify.py)  
**Receipt:** [A3_5_GATE0_AUDIT_RECEIPT.json](receipts/A3_5_GATE0_AUDIT_RECEIPT.json)  
**Resources:** CPU `0.0696` core-h (`196.03` user + `54.39` sys s; elapsed `1:29.34`, peak RSS `333 MB`), `0` GPU-h, `0` downloads, `0` installs, `0` private-data bytes copied into Git.  
**Preservation:** all historical A3-2R/A3-3B/A3-4/A3-4R public files and private artifact trees verified byte-identical before/after (`before_equals_after = true`).

---

## 1. Preflight

- Local HEAD `6a7006848264e342649d7f8b349fb9460524be4a` matches `origin/codex/acmmm-audit` and expected HEAD; branch `codex/acmmm-audit`.
- No modified tracked files; only new A3-5 public files (`a3_5_*`, `A3_5_*`, `receipts/A3_5_*`) are untracked prior to commit.
- AGENTS.md, MEMORY.md, and A3-1 through A3-4R reports read; official references re-checked (`SynIB 3f3d3b86…`, `CoMM f1fc87f8…`, `PID a4d9eef8…`; MSCR resolved in Gate 1 below).

## 2. Independent Reconstruction of A3-4 / A3-4R

All reconstructions are from saved logits, labels, temperatures, manifests, and feature pools; no production module was imported.

| Reconstruction | Scope | Result |
|---|---|---|
| **A3-4 primary** | `420` `.npz`, strict temp refit (`xatol=1e-10`) | `0` non-converged, `0` bounds hit; `max_temp_diff_vs_saved = 4.22e-6`; `max_raw_nll_err = 2.22e-16`; `max_cal_saved_temp_err = 2.22e-16` |
| **A3-4 `B_full` speaker stats** | `n=14, df=13`, Bonf `M=2` | `D_arch` and `M_B` (raw & cal) mean/CI/TOST **exact vs Gate 1 receipt (`max_err = 0.0`)**; all secondary contrasts, per-mapping, LOSO `14/14`, LOMO `3/3` exact |
| **A3-4 primary readout** | — | `raw M_B = -0.0035` (TOST `p_bonf = 0.00872`), `cal M_B = -0.0006` (`6.42e-8`), `cal D_arch = +0.0124 [+0.0047,+0.0200]` (`p_bonf = 0.00256`); LOSO `cal D_arch` `14/14` sig, max `p_bonf = 0.00639` |
| **A3-4 confusion-channel predictions** | `3` mappings, training-only `source_assess` probes | Probe accuracies and `3×3` confusion matrices re-fit **exactly (`0.0` diff)**; predicted `B−A` gaps `+0.00714/+0.00732/+0.00868` vs oracle `+0.30805` re-optimized within `1.5e-7` BFGS tolerance (`2.3–2.8%` attenuation) |
| **A3-4R Gate 2 CREMA-D** | `90` `.npz` (`5×3×2×3`) | Speaker-level (`df=13`, Bonf `M=2`) raw/cal `M_B` exact (`cal = -0.0044`, `tost_p_bonf = 0.00377`); penalty-grid counts exact and subset of `[1e-4..10]` |
| **A3-4R Gate 2 CoMM** | `120` `.npz` (`5×2×2×2×3`) | Seed-level (`df=4`, Bonf `M=2`) `B8190 raw M_B = -0.0071` (`tost_p_bonf = 0.0421`), `B1026` inconclusive; all exact vs receipt |
| **Actual CoMM image disjointness** | `10` manifests (`5` pools × `2` mappings) | `max_actual_sel_cal_image_overlap = 0`, `max_fit_val_image_overlap = 0`, `max_self_pair_same_image = 0` (`v1≠v2`, `e1≠e2`, `f1≠f2`); recomputed `(n_vs, n_vc)` matches all saved files; `max_saved_overlap_vs_recomputed = 0`; train/val indices `<2400`, eval indices `<200` in separate test pool |
| **A3-4R Gate 3 noise pilot** | `200` `.npz` (`5×2×5×2×2`) | Recomputed raw NLL from logits (`max_err = 1.11e-16`); per-`sigma` stats, paired slope `-0.138813 / sigma`, drop `-0.264949` **exact (`<=1.4e-17`)**; implemented slope uses recomputed logits |
| **Gate 3 confusion-channel probes** | `50` `(seed,mapping,sigma)` probes | Re-fit all `100` logistic probes from corrupted features; accuracies exact (`0.0`), predicted gaps within `1.3e-8` BFGS tolerance (`50/50` match) |

**Tamper rejection (real temporary copies, then deleted):** seven injected corruptions were all rejected: A3-4 primary Task-B logits (`saved_raw_nll` diff `0.0797`, `M_B` diff `0.00531`), Gate 2 CoMM logits (`0.00020`), Gate 2 CREMA-D logits (`0.00774`), Gate 3 noise logits (slope `-0.13881 → -0.13508`), manifest fit/val overlap (`5` images), manifest self-pair (`1`), and `probes.json` predicted gap (`+0.124`).

## 3. A3-2R vs A3-4R Clean `D_arch` Difference

- A3-2R `all_10` CONCAT `B8190` `D_arch = +0.2290` (`+0.228952` reconstructed).
- A3-4R Gate 3 `sigma=0` CONCAT on the `5` original pools `D_arch = +0.2956`.
- Reconstructed decomposition (**same estimator, different audits**):
  - A3-2R `original_5`, 2-init average: `+0.21895`; `all_10`, 2-init average: `+0.228952`.
  - Seed-cohort effect (`all_10 → original_5`): **`-0.01000`**.
  - Init-averaging effect on `original_5` (init average vs init `0`): **`-0.01206`** (`init0 +0.20689`, `init1 +0.23101`).
  - Residual (`+0.08875`) is explained by documented implementation differences, not a defect:
    1. **Architecture:** A3-2R CONCAT/NL_ADD has no LayerNorm on encoder outputs `z1,z2`; A3-4/A3-4R (inherited by Gate 3) applies `LayerNorm` to each 64-d output.
    2. **Tuning:** A3-2R tunes over `lr ∈ {1e-3,3e-3} × wd ∈ {1e-4,0.01}` and selected `wd=0.01` in `54/80` `B8190` original-5 NL_ADD/CONCAT runs; A3-4R Gate 3 fixes `wd=1e-4` and tunes `lr` only (`3e-3` selected `180/200`).
    3. **Initialization/RNG:** A3-2R averages two init seeds (`iseed + seed*10`) with default torch `randperm`; A3-4R Gate 3 uses one init per pool (`run_seed ∈ {42,1027,3407,67,666}`) and an isolated batch-order generator (`seed+100003`).
  - Aligned per-pool differences (`A3-4R − A3-2R original_5 initavg`): `42: +0.1413`, `1027/1042: -0.0311`, `3407/2042: +0.0380`, `67/3042: +0.0902`, `666/4042: +0.1451` — seed-pool variance dominates the mean shift.
- Both independent audits agree on the qualitative conclusion (strong positive clean CoMM `D_arch`); A3-4R's `+0.2956` is the 5-pool A3-4-architecture sigma=0 reference for the noise pilot, while A3-2R's `+0.2290` remains the 10-seed A3-2-architecture reference. No historical artifact was modified; no addendum to historical reports is required beyond this explanation.

## 4. Gate 0 Disposition

`A3_5_GATE0_VERIFIED` — proceed to **Gate 1 (MSCR source and fidelity qualification)**. No training, dataset access, or installations performed in Gate 0.
