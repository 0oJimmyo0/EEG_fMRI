# P7-A2-R Fixed-Projector BCG Defect Audit and Fresh Synthetic Verification

**Stage:** ICME-R9 Task 4 (existing ds003768 technical pilots only; synthetic verification only)
**Status:** defect **confirmed and prospectively corrected on fresh synthetic fixtures (seeds 9101–9104)**; all structural identity checks pass; **no real pilot data were recomputed or modified**; prior P7-A2-P `TECHNICAL_NO_GO` / P7-A2-R decisions and frozen thresholds are preserved.

## 1. Defect in historical P7-A2-R combined-condition evaluation

Code path: `pilot/transfer/p7/p7a2r/p7a2r_qualify_lib.py` → `evaluate_combined_fixture()` called `_run_combined_condition()` separately on `fx["eeg_artifact"]` and `fx["eeg_mixture"]`. Each call ran `apply_ssp_bcg(..., "ECG", 2, cfg)`, which called official `mne.preprocessing.compute_proj_ecg` on that condition and applied its own projector. Thus:

- Artifact-only output: `F_A(A) = P_A A` (projector `P_A` fitted on artifact-only after gradient AAS).
- Mixture output: `F_M(M) = P_M (A + N)` (projector `P_M` fitted on mixture after gradient AAS).
- Historical paired counterfactual: `paired_old = F_M(A+N) - F_A(A) = P_M N + (P_M − P_A) A`.

Because `P_A` and `P_M` are separately data-dependent SSP projectors, the paired difference includes the adaptation term `(P_M − P_A) A`, and the isolated neural-transfer claim `paired_old = P_M N` is not identifiable without verifying `P_M = P_A` or fixing one projector. Historical P7-A2-R combined-condition neural-retention interpretation is therefore confounded; its frozen synthetic results/decisions are preserved as historical and not retroactively edited.

## 2. Prospective corrected estimator and fresh verification design

Frozen before running fresh fixtures:

- `R9_FIXED_PROJECTOR_SYNTHETIC_PROTOCOL.md` (`sha256 c0539393…`), `R9_FIXED_PROJECTOR_FROZEN_CONFIG.json` (`sha256 c429fe2d…`), `R9_FIXED_PROJECTOR_FREEZE_MANIFEST.json`.
- Fresh seeds `9101–9104`, verified disjoint from all historical P7-A2-P/P7-A2-R seeds (`dev 5101–5112`, `heldout 7301–7312`, `p7a2p 1301/2301/2302`).
- Official MNE 1.13.2 `compute_proj_ecg` rank-2 SSP fitted once on (a) mixture condition (`P_M`) and (b) artifact-only condition (`P_A`), projector vectors stored explicitly (2×19 required channels), and each stored projector applied **identically** to both artifact-only and mixture conditions after gradient AAS. Fixed-projector pairing: `paired_P = F_P(mixture) − F_P(artifact-only)`.
- Both frozen windows evaluated: primary `[32,32]` and historical comparator `[4,4]`; P7-A2-R thresholds used descriptively only.

## 3. Fresh fixture results

Identity checks (all 8 fixture×window combinations; `R9_FIXED_PROJECTOR_RESULTS.json`):

- `F_P(mixture) − F_P(artifact-only)` equals `F_P(neural-only crop)` within max residual **3.11e-14 µV** (`P_M`) and **3.06e-14 µV** (`P_A`) (tolerance 1e-6 µV).
- Old-pipeline identity `paired_old = paired_(P_M) + (P_M−P_A)A` holds within max residual **7.11e-15 µV**.
- Direct relabel/application path matches official P7-A2-R evaluator to **4.44e-16** max scalar metric difference; 19-channel vs 21-channel MNE application path max difference **1.69e-14 µV**.
- All 8/8 fixture×window structural identity checks pass; all arrays finite; stored projectors finite, shape 2×19, channel names match.

Data-dependent adaptation bias `(P_M−P_A)A` quantified on fresh fixtures:

| Fixture (seed) | Mode / rho | Window | Adapt RMS / neural RMS | Old−fixed_PM RMS (µV) | P_M vs P_A Frobenius diff | Old whole slope / alpha NB power | Fixed_PM whole slope / alpha NB power | Old vs fixed failed gates |
|---|---|---:|---:|---:|---:|---|---|---|
| `r9_fp_nonoverlap` (9101) | combined / 0.05 | 32,32 | 0.0286 | 0.0733 | 0.021 | 0.9988 / 1.0236 | 0.9990 / 1.0236 | none vs none |
| `r9_fp_nonoverlap` (9101) | combined / 0.05 | 4,4 | 0.0033 | 0.0092 | 0.002 | 1.0771 / 1.4720 | 1.0771 / 1.4721 | same combined_nonoverlap failures for both |
| `r9_fp_overlap` (9102) | combined_overlap / 0.50 | 32,32 | 0.0375 | 0.0921 | 0.027 | 0.8953 / 0.5703 | 0.8955 / 0.5701 | none; overlap-adverse flag true both |
| `r9_fp_overlap` (9102) | combined_overlap / 0.50 | 4,4 | 0.0234 | 0.0636 | 0.017 | 0.9574 / 0.8192 | 0.9573 / 0.8193 | none |
| `r9_fp_nonoverlap_qrs_jitter` (9103) | report_only / 0.05 | 32,32 | 0.0336 | 0.0854 | 0.022 | 1.0008 / 1.0245 | 1.0013 / 1.0241 | report-only |
| `r9_fp_nonoverlap_qrs_jitter` (9103) | report_only / 0.05 | 4,4 | 0.0120 | 0.0344 | 0.009 | 1.0751 / 1.4771 | 1.0753 / 1.4778 | report-only |
| `r9_fp_overlap_qrs_jitter` (9104) | report_only / 0.50 | 32,32 | 0.0351 | 0.0870 | 0.023 | 0.8995 / 0.5814 | 0.9006 / 0.5813 | report-only; overlap-adverse flag true both |
| `r9_fp_overlap_qrs_jitter` (9104) | report_only / 0.50 | 4,4 | 0.0086 | 0.0232 | 0.009 | 0.9600 / 0.8294 | 0.9599 / 0.8294 | report-only |

Observations:

- Adaptation bias is nonzero on every fresh fixture (adaptation/neural RMS ratio **0.0033–0.0375**), confirming the historical paired counterfactual was formally confounded. On these rank-2 fixtures the P_M–P_A distance is modest and metric deltas are small, but this is empirical, not guaranteed; fixed-projector application removes the term exactly.
- For fixed-projector BCG gates on artifact-only (`P_M` applied to artifact-only; frozen P7-A2-R thresholds descriptive): matched-domain BCG residual ratios were **0.0112–0.0277** (≤0.30 gate pass) and INPS harmonic power ratios **~196–351** (≥4.0 gate pass); QRS passed all fixture×window cases including QRS-jitter stress (sensitivity ≥0.9756, precision 1.0, median abs error ≤1.33 ms).
- Overlap adverse-case limitation persists and is disclosed: at `rho=0.50` primary window, alpha narrowband power ratio ≈0.57 (<0.75 frozen adverse threshold) and whole slope ≈0.895–0.901 (<0.95) for both old and corrected estimators. Fixing the projector identifies/removes the adaptation confound but does **not** remove genuine spatial-overlap attenuation.
- Fresh QRS-jitter stress cases remained structurally identifiable/linear; QRS stress did not by itself break equivalence. Report-only stress fixtures do not gate.

## 4. Decision and scope boundary

The prospective fixed-projector estimator is **synthetically verified as identifiable and linear** on fresh seeds, and the historical defect/bias is independently quantified. However:

- **No real ds003768 (or other) pilot data were re-run, re-scored or altered in R9.** Prior P7-A1a `TECHNICAL_NO_GO`, P7-A2-P/P7-A2-R decisions, frozen artifacts and thresholds remain preserved; prior combined-condition neural-retention claims are flagged as confounded by data-dependent projector adaptation.
- Any future real-pilot application of the corrected fixed-projector pipeline requires a separately frozen protocol/authorization and fresh verification receipts; passing synthetic identity checks does not qualify ds003768 or authorize predictive experiments.

Artifacts: `r9_fixed_projector_verify.py`, `R9_FIXED_PROJECTOR_SYNTHETIC_PROTOCOL.md`, `R9_FIXED_PROJECTOR_FROZEN_CONFIG.json`, `R9_FIXED_PROJECTOR_FREEZE_MANIFEST.json`, `R9_FIXED_PROJECTOR_RESULTS.json` (public synthetic results; projector matrices derived from synthetic fixtures only), private receipt copy under the R9 private root.
