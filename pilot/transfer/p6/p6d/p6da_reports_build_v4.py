#!/usr/bin/env python3
"""Build P6-D-A public-safe reports, resource ledger, scientific decision and external-replication proposal."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from p6da_common import (P6DA_CONFIG_PATH, PRIMARY_VARIANTS, P6DAError, append_p6da_resource_event,
                         assert_public_safe_text, load_json, load_p6da_predeclaration, now, sha256_file,
                         verify_p6da_config, verify_p6da_preaccess_freeze, verify_p6da_role_binding, write_json)

METRIC_NAMES = ["common_reference_nmse", "raw_mse", "pearson_r", "r2_eval", "bias",
                "prediction_variance", "target_variance", "budget_local_nmse",
                "B2_var", "A2_var", "U_var", "S2_var", "R_var"]


def _fmt(x: Any, nd: int = 5) -> str:
    if x is None:
        return "None"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, float, np.floating, np.integer)):
        return f"{float(x):.{nd}g}"
    return str(x)


def _write_text(path: Path, text: str) -> None:
    assert_public_safe_text(text)
    if path.exists() or path.is_symlink():
        raise P6DAError(f"refusing overwrite existing public artifact {path.name}")
    path.write_text(text, encoding="utf-8")
    os.chmod(path, 0o644)


def _get(obj: Any, *keys: Any, default: Any = None) -> Any:
    cur = obj
    for k in keys:
        try:
            if isinstance(cur, list):
                cur = cur[int(k)]
            else:
                cur = cur[k]
        except Exception:
            return default
    return cur


def _summary(v: Any) -> dict[str, Any]:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return {"mean": None, "sd": None, "min": None, "max": None, "neg": 0, "pos": 0, "n": 0}
    return {"mean": float(np.mean(a)), "sd": float(np.std(a, ddof=1)) if a.size > 1 else 0.0,
            "min": float(np.min(a)), "max": float(np.max(a)), "neg": int(np.sum(a < 0)), "pos": int(np.sum(a > 0)), "n": int(a.size)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ.get("P6DA_PRIVATE_ROOT") or os.environ["P6D_PRIVATE_ROOT"]).resolve()
    success = False; err_msg = None
    try:
        cfg = verify_p6da_config(); verify_p6da_preaccess_freeze()
        pre = load_p6da_predeclaration(root); verify_p6da_role_binding(pre, verify_reuse_hashes=False)
        cfg_sha = sha256_file(P6DA_CONFIG_PATH); freeze_sha = sha256_file(HERE / "P6DA_PREACCESS_FREEZE.json")
        # Required upstream receipts/results must be present and PASS.
        req = {
            "synthetic": "P6DA_SYNTHETIC_VERIFICATION_RECEIPT.json",
            "smoke": "P6DA_SMOKE_QUALIFICATION_RECEIPT.json",
            "replay": "P6DA_INDEPENDENT_REPLAY_RECEIPT.json",
        }
        objs = {}
        for k, nm in req.items():
            p = HERE / nm
            if not p.is_file() or p.is_symlink():
                raise P6DAError(f"required receipt missing: {nm}")
            objs[k] = load_json(p)
            if objs[k].get("config_sha256") != cfg_sha:
                raise P6DAError(f"receipt config binding mismatch: {nm}")
        if objs["synthetic"].get("verification_passed") is not True or int(objs["synthetic"].get("failures_count", 1)) != 0:
            raise P6DAError("synthetic verification receipt not PASS")
        if objs["smoke"].get("verification_passed") is not True or objs["smoke"].get("decision") != "SMOKE_QUALIFICATION_PASS":
            raise P6DAError("smoke qualification receipt not PASS")
        if objs["replay"].get("verification_passed") is not True or objs["replay"].get("decision") != "INDEPENDENT_REPLAY_PASS":
            raise P6DAError("independent replay receipt not PASS")
        geom_path = HERE / "P6DA_GEOMETRY_RESULTS.json"; int_path = HERE / "P6DA_INTERVENTION_RESULTS.json"
        for p in (geom_path, int_path):
            if not p.is_file() or p.is_symlink():
                raise P6DAError("required Task-1/2 public results missing")
        geom = load_json(geom_path); inter = load_json(int_path)
        if geom.get("schema") != "p6da-geometry-and-readout-diagnostics-v1" or geom.get("config_sha256") != cfg_sha:
            raise P6DAError("Task-1 geometry results binding invalid")
        if inter.get("schema") != "p6da-intervention-results-v1" or inter.get("config_sha256") != cfg_sha:
            raise P6DAError("Task-2 intervention results binding invalid")
        # Private evidence consistency (never emit private paths/hashes).
        task1_priv_path = root / "results" / "task1_diagnostics_private.json"
        score_priv_path = root / "results" / "task2_interventions_private.json"
        arrays_path = root / "results" / "task2_scoring_arrays_private.npz"
        replay_priv_path = root / "replay" / "independent_replay_private.json"
        for p in (task1_priv_path, score_priv_path, arrays_path, replay_priv_path):
            if not p.is_file() or p.is_symlink():
                raise P6DAError("required private Task-1/2/replay evidence missing")
        score_priv = load_json(score_priv_path); replay_priv = load_json(replay_priv_path)
        if replay_priv.get("verification_passed") is not True or replay_priv.get("decision") != "INDEPENDENT_REPLAY_PASS":
            raise P6DAError("private replay receipt not PASS")
        if (replay_priv.get("public_geometry_results_sha256") != sha256_file(geom_path)
                or replay_priv.get("public_intervention_results_sha256") != sha256_file(int_path)
                or replay_priv.get("production_scoring_arrays_sha256") != sha256_file(arrays_path)):
            raise P6DAError("private replay/public results hash binding mismatch")
        if inter.get("analysis_results") != score_priv.get("analysis_results"):
            raise P6DAError("public Task-2 analysis differs from private scoring analysis")
        ledger_path = root / "receipts" / "resource_events_p6da.json"
        if not ledger_path.is_file() or ledger_path.is_symlink():
            raise P6DAError("private resource ledger missing")
        ledger = load_json(ledger_path)
        out_files = ["P6DA_TASK1_DIAGNOSTICS_REPORT.md", "P6DA_TASK2_INTERVENTION_REPORT.md",
                     "P6DA_FULL_RESOURCE_LEDGER.md", "P6DA_SCIENTIFIC_DECISION.md",
                     "P6DA_EXTERNAL_REPLICATION_PROPOSAL.md"]
        for nm in out_files:
            if (HERE / nm).exists() or (HERE / nm).is_symlink():
                raise P6DAError(f"refusing overwrite existing report {nm}")

        # ---------------- Task-1 diagnostics report ----------------
        std = geom["standardization_sensitivity_scan_level"]
        fg = geom["fit_geometry"]["representations"]
        alpha = geom["alpha_df_boundary_near_tie"]["representations"]
        md = geom["mse_decomposition"]
        ess = geom["temporal_autocorrelation_ess"]["prediction_residual_by_representation"]
        cov = geom["prediction_target_covariance"]["conditions"]
        t1 = [
            "# P6-D-A — Task-1 Geometry and Readout Diagnostics Report\n",
            f"Created `{{_NOW}}`.".replace("{_NOW}", now()),
            f"Status: **complete; pending final closeout**; config SHA-256 `{cfg_sha}`; freeze SHA-256 `{freeze_sha}`. All diagnostics were recomputed from verified P6-B1/P6-C caches/artifacts by the independent replay (PASS). Descriptive only; no confirmatory/FWER/causal/external claim. **STOP after P6-D; P7 NOT AUTHORIZED.**\n",
            "## 1. Standardization sensitivity and fit geometry\n",
            f"- All 15 scans ×16 representations full-501 support-frame raw-vs-standardized summaries: raw PR mean `{_fmt(std['raw_PR_summary']['mean'])}` vs standardized PR mean `{_fmt(std['std_PR_summary']['mean'])}`; raw entropy-erank mean `{_fmt(std['raw_erank_summary']['mean'])}` vs standardized `{_fmt(std['std_erank_summary']['mean'])}`; standardized rank90 fraction mean `{_fmt(_get(std['by_representation'], 'C1_ordered', 'std_rank90_fraction_mean'))}` (C1_ordered) and `{_fmt(_get(std['by_representation'], 'F2_ordered', 'std_rank90_fraction_mean'))}` (F2_ordered). n_fits `{std['n_fits']}`.\n",
            "- Representative-allocation standardization sensitivity (4 predeclared allocations ×16 representations): overall raw PR mean `{raw:.5g}` vs standardized PR mean `{stdm:.5g}`; overall raw erank mean `{rawe:.5g}` vs standardized erank mean `{stde:.5g}`; n_fits `{n}`.\n".format(
                raw=geom["standardization_sensitivity_representative_allocations"]["raw_PR_summary"]["mean"],
                stdm=geom["standardization_sensitivity_representative_allocations"]["std_PR_summary"]["mean"],
                rawe=geom["standardization_sensitivity_representative_allocations"]["raw_erank_summary"]["mean"],
                stde=geom["standardization_sensitivity_representative_allocations"]["std_erank_summary"]["mean"],
                n=geom["standardization_sensitivity_representative_allocations"]["n_fits"]),
            "### Fit-geometry summaries (stored centered standardized fitting-design singular values; λ=s²/(n_fit−1))\n",
            "| Representation | nominal d | fits | PR mean | erank mean | rank95 fraction mean | rank90 fraction mean | rank mean |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for rep in list(fg):
            o = fg[rep]["overall"]
            t1.append(f"| {rep} | {fg[rep]['nominal_dimension']} | {fg[rep]['n_fits_total']} | {_fmt(o['PR']['mean'])} | {_fmt(o['entropy_erank']['mean'])} | {_fmt(o['rank95_fraction']['mean'])} | {_fmt(o['rank90_fraction']['mean'])} | {_fmt(o['rank']['mean'])} |")
        # condition median column above uses rank mean if condition unavailable; append separate by budget table below
        t1.append("\n- Fit-geometry per-budget/N definitions and all categories are stored in `P6DA_GEOMETRY_RESULTS.json`; no representation is treated as causal.\n")
        # Alpha diagnostics table
        t1 += ["## 2. Selected α, achieved df, boundary and near-tie diagnostics\n",
               "| Representation | fits | α mean | achieved df mean | df/n_fit mean | lower 1e-7 hits | upper 1e3 hits | intermediate 1e4 hits | extended 1e5 hits | interior | near-tie ≤0.005 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for rep in list(alpha):
            o = alpha[rep]["overall"]
            t1.append(f"| {rep} | {o['n_fits']} | {_fmt(o['selected_alpha']['mean'])} | {_fmt(o['achieved_df']['mean'])} | {_fmt(o['achieved_df_fraction']['mean'])} | {o['boundary_lower_1e-7_count']} | {o['boundary_historical_upper_1e3_count']} | {o['boundary_intermediate_1e4_count']} | {o['boundary_extended_upper_1e5_count']} | {o['interior_count']} | {o['best_to_second_relative_gap_le_0.005_count']} |")
        recon = geom["alpha_df_boundary_near_tie"].get("denominator_reconciliation", {})
        t1 += [f"\n- **Boundary/interior/arm-denominator reconciliation:** primary representations have `1296 = 3 arms (A/H/C) × 432` fits (432 per arm over 4 universes ×12 draws ×12 B/N cells; 48 per budget/N/arm cell); random representations have `384 = 2 arms (A/C) × 192` fits (192 per arm; 48 per budget/N/arm cell). In every representation/arm/cell, `boundary_any + interior = n_fits`; interior excludes all four boundary values {1e-7, 1e3, 1e4, 1e5}. Reconciliation flags: `all_cells_boundary_plus_interior_equal_n_fits=True` for {sum(1 for v in recon.values() if v.get('all_cells_boundary_plus_interior_equal_n_fits'))}/{len(recon)} representations. Near-tie relative gap uses the 13-point extended grid; `best_to_second_relative_gap_le_0.005_count` denominators are the representation/arm/cell n_fits; `exact_tie_ge2_count` counts fits with ≥2 exact minima (exact_tie_count includes the winner).\n"]
        # Decomposition primary contrasts table (NMSE I and all terms for Arm A B1440/B720; all arms NMSE I)
        t1 += ["## 3. MSE decomposition and interaction contrasts (descriptive)\n",
               f"Exact decomposition closure maximum absolute error: P6-B1 B²+A²+U `{_fmt(md['closure_max_abs']['P6-B1_BAU'])}`, B²+S²+R `{_fmt(md['closure_max_abs']['P6-B1_BSR'])}`; P6-C B²+A²+U `{_fmt(md['closure_max_abs']['P6-C_BAU'])}`, B²+S²+R `{_fmt(md['closure_max_abs']['P6-C_BSR'])}` (tolerance 1e-8).\n",
               "### Primary P6-B1 contrast means: I = G_target − G_C1 (all terms, Arm A)\n",
               "| Family | Budget | I_NMSE | I_B2 | I_A2 | I_U | I_S2 | I_R | I_r | I_R² | target G_NMSE | C1 G_NMSE |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        pdc = md["primary_decomposition_contrasts"]
        for fam in ("C2", "F1", "F2", "M1", "M2"):
            for b in (1440, 720):
                k = f"{fam}|A|B{b}"; block = pdc.get(k, {})
                def im(metric: str, field: str = "I") -> str:
                    return _fmt(_get(block, metric, field, "mean"))
                t1.append(f"| {fam} | {b} | {im('common_reference_nmse')} | {im('B2_var')} | {im('A2_var')} | {im('U_var')} | {im('S2_var')} | {im('R_var')} | {im('pearson_r')} | {im('r2_eval')} | {im('common_reference_nmse','G_target')} | {im('common_reference_nmse','G_ref_C1')} |")
        t1 += ["\n### Primary interaction I_NMSE across all arms (Arm H historical-grid reuse / Arm C fixed-df)\n",
               "| Family | Arm | B1440 I_NMSE | B720 I_NMSE | B1440 negative participants | B720 negative participants |",
               "|---|---|---:|---:|---:|---:|"]
        for fam in ("C2", "F1", "F2", "M1", "M2"):
            for arm in ("A", "H", "C"):
                a = pdc.get(f"{fam}|{arm}|B1440", {}); b = pdc.get(f"{fam}|{arm}|B720", {})
                t1.append(f"| {fam} | {arm} | {_fmt(_get(a,'common_reference_nmse','I','mean'))} | {_fmt(_get(b,'common_reference_nmse','I','mean'))} | {_get(a,'common_reference_nmse','participant_negative_count')} | {_get(b,'common_reference_nmse','participant_negative_count')} |")
        t1 += ["\n### Random architecture-matched encoder interaction context (P6-C fully random downstream controls)\n",
               "| Random encoder | Arm A B1440 I_NMSE | Arm A B720 I_NMSE | Arm C B1440 I_NMSE | Arm C B720 I_NMSE |",
               "|---|---:|---:|---:|---:|"]
        rcon = md.get("random_encoder_interaction_contrasts", {})
        for eid in sorted({k.split("|")[0] for k in rcon}):
            def rv(arm: str, b: int) -> str:
                return _fmt(_get(rcon, f"{eid}|{arm}|B{b}", "common_reference_nmse", "I", "mean"))
            t1.append(f"| {eid} | {rv('A',1440)} | {rv('A',720)} | {rv('C',1440)} | {rv('C',720)} |")
        # Universe/draw sensitivity sample
        uds = geom.get("universe_draw_sensitivity", {}).get("primary_interaction_contrasts", {})
        t1 += ["\n### Universe/draw sensitivity (all four universes and 12 draws summarized)\n",
               "| Family | Arm | Budget | I mean | fold mean range | per-draw range | LOO participant range | leave-one-universe-out range |",
               "|---|---|---:|---:|---|---|---|---|"]
        for fam in ("C2", "F1", "F2", "M1", "M2"):
            for arm in ("A", "H", "C"):
                for b in (1440, 720):
                    u = _get(uds, f"{fam}|{arm}|B{b}", "common_reference_nmse", default={})
                    if not u:
                        continue
                    fr = u.get("I_fold_mean_range"); dr = u.get("I_per_draw_range"); lr = u.get("leave_one_participant_out_range"); lor = u.get("leave_one_universe_out_range")
                    t1.append(f"| {fam} | {arm} | {b} | {_fmt(_get(u,'I','mean'))} | {_fmt(fr)} | {_fmt(dr)} | {_fmt(lr)} | {_fmt(lor)} |")
        # Covariance/ESS overall summaries
        t1 += ["## 4. Prediction/target covariance and temporal autocorrelation/ESS\n",
               "### Prediction/target covariance summary means (Arm A, 12-draw scan mean prediction)\n",
               "| Condition | Representation | covariance cosine | trace-norm Frobenius distance | calibration slope | calibration intercept | subspace k=8 mean canonical corr |",
               "|---|---|---:|---:|---:|---:|---:|"]
        for cond_label in ("primary_B1440_N9_A", "sensitivity_B1440_N3_A"):
            reps_c = _get(cov, cond_label, "representations", default={})
            for rep in list(reps_c)[:16]:
                r = reps_c[rep]
                t1.append(f"| {cond_label} | {rep} | {_fmt(r['covariance_cosine']['mean'])} | {_fmt(r['trace_normalized_frobenius_distance']['mean'])} | {_fmt(r['calibration_slope_pred_on_target_mean']['mean'])} | {_fmt(r['calibration_intercept_pred_on_target_mean']['mean'])} | {_fmt(_get(r,'subspace','k8','mean_canonical_correlation','mean'))} |")
        t1 += ["\n### Temporal autocorrelation/ESS summary (primary K=10 Bartlett/Newey-West taper; constants flagged)\n",
               "| Representation | prediction tau_raw mean | prediction ESS clamped mean | prediction ESS/T mean | residual tau_raw mean | residual ESS clamped mean | residual ESS/T mean |",
               "|---|---:|---:|---:|---:|---:|---:|"]
        for rep in list(ess)[:16]:
            e = ess[rep]
            def ev(which: str, key: str) -> str:
                return _fmt(_get(e, which, f"K10_{key}", "mean"))
            t1.append(f"| {rep} | {ev('overall_prediction','tau_raw_mean')} | {ev('overall_prediction','ess_clamped_mean')} | {ev('overall_prediction','ess_over_T_mean')} | {ev('overall_residual','tau_raw_mean')} | {ev('overall_residual','ess_clamped_mean')} | {ev('overall_residual','ess_over_T_mean')} |")
        t1 += ["\n- Constant/degenerate series are flagged and excluded from nonconstant ESS summaries; ESS is a diagnostic approximation, not a validated independent sample count. All additional raw/clamped/ROI/participant/universe/draw/near-tie/random-control details are in `P6DA_GEOMETRY_RESULTS.json`.\n"]
        _write_text(HERE / "P6DA_TASK1_DIAGNOSTICS_REPORT.md", "\n".join(t1))

        # ---------------- Task-2 intervention report ----------------
        ar = inter["analysis_results"]
        t2 = ["# P6-D-A — Task-2 Normalization Intervention Report\n",
              f"Created `{now()}`. Config SHA-256 `{cfg_sha}`; freeze SHA-256 `{freeze_sha}`. All 4,320 scan-specific transductive models + 192 UBM alternative-scaler outer models were independently re-fit and re-scored (replay PASS); descriptive only; no confirmatory/causal/external claim. **STOP after P6-D; P7 NOT AUTHORIZED.**\n",
              "## 1. Scope and access labels\n",
              f"- **A1 transductive_full501:** {ar['labels_and_scope']['transductive_models']} scan-specific outer models; {ar['labels_and_scope']['transductive_outer_conditions']} condition groups; explicitly non-deployable retrospective transductive access diagnostic. Each held scan's 501 EEG feature frames fit only that scan's feature mean/scale; same scaler transforms allocated training features; Ridge refit at frozen P6-B1 Arm A α; held targets never accessed during scaling/fitting/prediction.\n",
              f"- **A2 UBM_fullrecord_vs_training_scaler_allocation_specific:** {ar['labels_and_scope']['ubm_alternative_models']} outer models; {ar['labels_and_scope']['ubm_alternative_outer_conditions']} groups; non-primary/non-deployable training-only allocation-scaler sensitivity using official per-channel RobustScaler fit on exact deduplicated physical sample unions of allocated outer-training windows separately per source scan; official preprocessing/clip/two-halves/checkpoint/bf16 path preserved; distinguished from official full-record preprocessing.\n",
              f"- Common-reference denominators matched verified P6-B1 for all four universes: `{ar['common_reference_denominator_match_p6b1']}`; decomposition closure max abs `{_fmt(ar['decomposition_closure_max_abs'])}`; frozen-alpha reuse audit: `{ar['fixed_alpha_reuse_audit']}`.\n",
              "## 2. Condition summaries (all 28 groups; participant/draw macro means)\n",
              "| Group | Variant | Budget | N | NMSE mean | Pearson r mean | R² mean | B² | A² | U | S² | R | prediction var | target var | constant ROI count mean | weak-Pearson ROI count mean |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for ck, c in ar["condition_summaries"].items():
            m = c["metric_means"]; ds = c["diagnostic_summaries"]
            t2.append(f"| {c['group']} | {c['variant']} | {c['budget']} | {c['n_participants']} | {_fmt(m['common_reference_nmse'])} | {_fmt(m['pearson_r'])} | {_fmt(m['r2_eval'])} | {_fmt(m['B2_var'])} | {_fmt(m['A2_var'])} | {_fmt(m['U_var'])} | {_fmt(m['S2_var'])} | {_fmt(m['R_var'])} | {_fmt(m['prediction_variance'])} | {_fmt(m['target_variance'])} | {_fmt(_get(ds,'constant_prediction_roi_count','mean_per_scan_roi_count'))} | {_fmt(_get(ds,'weak_pearson_roi_count','mean_per_scan_roi_count'))} |")
        t2 += ["\n## 3. Transductive condition change vs P6-B1 Arm A baseline\n",
               "| Representation | Budget | N | baseline NMSE | transductive NMSE | delta NMSE | delta B² | delta A² | delta U | delta Pearson r | delta R² |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        tc = ar["transductive_condition_change_vs_baseline_ArmA"]
        for v in PRIMARY_VARIANTS:
            for b in (1440, 720):
                for n in (3, 9):
                    k = f"{v}|B{b}|N{n}"; blk = tc[k]
                    def ch(metric: str, which: str = "delta") -> str:
                        return _fmt(_get(blk, metric, which, "mean"))
                    t2.append(f"| {v} | {b} | {n} | {ch('common_reference_nmse','baseline')} | {ch('common_reference_nmse','intervention')} | {ch('common_reference_nmse')} | {ch('B2_var')} | {ch('A2_var')} | {ch('U_var')} | {ch('pearson_r')} | {ch('r2_eval')} |")
        t2 += ["\n## 4. Transductive interaction contrasts vs C1 reference (within-regime and cross-reference sensitivity)\n",
               "| Family | Budget | baseline I_NMSE | transductive I_NMSE | delta I_NMSE | trans G_NMSE (target) | trans G_NMSE (C1) | base G_NMSE (C1) | cross-ref trans target vs base C1 | sign-flip participants |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        ti = ar["transductive_interaction_contrasts_vs_C1"]
        for fam in ("C2", "F1", "F2", "M1", "M2"):
            for b in (1440, 720):
                k = f"{fam}|B{b}"; d = ti[k]; nm = "common_reference_nmse"
                ex = d["delta_and_reference_sensitivity"][nm]
                t2.append(f"| {fam} | {b} | {_fmt(_get(d,'baseline',nm,'I','mean'))} | {_fmt(_get(d,'transductive',nm,'I','mean'))} | {_fmt(_get(ex,'delta_I_within_regime','mean'))} | {_fmt(_get(d,'transductive',nm,'G_target','mean'))} | {_fmt(_get(d,'transductive',nm,'G_ref_C1','mean'))} | {_fmt(_get(ex,'baseline_G_ref_C1','mean'))} | {_fmt(_get(ex,'cross_reference_transductive_target_vs_baseline_C1','mean'))} | {_get(ex,'delta_I_sign_flip_count')} |")
        t2 += ["\n## 5. UBM alternative-scaler condition change and interaction (non-primary; vs P6-B1 Arm A)\n",
               "| Budget | N | baseline M1 NMSE | alt M1 NMSE | delta vs M1 | delta B² | delta A² | delta U | delta Pearson r | delta R² | C1 baseline NMSE | delta vs C1 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        uc = ar["ubm_alternative_condition_change_vs_baseline_ArmA"]
        for b in (1440, 720):
            for n in (3, 9):
                blk = uc[f"M1_ordered|B{b}|N{n}"]; m1 = blk["vs_baseline_M1_ordered"]; c1b = blk["vs_baseline_C1_ordered"]
                def ucm(metric: str, which: str) -> str:
                    return _fmt(_get(m1, metric, which, "mean"))
                t2.append(f"| {b} | {n} | {ucm('common_reference_nmse','baseline')} | {ucm('common_reference_nmse','intervention')} | {ucm('common_reference_nmse','delta')} | {ucm('B2_var','delta')} | {ucm('A2_var','delta')} | {ucm('U_var','delta')} | {ucm('pearson_r','delta')} | {ucm('r2_eval','delta')} | {_fmt(_get(c1b,'common_reference_nmse','baseline','mean'))} | {_fmt(_get(m1,'common_reference_nmse','intervention','mean'))} |")
        t2 += ["\n### UBM alternative interaction vs C1 reference\n",
               "| Budget | baseline M1 I_NMSE | UBM alternative M1 I_NMSE | delta I_NMSE | baseline G_NMSE (M1) | alt G_NMSE (M1) | base G_NMSE (C1) | sign-flip participants |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
        ui = ar["ubm_alternative_interaction_contrasts_vs_C1"]
        for b in (1440, 720):
            d = ui[f"M1_ordered|B{b}"]; nm = "common_reference_nmse"; ex = d["delta_and_reference_sensitivity"][nm]
            t2.append(f"| {b} | {_fmt(_get(d,'baseline',nm,'I','mean'))} | {_fmt(_get(d,'ubm_alternative',nm,'I','mean'))} | {_fmt(_get(ex,'delta_I_within_fixed_C1_reference','mean'))} | {_fmt(_get(ex,'baseline_G_target','mean'))} | {_fmt(_get(ex,'ubm_alternative_G_target','mean'))} | {_fmt(_get(ex,'baseline_G_ref_C1','mean'))} | {_get(ex,'delta_I_sign_flip_count')} |")
        t2 += ["\n- All 28 groups, all 13 metrics, all decomposition terms, calibration/constant/weak diagnostics and all participant-level sorted summaries are in `P6DA_INTERVENTION_RESULTS.json`. Transductive and UBM-alternative regimes are non-deployable sensitivities; no outcome tuning, exclusions, α reselection or target access in fitting/extraction occurred.\n"]
        _write_text(HERE / "P6DA_TASK2_INTERVENTION_REPORT.md", "\n".join(t2))

        # ---------------- Resource ledger ----------------
        events = ledger.get("events", []); cap_cpu = 24.0; cap_gpu = 3.0; cap_storage = 20_000_000_000
        cum_cpu = float(ledger.get("cumulative_allocated_cpu_core_hours", 0.0)); cum_gpu = float(ledger.get("cumulative_allocated_gpu_hours", 0.0))
        storage_bytes = int(ledger.get("storage_current_p6da_root", {}).get("apparent_bytes", 0))
        lines = ["# P6-D-A — Full Resource Ledger\n",
                 f"Created `{now()}`. All events include prior P6-D Task-0 profiling/synthetic usage, every P6-D-A setup/synthetic/smoke/extraction/fit/scoring/replay/report/verification attempt (including failures/cancellations). Revised caps: CPU ≤24 allocated core-hours; A6000 GPU ≤3 GPU-hours (max one concurrent GPU, each GPU job ≤30 min); peak new P6-D private storage ≤20,000,000,000 B; zero new downloads/checkpoints/source/dependency payload; zero neural training/fine-tuning; zero shared-environment edits; ACM MM isolated. **STOP after P6-D; P7 NOT AUTHORIZED.**\n",
                 "## Recorded P6-D/P6-D-A private resource events (all counted)\n",
                 "| Phase | Job | Slurm job id | Wall seconds | Allocated CPU core-hours | Allocated GPU hours | Success |",
                 "|---|---|---|---|---|---|---|"]
        for e in events:
            lines.append(f"| {e.get('phase')} | {e.get('job')} | {e.get('slurm_job_id')} | {float(e.get('wall_seconds', 0.0)):.3f} | {float(e.get('allocated_cpu_core_hours', 0.0)):.6f} | {float(e.get('allocated_gpu_hours', 0.0)):.6f} | {e.get('success')} |")
        lines += [f"\n- Recorded events: {len(events)}; cumulative allocated CPU `{cum_cpu:.6f}` / 24 core-h (headroom `{cap_cpu - cum_cpu:.6f}`); cumulative A6000 GPU `{cum_gpu:.6f}` / 3 GPU-h (headroom `{cap_gpu - cum_gpu:.6f}`); current private P6-D root storage `{storage_bytes:,}` B / 20,000,000,000 B (headroom `{cap_storage - storage_bytes:,}` B).\n",
                  "- Prior P6-D Task-0 synthetic/profile usage (CPU `0.048611` core-h, GPU `0.028611` GPU-h) is included. Failed/cancelled attempts and verification events are counted explicitly; report-build and closeout verification append their own single-core events after this table is generated; final authoritative totals are in `P6DA_FINAL_EXECUTION_RECEIPT.json`. Zero new downloads/checkpoints/neural training/shared-env edits/ACM MM modifications; maximum one concurrent A6000 GPU.\n"]
        _write_text(HERE / "P6DA_FULL_RESOURCE_LEDGER.md", "\n".join(lines))

        # ---------------- Scientific decision (descriptive, data-driven) ----------------
        # Summaries used only to generate neutral data-driven statements.
        primary_I = []
        for fam in ("C2", "F1", "F2", "M1", "M2"):
            for arm in ("A", "H", "C"):
                for b in (1440, 720):
                    x = _get(pdc, f"{fam}|{arm}|B{b}", "common_reference_nmse", "I", "mean")
                    if x is not None:
                        primary_I.append(float(x))
        rand_I = []
        for eid in sorted({k.split("|")[0] for k in rcon}):
            for arm in ("A", "C"):
                for b in (1440, 720):
                    x = _get(rcon, f"{eid}|{arm}|B{b}", "common_reference_nmse", "I", "mean")
                    if x is not None:
                        rand_I.append(float(x))
        tdeltas = []
        for v in PRIMARY_VARIANTS:
            for b in (1440, 720):
                for n in (3, 9):
                    x = _get(tc, f"{v}|B{b}|N{n}", "common_reference_nmse", "delta", "mean")
                    if x is not None:
                        tdeltas.append(float(x))
        t_cross = []
        t_signflips = []
        for fam in ("C2", "F1", "F2", "M1", "M2"):
            for b in (1440, 720):
                ex = _get(ti, f"{fam}|B{b}", "delta_and_reference_sensitivity", "common_reference_nmse", default={})
                if ex:
                    t_cross.append(abs(float(ex["delta_G_ref_C1"]["mean"])))
                    t_signflips.append(int(ex["delta_I_sign_flip_count"]))
        u_deltas = []; u_I_delta = []; u_I_base = []; u_I_alt = []
        for b in (1440, 720):
            for n in (3, 9):
                x = _get(uc, f"M1_ordered|B{b}|N{n}", "vs_baseline_M1_ordered", "common_reference_nmse", "delta", "mean")
                if x is not None:
                    u_deltas.append(float(x))
            d = _get(ui, f"M1_ordered|B{b}", "delta_and_reference_sensitivity", "common_reference_nmse", default={})
            if d:
                u_I_delta.append(float(d["delta_I_within_fixed_C1_reference"]["mean"]))
                u_I_base.append(float(d["baseline_I"]["mean"]))
                u_I_alt.append(float(d["ubm_alternative_I"]["mean"]))
        # Metric-specific interaction sign orientation audit (distinguish orientation from genuine disagreement).
        orient_audit = {"primary_n": 0, "primary_nmse_negative": 0, "primary_raw_same": 0,
                        "primary_oriented_r2_agree": 0, "primary_oriented_r2_disagree": 0,
                        "primary_oriented_r_agree": 0, "primary_oriented_r_disagree": 0, "primary_genuine": [],
                        "random_n": 0, "random_nmse_negative": 0, "random_oriented_r2_agree": 0, "random_oriented_r2_disagree": 0,
                        "random_oriented_r_agree": 0, "random_oriented_r_disagree": 0, "random_genuine": []}
        for arm in ("A", "H", "C"):
            for fam in ("C2", "F1", "F2", "M1", "M2"):
                for b in (1440, 720):
                    key = f"{fam}|{arm}|B{b}"; blk = pdc[key]
                    n = float(_get(blk, "common_reference_nmse", "I", "mean")); raw = float(_get(blk, "raw_mse", "I", "mean"))
                    r = float(_get(blk, "pearson_r", "I", "mean")); r2 = float(_get(blk, "r2_eval", "I", "mean"))
                    orient_audit["primary_n"] += 1
                    if n < 0.0: orient_audit["primary_nmse_negative"] += 1
                    if (n < 0.0) == (raw < 0.0): orient_audit["primary_raw_same"] += 1
                    else: orient_audit["primary_genuine"].append({"cell": key, "pair": ["common_reference_nmse", "raw_mse"], "values": [n, raw]})
                    if (n < 0.0) == ((-r2) < 0.0): orient_audit["primary_oriented_r2_agree"] += 1
                    else:
                        orient_audit["primary_oriented_r2_disagree"] += 1
                        orient_audit["primary_genuine"].append({"cell": key, "pair": ["common_reference_nmse", "r2_eval"], "values": [n, r2]})
                    if (n < 0.0) == ((-r) < 0.0): orient_audit["primary_oriented_r_agree"] += 1
                    else:
                        orient_audit["primary_oriented_r_disagree"] += 1
                        orient_audit["primary_genuine"].append({"cell": key, "pair": ["common_reference_nmse", "pearson_r"], "values": [n, r]})
        for arm in ("A", "C"):
            for eid in sorted({k.split("|")[0] for k in rcon}):
                for b in (1440, 720):
                    key = f"{eid}|{arm}|B{b}"; blk = rcon[key]
                    n = float(_get(blk, "common_reference_nmse", "I", "mean")); r = float(_get(blk, "pearson_r", "I", "mean")); r2 = float(_get(blk, "r2_eval", "I", "mean"))
                    orient_audit["random_n"] += 1
                    if n < 0.0: orient_audit["random_nmse_negative"] += 1
                    if (n < 0.0) == ((-r2) < 0.0): orient_audit["random_oriented_r2_agree"] += 1
                    else:
                        orient_audit["random_oriented_r2_disagree"] += 1
                        orient_audit["random_genuine"].append({"cell": key, "pair": ["common_reference_nmse", "r2_eval"], "values": [n, r2]})
                    if (n < 0.0) == ((-r) < 0.0): orient_audit["random_oriented_r_agree"] += 1
                    else:
                        orient_audit["random_oriented_r_disagree"] += 1
                        orient_audit["random_genuine"].append({"cell": key, "pair": ["common_reference_nmse", "pearson_r"], "values": [n, r]})
        # Weak/constant diagnostics across all 28 groups.
        const_vals = []; weak_vals = []
        for ck, c in ar["condition_summaries"].items():
            ds = c["diagnostic_summaries"]
            const_vals.append(float(_get(ds, "constant_prediction_roi_count", "mean_per_scan_roi_count", default=0.0)))
            weak_vals.append(float(_get(ds, "weak_pearson_roi_count", "mean_per_scan_roi_count", default=0.0)))
        # Primary interaction sign counts and range.
        p_s = _summary(primary_I); r_s = _summary(rand_I); td_s = _summary(tdeltas); u_s = _summary(u_deltas)
        # Fit-geometry/standardization ranges.
        prs = [fg[r]["overall"]["PR"]["mean"] for r in fg]; ers = [fg[r]["overall"]["entropy_erank"]["mean"] for r in fg]
        sci = ["# P6-D-A — Scientific Decision (Descriptive Synthesis Only)\n",
               f"Created `{now()}`. Config SHA-256 `{cfg_sha}`; freeze SHA-256 `{freeze_sha}`. Independent replay PASS; smoke qualification PASS. **Decision label: `DESCRIPTIVE_MECHANISTIC_AND_SENSITIVITY_SYNTHESIS_ONLY_NO_CONFIRMATORY_CAUSAL_EXTERNAL_CLAIM`. STOP after P6-D; P7 NOT AUTHORIZED.**\n",
               "## 1. What was executed and what is verified\n",
               "- Task 1: complete prespecified geometry/readout diagnostics on verified P6-B1/P6-C discovery-cohort caches/artifacts (six primary representations and ten available architecture-matched random encoders); all outputs independently recomputed by complete replay.\n",
               "- Task 2: amended 4,320 scan-specific transductive Ridge models + 192 allocation-specific UBM alternative-scaler outer Ridge models, each with sealed target-free predictions, independent sklearn/own-math refit parity, independent complete scoring and independent Task-1 verification; both regimes are explicitly non-deployable sensitivities; official P6-B1/P6-C baselines and historical artifacts remain untouched.\n",
               "- Task 3: this bounded descriptive synthesis integrates geometry, readout, decomposition, normality/access sensitivity, random-control context and all negative/contradictory findings. No confirmatory test, p-value/FWER gate, causal mediation, external validation or post-hoc rescue is claimed.\n",
               "## 2. Absolute performance and G/I findings together\n",
               f"- Across existing P6-B1 primary Arm A/H/C and P6-C random-control groups, all absolute metrics/decompositions are reported in `P6DA_GEOMETRY_RESULTS.json` and condition tables; all 28 Task-2 condition groups and 13 metrics are in `P6DA_INTERVENTION_RESULTS.json`. Primary interaction mean range across reported family×arm×budget cells: `[{_fmt(p_s['min'])}, {_fmt(p_s['max'])}]`, mean `{_fmt(p_s['mean'])}`, negative mean count `{p_s['neg']}/{p_s['n']}`; random-encoder interaction mean range `[{_fmt(r_s['min'])}, {_fmt(r_s['max'])}]`, mean `{_fmt(r_s['mean'])}`, negative `{r_s['neg']}/{r_s['n']}`.\n",
               "- `G = NMSE(N3) − NMSE(N9)` and `I = G_target − G_C1` are joint allocation-contrast quantities, not absolute prediction quality; absolute NMSE/r/R²/decomposition terms are reported alongside every G/I value, including conditions where representation-family differences in absolute performance contrast with interaction signs. Sign convention remains negative I = smaller diversity effect relative to C1 (not necessarily better absolute prediction).\n",
               "## 3. Geometry, redundancy and readout associations (descriptive)\n",
               f"- Fit-geometry participation ratio means span `[{_fmt(min(prs))}, {_fmt(max(prs))}]` and entropy effective-rank means span `[{_fmt(min(ers))}, {_fmt(max(ers))}]` across the 16 representations; standardization changes spectra/participation ratios (raw PR mean `{_fmt(std['raw_PR_summary']['mean'])}` vs standardized `{_fmt(std['std_PR_summary']['mean'])}`). Achieved-df/α boundary saturation and near-tie diagnostics are reported per representation/arm/budget/N/draw without treating boundaries as automatic invalidity or retuning α.\n",
               "- These geometry/α/df/ESS/covariance relations are cross-condition descriptive associations only; no identified mechanism or causal mediation is claimed.\n",
               "## 4. Conventional, random and pretrained representation context\n",
               f"- Conventional C1/C2 geometry and interactions, all ten random CBraMod/LaBraM-seed interactions, and pretrained F1/F2 interactions are reported in full. F1 CBraMod pretraining-specific benefit is **not established** by this design: F1_ordered is a bundled family pipeline, available random seeds show the random-control interaction range above, and P6-C bounded random-control findings are preserved without seed selection or n-inflation. No M1/M2 pretraining-specific claim is made.\n",
               "- **Metric orientation audit (not a false disagreement claim):** NMSE/raw MSE and error-decomposition terms are lower-is-better; Pearson r and R² are higher-is-better, so their error-oriented interaction is −I. Across the 30 primary family×arm×budget cells and 40 random-encoder×arm×budget cells, I_NMSE<0 in `" + str(orient_audit["primary_nmse_negative"]) + "/" + str(orient_audit["primary_n"]) + "` and `" + str(orient_audit["random_nmse_negative"]) + "/" + str(orient_audit["random_n"]) + "` cells, and raw-MSE I has the same sign as NMSE I in `" + str(orient_audit["primary_raw_same"]) + "/" + str(orient_audit["primary_n"]) + "` primary cells. After orientation, R² agrees in `" + str(orient_audit["primary_oriented_r2_agree"]) + "/" + str(orient_audit["primary_n"]) + "` primary and `" + str(orient_audit["random_oriented_r2_agree"]) + "/" + str(orient_audit["random_n"]) + "` random cells; Pearson r agrees in `" + str(orient_audit["primary_oriented_r_agree"]) + "/" + str(orient_audit["primary_n"]) + "` primary and `" + str(orient_audit["random_oriented_r_agree"]) + "/" + str(orient_audit["random_n"]) + "` random cells. Genuine oriented disagreements are listed explicitly in the replay receipt (`" + json.dumps(orient_audit["primary_genuine"] + orient_audit["random_genuine"], sort_keys=True) + "`), rather than mislabelling expected opposite raw signs of lower-is-better and higher-is-better metrics as contradiction. LaBraM F2’s negative I_NMSE together with positive I_R²/I_Pearson r is therefore orientation-consistent, while its decomposition components and absolute magnitudes still differ by family and condition; no single metric rescues another.\n",
               "## 5. Transductive normalization sensitivity (A1; non-deployable)\n",
               f"- Across the 24 transductive condition groups, NMSE change vs matched P6-B1 Arm A baseline spans `[{_fmt(td_s['min'])}, {_fmt(td_s['max'])}]` (mean `{_fmt(td_s['mean'])}`, negative `{td_s['neg']}/{td_s['n']}`). Transductive interactions versus within-regime C1 reference and cross-reference sensitivity are sensitivity diagnostics, not deployable normalization claims: effects are heterogeneous across representations/conditions, sign flips occur (per-cell participant sign-flip counts `{t_signflips}`), and no uniform direction or causality is claimed.\n",
               f"- **C1 reference sensitivity:** C1 itself changes under transductive normalization; `delta_G_ref_C1` absolute means per family/budget reach up to `{_fmt(max(t_cross) if t_cross else None)}`. Thus interaction changes partly reflect the normalization-dependent reference as well as target representation; both within-regime and cross-reference (transductive target vs baseline C1) contrasts are reported explicitly and neither is cherry-picked.\n",
               "## 6. UBM alternative-scaler sensitivity (A2; non-primary, non-deployable)\n",
               f"- UBM alternative-scaler NMSE change vs matched P6-B1 Arm A M1_ordered baseline spans `[{_fmt(u_s['min'])}, {_fmt(u_s['max'])}]` across budget/N conditions (mean `{_fmt(u_s['mean'])}`). M1 interaction I means are baseline `{_fmt(u_I_base)}` vs alternative `{_fmt(u_I_alt)}` by budget (delta `{_fmt(u_I_delta)}`), with C1 fixed at verified P6-B1 Arm A; sign changes/mixed direction are reported without rescue. This training-only allocation-scaler sensitivity is not a replacement for official full-record UBM preprocessing and does not establish deployability or causal preprocessing effects.\n",
               "## 7. Weak-prediction behavior and contradictions/negative findings\n",
               f"- Constant-prediction ROI counts across Task-2 condition groups are low on average (`{_fmt(float(np.mean(const_vals)) if const_vals else None)}` per scan ROI mean) but weak Pearson (`|r|<0.05`) ROI counts average `{_fmt(float(np.mean(weak_vals)) if weak_vals else None)}` across 64 ROIs, confirming weak/mixed prediction behavior in many conditions; decomposition terms and zero-variance/constant rules are reported explicitly and are not hidden by correlation-only summaries. All contradictory sign/magnitude patterns across representations, arms, budgets, universes, draws, random seeds and normalization regimes are preserved in the public results JSON without exclusion or favorable selection.\n",
               "## 8. Claim boundaries and progression\n",
               "- Evidence is restricted to the existing 12-participant/15-training-role-scan NeuroBOLT discovery cohort; development data remain CLOSED; former locked-test participants/eight scans are EXPOSED/unavailable and are not independent confirmation or fresh data; ACM MM is isolated. F3/F4 remain blocked; UBM Track-B/Brain-OF limitations and P7-A1a `TECHNICAL_NO_GO` are preserved.\n",
               "- No confirmatory/FWER, causal, external-validation, deployability or pretraining-specific claim is made. External replication is proposed separately only (not executed/not authorized). Science stops at P6-D synthesis; **P7 remains NOT AUTHORIZED**.\n"]
        _write_text(HERE / "P6DA_SCIENTIFIC_DECISION.md", "\n".join(sci))

        # ---------------- External replication proposal ----------------
        proposal = ["# P6-D-A — External Replication Proposal (NOT AUTHORIZED; NOT EXECUTED)\n",
                    f"Created `{now()}`. **Status: proposal only; no external data/checkpoints/GPU acquisition or execution occurred; P7 remains NOT AUTHORIZED; stop after P6-D.**\n",
                    "## 1. Why a separate independent cohort would be needed\n",
                    "- P6-D-A and P6-B1/P6-C remain same-cohort discovery-cohort evidence (12 participants/15 training-role scans). Independent validation cannot be obtained from development (CLOSED), former locked-test scans (EXPOSED/unavailable) or re-used discovery scans. Any future confirmation requires a fresh, separately authorized dataset and exposure audit.\n",
                    "## 2. Proposed scope for future consideration (not executed)\n",
                    "- Pre-register a fixed external-cohort protocol using only pre-existing, explicitly licensed/authorized resting-state simultaneous EEG-fMRI with sufficient contiguous support frames for a fixed budget; do not tune EEG preprocessing, models, α grids, normalization regimes or allocation contrasts on the external cohort after outcomes are seen.\n",
                    "- Replicate the primary representation-by-allocation interaction (C1 conventional reference, C2 conventional bundle, frozen CBraMod, frozen LaBraM, and any qualified representation) with participant-disjoint outer and inner folds, identical allocation/inner manifests where feasible, evaluator-only common-reference denominators, all absolute metrics/G/I/decomposition/α-df/boundary/ESS/covariance/weak-prediction diagnostics, and full negative/contradictory reporting.\n",
                    "- Treat P6-D-A transductive normalization as an explicitly non-deployable sensitivity (or omit unless separately justified); treat UBM alternative training-only scaler sensitivity as non-primary and keep official full-record UBM preprocessing primary; preserve F3/F4 blockers and any licensing/overlap restrictions.\n",
                    "## 3. Current external-feasibility context (unchanged; no access)\n",
                    "- P4-B1 remains blocked; P4-R found NATVIEW infeasible under tested eligibility gates; P4-S0 is proposed only; P7-A0 metadata audit found exact historical B1440/N3 resting-state replication metadata-infeasible across audited candidates (ds003768 only metadata-qualified for a reduced-budget B720/B360 + N6/N9 sensitivity payload gate under separate authorization, not executed); P7-A1a ds003768 technical pilot remains `TECHNICAL_NO_GO`; ds006040 remains restricted by exposure/authorization; ACM MM data/results are isolated and unusable here.\n",
                    "## 4. Resource and governance gates for any future stage\n",
                    "- Any future external acquisition/execution requires a new explicit researcher authorization recorded in `CURRENT_STAGE.md` before access, fresh source/checkpoint/license/exposure audit, fresh private predeclaration/allow-list/public pre-access freeze, synthetic and representative real-data smoke gates, separate resource caps, and independent complete-matrix replay. No external payload, checkpoint, download, GPU job or participant-level outcome was touched in P6-D-A.\n",
                    "- **No external confirmation claim exists. STOP after P6-D; P7 NOT AUTHORIZED.**\n"]
        _write_text(HERE / "P6DA_EXTERNAL_REPLICATION_PROPOSAL.md", "\n".join(proposal))
        wall = time.monotonic() - started
        ledger2 = append_p6da_resource_event(root, {"phase": "p6da_reports_build", "job": "p6da_reports_build",
                                                      "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                      "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                      "success": True, "error": None})
        if not (ledger2["within_cpu_cap"] and ledger2["within_gpu_cap"] and ledger2["within_storage_cap"]):
            raise P6DAError("P6-D-A cap exceeded after reports build")
        success = True
        print(json.dumps({"status": "PASS", "phase": "p6da_public_reports_build", "outputs": out_files,
                          "wall_seconds": round(float(wall), 3)}, sort_keys=True))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"; raise
    finally:
        if not success:
            try:
                wall = time.monotonic() - started
                append_p6da_resource_event(root, {"phase": "p6da_reports_build_failed", "job": "p6da_reports_build",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                    "success": False, "error": err_msg})
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
