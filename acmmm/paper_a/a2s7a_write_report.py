"""Generate A2-S7A scientific report and aggregate tables from public receipts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s7a_common as c

TASK_LABEL = {"mosi_lv": "CMU-MOSI L+V", "mosi_la": "CMU-MOSI L+A",
              "enrico_sw": "Enrico", "har_ag": "UCI HAR"}


def _load(name: str) -> dict[str, Any]:
    return json.loads((c.PUBLIC_RECEIPT_DIR / name).read_text(encoding="utf-8"))


def fnum(x: Any, nd: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    try:
        v = float(x)
        if not math.isfinite(v):
            return "—"
        return f"{v:+.{nd}f}"
    except Exception:
        return str(x)


def ci(row: dict[str, Any], key: str = "ci95_adjusted", nd: int = 4) -> str:
    lo, hi = row[key]
    return f"[{lo:+.{nd}f}, {hi:+.{nd}f}]"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def _main_g_map(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    return {(r["task"], int(r["dim"]), r["arch"], r["projection"]): r for r in rows}


def _main_cell_table(mech: dict[str, Any], dim: int) -> list[list[Any]]:
    rows = mech["primary_LU_rows_d32"] if dim == 32 else mech["primary_LU_rows_d8_sensitivity"]
    grows = _main_g_map(mech["G_rows_d32"] if dim == 32 else mech["G_rows_d8_sensitivity"])
    # Build U map from repeated rows
    umap = {}
    for r in rows:
        if r["estimand"] == "U":
            umap[(r["task"], int(r["dim"]), r["arch"], r["projection"])] = r
    out = []
    for r in rows:
        if not str(r["estimand"]).startswith("L_"):
            continue
        key = (r["task"], int(r["dim"]), r["arch"], r["projection"])
        u = umap[key]; g = grows[key]
        out.append([TASK_LABEL[r["task"]], dim, r["arch"], r["projection"],
                    fnum(r["mean"]), ci(r), fnum(u["mean"]), ci(u),
                    r["simultaneous_statistical_support"], r["practical_both_flags"],
                    r["decision"], fnum(g["mean"]), ci(g), g["decision"]])
    return out


def _a26_cell_table(mech: dict[str, Any], dim: int) -> list[list[Any]]:
    rows = mech["A2S6A_B_LU_rows_d32"] if dim == 32 else mech["A2S6A_B_LU_rows_d8_sensitivity"]
    grows = mech["A2S6A_B_G_rows_d32"] if dim == 32 else mech["A2S6A_B_G_rows_d8_sensitivity"]
    gmap = {(r["task"], int(r["dim"]), r["projection"]): r for r in grows}
    umap = {(r["task"], r["projection"]): r for r in rows if r["estimand"] == "U"}
    out = []
    for r in rows:
        if not str(r["estimand"]).startswith("L_"):
            continue
        key = (r["task"], r["projection"])
        u = umap[key]; g = gmap[(r["task"], int(r["dim"]), r["projection"])]
        out.append([TASK_LABEL[r["task"]], dim, r["projection"], fnum(r["mean"]), ci(r),
                    fnum(u["mean"]), ci(u), r["simultaneous_statistical_support"],
                    r["practical_both_flags"], r["decision"], fnum(g["mean"]), ci(g), g["decision"]])
    return out


def _row_by_key(rows: list[dict[str, Any]], key_fields: tuple[str, ...], **kw: Any) -> dict[str, Any]:
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    raise KeyError(kw)


def main() -> None:
    cfg = json.loads((c.config_path()).read_text(encoding="utf-8"))
    mech = _load("A2S7A_MECHANISM_RESULTS_RECEIPT.json")
    iv = _load("A2S7A_INDEPENDENT_VERIFICATION_RECEIPT.json")
    mathr = _load("A2S7A_MATH_VERIFICATION_RECEIPT.json")
    freeze = _load("A2S7A_PROTOCOL_FREEZE_RECEIPT.json")
    pre = _load("A2S7A_PREFLIGHT_RECEIPT.json")
    red = _load("A2S7A_PUBLIC_SAFE_REDACTION_RECEIPT.json")
    hist6b = _load("A2S6B_STATISTICAL_RESULTS_RECEIPT.json")
    freeze_sha = c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7A_PROTOCOL_FREEZE_RECEIPT.json")
    math_sha = c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7A_MATH_VERIFICATION_RECEIPT.json")
    mech_sha = c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7A_MECHANISM_RESULTS_RECEIPT.json")
    iv_sha = c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7A_INDEPENDENT_VERIFICATION_RECEIPT.json")
    res_path = c.PUBLIC_RECEIPT_DIR / "A2S7A_RESOURCE_ACCOUNTING_RECEIPT.json"
    resource = json.loads(res_path.read_text()) if res_path.is_file() else None
    cfg6b = json.loads((c.WORKTREE / "acmmm/paper_a/A2S6B_FROZEN_EXPERIMENT_CONFIG.json").read_text())
    cls32 = mech["classifications"]["d32"]; cls8 = mech["classifications"]["d8"]

    # ------------------------------------------------------------------
    # Aggregate tables Markdown
    # ------------------------------------------------------------------
    T: list[str] = []
    T.append("# ACM MM 2027 Paper A — A2-S7A Aggregate Tables\n")
    T.append(f"**Starting commit:** `{c.EXPECTED_HEAD}`. **Frozen config SHA-256:** `{freeze['frozen_config_sha256']}`. All tables are retrospective development-only aggregates from frozen A2-S6A/A2-S6B artifacts. Full machine-readable rows are in `receipts/A2S7A_MECHANISM_RESULTS_RECEIPT.json` and `receipts/A2S7A_INDEPENDENT_VERIFICATION_RECEIPT.json`.\n")

    # Family table
    fam_rows = []
    for name, spec in cfg["multiplicity_families"].items():
        if "M_per_dim" in spec:
            fam_rows.append([name, spec["M_per_dim"], spec["cells_per_dim"], "per dimension"])
        elif "M" in spec:
            fam_rows.append([name, spec["M"], spec.get("cells", "—"), "supplemental"])
    T.append("## Table A1. Frozen multiplicity families\n")
    T.append(md_table(["Family", "M", "cells", "note"], fam_rows))

    # Capacity table
    cap_rows = []
    for cell, spec in cfg6b["architectures"]["architecture_specs"].items():
        for arch in ("ADD", "CONCAT", "LRTF", "MIF"):
            params = spec["target_params_ADD"] if arch == "ADD" else spec["widths"][arch]["params"]
            dev = 0.0 if arch == "ADD" else 100.0 * spec["relative_param_deviation"][arch]
            w = spec["widths"][arch]
            detail = "two ReLU MLPs width 30" if arch == "ADD" else (
                f"ReLU MLP hidden {w.get('hidden', '—')}" if arch == "CONCAT" else (
                    f"rank {w.get('rank')}, output {w.get('output_dim')}" if arch == "LRTF" else
                    f"output {w.get('output_dim')}"))
            cap_rows.append([cell, arch, params, f"{dev:+.2f}%", detail])
    T.append("\n## Table A2. Frozen architecture capacity matching (A2-S6B)\n")
    T.append(md_table(["cell", "architecture", "parameters", "deviation vs ADD", "structure"], cap_rows))

    # Effective parity and rank
    eff = mech["effective_models"]
    T.append("\n## Table A3. Effective bilinear reconstruction and projection parity\n")
    T.append(md_table(["quantity", "value"], [
        ["eligible A2-S6B bilinear models", eff["n_cases"]],
        ["max abs original logit parity", f"{eff['max_abs_full_logit_parity']:.3e}"],
        ["max RMS original logit parity", f"{eff['max_rms_full_logit_parity']:.3e}"],
        ["max abs D2 formula parity", f"{eff['max_abs_D2_parity']:.3e}"],
        ["max abs D3 OLS parity", f"{eff['max_abs_D3_parity']:.3e}"],
        ["max abs D3 coefficient parity", f"{eff['max_abs_D3_coef_parity']:.3e}"],
        ["max abs moment-identity error", f"{eff['max_abs_moment_identity_error']:.3e}"],
        ["max abs D3 = D2-I + D2-S - D2 error", f"{eff['max_abs_new_identity_error']:.3e}"],
        ["A2-S6A historical B param/logit parity", f"{eff['A2S6A_param_full_logit_parity']:.3e}"],
        ["A2-S6A D2 / D3 parity", f"{eff['A2S6A_D2_parity']:.3e} / {eff['A2S6A_D3_parity']:.3e}"],
        ["A2-S6A moment / identity error", f"{eff['A2S6A_moment_error']:.3e} / {eff['A2S6A_identity_error']:.3e}"],
    ]))
    rank_rows = []
    eff_cases = eff["per_case_effective_summary"]
    for arch in ("LRTF", "MIF"):
        for dim in (32, 8):
            sub = [x for x in eff_cases if x["arch"] == arch and x["dim"] == dim]
            rank_rows.append([arch, dim, len(sub),
                              f"{float(sum(x['max_class_interaction_matrix_rank'] for x in sub)) / len(sub):.2f}",
                              f"{float(sum(x['mean_class_interaction_matrix_rank'] for x in sub)) / len(sub):.2f}",
                              f"{float(sum(x['interaction_tensor_flattened_rank'] for x in sub)) / len(sub):.2f}",
                              f"{float(sum(x['interaction_tensor_frobenius_norm'] for x in sub)) / len(sub):.3f}",
                              sub[0]["parameter_count"]])
    T.append("\n## Table A4. Effective interaction structure (means over models)\n")
    T.append(md_table(["arch", "d", "models", "max class W rank", "mean class W rank",
                       "flattened tensor rank", "mean Frobenius norm", "params"], rank_rows))

    # All A2-S6B condition metrics
    T.append("\n## Table A5. A2-S6B all condition metrics (historical preserved + new D2-I/D2-S)\n")
    rows = []
    for r in mech["condition_metrics_a2s6b_all"]:
        rows.append([TASK_LABEL[r["task"]], r["dim"], r["arch"], r["condition"], r["param_count"],
                     fnum(r["nll_mean_group"]), fnum(r.get("nll_mean_group_seed_sd")),
                     fnum(r.get("nll_mean_obs")), fnum(r.get("accuracy")),
                     fnum(r.get("balanced_accuracy")), fnum(r.get("brier")),
                     fnum(r.get("ece_10bin")), fnum(r.get("auroc_ovr_macro") if r.get("auroc") is None else r.get("auroc"))])
    T.append(md_table(["task", "d", "arch", "condition", "params", "group NLL", "seed SD",
                       "obs NLL", "acc", "bal acc", "Brier", "ECE10", "AUROC"], rows))

    # Main L/U/G tables
    for dim in (32, 8):
        T.append(f"\n## Table A6.{dim}. A2-S6B main L/U/G cells at d={dim} (M_LU=128, M_G=64)\n")
        T.append(md_table(["task", "d", "arch", "P", "L", "L adj CI", "U", "U adj CI",
                           "sim L>0&U<0", "practical both", "LU decision", "G", "G adj CI", "G decision"],
                          _main_cell_table(mech, dim)))
    for dim in (32, 8):
        T.append(f"\n## Table A7.{dim}. A2-S6A historical B main L/U/G at d={dim} (M_LU=40, M_G=20)\n")
        T.append(md_table(["task", "d", "P", "L", "L adj CI", "U", "U adj CI",
                           "sim L>0&U<0", "practical both", "LU decision", "G", "G adj CI", "G decision"],
                          _a26_cell_table(mech, dim)))

    # Direct D3-D2
    for dim, rows_key in ((32, "direct_D3_minus_D2_rows_d32"), (8, "direct_D3_minus_D2_rows_d8_sensitivity")):
        T.append(f"\n## Table A8.{dim}. Direct D3-minus-D2 paired NLL differences (A2-S6B, M=16)\n")
        T.append(md_table(["task", "d", "arch", "mean NLL(D3)-NLL(D2)", "adj CI", "decision"],
                          [[TASK_LABEL[r["task"]], r["dim"], r["arch"], fnum(r["mean"]), ci(r), r["decision"]]
                           for r in mech[rows_key]]))

    # Sequential + attribution A2-S6B
    for dim, seq_key, att_key in ((32, "bilinear_sequential_contrast_rows_d32", "symmetric_attribution_component_rows_d32"),
                                  (8, "bilinear_sequential_contrast_rows_d8_sensitivity", "symmetric_attribution_component_rows_d8_sensitivity")):
        T.append(f"\n## Table A9.{dim}. Bilinear sequential contrasts and symmetric attribution (A2-S6B, M_seq=48, M_attr=16)\n")
        seq_rows = [[TASK_LABEL[r["task"]], r["dim"], r["arch"], r["contrast"], fnum(r["mean"]), ci(r), r["decision"]]
                    for r in mech[seq_key]]
        T.append(md_table(["task", "d", "arch", "contrast", "mean", "adj CI", "decision"], seq_rows))
        att_rows = [[TASK_LABEL[r["task"]], r["dim"], r["arch"], r["component"], fnum(r["mean"]), ci(r), r["decision"]]
                    for r in mech[att_key]]
        T.append("\n" + md_table(["task", "d", "arch", "component", "mean", "adj CI", "decision"], att_rows))

    # A2-S6A seq/attr
    for dim in (32, 8):
        T.append(f"\n## Table A10.{dim}. A2-S6A B sequential contrasts and attribution (M_seq=24, M_attr=8)\n")
        seq_rows = [[TASK_LABEL[r["task"]], r["dim"], r["contrast"], fnum(r["mean"]), ci(r), r["decision"]]
                    for r in mech["A2S6A_B_sequential_contrast_rows"][f"d{dim}"]]
        T.append(md_table(["task", "d", "contrast", "mean", "adj CI", "decision"], seq_rows))
        att_rows = [[TASK_LABEL[r["task"]], r["dim"], r["component"], fnum(r["mean"]), ci(r), r["decision"]]
                    for r in mech["A2S6A_B_symmetric_attribution_rows"][f"d{dim}"]]
        T.append("\n" + md_table(["task", "d", "component", "mean", "adj CI", "decision"], att_rows))

    # Reversals
    T.append("\n## Table A11. Supported D2/D0-to-D3 reliance sign reversals\n")
    rr = []
    for name, revs in mech["supported_sign_reversals"].items():
        for r in revs:
            rr.append([name, TASK_LABEL[r["task"]], r["dim"], r["arch"], r["projection_first"], r["projection_second"],
                       fnum(r["L_first_mean"]), fnum(r["L_second_mean"]),
                       fnum(r["paired_difference_mean"]), f"[{r['paired_difference_ci95_adjusted'][0]:+.4f}, {r['paired_difference_ci95_adjusted'][1]:+.4f}]"])
    T.append(md_table(["family", "task", "d", "arch", "P first", "P second", "L first", "L second",
                       "paired diff", "adj CI"], rr) if rr else "None.")

    # Moment summary
    T.append("\n## Table A12. Moment decomposition summaries\n")
    T.append(md_table(["task", "d", "arch", "cases", "mean ||E[h]||", "mean ||Σ†E[Xh]||",
                       "mean logit RMS(D3-D2)", "max moment formula error", "mean E[h] scalar"],
                      [[TASK_LABEL[r["task"]], r["dim"], r["arch"], r["n_cases"],
                        fnum(r["mean_Eh_norm"], 3), fnum(r["mean_slope_correction_norm"], 3),
                        fnum(r["mean_D3_minus_D2_logit_rms"], 3), f"{r['max_moment_formula_error']:.3e}",
                        fnum(r["mean_mean_interaction_logit_Eh"], 3)]
                       for r in mech["moment_decomposition_summary"]]))

    # Teacher rows
    T.append("\n## Table A13. Teacher quality, calibration, and projection-gap mechanism rows\n")
    T.append(md_table(["task", "d", "arch", "teacher group NLL", "NLL seed SD", "ECE10", "Brier",
                       "cal slope", "L_D2", "L_D3", "G_D2", "G_D3", "D3-D2 loss", "G_D3 seed SD", "G sign flips"],
                      [[TASK_LABEL[r["task"]], r["dim"], r["arch"], fnum(r["teacher_nll_group"]),
                        fnum(r["teacher_seed_nll_sd"]), fnum(r["teacher_ece10"]), fnum(r["teacher_brier"]),
                        fnum(r["teacher_calibration_slope"], 3), fnum(r["L_D2"]), fnum(r["L_D3"]),
                        fnum(r["G_D2"]), fnum(r["G_D3"]), fnum(r["D3_minus_D2_loss"]),
                        fnum(r["seed_G_D3_sd"]), r["seed_G_D3_flip_cells"]]
                       for r in mech["teacher_quality_mechanism_rows"]]))

    # Correlations
    T.append("\n## Table A14. Descriptive associations (no p-values; folds/seeds not independent)\n")
    corr_rows = []
    for k, v in mech["teacher_quality_correlations"].items():
        for kk, vv in v.items():
            if kk == "n" or not isinstance(vv, dict):
                continue
            corr_rows.append(["teacher:" + k, kk, vv["n"], fnum(vv["pearson"], 3), fnum(vv["spearman"], 3)])
    for k, v in mech["descriptive_associations"]["cell_correlations"].items():
        if isinstance(v, dict):
            corr_rows.append(["cell", k, v["n"], fnum(v["pearson"], 3), fnum(v["spearman"], 3)])
    for k, v in mech["descriptive_associations"]["case_correlations"].items():
        if isinstance(v, dict):
            corr_rows.append(["case", k, v["n"], fnum(v["pearson"], 3), fnum(v["spearman"], 3)])
    T.append(md_table(["scope", "association", "n", "Pearson", "Spearman"], corr_rows))

    # CCA
    T.append("\n## Table A15. Training-only modality dependence (canonical correlations)\n")
    T.append(md_table(["task", "d", "folds", "top canonical corr mean", "SD", "mean squared canonical corr", "SD"],
                      [[TASK_LABEL[r["task"]], r["dim"], r["n_folds"],
                        fnum(r["top_canonical_correlation_mean"], 3), fnum(r["top_canonical_correlation_sd"], 3),
                        fnum(r["mean_squared_canonical_correlation_mean"], 3), fnum(r["mean_squared_canonical_correlation_sd"], 3)]
                       for r in mech["CCA_rows"]]))

    # Init sensitivity aggregate
    T.append("\n## Table A16. Seed initialization sensitivity summary (D2 vs D3)\n")
    init_rows = []
    for dim in (32, 8):
        for arch in ("CONCAT", "LRTF", "MIF"):
            for P in ("D2", "D3"):
                sub = [r for r in mech["initialization_sensitivity_rows"]
                       if r["dim"] == dim and r["arch"] == arch and r["projection"] == P]
                if not sub:
                    continue
                init_rows.append([dim, arch, P, len(sub), fnum(sum(r["seed_G_sd"] for r in sub) / len(sub), 4),
                                  fnum(max(r["seed_G_sd"] for r in sub), 4),
                                  sum(r["seed_sign_flip_cells_G"] for r in sub),
                                  fnum(sum(r["seed_L_sd"] for r in sub) / len(sub), 4),
                                  sum(r["seed_sign_flip_cells_L"] for r in sub)])
    T.append(md_table(["d", "arch", "P", "cells", "mean G seed SD", "max G seed SD",
                       "G sign-flip seeds", "mean L seed SD", "L sign-flip seeds"], init_rows))

    # Historical D4 contrast rows
    T.append("\n## Table A17. Historical A2-S6B D4 gap contrasts retained (M=24)\n")
    d4rows = []
    for dim in (32, 8):
        rows = hist6b["D4_gap_contrast_rows_d32"] if dim == 32 else hist6b["sensitivity_d8"]["D4_contrast_rows"]
        for r in rows:
            d4rows.append([TASK_LABEL[r["task"]], dim, r["arch"], "D4 vs " + r["projection_second"],
                           fnum(r["mean"]), ci(r), r["decision"]])
    T.append(md_table(["task", "d", "arch", "contrast", "mean", "adj CI", "decision"], d4rows))

    aggregate = "\n".join(T) + "\n"
    (c.WORKTREE / "acmmm/paper_a/A2S7A_AGGREGATE_TABLES.md").write_text(aggregate, encoding="utf-8")

    # ------------------------------------------------------------------
    # Scientific report
    # ------------------------------------------------------------------
    R: list[str] = []
    R.append("# ACM MM 2027 Paper A — A2-S7A Mathematical Mechanism and Retrospective Projection Audit: Scientific Report\n")
    R.append(f"**Starting commit:** `{c.EXPECTED_HEAD}` (`codex/acmmm-audit`). **Frozen retrospective config SHA-256:** `{freeze['frozen_config_sha256']}`. **Protocol freeze receipt SHA-256:** `{freeze_sha}`. **Math / mechanism / independent receipt SHA-256:** `{math_sha}` / `{mech_sha}` / `{iv_sha}`. **Final verification status:** see `receipts/A2S7A_FINAL_VERIFICATION_RECEIPT.json` after final verification. **Scope:** mathematical qualification and retrospective mechanism audit of frozen A2-S6A/A2-S6B development artifacts only; no sealed evaluation, reserve access, new datasets, new supervised training, backbone training/retraining, package installation, historical modification, or A2-S7B.")
    R.append("\n## 1. Executive summary and final classification\n")
    R.append(f"- **Mathematical gate:** `{mathr['status']}` ({mathr['checks_passed']}/{mathr['checks_total']} checks). It independently verifies bilinear/EMAP algebra, the joint-versus-product projection identity, the shared-support and full-support counterexample regimes, and nested-logistic forward-KL/supervised score conditions with ridge corrections. Failed conjectures are documented in Section 4 and the mathematical appendix.")
    R.append(f"- **Primary d=32 A2-S6B classification (all interaction architectures):** `{cls32['all_interaction']['architecture_survival_classification']}`, `{cls32['all_interaction']['dataset_transfer_classification']}`, and `{cls32['all_interaction']['projection_survival_label']}`. Simultaneous reliance–utility support (adjusted L>0 and U<0) occurs in **{len(cls32['all_interaction']['supported_cells'])}/64** cells, all in Enrico LRTF: D1, D2, and new D2-I. Practical-both flags occur in **{len(cls32['all_interaction']['practical_both_cells'])}/64** cells.")
    R.append(f"- **d=8 exploratory sensitivity:** `{cls8['all_interaction']['architecture_survival_classification']}`, `{cls8['all_interaction']['dataset_transfer_classification']}`, `{cls8['all_interaction']['projection_survival_label']}`; **{len(cls8['all_interaction']['supported_cells'])}/64** simultaneous-support cells (Enrico MIF D1/D2/D2-I; HAR LRTF D1/D2/D2-I/D2-S/D3; HAR MIF D1/D2/D2-I/D2-S/D3) and **{len(cls8['all_interaction']['practical_both_cells'])}/64** practical-both cells. This remains exploratory sensitivity, not a primary claim.")
    R.append(f"- **Historical A2-S6A bilinear B:** the frozen mechanism family gives `{cls32['A2S6A_B']['dataset_transfer_classification']}` at d=32 (6 supported cells: Enrico and UCI HAR D0, D1, D2-I) and `{cls8['A2S6A_B']['dataset_transfer_classification']}` at d=8 (Enrico D0, D1, D2-I, D2-S). D2-I retains simultaneous support where D3/D2-S largely remove positive reliance.")
    R.append(r"- **Mechanism headline:** the A2-S5/A2-S6 reliance–utility disagreement is **projection-geometry sensitive**. For bilinear functions, product-marginal D2 differs from joint additive D3 by an intercept term \(E[h]\) plus a covariance-weighted mixed-moment slope correction \(\Sigma^\dagger E[Xh]\). The slope correction dominates empirically. Pairwise D3-minus-D2 loss differences are practically negative in 8/16 d=32 cells (all LRTF/MIF task cells), and the only supported D2-to-D3 sign reversal is **Enrico LRTF at d=32** (L_D2=+0.2079; L_D3=-0.1569; paired D3-D2=-0.3648, adjusted CI [-0.4289, -0.3007]).")
    R.append(f"- **Projection-retraining gap G=NLL(Pf)-NLL(ADD):** d=32 practical positive in **{cls32['G_counts'].get('PRACTICAL_PROJECTION_GAP_POSITIVE',0)}/64** cells, practical negative in **{cls32['G_counts'].get('PRACTICAL_PROJECTION_GAP_NEGATIVE',0)}**, inconclusive in **{cls32['G_counts'].get('INCONCLUSIVE',0)}**. At d=8: **{cls8['G_counts'].get('PRACTICAL_PROJECTION_GAP_POSITIVE',0)}/64** positive, **0** negative. G is concentrated in factorized bilinear architectures: at d=32, CONCAT 0/16 positive, LRTF 14/24, MIF 24/24; excluding MIF leaves 14/40 positive, and excluding both MIF and LRTF leaves CONCAT 0/16.")
    R.append("- **Architecture conclusion:** ADD/linear-unimodal models remain strongest or near-strongest; interaction-capable architectures do not broadly beat supervised additive retraining. LRTF and MIF are exactly affine-plus-bilinear (factorized/bottlenecked) functions, not general nonlinear interaction models; CONCAT is the only nonlinear interaction neural architecture and shows no simultaneous reliance–utility support and no practical positive projection-retraining gap. MIF is poor and initialization-unstable, especially at d=32.")
    R.append("- **Competing explanations:** teacher predictive quality, calibration, and initialization sensitivity are materially associated with gaps. Across full-model cells, G_D3 correlates positively with teacher NLL (Pearson 0.543, Spearman 0.332) and with seed NLL SD (Spearman 0.625); where binary calibration slope exists, worse calibration is strongly associated with larger gaps (interaction Spearman -0.839). These are descriptive associations, not causal attributions, and empirical n is small.")
    R.append("- **Retained D4 results:** historical A2-S6B D4 nonlinear additive logit distillation remains distinct from forward-KL projection and from D3 linear projection. At d=32 D4 reduces the gap versus D1 in 7/12 cells but versus D3 in only 1/12 (1 increase, 10 inconclusive); at d=8, 5/12 vs D3 3/12 reductions, 0 increases. D4 is partial, not uniformly gap-closing.")
    R.append("- **Verification:** independent standalone verifier `A2S7A_INDEPENDENT_VERIFICATION_VERIFIED` (21/21 checks, zero production imports), full metric/statistical replay max absolute difference 4.44e-16, effective logit parity all 240 models <=1.77e-5, fail-closed coefficient/sign/leakage/centering tams all passed.")

    R.append("\n## 2. Task 0 — Preflight, frozen inputs, and prior exposure\n")
    R.append(f"Preflight status `{pre['status']}` ({pre['checks_passed']}/{pre['checks_total']} checks) at starting commit `{c.EXPECTED_HEAD}` on branch `codex/acmmm-audit`, with clean tracked worktree plus authorized new A2-S7A files. Historical A2-S5/A2-S6A/A2-S6B public hashes were checked and preserved; private frozen model/projection artifact manifests were verified in place. Official reference pins: EMAP commit `{c.OFFICIAL_EMAP_COMMIT}` (`emap.py` SHA-256 `{c.OFFICIAL_EMAP_SHA}`) and MultiBench commit `{c.OFFICIAL_MULTIBENCH_COMMIT}` (`common_fusions.py` SHA-256 `{c.OFFICIAL_MULTIBENCH_FUSIONS_SHA}`). Existing local pinned reference copies were reused with zero new network transfer.")
    R.append("All A2-S6A and A2-S6B reports/receipts were visible before this audit; every A2-S7A analysis is explicitly retrospective. Task 1 mathematical qualification and synthetic controls were completed before Task 2 protocol freeze; no new empirical mechanism outcomes were computed before freeze. The frozen config SHA-256 is `" + freeze["frozen_config_sha256"] + "`. Local private filesystem path fields were removed from public preflight/math receipts by public-safe redaction without changing statuses, checks, hashes, or numerical content (redaction receipt `" + c.sha_file(c.PUBLIC_RECEIPT_DIR / 'A2S7A_PUBLIC_SAFE_REDACTION_RECEIPT.json') + "`).")

    R.append("\n## 3. Task 1 — Mathematical qualification in brief\n")
    R.append("The full derivations, assumptions, and failed conjectures are in `A2S7A_MATHEMATICAL_APPENDIX.md`. Key qualified results:")
    R.append(r"1. **Function classes.** Historical A2-S6A B and A2-S6B LRTF/MIF are affine-plus-bilinear in the supplied PCA features: \(f_k(z_1,z_2)=b_k+a_{1,k}^\top z_1+a_{2,k}^\top z_2+z_1^\top W_{:,:,k}z_2\). LRTF's product of factors gives \(W_{i,j,k}=\sum_{r,h}W^h_{k,h}w^f_rF_1[r,i+1,h]F_2[r,j+1,h]\); MIF gives \(W_{i,j,k}=\sum_h W^h_{k,h}W_{i,j,h}\). Neither contains a hidden nonlinear activation. ADD is nonlinear additive ReLU MLPs; CONCAT is a nonlinear ReLU MLP on concatenated features.")
    R.append(r"2. **Joint minus product projection.** For centered \(X=[X_1;X_2]\), covariance \(\Sigma\), and \(h_k=X_1^\top W_{:,:,k}X_2\), the exact identity is \(P_{\mathrm{joint}}(f_k)-P_{\mathrm{product}}(f_k)=E[h_k]+X^\top\Sigma^\dagger E[Xh_k]\). The intercept shift is \(E[h]\); the slope correction is \(\Sigma^\dagger E[Xh]\). Rank deficiency is handled by the Moore-Penrose inverse because \(E[Xh]\perp\ker\Sigma\). Under independent centered modalities both terms vanish and D3=D2.")
    R.append(r"3. **Interaction counterexample.** With balanced \(X_1=X_2\in\{-1,+1\}\), independent balanced labels, and \(f=t+c(X_1X_2-1)\), \(f\equiv t\) on support; product-marginal EMAP gives \(t-c\), so \(L(c,t)=\ell(t-c)-\ell(t)\to+\infty\) linearly while observed predictions and \(U=\log2-\ell(t)<0\) stay fixed for any fixed \(t\neq0\). In the full-support mismatch extension \(P(X_2\neq X_1)=p\), exact \(L_p\to+\infty\) only for \(p<1/2\), to \(-\infty\) for \(p>1/2\), and to a finite limit at \(p=1/2\); fixed utility additionally requires \(p(c)c\) finite as \(p\to0\). The naive conjecture that the pathology persists for all rare-mismatch mixtures is false.")
    R.append(r"4. **Forward-KL versus supervised retraining.** For same-sample logistic teacher and nested additive logistic student, teacher FOC on nested features gives \(S^T_{j,k}=\sum_i(p^f_{ik}-y_{ik})\psi_j=-\lambda^T_jw^T_{j,k}\). Coincidence of forward-KL and supervised student optima requires \(\lambda^T_jw^T_{j,k}+(\lambda^S_j-\lambda^K_j)v_{j,k}=0\). With an unpenalized teacher on nested features and equal student ridge penalties, the optima coincide exactly (finite sample). Teacher ridge induces a nonzero score correction \(-\sum_{j,k}\lambda^T_jw^T_{j,k}v_{j,k}\); adding it to the KL objective restores coincidence. Nonlinear students, nonstationary teachers, and logit-MSE objectives (D3/D4) break the equivalence.")
    R.append(f"Math receipt: {mathr['status']} ({mathr['checks_passed']}/{mathr['checks_total']} checks; failed conjectures preserved in receipt). Key numeric errors: exhaustive EMAP identity <=1e-15, rank-deficient joint-product formula <=1e-15, nested unpenalized KL/supervised parameter difference <=1e-9, ridge-corrected difference <=1e-8, uncorrected ridge difference ~1e-2.")

    R.append("\n## 4. Task 2 — Frozen retrospective mechanism protocol\n")
    R.append("The frozen protocol retains every existing A2-S6A/A2-S6B full-budget development condition (`mosi_lv`, `mosi_la`, `enrico_sw`, `har_ag`; d=32 primary and d=8 sensitivity; budget 100%; five grouped outer folds; three initialization seeds per fold averaged within groups for A2-S6B). New projections are defined only for eligible bilinear models (A2-S6B LRTF/MIF and historical A2-S6A B) in outer-training-centered coordinates:")
    R.append("- `D2`: training-reference product-marginal EMAP; equality to the bilinear affine form verified.")
    R.append(r"- `D2-I`: D2 with the joint OLS intercept \(c_3\) but original D2 slopes.")
    R.append(r"- `D2-S`: D2 with joint OLS slopes \(A_1,A_2\) but original D2 intercept.")
    R.append(r"- `D3`: full joint linear additive least-squares projection; exact identity \(D3=D2-I+D2-S-D2\).")
    R.append("- Historical D1/D4 are retained; D4 is explicitly not forward-KL and not supervised retraining.")
    R.append("All projections fit on outer-training features and frozen teacher logits only; evaluation labels are never used. Paired inference is at the independent group level with two-sided t intervals and Bonferroni-adjusted CIs within each declared family; seeds/folds are not independent subjects. Frozen families: A2-S6B main L/U M=128 per dim (64 cells×2); G M=64; direct D3-D2 M=16; sequential contrasts M=48; symmetric attribution M=16; A2-S6A B L/U M=40, G M=20, direct M=4, sequential M=24, attribution M=8. Practical margin is ±0.005 nats. Full family definitions are in `A2S7A_FROZEN_ANALYSIS_CONFIG.json` and aggregate Table A1.")

    R.append("\n## 5. Task 3 — Architecture/function-class findings\n")
    R.append("Effective coefficient recovery used frozen parameters only. Across all 240 eligible A2-S6B LRTF/MIF models (4 tasks×2 dims×5 folds×3 seeds×2 architectures), the maximum absolute logit parity versus original frozen logits is **1.77e-5** (max per-case RMS 7.99e-7), D2 parity **3.41e-6**, D3 parity **2.24e-6**, and D3 coefficient parity **2.10e-7**. Independent extraction reproduced the effective coefficients and private projections to <=1e-12. A2-S6A historical B parameter/logit parity is **1.02e-5** with D2/D3 parity <=2e-13; moment identity errors are <=8.7e-13 across all cases. Effective ranks and norms are reported in aggregate Table A4.")
    R.append("Functional interpretation:")
    R.append("- **ADD:** two nonlinear ReLU modality MLPs width 30 with summed logits; no cross interaction. It is the supervised retrained additive comparator and often the best or near-best predictor on every task.")
    R.append("- **CONCAT:** capacity-matched nonlinear ReLU MLP on concatenated features; broader non-additive nonlinear function class, not a factorized bilinear model. It shows no simultaneous survival and no practical positive G at either dim.")
    R.append("- **LRTF/MIF:** exactly bilinear in supplied PCA features; factorized/bottlenecked interaction representation with no hidden nonlinearity. They should not be described as general nonlinear interaction architectures. Across recovered models, LRTF has lower interaction norm than MIF at d=32 (mean Frobenius norm ~2.28 vs 4.64); parameter counts and rank summaries are in aggregate Tables A2 and A4.")
    R.append("- **U1/U2 unimodal MLPs** remain strong on MOSI and HAR in the historical A2-S6B metrics; interaction-capable models do not broadly outperform additive retraining. MIF is particularly poor and high-variance (e.g., median/mean teacher group NLL for MIF at d=32 is ~1.55 MOSI L+V, ~1.40 MOSI L+A, ~3.21 Enrico, ~1.19 HAR; seed SDs up to 0.77).")

    R.append("\n## 6. Task 3 — Reliance, utility, reversal, and attribution\n")
    R.append("### 6.1 Primary simultaneous reliance–utility matrix (d=32, selected cells)\n")
    sel_cells = [("enrico_sw", "LRTF", "D1"), ("enrico_sw", "LRTF", "D2"), ("enrico_sw", "LRTF", "D2-I"),
                 ("enrico_sw", "LRTF", "D2-S"), ("enrico_sw", "LRTF", "D3"), ("enrico_sw", "LRTF", "D4"),
                 ("enrico_sw", "MIF", "D1"), ("enrico_sw", "MIF", "D2"), ("enrico_sw", "MIF", "D2-I"),
                 ("enrico_sw", "MIF", "D3"), ("har_ag", "LRTF", "D1"), ("har_ag", "LRTF", "D2"),
                 ("har_ag", "LRTF", "D2-I"), ("har_ag", "LRTF", "D2-S"), ("har_ag", "LRTF", "D3"),
                 ("har_ag", "MIF", "D1"), ("har_ag", "MIF", "D2"), ("har_ag", "MIF", "D2-I"), ("har_ag", "MIF", "D3")]
    lmap = {(r["task"], r["arch"], r["projection"]): r for r in mech["primary_LU_rows_d32"]
            if str(r["estimand"]).startswith("L_")}
    umap = {(r["task"], r["arch"], r["projection"]): r for r in mech["primary_LU_rows_d32"] if r["estimand"] == "U"}
    gmap = {(r["task"], r["arch"], r["projection"]): r for r in mech["G_rows_d32"]}
    rows_sel = []
    for k in sel_cells:
        L = lmap[k]; U = umap[k]; G = gmap[k]
        rows_sel.append([TASK_LABEL[k[0]], k[1], k[2], fnum(L["mean"]), ci(L), fnum(U["mean"]), ci(U),
                         fnum(G["mean"]), ci(G), L["simultaneous_statistical_support"], L["decision"]])
    R.append(md_table(["task", "arch", "P", "L", "L adj CI", "U", "U adj CI", "G", "G adj CI", "sim L>0&U<0", "LU decision"], rows_sel))
    R.append("\nThe full d=32 and d=8 matrices are in aggregate Tables A6.32 and A6.8. Only Enrico LRTF D1, D2, and D2-I meet simultaneous adjusted statistical support at d=32; D2-I has L=+0.1268 [+0.0408,+0.2129] and the same U=-0.4884. D2-S and D3 flip the L sign (D2-S -0.0989, D3 -0.1569), and no D3/D4 cell is simultaneously supported. At d=8, 13/64 cells support the conjunction, concentrated in HAR LRTF/MIF and Enrico MIF (aggregate Table A6.8).")
    R.append("\n### 6.2 Historical A2-S6A B\n")
    rows_a = _a26_cell_table(mech, 32)
    # Selected key rows Enrico/HAR D0,D1,D2-I,D2-S,D3
    sel_a = [r for r in rows_a if r[0] in ("Enrico", "UCI HAR")]
    R.append(md_table(["task", "d", "P", "L", "L adj CI", "U", "U adj CI", "sim L>0&U<0", "practical both", "LU decision", "G", "G adj CI", "G decision"], sel_a))
    R.append("\nHistorical B shows positive simultaneous support at d=32 in Enrico and UCI HAR for D0/D1/D2-I (6 cells total), but not D2-S/D3; at d=8 only Enrico D0/D1/D2-I/D2-S survive (4 cells), and D3 is no longer supported under the new M=40 family. G is practical positive in 18/20 A2-S6A cells at d=32 and 10/20 at d=8, with no practical negative cells (aggregate Tables A7).")

    R.append("\n### 6.3 Direct D2-versus-D3 differences and supported sign reversals\n")
    dmap32 = {(r["task"], r["arch"]): r for r in mech["direct_D3_minus_D2_rows_d32"]}
    dmap8 = {(r["task"], r["arch"]): r for r in mech["direct_D3_minus_D2_rows_d8_sensitivity"]}
    d32rows = []
    for task in c.DATASET_TASKS:
        for arch in c.FULL_MODELS:
            r = dmap32[(task, arch)]
            d32rows.append([TASK_LABEL[task], arch, fnum(r["mean"]), ci(r), r["decision"]])
    R.append("At d=32, 8/16 direct D3-minus-D2 paired contrasts are practically negative (all LRTF and MIF task cells), 0 positive, 8 inconclusive; ADD and CONCAT are inconclusive. Mean D3-minus-D2 is -0.2149 for LRTF and -0.2618 for MIF (vs +0.0045 ADD, -0.0010 CONCAT). At d=8 the counts are 3 practical negative, 4 practical positive, 9 inconclusive.")
    R.append(md_table(["task", "d", "arch", "mean NLL(D3)-NLL(D2)", "adj CI", "decision"], d32rows))
    rev = mech["supported_sign_reversals"]["a2s6b_D2_to_D3_d32"]
    R.append(f"\n**Supported sign reversal:** {len(rev)} cell satisfies the frozen definition (both L adjusted CIs exclude zero with opposite signs and the paired D3-D2 difference adjusted CI excludes zero in the implied direction). It is Enrico LRTF d=32: L_D2=+0.2079 [+0.1211,+0.2947], L_D3=-0.1569 [-0.2330,-0.0808], paired D3-D2=-0.3648 [-0.4289,-0.3007]. No d=8 cell meets the full reversal criterion, and no A2-S6A B cell meets it under the frozen new family definition. The direct d=8 and A2-S6A rows are in aggregate Tables A8 and A10.")

    R.append("\n### 6.4 Intercept versus slope contributions\n")
    seq32 = mech["bilinear_sequential_contrast_rows_d32"]
    seq_summary = []
    for cname in ("D2-I_minus_D2", "D2-S_minus_D2", "D3_minus_D2-I", "D3_minus_D2-S", "D3_minus_D2", "D2-S_minus_D2-I"):
        sub = [r for r in seq32 if r["contrast"] == cname]
        decisions = {}
        for r in sub:
            decisions[r["decision"]] = decisions.get(r["decision"], 0) + 1
        seq_summary.append([cname, fnum(sum(r["mean"] for r in sub) / len(sub)),
                            len([r for r in sub if r["decision"].startswith("PRACTICAL")]),
                            len([r for r in sub if r["decision"] == "INCONCLUSIVE"]),
                            sum(r["mean"] for r in sub) / len(sub)])
    R.append("At d=32 across the 8 eligible LRTF/MIF task cells: D2-S minus D2 is practically negative in 8/8 cells (mean -0.2202 nats), and D3 minus D2-I is practically negative in 8/8 (mean -0.2145); D2-I minus D2 is practically negative in 2/8 (mean -0.0239), and D3 minus D2-S in 2/8 (mean -0.0181). Symmetric attribution gives practical negative C_slope in 8/8 cells (mean -0.2174, range -0.4816 to -0.0155) versus practical negative C_intercept in 4/8 (mean -0.0210, range -0.0695 to +0.0002). For A2-S6A B d=32, C_slope is practically negative in 4/4 tasks (mean -0.1747) and C_intercept in 2/4 (mean -0.0077). The symmetric attribution sum equals D3-D2 in every group (max error 4.44e-16).")
    R.append(md_table(["contrast", "mean across 8 LRTF/MIF cells", "practical cells", "inconclusive", "summary mean"],
                       [[a, b, c, d, fnum(e)] for a, b, c, d, e in seq_summary]))
    R.append("\nThus the D2-versus-D3 divergence is predominantly a **slope (mixed-moment/covariance) correction**, not a constant intercept shift. This is confirmed by the moment decomposition: mean slope-correction norm is much larger than mean ||E[h]|| at d=32 (e.g., Enrico LRTF 2.78 vs 1.28; Enrico MIF 5.67 vs 1.71; HAR LRTF 5.35 vs 1.05; HAR MIF 9.18 vs 0.85; MOSI LRTF ~0.13 vs ~0.02). Across all 240 A2-S6B bilinear cases, D3-D2 logit RMS correlates strongly with slope-correction norm (Pearson 0.951, Spearman 0.974) and less with ||E[h]|| (0.523, 0.798).")

    R.append("\n### 6.5 Relationship to dependence and support diagnostics\n")
    R.append("Training-only CCA top canonical correlations are high on Enrico and HAR (d=32: Enrico 0.855, HAR 0.988; MOSI L+V 0.458, L+A 0.478; d=8 correspondingly 0.790, 0.917, 0.217, 0.240). These dependence diagnostics align descriptively with projection disagreement: across the 16 bilinear task×arch cells, D3-D2 loss correlates with CCA top (Pearson -0.701, Spearman -0.817), G_D2 with CCA top (0.709/0.852), and G_D3 with CCA top (0.616/0.763). At the 240-case fold×seed level, fold D3-D2 loss vs slope norm is -0.629/-0.706, fold L_D2 vs CCA top is 0.397/0.612, fold L_D2 vs crossed-minus-observed NLL for D2 is 0.507/0.684, and fold G_D3 vs D3 cross-support gap is 0.440/0.534. All are descriptive associations; folds/seeds are not independent subjects and no causal claim is made.")
    R.append("Existing observed-versus-crossed-pair support diagnostics and CCA rows are retained in aggregate Table A15 and the public mechanism receipt. The pattern is consistent with dependence/mixed-moment geometry contributing to the D2-to-D3 shift, but it does not isolate causality: dependence, teacher quality, calibration, and optimization all co-vary across tasks/architectures.")

    R.append("\n### 6.6 Teacher quality, calibration, initialization sensitivity, and projection gaps\n")
    R.append("Competing explanations were examined descriptively across the 32 full-model cells (and 24 interaction-architecture cells; n=32 full, n=24 interaction). The strongest associations with G_D3 are teacher NLL/quality (full-model Pearson 0.543, Spearman 0.332; interaction Pearson 0.583, Spearman 0.370; d=32 interaction Pearson 0.703/Spearman 0.517) and seed instability (vs teacher NLL seed SD: Spearman 0.648 interaction; vs G_D3 seed SD: Pearson 0.687/Spearman 0.612). Binary calibration slope is negatively associated with G_D3 where available (interaction Spearman -0.839, n=12; d=32 -0.943, n=6), meaning worse calibration tends to accompany larger gaps; ECE10 and Brier associations are weaker (Brier Spearman 0.304, ECE 0.227). This is consistent with multiple competing explanations—badly calibrated/weak teachers and optimization instability—rather than a single interaction mechanism.")
    R.append("Initialization sensitivity is architecturally uneven: at d=32 mean G_D3 seed SD is 0.1485 for MIF vs 0.0132 for LRTF and 0.0163 for CONCAT (max MIF 0.1827); at d=8 MIF is 0.0400 vs LRTF 0.0161 and CONCAT 0.0064. Seed sign flips for G_D3 are rare in LRTF/MIF but occur in CONCAT (2/4 d=32 cells, 1/4 d=8). Because seeds are initialization indices, not independent replicates, these summarize optimization-only variation rather than sampling uncertainty.")
    R.append("Projection-retraining gaps G are practical positive in 38/64 d=32 cells (26 inconclusive, 0 negative). By architecture: CONCAT 0/16, LRTF 14/24, MIF 24/24; by projection count (out of 12 interaction cells per projection): D1 7, D2 8, D2-I 8, D2-S 5, D3 5, D4 5. At d=8: 29/64 positive (35 inconclusive, 0 negative), with CONCAT 0/16, LRTF 11/24, MIF 18/24 positive. Retrospective architecture sensitivity: excluding MIF leaves 14/40 positive at d=32 and 11/40 at d=8; excluding both bilinear neural parameterizations leaves CONCAT 0/16 at both dims. Thus the practical projection-retraining gap is concentrated in the factorized bilinear architectures, not in nonlinear CONCAT; it is not a broad neural-architecture phenomenon. The full G matrices and architecture subset counts are in aggregate Tables A6 and the mechanism receipt.")

    R.append("\n## 7. Statistical uncertainty and limitations\n")
    R.append("- **Retrospective, development-only:** prior outcome exposure is acknowledged; all A2-S7A findings are retrospective exploratory mechanism analyses. No sealed test/reserve scoring, new datasets, new supervised training, backbone training, or historical result changes.")
    R.append("- **Group-level uncertainty:** paired t intervals use independent development groups (61 MOSI videos, 950 Enrico components, 21 HAR participants), average three initialization seeds within groups, and apply Bonferroni adjustment within declared families. Wide intervals and inconclusive cells are retained; nonsignificance is not equivalence. Overlapping training groups across outer folds induce dependence not modeled by independent-group t intervals, a general development OOF limitation.")
    R.append("- **Small descriptive n and no causal claims:** teacher/quality/calibration/CCA correlations have n=8–32 at cell level (folds/seeds not independent subjects) and are descriptive only; they compete explanations but do not identify a causal mechanism. MIF has extreme calibration-slope outliers and poor optimization stability.")
    R.append("- **Restricted projections/classes:** D1–D4 are restricted product-marginal or additive projections in supplied PCA feature space, not unrestricted functional ANOVA or general projection-predictive inference. D4 is logit distillation, not forward-KL. LRTF/MIF are factorized bilinear classes, not general nonlinear interaction models; CONCAT and ADD are one-hidden-layer models with frozen capacity/hyperparameter budget. The interaction counterexample is a population diagnostic, not an empirical claim about these tasks.")
    R.append("- **Dimension sensitivity:** d=32 is primary; d=8 is exploratory and shows more simultaneous support, underscoring rank/dimension sensitivity. Architecture exclusions are retrospective sensitivities without new multiplicity, not new confirmatory families.")

    R.append("\n## 8. Verification, failures, and resources\n")
    R.append(f"- **Math gate:** `{mathr['status']}` ({mathr['checks_passed']}/{mathr['checks_total']} checks).")
    R.append(f"- **Mechanism computation:** `{mech['status']}` ({mech['checks_passed']}/{mech['checks_total']} checks). Historical replay max abs diffs: A2-S6B group vector 0.0, A2-S6B condition metrics 0.0, A2-S6A group losses 3.6e-15, A2-S6A metrics 0.0, CCA 5.6e-16. Identity checks: G=L-U max error 8.88e-16; attribution sum max error 4.44e-16.")
    R.append(f"- **Independent verification:** `{iv['status']}` ({iv['checks_passed']}/{iv['checks_total']} checks, zero production imports). Full independent replay maximum absolute difference on all main inference rows is 4.44e-16; effective model parity max 1.77e-5; new projection/moment identities independent max <=7.96e-13; independent synthetic math controls passed; fail-closed coefficient tamper, sign tamper, centering-transform, and evaluation-label leakage controls all passed.")
    R.append("- **Regression tests:** A2-S7A qualification 5/5 and complete Paper A suite 152/152 passed (final rerun after report generation recorded in final verification receipt).")
    if resource:
        R.append(f"- **Resources:** status `{resource['status']}`. CPU {resource['cpu_core_hours']:.4f}/12 core-hours; GPU {resource['gpu_hours']:.2f}/0 GPU-hours (0 GPUs); official-reference new network transfer {resource['transfer_bytes']}/100,000,000 bytes (existing local pinned references reused); new storage {resource['new_storage_gib']:.4f}/2 GiB; attempt ledger: {resource['attempts_total']} attempts, {resource['failed_attempts']} failed with logs preserved; no package installations.")
    else:
        R.append("- **Resources:** see `receipts/A2S7A_RESOURCE_ACCOUNTING_RECEIPT.json`.")
    R.append("- **Failures preserved:** failed attempts included initial preflight status checks, several mathematical verification shape/index checks, one failed math-check version with six failed assertions, one mechanism missing-config path error, one independent-verification broadcast error, and missing pytest module in the environment; all failed attempts/logs/superseded receipts are preserved externally and no outcome was altered by these fixes. No experimental methodology or cap changed after freeze.")
    R.append("- **Final verification:** `receipts/A2S7A_FINAL_VERIFICATION_RECEIPT.json` binds config, receipts, report, tables, figures, tests, and resource accounting.")

    R.append("\n## 9. Artifacts and stop boundary\n")
    R.append("Public-safe artifacts: `A2S7A_FROZEN_ANALYSIS_CONFIG.json`; this report; `A2S7A_MATHEMATICAL_APPENDIX.md`; `A2S7A_AGGREGATE_TABLES.md`; receipts `A2S7A_*.json`; vector figures `figures/A2S7A_fig1_math_dependence_mechanism.pdf`, `figures/A2S7A_fig2_projection_moment_reversal.pdf`, `figures/A2S7A_fig3_gap_teacher_sensitivity.pdf`; scripts `a2s7a_*.py`; tests `tests/test_a2s7a_qualification.py`. Private intermediate arrays, group losses, logs, failed attempts, and quarantined originals remain outside Git in the external private stage and are never committed.")
    R.append("\n**STOP after A2-S7A.** No A2-S7B, additional neural experiments, sealed evaluation, reserve access, or manuscript preparation is performed or authorized by this stage.")
    R.append("\n## 10. References and official source anchors\n")
    R.append("- Hessel & Lee, EMAP_EMNLP2020, commit `b14bed3dbb4b2bba417fa4974f113506e596483c` (`https://github.com/jmhessel/EMAP_EMNLP2020`; `emap.py` SHA-256 `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e`).")
    R.append("- MultiBench, commit `49f9be224f342de005b7f001281f33df4301eb22` (`https://github.com/pliang279/MultiBench`; `fusions/common_fusions.py` SHA-256 `f2ac6316a519cb8d2de98db5d3af0180e3899a6480fb948272f08b126ffcd1fb`).")
    R.append("- Lengerich et al., AISTATS 2020, PMLR 108:2402–2412 (`https://proceedings.mlr.press/v108/lengerich20a.html`).")
    R.append("- Catalina et al., AISTATS 2022, PMLR 151:4446–4461 (`https://proceedings.mlr.press/v151/catalina22a.html`).")

    report = "\n".join(R) + "\n"
    (c.WORKTREE / "acmmm/paper_a/A2S7A_SCIENTIFIC_REPORT.md").write_text(report, encoding="utf-8")
    print({"aggregate_bytes": len(aggregate.encode()), "report_bytes": len(report.encode()),
           "resource_included": bool(resource)})


if __name__ == "__main__":
    main()
