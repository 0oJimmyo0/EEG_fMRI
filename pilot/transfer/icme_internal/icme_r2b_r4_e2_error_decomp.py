"""ICME-R2B-R4 E2: prediction-error decomposition using compatible discovery predictions.

Reads existing verified P6-B1 primary-ordered discovery predictions (arms A/C/H,
B360/B720/B1440, N3/N9, six representations) and P6-C random-encoder controls
(F1/F2 x 5 seeds, arms A/C, B720/B1440, N3/N9) from private prediction shards,
plus existing training-role targets (never persisted).

Per scan/ROI, with population moments and covariance-based degenerate handling:
  MSE = (mean_y - mean_pred)^2
        + (sd_y - sd_pred)^2
        + 2*sd_y*sd_pred*(1-r)
Checks numerical closure per scan/ROI before historical aggregation and
common-reference normalization. Decomposes condition NMSE, G, I and J (signed).
Writes ERROR_DECOMPOSITION.csv, METRIC_AGREEMENT.csv (E2 rows) and an E2 receipt.
No causal mediation interpretation. No private arrays/paths/identifiers written.
"""
from __future__ import annotations

import csv
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
P6B1_DIR = WT / "pilot/transfer/p6/p6b1"
if str(P6B1_DIR) not in sys.path:
    sys.path.insert(0, str(P6B1_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6b1_full_common as fc  # noqa: E402
import p6b1_targets as tgt  # noqa: E402
import p6b1_fitting as fit  # noqa: E402

METRIC_KEYS = [
    "total_nmse", "bias_sq_nmse", "scale_nmse", "corr_nmse",
    "raw_mse", "raw_bias_sq", "raw_scale", "raw_corr",
    "pearson_r", "r2_eval", "prediction_variance", "target_variance",
    "bias_signed", "shrinkage_slope",
]

FIELDS = [
    "record_type", "source_stage", "contract_id", "representation", "representation_group", "variant",
    "arm", "budget", "n_control", "effect_type", "effect_name", "reference",
    "total_nmse_mean", "bias_sq_nmse_mean", "scale_mismatch_nmse_mean", "correlation_nmse_mean",
    "component_sum_mean", "component_closure_abs", "cancellation_index",
    "total_sd_sample", "total_min", "total_max", "total_negative_count", "total_positive_count",
    "bias_sq_sd_sample", "scale_sd_sample", "corr_sd_sample",
    "bias_sq_negative_count", "scale_negative_count", "corr_negative_count",
    "raw_mse_value", "raw_bias_sq_value", "raw_scale_value", "raw_corr_value",
    "pearson_r_value", "r2_eval_value", "prediction_variance_value", "target_variance_value",
    "variance_ratio_pred_over_target", "shrinkage_slope_value", "bias_signed_value",
    "constant_prediction_roi_count_total", "notes",
]

METRIC_AGREEMENT_FIELDS = [
    "row_type", "source_stage", "analysis_task", "contract_group", "representation", "arm", "budget",
    "n_participants", "comparison", "effect_type", "metric_a", "metric_b", "value_a", "value_b",
    "direction_a", "direction_b", "direction_agreement", "rank_correlation", "kendall_tau",
    "n_units", "negative_a", "negative_b", "notes",
]


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def p6b1_private_root() -> Path:
    v = os.environ.get("P6B1_PRIVATE_ROOT")
    if not v:
        raise RuntimeError("P6B1_PRIVATE_ROOT required")
    return Path(v).resolve()


def p6c_private_root() -> Path:
    v = os.environ.get("P6C_PRIVATE_ROOT")
    if not v:
        raise RuntimeError("P6C_PRIVATE_ROOT required")
    return Path(v).resolve()


def data_root() -> Path:
    v = os.environ.get("NEUROBOLT_DATA")
    if not v:
        raise RuntimeError("NEUROBOLT_DATA required")
    return Path(v).resolve()


def decompose_scan(pred: np.ndarray, y: np.ndarray, ref_var: np.ndarray):
    P = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(y, dtype=np.float64)
    V = np.asarray(ref_var, dtype=np.float64)
    if P.shape != Y.shape or P.ndim != 2 or P.shape[1] != 64 or P.shape[0] != 501:
        raise RuntimeError("scan shape mismatch")
    mu_y = Y.mean(axis=0)
    mu_p = P.mean(axis=0)
    vy = Y.var(axis=0, ddof=0)
    vp = P.var(axis=0, ddof=0)
    cov = np.mean((Y - mu_y) * (P - mu_p), axis=0)
    mse = np.mean((Y - P) ** 2, axis=0)
    bias = (mu_y - mu_p) ** 2
    sd_y = np.sqrt(vy)
    sd_p = np.sqrt(vp)
    scale = (sd_y - sd_p) ** 2
    corr = 2.0 * (sd_y * sd_p - cov)
    closure = np.abs(bias + scale + corr - mse)
    max_closure = float(np.max(closure))
    constant = vp <= 1e-24
    r = np.where(constant, 0.0, cov / np.where(constant, 1.0, sd_y * sd_p))
    r2 = 1.0 - np.sum((Y - P) ** 2, axis=0) / np.sum((Y - mu_y) ** 2, axis=0)
    slope = cov / vy
    vals = {
        "total_nmse": float(np.mean(mse / V)),
        "bias_sq_nmse": float(np.mean(bias / V)),
        "scale_nmse": float(np.mean(scale / V)),
        "corr_nmse": float(np.mean(corr / V)),
        "raw_mse": float(np.mean(mse)),
        "raw_bias_sq": float(np.mean(bias)),
        "raw_scale": float(np.mean(scale)),
        "raw_corr": float(np.mean(corr)),
        "pearson_r": float(np.mean(r)),
        "r2_eval": float(np.mean(r2)),
        "prediction_variance": float(np.mean(vp)),
        "target_variance": float(np.mean(vy)),
        "bias_signed": float(np.mean(mu_p - mu_y)),
        "shrinkage_slope": float(np.mean(slope)),
        "constant_prediction_roi_count": int(np.sum(constant)),
    }
    return vals, max_closure, float(np.max(np.abs(bias + scale + corr - mse) / np.maximum(mse, 1e-12)))


def summarize(vals: np.ndarray):
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min": float(a.min()), "max": float(a.max()),
        "neg": int(np.sum(a < 0.0)), "pos": int(np.sum(a > 0.0)),
    }


def main() -> int:
    t0 = time.time()
    checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": name, "passed": bool(cond), "detail": str(detail)})
        if not cond:
            print("FAIL", name, detail)

    p6root = p6b1_private_root()
    p6croot = p6c_private_root()
    droot = data_root()
    pre = fc.load_full_predeclaration(p6root)
    rb = fc.verify_full_role_binding(pre)
    participant_names = sorted(str(r["alias"]) for r in rb["participant_aliases"])
    pidx = {name: i for i, name in enumerate(participant_names)}
    scan_to_part = rb["scan_alias_to_participant_alias"]
    aliases = sorted(rb["scan_alias_to_id"])
    targets = {}
    for alias in aliases:
        sid = rb["scan_alias_to_id"][alias]
        res = tgt.load_training_target_support(pre, role_binding=rb, scan_id=sid, timing=None, data_root=droot)
        targets[alias] = np.asarray(res["support_target"], dtype=np.float64)
    refs = {}
    for u in range(4):
        fs = sorted(rb["folds_by_universe"][str(u)]["fit_scans"])
        joined = np.concatenate([targets[a] for a in fs], axis=0)
        refs[u] = joined.var(axis=0, ddof=0)

    sources = [
        {"name": "P6-B1", "root": p6root, "variants": ["C1_ordered", "C2_ordered", "F1_ordered", "F2_ordered", "M1_ordered", "M2_native"],
         "arms": ["A", "C", "H"], "budgets": [360, 720, 1440], "field": "task_id", "group_label": "primary_ordered_19ch",
         "rep_map": {"C1_ordered": "C1", "C2_ordered": "C2", "F1_ordered": "F1", "F2_ordered": "F2", "M1_ordered": "M1", "M2_native": "M2"}},
        {"name": "P6-C", "root": p6croot, "variants": [f"{a}_random_seed{s}" for a in ("F1", "F2") for s in (11, 23, 47, 89, 137)],
         "arms": ["A", "C"], "budgets": [720, 1440], "field": "encoder_id", "group_label": "random_control_19ch",
         "rep_map": {f"{a}_random_seed{s}": f"{a}_random" for a in ("F1", "F2") for s in (11, 23, 47, 89, 137)}},
    ]
    # accumulations: key -> {metric -> array(12)}, counts
    acc = {}
    counts = {}
    closure_max_abs = 0.0
    closure_max_rel = 0.0
    closure_samples = 0
    constant_roi_total = 0
    n_records = 0
    n_scan_preds = 0
    for src in sources:
        root = src["root"]
        for variant in src["variants"]:
            adir = root / ("full/artifacts" if src["name"] == "P6-B1" else "artifacts") / variant
            pdir = root / ("full/predictions" if src["name"] == "P6-B1" else "predictions") / variant
            for u in range(4):
                aidx = json.loads((adir / f"u{u}.index.json").read_text(encoding="utf-8"))
                pidx_json = json.loads((pdir / f"u{u}.index.json").read_text(encoding="utf-8"))
                held_scans = sorted(rb["folds_by_universe"][str(u)]["held_scans"])
                # Map records by (allocation_id, arm)
                rec_map = {}
                for rec in aidx["records"]:
                    if rec.get("pca_rank") is not None:
                        continue
                    rec_map[(rec["allocation_id"], rec.get("arm"))] = rec
                pred_path = pdir / pidx_json["prediction_file"]
                with pred_path.open("rb") as fh:
                    for budget in src["budgets"]:
                        for npar in (3, 9):
                            for arm in src["arms"]:
                                for d in range(12):
                                    aid = f"u{u}-d{d:02d}-B{budget}-N{npar}"
                                    rec = rec_map.get((aid, arm))
                                    if rec is None:
                                        ck(f"missing_record_{src['name']}_{variant}_{u}_{aid}_{arm}", False)
                                        continue
                                    ent = rec["prediction"]
                                    fh.seek(int(ent["offset"]))
                                    raw = fh.read(int(ent["nbytes"]))
                                    pred = np.frombuffer(raw, dtype="<f4").reshape(tuple(int(x) for x in ent["shape"]))
                                    assert sorted(rec["held_scan_aliases"]) == held_scans
                                    # score scans grouped by participant
                                    by_part = {}
                                    for hi, alias in enumerate(rec["held_scan_aliases"]):
                                        vals, mc, mr = decompose_scan(pred[hi], targets[alias], refs[u])
                                        closure_max_abs = max(closure_max_abs, mc)
                                        closure_max_rel = max(closure_max_rel, mr)
                                        closure_samples += 64
                                        constant_roi_total += vals["constant_prediction_roi_count"]
                                        n_scan_preds += 1
                                        pa = scan_to_part[alias]
                                        by_part.setdefault(pa, []).append(vals)
                                    for pa, vlist in by_part.items():
                                        key = (src["name"], variant, arm, budget, npar)
                                        if key not in acc:
                                            acc[key] = {m: np.zeros(12, dtype=np.float64) for m in METRIC_KEYS}
                                            counts[key] = np.zeros(12, dtype=np.int64)
                                        pi = pidx[pa]
                                        for m in METRIC_KEYS:
                                            acc[key][m][pi] += float(np.mean([v[m] for v in vlist]))
                                        counts[key][pi] += 1
                                    n_records += 1
    ck("closure_scan_roi_max_abs", closure_max_abs <= 1e-8, f"max={closure_max_abs:.3e}")
    ck("closure_scan_roi_samples", closure_samples > 0, f"n={closure_samples}")
    # finalize conditions
    conds = {}
    for key, md in acc.items():
        cnt = counts[key]
        ck(f"participant_draw_counts_{key}", bool(np.all(cnt == 12)), f"counts={cnt.tolist()}")
        conds[key] = {m: md[m] / np.maximum(cnt, 1) for m in METRIC_KEYS}
    ck("total_records_read", n_records == 5184 + 3840, f"n={n_records}")
    # Verify conditions against published public condition summaries.
    p6b1_pub = json.loads((WT / "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json").read_text())
    p6c_pub = json.loads((WT / "pilot/transfer/p6c".replace("p6c", "p6/p6c") / "P6C_SCIENTIFIC_RESULTS.json").read_text())
    p6b1_checked = 0
    p6c_checked = 0
    for key, cv in conds.items():
        sname, variant, arm, budget, npar = key
        mean_nmse = float(cv["total_nmse"].mean())
        if sname == "P6-B1":
            pkey = f"primary|{variant}|{arm}|None|B{budget}|N{npar}"
            stored = p6b1_pub["condition_summaries"][pkey]["condition_nmse_mean"]
            ck(f"condition_nmse_match_{pkey}", abs(mean_nmse - stored) <= 1e-8,
               f"ours={mean_nmse} stored={stored}")
            p6b1_checked += 1
        else:
            pkey = f"random|{variant}|{arm}|None|B{budget}|N{npar}"
            stored = p6c_pub["condition_summaries"][pkey]["condition_nmse_mean"]
            ck(f"condition_nmse_match_{pkey}", abs(mean_nmse - stored) <= 1e-8,
               f"ours={mean_nmse} stored={stored}")
            p6c_checked += 1
    # Build effect rows.
    effect_rows = []
    def make_effect(src_name, variant, rep, group_label, arm, budget, effect_type, effect_name, reference, component_arrays):
        # component_arrays: dict metric -> participant array length 12 (effect on participant scale)
        total = component_arrays["total_nmse"]
        comps = [component_arrays["bias_sq_nmse"], component_arrays["scale_nmse"], component_arrays["corr_nmse"]]
        comp_sum = sum(comps)
        closure = float(np.max(np.abs(total - comp_sum)))
        ck(f"effect_closure_{effect_name}_{variant}_{arm}_{budget}", closure <= 1e-10, f"abs={closure:.3e}")
        abs_sum = float(np.mean(np.abs(component_arrays["bias_sq_nmse"]) + np.abs(component_arrays["scale_nmse"]) + np.abs(component_arrays["corr_nmse"])))
        total_mean = float(total.mean())
        cancellation = float((abs_sum - abs(total_mean)) / abs_sum) if abs_sum > 1e-15 else 0.0
        ts = summarize(total)
        bs = summarize(component_arrays["bias_sq_nmse"])
        ss = summarize(component_arrays["scale_nmse"])
        cs = summarize(component_arrays["corr_nmse"])
        return {
            "record_type": "effect", "source_stage": src_name,
            "contract_id": "P6B1_primary_ordered_19ch" if src_name == "P6-B1" else "P6C_random_control_19ch",
            "representation": rep, "representation_group": group_label, "variant": variant,
            "arm": arm, "budget": budget, "n_control": None,
            "effect_type": effect_type, "effect_name": effect_name, "reference": reference,
            "total_nmse_mean": total_mean,
            "bias_sq_nmse_mean": bs["mean"], "scale_mismatch_nmse_mean": ss["mean"],
            "correlation_nmse_mean": cs["mean"], "component_sum_mean": float(comp_sum.mean()),
            "component_closure_abs": closure, "cancellation_index": cancellation,
            "total_sd_sample": ts["sd"], "total_min": ts["min"], "total_max": ts["max"],
            "total_negative_count": ts["neg"], "total_positive_count": ts["pos"],
            "bias_sq_sd_sample": bs["sd"], "scale_sd_sample": ss["sd"], "corr_sd_sample": cs["sd"],
            "bias_sq_negative_count": bs["neg"], "scale_negative_count": ss["neg"], "corr_negative_count": cs["neg"],
            "raw_mse_value": float(np.mean(component_arrays["raw_mse"])),
            "raw_bias_sq_value": float(np.mean(component_arrays["raw_bias_sq"])),
            "raw_scale_value": float(np.mean(component_arrays["raw_scale"])),
            "raw_corr_value": float(np.mean(component_arrays["raw_corr"])),
            "pearson_r_value": float(np.mean(component_arrays["pearson_r"])),
            "r2_eval_value": float(np.mean(component_arrays["r2_eval"])),
            "prediction_variance_value": float(np.mean(component_arrays["prediction_variance"])),
            "target_variance_value": float(np.mean(component_arrays["target_variance"])),
            "variance_ratio_pred_over_target": None,
            "shrinkage_slope_value": float(np.mean(component_arrays["shrinkage_slope"])),
            "bias_signed_value": float(np.mean(component_arrays["bias_signed"])),
            "constant_prediction_roi_count_total": None,
            "notes": "effect target variance delta is 0 because held full501 support is identical across N3/N9; variance ratio undefined for effect rows",
        }
    # G effects
    G_arrays = {}
    for src in sources:
        for variant in src["variants"]:
            for arm in src["arms"]:
                for budget in src["budgets"]:
                    k3 = (src["name"], variant, arm, budget, 3)
                    k9 = (src["name"], variant, arm, budget, 9)
                    if k3 not in conds or k9 not in conds:
                        continue
                    ga = {m: conds[k3][m] - conds[k9][m] for m in METRIC_KEYS}
                    G_arrays[(src["name"], variant, arm, budget)] = ga
                    rep = src["rep_map"].get(variant, variant)
                    row = make_effect(src["name"], variant, rep, src["group_label"], arm, budget, "G",
                                      "G", "none", ga)
                    row["notes"] = "G=NMSE(N3)-NMSE(N9); positive means N9 lower NMSE; components are signed differences of nonnegative condition components"
                    effect_rows.append(row)
    # Verify P6-B1 primary G/I against published contrasts; P6-C J etc.
    pub_checked_g = 0
    pub_checked_i = 0
    for arm in ("A", "C", "H"):
        for budget in (360, 720, 1440):
            for tgt_name, pub_name in (("C2_ordered", "C2"), ("F1_ordered", "F1"), ("F2_ordered", "F2"),
                                       ("M1_ordered", "M1"), ("M2_native", "M2")):
                kt = ("P6-B1", tgt_name, arm, budget)
                kr = ("P6-B1", "C1_ordered", arm, budget)
                if kt not in G_arrays or kr not in G_arrays:
                    continue
                ia = {m: G_arrays[kt][m] - G_arrays[kr][m] for m in METRIC_KEYS}
                rep = {"C2_ordered": "C2", "F1_ordered": "F1", "F2_ordered": "F2", "M1_ordered": "M1", "M2_native": "M2"}[tgt_name]
                row = make_effect("P6-B1", tgt_name, rep, "primary_ordered_19ch", arm, budget, "I",
                                  "I", "C1", ia)
                row["notes"] = "I=G_target-G_C1; negative means smaller diversity benefit relative to C1 (not necessarily worse absolute prediction)"
                effect_rows.append(row)
                pkey = f"primary|{pub_name}|{arm}|B{budget}"
                if pkey in p6b1_pub["contrasts"]:
                    stored_g = float(p6b1_pub["contrasts"][pkey]["G_target"]["mean"])
                    stored_i = float(p6b1_pub["contrasts"][pkey]["I"]["mean"])
                    ck(f"G_match_{pkey}", abs(float(G_arrays[kt]["total_nmse"].mean()) - stored_g) <= 1e-10)
                    ck(f"I_match_{pkey}", abs(float(ia["total_nmse"].mean()) - stored_i) <= 1e-10)
                    pub_checked_g += 1
                    pub_checked_i += 1
    # P6-C random I vs C1
    for variant in [f"{a}_random_seed{s}" for a in ("F1", "F2") for s in (11, 23, 47, 89, 137)]:
        for arm in ("A", "C"):
            for budget in (720, 1440):
                kt = ("P6-C", variant, arm, budget)
                kr = ("P6-B1", "C1_ordered", arm, budget)
                if kt not in G_arrays or kr not in G_arrays:
                    continue
                ia = {m: G_arrays[kt][m] - G_arrays[kr][m] for m in METRIC_KEYS}
                row = make_effect("P6-C", variant, variant.split("_random")[0] + "_random", "random_control_19ch",
                                  arm, budget, "I_random_vs_C1", "I_random_vs_C1", "C1_ordered", ia)
                row["notes"] = "Random-encoder diversity interaction relative to C1_ordered (descriptive; seeds are not participants)"
                effect_rows.append(row)
    # J effects: pretrained G - mean_seed random G, P6-C definition.
    for arch in ("F1", "F2"):
        for arm in ("A", "C"):
            for budget in (720, 1440):
                kp = ("P6-B1", f"{arch}_ordered", arm, budget)
                seeds = [(f"{arch}_random_seed{s}", G_arrays.get(("P6-C", f"{arch}_random_seed{s}", arm, budget)))
                         for s in (11, 23, 47, 89, 137)]
                if kp not in G_arrays or any(v is None for _, v in seeds):
                    continue
                mean_rand = {m: np.mean([v[m] for _, v in seeds], axis=0) for m in METRIC_KEYS}
                ja = {m: G_arrays[kp][m] - mean_rand[m] for m in METRIC_KEYS}
                row = make_effect("P6-C", f"{arch}_random_controls", arch, "pretrained_vs_random_control_19ch",
                                  arm, budget, "J", "J", "mean_seed_random", ja)
                row["notes"] = "J=G_pretrained-mean_seed(G_random); five seeds [11,23,47,89,137] averaged within participant; seeds not participants"
                effect_rows.append(row)
                # Verify J against P6C public analysis
                pj = p6c_pub["analysis_results"]["architectures"][arch]["budgets"][f"B{budget}"]["arms"][arm]["J"]["mean"]
                ck(f"J_match_{arch}_{arm}_{budget}", abs(float(ja["total_nmse"].mean()) - float(pj)) <= 1e-10,
                   f"ours={ja['total_nmse'].mean()} stored={pj}")
    # Condition rows
    rows = []
    for key, cv in conds.items():
        sname, variant, arm, budget, npar = key
        src = next(s for s in sources if s["name"] == sname)
        rep = src["rep_map"].get(variant, variant)
        total = cv["total_nmse"]
        comp_sum = cv["bias_sq_nmse"] + cv["scale_nmse"] + cv["corr_nmse"]
        closure = float(np.max(np.abs(total - comp_sum)))
        ck(f"condition_component_sum_{key}", closure <= 1e-10, f"abs={closure:.3e}")
        ts = summarize(total); bs = summarize(cv["bias_sq_nmse"]); ss = summarize(cv["scale_nmse"]); cs = summarize(cv["corr_nmse"])
        abs_sum = float(np.mean(np.abs(cv["bias_sq_nmse"]) + np.abs(cv["scale_nmse"]) + np.abs(cv["corr_nmse"])))
        total_mean = float(total.mean())
        rows.append({
            "record_type": "condition", "source_stage": sname,
            "contract_id": "P6B1_primary_ordered_19ch" if sname == "P6-B1" else "P6C_random_control_19ch",
            "representation": rep, "representation_group": src["group_label"], "variant": variant,
            "arm": arm, "budget": budget, "n_control": npar,
            "effect_type": "condition", "effect_name": "condition", "reference": "none",
            "total_nmse_mean": total_mean,
            "bias_sq_nmse_mean": bs["mean"], "scale_mismatch_nmse_mean": ss["mean"],
            "correlation_nmse_mean": cs["mean"], "component_sum_mean": float(comp_sum.mean()),
            "component_closure_abs": closure, "cancellation_index": float((abs_sum - abs(total_mean)) / abs_sum) if abs_sum > 1e-15 else 0.0,
            "total_sd_sample": ts["sd"], "total_min": ts["min"], "total_max": ts["max"],
            "total_negative_count": ts["neg"], "total_positive_count": ts["pos"],
            "bias_sq_sd_sample": bs["sd"], "scale_sd_sample": ss["sd"], "corr_sd_sample": cs["sd"],
            "bias_sq_negative_count": bs["neg"], "scale_negative_count": ss["neg"], "corr_negative_count": cs["neg"],
            "raw_mse_value": float(cv["raw_mse"].mean()),
            "raw_bias_sq_value": float(cv["raw_bias_sq"].mean()),
            "raw_scale_value": float(cv["raw_scale"].mean()),
            "raw_corr_value": float(cv["raw_corr"].mean()),
            "pearson_r_value": float(cv["pearson_r"].mean()),
            "r2_eval_value": float(cv["r2_eval"].mean()),
            "prediction_variance_value": float(cv["prediction_variance"].mean()),
            "target_variance_value": float(cv["target_variance"].mean()),
            "variance_ratio_pred_over_target": float(cv["prediction_variance"].mean() / cv["target_variance"].mean()),
            "shrinkage_slope_value": float(cv["shrinkage_slope"].mean()),
            "bias_signed_value": float(cv["bias_signed"].mean()),
            "constant_prediction_roi_count_total": constant_roi_total if key == next(iter(conds)) else None,
            "notes": f"condition key {key}",
        })
    rows.extend(effect_rows)
    # Write ERROR_DECOMPOSITION.csv
    with (HERE / "ERROR_DECOMPOSITION.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in FIELDS})
    # Metric agreement rows (E2).
    ma_rows = []
    def sign(x, tol=1e-12):
        if abs(x) <= tol:
            return 0
        return 1 if x > 0 else -1
    # Interaction direction agreement for P6B1 primary ordered I and G.
    for arm in ("A", "C", "H"):
        for budget in (360, 720, 1440):
            kr = ("P6-B1", "C1_ordered", arm, budget)
            for tgt_name, pub_name in (("C2_ordered", "C2"), ("F1_ordered", "F1"), ("F2_ordered", "F2"),
                                       ("M1_ordered", "M1"), ("M2_native", "M2")):
                kt = ("P6-B1", tgt_name, arm, budget)
                if kt not in G_arrays or kr not in G_arrays:
                    continue
                rep = {"C2_ordered": "C2", "F1_ordered": "F1", "F2_ordered": "F2", "M1_ordered": "M1", "M2_native": "M2"}[tgt_name]
                # Benefit orientation: NMSE G=NMSE(N3)-NMSE(N9); r/R2 benefit=r(N9)-r(N3); raw_mse benefit=raw_mse(N3)-raw_mse(N9)
                i_nmse = float((G_arrays[kt]["total_nmse"] - G_arrays[kr]["total_nmse"]).mean())
                i_r = float((-(G_arrays[kt]["pearson_r"] - G_arrays[kr]["pearson_r"])).mean())
                i_r2 = float((-(G_arrays[kt]["r2_eval"] - G_arrays[kr]["r2_eval"])).mean())
                i_raw = float((G_arrays[kt]["raw_mse"] - G_arrays[kr]["raw_mse"]).mean())
                vmap = {"common_reference_nmse": i_nmse, "pearson_r_benefit": i_r,
                        "r2_eval_benefit": i_r2, "raw_mse_benefit": i_raw}
                p_neg = {m: int(np.sum((G_arrays[kt][base] - G_arrays[kr][base]) < 0)) for m, base in
                         (("common_reference_nmse", "total_nmse"), ("raw_mse_benefit", "raw_mse"))}
                # participant-level r/R2 benefit signs: r benefit = -(r_N3-r_N9)
                neg_r = int(np.sum((-(G_arrays[kt]["pearson_r"] - G_arrays[kr]["pearson_r"])) < 0))
                neg_r2 = int(np.sum((-(G_arrays[kt]["r2_eval"] - G_arrays[kr]["r2_eval"])) < 0))
                for mb, vb, nb in (("pearson_r_benefit", i_r, neg_r), ("r2_eval_benefit", i_r2, neg_r2), ("raw_mse_benefit", i_raw, p_neg["raw_mse_benefit"])):
                    ma_rows.append({
                        "row_type": "interaction_direction", "source_stage": "P6-B1", "analysis_task": "E2",
                        "contract_group": "primary_ordered_19ch", "representation": rep, "arm": arm,
                        "budget": budget, "n_participants": 12,
                        "comparison": f"I_{pub_name}(B{budget})", "effect_type": "I",
                        "metric_a": "common_reference_nmse", "metric_b": mb,
                        "value_a": i_nmse, "value_b": vb,
                        "direction_a": sign(i_nmse), "direction_b": sign(vb),
                        "direction_agreement": (sign(i_nmse) == sign(vb)) if sign(i_nmse) != 0 and sign(vb) != 0 else None,
                        "rank_correlation": None, "kendall_tau": None, "n_units": 12,
                        "negative_a": int(np.sum((G_arrays[kt]["total_nmse"] - G_arrays[kr]["total_nmse"]) < 0)),
                        "negative_b": nb,
                        "notes": "Benefit orientation: NMSE benefit=N3-N9; r/R2 benefit=N9-N3; raw_mse benefit=N3-N9; negative I=smaller benefit than C1",
                    })
    # Ranking correlations across 6 primary reps per condition (budget, arm, N).
    try:
        from scipy.stats import spearmanr, kendalltau
    except Exception:
        spearmanr = kendalltau = None
    for arm in ("A", "C", "H"):
        for budget in (360, 720, 1440):
            for npar in (3, 9):
                variants = ["C1_ordered", "C2_ordered", "F1_ordered", "F2_ordered", "M1_ordered", "M2_native"]
                nmse = np.array([float(conds[("P6-B1", v, arm, budget, npar)]["total_nmse"].mean()) for v in variants])
                rvals = np.array([float(conds[("P6-B1", v, arm, budget, npar)]["pearson_r"].mean()) for v in variants])
                r2vals = np.array([float(conds[("P6-B1", v, arm, budget, npar)]["r2_eval"].mean()) for v in variants])
                for mb, bv in (("pearson_r", rvals), ("r2_eval", r2vals)):
                    if spearmanr is not None:
                        rho = float(spearmanr(nmse, bv).statistic)
                        tau = float(kendalltau(nmse, bv).statistic)
                    else:
                        rho = tau = None
                    ma_rows.append({
                        "row_type": "ranking_correlation", "source_stage": "P6-B1", "analysis_task": "E2",
                        "contract_group": "primary_ordered_19ch", "representation": "six_primary_representations",
                        "arm": arm, "budget": budget, "n_participants": npar,
                        "comparison": f"B{budget}|{arm}|N{npar}", "effect_type": "condition_ranking",
                        "metric_a": "common_reference_nmse", "metric_b": mb,
                        "value_a": None, "value_b": None, "direction_a": None, "direction_b": None,
                        "direction_agreement": None, "rank_correlation": rho, "kendall_tau": tau,
                        "n_units": len(variants), "negative_a": None, "negative_b": None,
                        "notes": "Lower NMSE is better; higher r/R2 is better; correlation of raw metric values across six representations",
                    })
    with (HERE / "METRIC_AGREEMENT.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=METRIC_AGREEMENT_FIELDS)
        w.writeheader()
        for r in ma_rows:
            w.writerow({k: r.get(k) for k in METRIC_AGREEMENT_FIELDS})
    # Verify no nonfinite numeric values in output CSV numeric fields.
    numeric_cols = [f for f in FIELDS if f not in ("record_type","source_stage","contract_id","representation","representation_group","variant","arm","effect_type","effect_name","reference","notes")]
    bad_numeric = 0
    for r in rows:
        for col in numeric_cols:
            val = r.get(col)
            if isinstance(val, float) and not math.isfinite(val):
                bad_numeric += 1
    ck("csv_numeric_values_finite", bad_numeric == 0, f"bad={bad_numeric}")
    failures = sum(1 for x in checks if not x["passed"])
    cpu_s = float(time.process_time())
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    receipt = {
        "schema": "icme-r2b-r4-e2-verification-receipt-v1",
        "stage": "ICME-R2B-R4_E2",
        "decision": "E2_ERROR_DECOMPOSITION_VERIFIED" if failures == 0 else "E2_ERROR_DECOMPOSITION_FAIL",
        "verification_passed": failures == 0,
        "checks_total": len(checks), "failures_total": failures,
        "decomposition": {
            "formula": "MSE=(mean_y-mean_pred)^2+(sd_y-sd_pred)^2+2*sd_y*sd_pred*(1-r)",
            "moment_convention": "population moments ddof=0; correlation term computed via covariance 2*(sd_y*sd_p-cov) to handle degenerate/constant predictions; r=0 flagged when prediction variance<=1e-24",
            "closure_scan_roi_max_abs": closure_max_abs,
            "closure_scan_roi_max_rel": closure_max_rel,
            "closure_tolerance": 1e-8,
            "closure_scan_roi_values_checked": closure_samples,
            "constant_prediction_roi_count_total": constant_roi_total,
        },
        "counts": {
            "records_read": n_records,
            "scan_predictions_decomposed": n_scan_preds,
            "condition_rows": len(conds),
            "effect_rows": len(effect_rows),
            "P6B1_conditions_verified_against_public": p6b1_checked,
            "P6C_conditions_verified_against_public": p6c_checked,
            "G_effects_verified_against_public_contrasts": pub_checked_g,
            "I_effects_verified_against_public_contrasts": pub_checked_i,
            "metric_agreement_rows": len(ma_rows),
        },
        "interpretation_limit": "Descriptive decomposition only; not causal mediation.",
        "runtime": {"wall_seconds": float(time.time() - t0), "process_cpu_seconds": cpu_s, "max_rss_kb": rss},
        "checks": checks,
    }
    (HERE / "ICME_R2B_R4_E2_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": receipt["decision"], "checks_total": len(checks), "failures_total": failures,
                      "rows": len(rows), "records_read": n_records, "wall_seconds": receipt["runtime"]["wall_seconds"]}))
    for x in checks:
        if not x["passed"]:
            print("FAIL", x["name"], x["detail"])
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
