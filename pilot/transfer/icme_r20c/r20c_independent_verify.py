#!/usr/bin/env python3
"""ICME-R20C independent verifier (fresh recomputation from source artifacts)."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import Any, Mapping

import numpy as np
from scipy import stats as scipy_stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
P6B1_PRIV = pathlib.Path(os.environ.get("P6B1_PRIVATE_ROOT", str(WT.parent / "runs/p6b1-full")))
P6C_PRIV = pathlib.Path(os.environ.get("P6C_PRIVATE_ROOT", str(WT.parent / "runs/p6c-discovery")))
P6D_PRIV = pathlib.Path(os.environ.get("P6D_PRIVATE_ROOT", os.environ.get("P6DA_PRIVATE_ROOT", str(WT.parent / "runs/p6d-discovery"))))
R20B_PRIV = pathlib.Path(os.environ.get("ICME_R20B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r20b-internal")))
P6B1_SRC = WT / "pilot/transfer/p6/p6b1"
if str(P6B1_SRC) not in sys.path:
    sys.path.insert(0, str(P6B1_SRC))
import p6b1_full_common as b1c  # noqa: E402

R20B = WT / "pilot/transfer/icme_r20b"
FIG1_CSV = WT / "pilot/transfer/icme_r16a/FIG1_F1_ALLOC_CURVES.csv"
OUT = HERE / "R20C_INDEPENDENT_VERIFICATION_RECEIPT.json"
TOL_NUM = 1e-8
TOL_P = 1e-10
TOL_ID = 1e-10


def load_json(p: pathlib.Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def sha_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_signs(n: int) -> np.ndarray:
    masks = np.arange(1 << n, dtype=np.uint32)[:, None]
    bits = (masks >> np.arange(n, dtype=np.uint32)[None, :]) & 1
    return np.where(bits == 1, 1.0, -1.0).astype(np.float64)


def make_boot(n: int) -> np.ndarray:
    return np.random.default_rng(20261222).integers(0, int(n), size=(10000, int(n)), dtype=np.int16)


SIGNS = {12: make_signs(12), 13: make_signs(13)}
BOOT = {12: make_boot(12), 13: make_boot(13)}


def sf_p(x: np.ndarray, signs: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    obs = abs(float(x.mean()))
    if obs == 0.0:
        return 1.0
    return float(np.mean(np.abs(signs @ x) / len(x) >= obs - 1e-15))


def stat_vec(x: np.ndarray, n: int) -> dict[str, Any]:
    v = np.asarray(x, dtype=np.float64)
    m = float(v.mean()); sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    se = sd / math.sqrt(len(v))
    if sd > 0:
        t = m / se; pt = float(2 * scipy_stats.t.sf(abs(t), df=len(v) - 1))
        tc = float(scipy_stats.t.ppf(0.975, df=len(v) - 1)); lo, hi = m - tc * se, m + tc * se
    else:
        t = 0.0 if m == 0 else (float("inf") if m > 0 else float("-inf"))
        pt = 1.0 if m == 0 else 0.0; lo = hi = m
    bm = BOOT[n] @ v / len(v)
    return {
        "mean": m, "median": float(np.median(v)), "sd_sample": sd, "se": se, "t": t,
        "p_t": pt, "ci95_t_low": lo, "ci95_t_high": hi, "p_signflip": sf_p(v, SIGNS[n]),
        "boot_ci_low": float(np.percentile(bm, 2.5)), "boot_ci_high": float(np.percentile(bm, 97.5)),
        "boot_support_pos": float(np.mean(bm > 0)), "boot_support_neg": float(np.mean(bm < 0)),
        "positive_count": int(np.sum(v > 0)), "negative_count": int(np.sum(v < 0)), "zero_count": int(np.sum(v == 0)),
    }


def pref_of(means: Mapping[int, float], labels: tuple[int, ...]) -> int:
    return int(min(sorted(labels), key=lambda lab: (float(means[lab]), lab)))


def margin_of(means: Mapping[int, float], labels: tuple[int, ...]) -> float:
    arr = sorted((float(means[lab]), lab) for lab in labels)
    return float(arr[1][0] - arr[0][0])


def boot_pref(vals: Mapping[int, np.ndarray], labels: tuple[int, ...]) -> dict[str, Any]:
    labs = tuple(sorted(labels)); n = len(next(iter(vals.values())))
    stacked = np.vstack([BOOT[n] @ np.asarray(vals[lab], dtype=np.float64) / float(n) for lab in labs])
    idx = np.argmin(stacked, axis=0)
    return {"idx": idx, "rates": {lab: float(np.mean(idx == i)) for i, lab in enumerate(labs)}}


def sign_rev(full: float, subs: list[float]) -> int:
    if abs(full) <= 1e-15:
        return 0
    s = 1 if full > 0 else -1
    return int(sum(1 for v in subs if abs(v) > 1e-15 and (1 if v > 0 else -1) == -s))


def subset_eval(vals: Mapping[str, Mapping[int, np.ndarray]], labels: tuple[int, ...], x: str, y: str, idx: np.ndarray) -> dict[str, Any]:
    labs = tuple(sorted(labels))
    means = {arm: {lab: float(np.asarray(vals[arm][lab], dtype=np.float64)[idx].mean()) for lab in labs} for arm in (x, y)}
    prefs = {arm: pref_of(means[arm], labs) for arm in (x, y)}
    g39 = {arm: means[arm][3] - means[arm][9] for arm in (x, y)}
    out = {"means": means, "prefs": prefs, "G39_x": g39[x], "G39_y": g39[y], "Delta39": g39[x] - g39[y]}
    if 6 in labs:
        g69 = {arm: means[arm][6] - means[arm][9] for arm in (x, y)}
        out.update({"G69_x": g69[x], "G69_y": g69[y], "Delta69": g69[x] - g69[y]})
    rx = (means[y][prefs[x]] - means[y][prefs[y]]) / means[y][prefs[y]]
    ry = (means[x][prefs[y]] - means[x][prefs[x]]) / means[x][prefs[x]]
    out.update({"regret_x_to_y": rx, "regret_y_to_x": ry, "max_rel_regret": max(rx, ry)})
    return out


def main() -> int:
    t0 = time.time(); c0 = time.process_time()
    checks: list[dict[str, Any]] = []
    fail_msgs: list[str] = []

    def chk(name: str, cond: bool, detail: str = "") -> None:
        checks.append({"name": name, "pass": bool(cond), "detail": str(detail)[:500]})
        if not bool(cond):
            fail_msgs.append(f"{name}: {detail}")

    # 1 freeze/repair
    man = load_json(HERE / "R20C_PROTOCOL_FREEZE_MANIFEST.json")
    frozen_ok = True
    for rel, info in man["frozen_files"].items():
        fp = WT / rel
        if not fp.is_file() or fp.stat().st_size != int(info["bytes"]) or sha_file(fp) != info["sha256"]:
            frozen_ok = False
    chk("frozen_protocol_config_v1_script_unchanged", frozen_ok)
    rep = load_json(HERE / "R20C_IMPLEMENTATION_REPAIR.json")
    rep_ok = sha_file(HERE / "r20c_useful_disagreement_audit.py") == rep["original_sha256"]
    for fld in ("repaired_sha256", "repaired_sha256_v3", "repaired_sha256_v4", "repaired_sha256_v5"):
        if fld in rep:
            key = {"repaired_sha256": "repaired_versioned_script", "repaired_sha256_v3": "repaired_versioned_script_v3",
                   "repaired_sha256_v4": "repaired_versioned_script_v4", "repaired_sha256_v5": "repaired_versioned_script_v5"}[fld]
            fp = WT / rep[key]
            if not fp.is_file() or sha_file(fp) != rep[fld]:
                rep_ok = False
    chk("versioned_repairs_preserve_hashes_and_originals", rep_ok)
    expected_outputs = [
        "R20C_RESULTS.json", "R20C_P6B1_PAIR_AUDIT.csv", "R20C_P6B1_CONTRASTS.csv",
        "R20C_P6C_ENDPOINT_COMPARISONS.csv", "R20C_P6C_MACRO_COMPARISONS.csv",
        "R20C_P6C_PAIR_AUDIT.csv", "R20C_P6C_PAIR_CONTRASTS.csv", "R20C_P6C_FIVE_USEFUL_REVERSALS.csv",
        "R20C_DS007216_PER_SEED.csv", "R20C_DS007216_SUMMARY.json", "R20C_ELIGIBILITY_AUDIT.json",
        "R20C_CLAIM_MATRIX.csv", "R20C_MANUSCRIPT_TABLES.md", "R20C_RESOURCE_LEDGER.json",
        "R20C_FINAL_REPORT.md",
    ]
    chk("all_expected_public_outputs_present", all((HERE / f).is_file() and (HERE / f).stat().st_size > 0 for f in expected_outputs))

    # 2 load inputs
    rows = list(csv.DictReader((R20B / "R20B_P6_USEFULNESS_CONDITIONS.csv").open(encoding="utf-8")))
    prefs = list(csv.DictReader((R20B / "R20B_P6_PREFERENCES.csv").open(encoding="utf-8")))
    revs = list(csv.DictReader((R20B / "R20B_P6_REVERSALS_REGRET.csv").open(encoding="utf-8")))
    r20b_res = load_json(R20B / "R20B_P6_RESCORE_RESULTS.json")
    if [r["source"] for r in rows] != ["P6B1"] * 432 + ["P6C"] * 96 + ["P6D"] * 28:
        raise RuntimeError("public condition ordering unexpected")
    z = np.load(R20B_PRIV / "p6_rescore_arrays_private.npz", allow_pickle=False)
    arrays = {"P6B1": (z["b1_nmse"], z["b1_r"], z["b1_r2"]), "P6C": (z["c_nmse"], z["c_r"], z["c_r2"]), "P6D": (z["d_nmse"], z["d_r"], z["d_r2"])}
    off = {"P6B1": 0, "P6C": 432, "P6D": 528}
    nmse: dict[tuple, np.ndarray] = {}; row_by_key: dict[tuple, dict] = {}; arr_index: dict[tuple, tuple[str, int]] = {}
    mean_parity_ok = True
    for i, r in enumerate(rows):
        src = r["source"]; idx = i - off[src]
        key = (src, r["group"], r["variant"], r["arm"], r["pca_rank"], int(r["budget"]), int(r["n_participants"]))
        v = np.asarray(arrays[src][0][idx], dtype=np.float64).mean(axis=0)
        if abs(float(v.mean()) - float(r["nmse_mean"])) > 1e-12:
            mean_parity_ok = False
        nmse[key] = v; row_by_key[key] = r; arr_index[key] = (src, idx)
    chk("private_scored_arrays_match_public_condition_means", mean_parity_ok)

    # fold mapping
    b1c.verify_full_config(); b1c.verify_full_preaccess_freeze()
    pre = b1c.load_full_predeclaration(P6B1_PRIV); rb = b1c.verify_full_role_binding(pre)
    palias = sorted(rb["participant_alias_to_id"].keys()); pidx = {pa: i for i, pa in enumerate(palias)}
    fold = np.full(12, -1, dtype=np.int64)
    for u in range(4):
        for pa in rb["folds_by_universe"][str(u)]["held_participants"]:
            fold[pidx[pa]] = u
    held_sets = [set(np.where(fold == f)[0].tolist()) for f in range(4)]
    fit_sets = [set(range(12)) - h for h in held_sets]
    overlap = [len(fit_sets[i] & fit_sets[j]) for i in range(4) for j in range(i + 1, 4)]
    chk("fold_mapping_12_participants_4_disjoint_held_triples_pairwise_train_overlap_6", bool(np.all(fold >= 0) and all(len(h) == 3 for h in held_sets) and overlap == [6] * 6))
    pc = load_json(P6C_PRIV / "p6c_predeclaration.json"); pd = load_json(P6D_PRIV / "p6da_predeclaration.json")
    chk("shared_participants_targets_manifest_split_training_only_p6b1_c_d", bool(
        {x["alias"] for x in pre["participant_aliases"]} == {x["alias"] for x in pc["participant_aliases"]} == {x["alias"] for x in pd["participant_aliases"]} and
        len(set(pre["target_scan_ids"])) == 15 and set(pre["target_scan_ids"]) == set(pc["target_scan_ids"]) == set(pd["target_scan_ids"]) and
        pre["training_manifest"]["sha256"] == pc["training_manifest"]["sha256"] == pd["training_manifest"]["sha256"] and
        pre["immutable_split"]["sha256"] == pc["immutable_split"]["sha256"] == pd["immutable_split"]["sha256"] and
        pre["allocation_manifest_sha256"] == pc["allocation_manifest_sha256"] == pd["allocation_manifest_sha256"] and
        all(pp.get("role") == "training-only" and pp.get("access_flags", {}).get("development") is False and pp.get("access_flags", {}).get("locked_test") is False for pp in (pre, pc, pd))
    ))

    # 3 audit / denominators independently
    audit = load_json(HERE / "R20C_ELIGIBILITY_AUDIT.json")
    chk("audit_checks_all_true", all(bool(v) for v in audit["checks"].values()))
    counts_by_src = {s: sum(1 for r in rows if r["source"] == s) for s in ("P6B1", "P6C", "P6D")}
    useful_n = sum(1 for r in rows if r["useful"] == "True")
    unique_n = sum(1 for r in rows if r["duplicate_of_p6b1"] != "True")
    useful_unique = sum(1 for r in rows if r["useful"] == "True" and r["duplicate_of_p6b1"] != "True")
    chk("denominators_556_540_241_228_sources", bool(len(rows) == 556 and counts_by_src == {"P6B1": 432, "P6C": 96, "P6D": 28} and unique_n == 540 and useful_n == 241 and useful_unique == 228))
    chk("denominators_match_r20b_json_and_audit", bool(
        r20b_res["condition_counts"]["by_source"] == counts_by_src and r20b_res["condition_counts"]["total_rows"] == 556 and
        r20b_res["condition_counts"]["unique_nonduplicate_conditions"] == 540 and r20b_res["gate_overall"]["n_useful"] == 241 and
        audit["denominators"]["p6_condition_counts"]["n_useful_unique"] == 228 and audit["denominators"]["p6_condition_counts"]["by_source"] == counts_by_src
    ))
    # gate consistency
    gate_ok = all((r["useful"] == "True") == (r["beats_zero_ci"] == "True" and r["beats_tm_ci"] == "True" and r["r_pos"] == "True" and r["r2_pos"] == "True") for r in rows)
    chk("four_criterion_gate_consistency_556_rows", gate_ok)
    # duplicates equality
    dup_rows = [r for r in rows if r["duplicate_of_p6b1"] == "True"]
    dup_max = 0.0
    for r in dup_rows:
        ck = ("P6C", r["group"], r["variant"], r["arm"], r["pca_rank"], int(r["budget"]), int(r["n_participants"]))
        bk = ("P6B1", "primary", r["variant"], r["arm"], "", int(r["budget"]), int(r["n_participants"]))
        ci = arr_index[ck][1]; bi = arr_index[bk][1]
        for mi in range(3):
            dup_max = max(dup_max, float(np.max(np.abs(arrays["P6C"][mi][ci] - arrays["P6B1"][mi][bi]))))
        br = row_by_key[bk]
        for f in ("nmse_mean", "pearson_r_mean", "r2_eval_mean", "gain_zero_mean", "gain_tm_mean"):
            dup_max = max(dup_max, abs(float(r[f]) - float(br[f])))
    chk("duplicate_groups_16_exact_equality_with_p6b1_primary", bool(len(dup_rows) == 16 and dup_max <= 1e-12), f"maxdiff={dup_max}")
    pca_rows = [r for r in rows if r["source"] == "P6B1" and r["group"] == "pca"]
    pca_prefs = [p for p in prefs if p["source"] == "P6B1" and p["group"] == "pca"]
    pca_ok = (len(pca_rows) == 108 and len(pca_prefs) == 36 and sorted(set(int(r["pca_rank"]) for r in pca_rows)) == [64, 128] and
              sorted(set(r["arm"] for r in pca_rows)) == ["A"] and sum(1 for p in pca_prefs if p["all_alloc_useful"] == "True") == 4 and
              audit["denominators"]["pca_eligibility"]["eligible_pair_count"] == 0)
    chk("pca_eligibility_108_36_single_arm_no_pairs", bool(pca_ok))
    p6c_rows = [r for r in rows if r["source"] == "P6C"]
    p6c_ok = (sorted(set(int(r["budget"]) for r in p6c_rows)) == [720, 1440] and sorted(set(int(r["n_participants"]) for r in p6c_rows)) == [3, 9] and
              len(set(r["variant"] for r in p6c_rows if r["group"] == "random")) == 10 and sorted(set(r["variant"] for r in p6c_rows if r["group"] == "pretrained_reused")) == ["F1_ordered", "F2_ordered"])
    chk("p6c_matched_strata_5_seeds_per_arch_two_endpoint_no_n6_b360", bool(p6c_ok))

    # expected eligible families
    base_map: dict[tuple, list[str]] = {}
    for p in prefs:
        if p["source"] == "P6B1" and p["all_alloc_useful"] == "True":
            base_map.setdefault((p["group"], p["variant"], p["pca_rank"], int(p["budget"])), []).append(p["arm"])
    expected_p6b1_pairs = []
    for k in sorted(base_map):
        arms = sorted(set(base_map[k]))
        for i in range(len(arms)):
            for j in range(i + 1, len(arms)):
                group, variant, pca, budget = k
                expected_p6b1_pairs.append((f"P6B1|{group}|{variant}|{pca or 'None'}|B{budget}|{arms[i]}_vs_{arms[j]}", group, variant, pca, budget, arms[i], arms[j]))
    chk("p6b1_expected_8_eligible_pair_ids", bool(len(expected_p6b1_pairs) == 8))

    def cmp_val(row: Mapping[str, Any], col: str, val: Any, detail_prefix: str, tol: float = TOL_NUM) -> None:
        if col not in row:
            chk(f"{detail_prefix}_{col}_present", False, f"missing {col}")
            return
        rv = row[col]
        if isinstance(val, (bool, np.bool_)):
            ok = str(rv) == str(bool(val))
        elif isinstance(val, (int, np.integer)) and not isinstance(val, bool):
            try:
                ok = int(float(rv)) == int(val)
            except Exception:
                ok = False
        elif isinstance(val, (float, np.floating)):
            try:
                ok = abs(float(rv) - float(val)) <= max(tol, tol * abs(float(val)))
            except Exception:
                ok = False
        else:
            ok = str(rv) == str(val)
        if not ok:
            chk(f"{detail_prefix}_{col}_match", False, f"csv={rv} recomputed={val}")
        else:
            # record aggregated per row later; avoid thousands of checks
            pass

    def cmp_stats(row: Mapping[str, Any], col_prefix: str, st: Mapping[str, Any], detail_prefix: str) -> bool:
        ok = True
        for key, tol in (("mean", TOL_NUM), ("median", TOL_NUM), ("sd_sample", TOL_NUM), ("se", TOL_NUM), ("t", TOL_NUM),
                         ("p_t", TOL_P), ("ci95_t_low", TOL_NUM), ("ci95_t_high", TOL_NUM), ("p_signflip", TOL_P),
                         ("boot_ci_low", TOL_NUM), ("boot_ci_high", TOL_NUM), ("boot_support_pos", TOL_NUM),
                         ("boot_support_neg", TOL_NUM)):
            col = f"{col_prefix}_{key}"
            if col not in row:
                ok = False; continue
            try:
                rv = float(row[col])
            except Exception:
                ok = False; continue
            if abs(rv - float(st[key])) > max(tol, tol * abs(float(st[key]))):
                ok = False
        for key in ("positive_count", "negative_count", "zero_count"):
            col = f"{col_prefix}_{key}"
            if col in row:
                try:
                    if int(float(row[col])) != int(st[key]):
                        ok = False
                except Exception:
                    ok = False
        if not ok:
            chk(f"{detail_prefix}_{col_prefix}_stats_match", False, f"prefix={col_prefix}")
        return ok

    # helper to compute pair vectors
    def pair_recompute(vals, labels, x, y):
        labs = tuple(sorted(labels)); n = 12
        full = subset_eval(vals, labs, x, y, np.arange(n))
        vec = {
            "G39_x": np.asarray(vals[x][3]) - np.asarray(vals[x][9]),
            "G39_y": np.asarray(vals[y][3]) - np.asarray(vals[y][9]),
        }
        if 6 in labs:
            vec["G69_x"] = np.asarray(vals[x][6]) - np.asarray(vals[x][9])
            vec["G69_y"] = np.asarray(vals[y][6]) - np.asarray(vals[y][9])
        vec["Delta39"] = vec["G39_x"] - vec["G39_y"]
        if 6 in labs:
            vec["Delta69"] = vec["G69_x"] - vec["G69_y"]
        pref_x = full["prefs"][x]; pref_y = full["prefs"][y]
        vec["regret_x_to_y_p"] = (np.asarray(vals[y][pref_x]) - np.asarray(vals[y][pref_y])) / np.asarray(vals[y][pref_y])
        vec["regret_y_to_x_p"] = (np.asarray(vals[x][pref_y]) - np.asarray(vals[x][pref_x])) / np.asarray(vals[x][pref_x])
        st = {k: stat_vec(v, n) for k, v in vec.items()}
        loo_idx = [np.delete(np.arange(n), i) for i in range(n)]
        loo_e = [subset_eval(vals, labs, x, y, ii) for ii in loo_idx]
        fold_e = {f: subset_eval(vals, labs, x, y, np.where(fold == f)[0]) for f in range(4)}
        lofo_e = {f: subset_eval(vals, labs, x, y, np.where(fold != f)[0]) for f in range(4)}
        subset = {}
        for name in vec:
            if name in ("G39_x", "G39_y", "Delta39", "G69_x", "G69_y", "Delta69"):
                lv = [float(e[name]) for e in loo_e]; fv = [float(e[name]) for e in fold_e.values()]; lov = [float(e[name]) for e in lofo_e.values()]
            else:
                lv = [float(vec[name][ii].mean()) for ii in loo_idx]
                fv = [float(vec[name][np.where(fold == f)[0]].mean()) for f in range(4)]
                lov = [float(vec[name][np.where(fold != f)[0]].mean()) for f in range(4)]
            subset[name] = {
                "loo_min": min(lv), "loo_max": max(lv), "loo_sign_reversal_count": sign_rev(float(st[name]["mean"]), lv),
                "lofo_min": min(lov), "lofo_max": max(lov), "lofo_sign_reversal_count": sign_rev(float(st[name]["mean"]), lov),
                "fold_min": min(fv), "fold_max": max(fv),
                "fold_sign_match_count": int(sum(1 for v in fv if abs(v) > 1e-15 and (1 if v > 0 else -1) == (1 if float(st[name]["mean"]) > 0 else -1))),
            }
        bp_x = boot_pref(vals[x], labs); bp_y = boot_pref(vals[y], labs)
        return full, vec, st, subset, bp_x, bp_y, loo_e, fold_e, lofo_e

    # 4 P6B1 pairs independent recomputation
    p6b1_csv = list(csv.DictReader((HERE / "R20C_P6B1_PAIR_AUDIT.csv").open(encoding="utf-8")))
    p6b1_map = {r["pair_id"]: r for r in p6b1_csv}
    chk("p6b1_pair_csv_8_rows_ids_match", bool(len(p6b1_csv) == 8 and set(p6b1_map) == {x[0] for x in expected_p6b1_pairs}))
    p6b1_contrast_csv = list(csv.DictReader((HERE / "R20C_P6B1_CONTRASTS.csv").open(encoding="utf-8")))
    p6b1_cmap = {(r["pair_id"], r["contrast"]): r for r in p6b1_contrast_csv}
    p6b1_all_ok = True
    def p6vals(src, group, variant, arm, pca, budget, labels):
        return {lab: nmse[(src, group, variant, arm, pca, int(budget), int(lab))] for lab in labels}
    for pid, group, variant, pca, budget, x, y in expected_p6b1_pairs:
        row = p6b1_map.get(pid)
        if row is None:
            p6b1_all_ok = False; continue
        vals = {x: p6vals("P6B1", group, variant, x, pca, budget, (3, 6, 9)), y: p6vals("P6B1", group, variant, y, pca, budget, (3, 6, 9))}
        full, vec, st, subset, bp_x, bp_y, loo_e, fold_e, lofo_e = pair_recompute(vals, (3, 6, 9), x, y)
        # compare key pair-level fields manually
        checks_vals = []
        for arm, prefix in ((x, "x"), (y, "y")):
            pref = full["prefs"][arm]; margin = margin_of(full["means"][arm], (3, 6, 9))
            checks_vals += [(f"pref_{prefix}", row[f"pref_{prefix}"], pref), (f"preference_margin_{prefix}", row[f"preference_margin_{prefix}"], margin)]
            for lab in (3, 6, 9):
                checks_vals.append((f"nmse_{prefix}_N{lab}", row[f"nmse_{prefix}_N{lab}"], full["means"][arm][lab]))
        for prefix, name in (("G39_x", "G39_x"), ("G39_y", "G39_y"), ("Delta39", "Delta39"), ("G69_x", "G69_x"), ("G69_y", "G69_y"), ("Delta69", "Delta69")):
            keys = ["mean", "ci95_t_low", "ci95_t_high", "p_t", "p_signflip"]
            if prefix.startswith("Delta"):
                keys += ["boot_ci_low", "boot_ci_high", "boot_support_pos", "boot_support_neg"]
            for key in keys:
                checks_vals.append((f"{prefix}_{key}", row[f"{prefix}_{key}"], st[name][key]))
        for prefix in ("regret_x_to_y_p", "regret_y_to_x_p"):
            for key in ("mean", "ci95_t_low", "ci95_t_high", "p_t", "p_signflip"):
                checks_vals.append((f"{prefix}_{key}", row[f"{prefix}_{key}"], st[prefix][key]))
        checks_vals += [("regret_x_to_y_global", row["regret_x_to_y_global"], full["regret_x_to_y"]),
                        ("regret_y_to_x_global", row["regret_y_to_x_global"], full["regret_y_to_x"]),
                        ("max_rel_regret_global", row["max_rel_regret_global"], full["max_rel_regret"])]
        bp_x_r = bp_x["rates"]; bp_y_r = bp_y["rates"]
        for lab in (3, 6, 9):
            checks_vals.append((f"boot_pref_rate_x_N{lab}", row[f"boot_pref_rate_x_N{lab}"], bp_x_r[lab]))
            checks_vals.append((f"boot_pref_rate_y_N{lab}", row[f"boot_pref_rate_y_N{lab}"], bp_y_r[lab]))
        pi_x = (3, 6, 9).index(full["prefs"][x]); pi_y = (3, 6, 9).index(full["prefs"][y])
        checks_vals += [("boot_disagreement_rate", row["boot_disagreement_rate"], float(np.mean(bp_x["idx"] != bp_y["idx"]))),
                        ("boot_observed_pref_pair_rate", row["boot_observed_pref_pair_rate"], float(np.mean((bp_x["idx"] == pi_x) & (bp_y["idx"] == pi_y)))),
                        ("boot_reverse_pref_pair_rate", row["boot_reverse_pref_pair_rate"], float(np.mean((bp_x["idx"] == pi_y) & (bp_y["idx"] == pi_x))))]
        loo_pref_x = sum(1 for e in loo_e if e["prefs"][x] != full["prefs"][x]); loo_pref_y = sum(1 for e in loo_e if e["prefs"][y] != full["prefs"][y])
        lofo_pref_x = sum(1 for e in lofo_e.values() if e["prefs"][x] != full["prefs"][x]); lofo_pref_y = sum(1 for e in lofo_e.values() if e["prefs"][y] != full["prefs"][y])
        fold_pref_x = sum(1 for e in fold_e.values() if e["prefs"][x] != full["prefs"][x]); fold_pref_y = sum(1 for e in fold_e.values() if e["prefs"][y] != full["prefs"][y])
        for key, val in (("loo_Delta39_min", subset["Delta39"]["loo_min"]), ("loo_Delta39_max", subset["Delta39"]["loo_max"]),
                         ("loo_Delta39_sign_reversal_count", subset["Delta39"]["loo_sign_reversal_count"]),
                         ("loo_pref_change_x_count", loo_pref_x), ("loo_pref_change_y_count", loo_pref_y),
                         ("lofo_Delta39_min", subset["Delta39"]["lofo_min"]), ("lofo_Delta39_max", subset["Delta39"]["lofo_max"]),
                         ("lofo_Delta39_sign_reversal_count", subset["Delta39"]["lofo_sign_reversal_count"]),
                         ("lofo_pref_change_x_count", lofo_pref_x), ("lofo_pref_change_y_count", lofo_pref_y),
                         ("fold_Delta39_min", subset["Delta39"]["fold_min"]), ("fold_Delta39_max", subset["Delta39"]["fold_max"]),
                         ("fold_Delta39_sign_match_count", subset["Delta39"]["fold_sign_match_count"]),
                         ("fold_pref_change_x_count", fold_pref_x), ("fold_pref_change_y_count", fold_pref_y)):
            checks_vals.append((key, row[key], val))
        for key, rowval, val in checks_vals:
            if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                ok = int(float(rowval)) == int(val)
            elif isinstance(val, float):
                ok = abs(float(rowval) - val) <= max(TOL_NUM, TOL_NUM * abs(val))
            else:
                ok = str(rowval) == str(val)
            if not ok:
                p6b1_all_ok = False
        # contrast CSV core stats and subset
        for cname, vec in vec.items():
            crow = p6b1_cmap.get((pid, cname))
            if crow is None:
                p6b1_all_ok = False; continue
            stv = st[cname]
            for k in ("mean", "median", "sd_sample", "se", "t", "p_t", "ci95_t_low", "ci95_t_high", "p_signflip", "boot_ci_low", "boot_ci_high", "boot_support_pos", "boot_support_neg"):
                tol = TOL_P if k in ("p_t", "p_signflip") else TOL_NUM
                if abs(float(crow[k]) - float(stv[k])) > max(tol, tol * abs(float(stv[k]))):
                    p6b1_all_ok = False
            if int(float(crow["positive_count"])) != stv["positive_count"] or int(float(crow["negative_count"])) != stv["negative_count"] or int(float(crow["zero_count"])) != stv["zero_count"]:
                p6b1_all_ok = False
            for k in ("loo_min", "loo_max", "lofo_min", "lofo_max", "fold_min", "fold_max"):
                if abs(float(crow[k]) - float(subset[cname][k])) > max(TOL_NUM, TOL_NUM * abs(float(subset[cname][k]))):
                    p6b1_all_ok = False
            for k in ("loo_sign_reversal_count", "lofo_sign_reversal_count", "fold_sign_match_count"):
                if int(float(crow[k])) != int(subset[cname][k]):
                    p6b1_all_ok = False
    chk("p6b1_all_8_pairs_and_64_contrasts_independently_match", p6b1_all_ok)

    # 5 P6C matched endpoint + macro independent recomputation
    ep_csv = list(csv.DictReader((HERE / "R20C_P6C_ENDPOINT_COMPARISONS.csv").open(encoding="utf-8")))
    ep_map = {r["comparison_id"]: r for r in ep_csv}
    macro_csv = list(csv.DictReader((HERE / "R20C_P6C_MACRO_COMPARISONS.csv").open(encoding="utf-8")))
    macro_map = {r["macro_id"]: r for r in macro_csv}
    ep_ok = True; macro_ok = True
    for arch in ("F1", "F2"):
        pv = f"{arch}_ordered"
        for arm in ("A", "C"):
            for budget in (720, 1440):
                pre_vals = {n: nmse[("P6C", "pretrained_reused", pv, arm, "", budget, n)] for n in (3, 9)}
                G_pre = pre_vals[3] - pre_vals[9]
                pre_pref = pref_of({3: float(pre_vals[3].mean()), 9: float(pre_vals[9].mean())}, (3, 9))
                pre_margin = margin_of({3: float(pre_vals[3].mean()), 9: float(pre_vals[9].mean())}, (3, 9))
                bp_pre = boot_pref(pre_vals, (3, 9))
                rand_G = []; rand3 = []; rand9 = []
                for seed in (11, 23, 47, 89, 137):
                    rv = f"{arch}_random_seed{seed}"
                    rvals = {n: nmse[("P6C", "random", rv, arm, "", budget, n)] for n in (3, 9)}
                    row = ep_map.get(f"P6C|{arch}|{arm}|B{budget}|seed{seed}")
                    if row is None:
                        ep_ok = False; continue
                    D3 = rvals[3] - pre_vals[3]; D9 = rvals[9] - pre_vals[9]
                    G_rand = rvals[3] - rvals[9]; J = G_pre - G_rand
                    rand_G.append(G_rand); rand3.append(rvals[3]); rand9.append(rvals[9])
                    bp_r = boot_pref(rvals, (3, 9))
                    rp = pref_of({3: float(rvals[3].mean()), 9: float(rvals[9].mean())}, (3, 9))
                    rm = margin_of({3: float(rvals[3].mean()), 9: float(rvals[9].mean())}, (3, 9))
                    stD3, stD9, stGp, stGr, stJ = stat_vec(D3, 12), stat_vec(D9, 12), stat_vec(G_pre, 12), stat_vec(G_rand, 12), stat_vec(J, 12)
                    for k, val in (("pref_pretrained", pre_pref), ("pref_random", rp), ("preference_margin_pretrained", pre_margin), ("preference_margin_random", rm),
                                   ("NMSE_pretrained_N3", float(pre_vals[3].mean())), ("NMSE_pretrained_N9", float(pre_vals[9].mean())),
                                   ("NMSE_random_N3", float(rvals[3].mean())), ("NMSE_random_N9", float(rvals[9].mean()))):
                        if isinstance(val, int): okv = int(float(row[k])) == val
                        else: okv = abs(float(row[k]) - val) <= max(TOL_NUM, TOL_NUM * abs(val))
                        if not okv: ep_ok = False
                    for pref, st in (("D3_rand_minus_pre", stD3), ("D9_rand_minus_pre", stD9), ("G39_pretrained", stGp), ("G39_random", stGr), ("J_seed", stJ)):
                        base_pref = "D3" if pref.startswith("D3_") else ("D9" if pref.startswith("D9_") else pref)
                        for key in ("mean", "ci95_t_low", "ci95_t_high", "p_t", "p_signflip"):
                            col = f"{pref}_{key}" if key == "mean" else f"{base_pref}_{key}"
                            if col not in row:
                                continue
                            tol = TOL_P if key in ("p_t", "p_signflip") else TOL_NUM
                            if abs(float(row[col]) - float(st[key])) > max(tol, tol * abs(float(st[key]))):
                                ep_ok = False
                        for key in ("boot_ci_low", "boot_ci_high", "boot_support_pos", "boot_support_neg"):
                            col = f"{base_pref}_{key}"
                            if col in row and abs(float(row[col]) - float(st[key])) > max(TOL_NUM, TOL_NUM * abs(float(st[key]))):
                                ep_ok = False
                    for k in ("boot_pref_rate_pretrained_N3", "boot_pref_rate_pretrained_N9"):
                        if abs(float(row[k]) - bp_pre["rates"][3 if k.endswith("N3") else 9]) > TOL_NUM: ep_ok = False
                    for k in ("boot_pref_rate_random_N3", "boot_pref_rate_random_N9"):
                        if abs(float(row[k]) - bp_r["rates"][3 if k.endswith("N3") else 9]) > TOL_NUM: ep_ok = False
                    pi1 = (3, 9).index(pre_pref); pi2 = (3, 9).index(rp)
                    for k, val in (("boot_disagreement_rate", float(np.mean(bp_pre["idx"] != bp_r["idx"]))),
                                   ("boot_observed_pref_pair_rate", float(np.mean((bp_pre["idx"] == pi1) & (bp_r["idx"] == pi2)))),
                                   ("boot_reverse_pref_pair_rate", float(np.mean((bp_pre["idx"] == pi2) & (bp_r["idx"] == pi1))))):
                        if abs(float(row[k]) - val) > TOL_NUM: ep_ok = False
                    looJ = [float((G_pre[np.delete(np.arange(12), i)] - G_rand[np.delete(np.arange(12), i)]).mean()) for i in range(12)]
                    lofoJ = [float((G_pre[np.where(fold != f)[0]] - G_rand[np.where(fold != f)[0]]).mean()) for f in range(4)]
                    if abs(float(row["loo_J_min"]) - min(looJ)) > TOL_NUM or abs(float(row["loo_J_max"]) - max(looJ)) > TOL_NUM or int(float(row["loo_J_sign_reversal_count"])) != sign_rev(stJ["mean"], looJ):
                        ep_ok = False
                    if abs(float(row["lofo_J_min"]) - min(lofoJ)) > TOL_NUM or abs(float(row["lofo_J_max"]) - max(lofoJ)) > TOL_NUM or int(float(row["lofo_J_sign_reversal_count"])) != sign_rev(stJ["mean"], lofoJ):
                        ep_ok = False
                # macro
                mid = f"P6C|{arch}|{arm}|B{budget}"
                mrow = macro_map.get(mid)
                if mrow is None:
                    macro_ok = False; continue
                G_rb = np.mean(np.vstack(rand_G), axis=0)
                Jm = G_pre - G_rb
                stGp, stGrb, stJm = stat_vec(G_pre, 12), stat_vec(G_rb, 12), stat_vec(Jm, 12)
                vals_rb = {3: np.mean(np.vstack(rand3), axis=0), 9: np.mean(np.vstack(rand9), axis=0)}
                rbp = pref_of({3: float(vals_rb[3].mean()), 9: float(vals_rb[9].mean())}, (3, 9))
                rbm = margin_of({3: float(vals_rb[3].mean()), 9: float(vals_rb[9].mean())}, (3, 9))
                bp_rb = boot_pref(vals_rb, (3, 9))
                for k, val in (("pref_pretrained", pre_pref), ("pref_randombar", rbp), ("preference_margin_pretrained", pre_margin), ("preference_margin_randombar", rbm)):
                    okv = int(float(mrow[k])) == val if isinstance(val, int) else abs(float(mrow[k]) - val) <= max(TOL_NUM, TOL_NUM * abs(val))
                    if not okv: macro_ok = False
                for pref, st in (("G39_pretrained", stGp), ("G39_randombar", stGrb), ("J_macro", stJm)):
                    for key in ("mean", "ci95_t_low", "ci95_t_high", "p_t", "p_signflip", "boot_ci_low", "boot_ci_high", "boot_support_pos", "boot_support_neg"):
                        col = f"{pref}_{key}"
                        if col not in mrow:
                            continue
                        tol = TOL_P if key in ("p_t", "p_signflip") else TOL_NUM
                        if abs(float(mrow[col]) - float(st[key])) > max(tol, tol * abs(float(st[key]))):
                            macro_ok = False
                seed_means = np.array([float(g.mean()) for g in rand_G])
                if abs(float(mrow["random_seed_G39_mean_min"]) - seed_means.min()) > TOL_NUM or abs(float(mrow["random_seed_G39_mean_max"]) - seed_means.max()) > TOL_NUM or abs(float(mrow["random_seed_G39_mean_sd_sample"]) - seed_means.std(ddof=1)) > TOL_NUM:
                    macro_ok = False
                loso = []
                for si in range(5):
                    other = [rand_G[k] for k in range(5) if k != si]
                    loso.append(float((G_pre - np.mean(np.vstack(other), axis=0)).mean()))
                if abs(float(mrow["leave_one_seed_out_J_macro_mean_min"]) - min(loso)) > TOL_NUM or abs(float(mrow["leave_one_seed_out_J_macro_mean_max"]) - max(loso)) > TOL_NUM or int(float(mrow["leave_one_seed_out_J_sign_reversal_count"])) != sign_rev(stJm["mean"], loso):
                    macro_ok = False
                for k in ("boot_pref_rate_pretrained_N3", "boot_pref_rate_pretrained_N9"):
                    if abs(float(mrow[k]) - bp_pre["rates"][3 if k.endswith("N3") else 9]) > TOL_NUM: macro_ok = False
                for k in ("boot_pref_rate_randombar_N3", "boot_pref_rate_randombar_N9"):
                    if abs(float(mrow[k]) - bp_rb["rates"][3 if k.endswith("N3") else 9]) > TOL_NUM: macro_ok = False
                looJm = [float(Jm[np.delete(np.arange(12), i)].mean()) for i in range(12)]
                lofoJm = [float(Jm[np.where(fold != f)[0]].mean()) for f in range(4)]
                if abs(float(mrow["loo_J_min"]) - min(looJm)) > TOL_NUM or abs(float(mrow["loo_J_max"]) - max(looJm)) > TOL_NUM or int(float(mrow["loo_J_sign_reversal_count"])) != sign_rev(stJm["mean"], looJm):
                    macro_ok = False
                if abs(float(mrow["lofo_J_min"]) - min(lofoJm)) > TOL_NUM or abs(float(mrow["lofo_J_max"]) - max(lofoJm)) > TOL_NUM or int(float(mrow["lofo_J_sign_reversal_count"])) != sign_rev(stJm["mean"], lofoJm):
                    macro_ok = False
    chk("p6c_40_matched_seed_endpoint_comparisons_independently_match", bool(len(ep_csv) == 40 and len(ep_map) == 40 and ep_ok))
    chk("p6c_8_macro_blocks_independently_match", bool(len(macro_csv) == 8 and len(macro_map) == 8 and macro_ok))

    # 6 P6C pair audit all 24 and five reversals
    p6c_pair_csv = list(csv.DictReader((HERE / "R20C_P6C_PAIR_AUDIT.csv").open(encoding="utf-8")))
    p6c_pair_map = {r["pair_id"]: r for r in p6c_pair_csv}
    p6c_contrast_csv = list(csv.DictReader((HERE / "R20C_P6C_PAIR_CONTRASTS.csv").open(encoding="utf-8")))
    p6c_cmap = {(r["pair_id"], r["contrast"]): r for r in p6c_contrast_csv}
    expected_p6c_pairs = []
    rev_lookup = {(r["group"], r["variant"], r["pca_rank"], int(r["budget"])): r for r in revs if r["source"] == "P6C" and r["arm_a"] == "A" and r["arm_b"] == "C"}
    for group, variants in (("random", sorted(set(p["variant"] for p in prefs if p["source"] == "P6C" and p["group"] == "random"))),
                            ("pretrained_reused", sorted(set(p["variant"] for p in prefs if p["source"] == "P6C" and p["group"] == "pretrained_reused")))):
        for v in variants:
            for b in (720, 1440):
                expected_p6c_pairs.append((f"P6C|{group}|{v}|None|B{b}|A_vs_C", group, v, b))
    chk("p6c_pair_csv_24_rows_ids_match", bool(len(p6c_pair_csv) == 24 and set(p6c_pair_map) == {x[0] for x in expected_p6c_pairs}))
    five_ids = {r["pair_id"] for r in p6c_pair_csv if r["in_five_useful_b720_reversals"] == "True"}
    expected_five = {
        "P6C|random|F1_random_seed11|None|B720|A_vs_C", "P6C|random|F2_random_seed11|None|B720|A_vs_C",
        "P6C|random|F2_random_seed47|None|B720|A_vs_C", "P6C|random|F2_random_seed89|None|B720|A_vs_C",
        "P6C|random|F2_random_seed137|None|B720|A_vs_C",
    }
    chk("p6c_five_useful_b720_reversal_flags_match", five_ids == expected_five)
    five_csv = list(csv.DictReader((HERE / "R20C_P6C_FIVE_USEFUL_REVERSALS.csv").open(encoding="utf-8")))
    chk("p6c_five_useful_reversal_csv_subset_matches", {r["pair_id"] for r in five_csv} == expected_five and len(five_csv) == 5)
    p6c_all_ok = True
    for pid, group, v, budget in expected_p6c_pairs:
        row = p6c_pair_map.get(pid)
        if row is None:
            p6c_all_ok = False; continue
        vals = {"A": {n: nmse[("P6C", group, v, "A", "", budget, n)] for n in (3, 9)},
                "C": {n: nmse[("P6C", group, v, "C", "", budget, n)] for n in (3, 9)}}
        full, vec, st, subset, bp_x, bp_y, loo_e, fold_e, lofo_e = pair_recompute(vals, (3, 9), "A", "C")
        rv = rev_lookup.get((group, v, "", budget))
        strict = bool(rv is not None and rv["strict_reversal"] == "True")
        useful_strict = bool(rv is not None and rv["useful_strict_reversal"] == "True")
        all_useful = bool(all(row_by_key[("P6C", group, v, arm, "", budget, n)]["useful"] == "True" for arm in ("A", "C") for n in (3, 9)))
        in_five = bool(useful_strict and budget == 720 and group == "random")
        meta_checks = [("strict_reversal", str(strict)), ("useful_strict_reversal", str(useful_strict)), ("all_alloc_useful_pair", str(all_useful)), ("in_five_useful_b720_reversals", str(in_five)),
                       ("scope", "two_endpoint_N3_N9_N6_unavailable")]
        for k, val in meta_checks:
            if str(row[k]) != val:
                p6c_all_ok = False
        vals_check = []
        for arm, prefix in (("A", "x"), ("C", "y")):
            pref = full["prefs"][arm]; margin = margin_of(full["means"][arm], (3, 9))
            vals_check += [(f"pref_{prefix}", row[f"pref_{prefix}"], pref), (f"preference_margin_{prefix}", row[f"preference_margin_{prefix}"], margin),
                           (f"nmse_{prefix}_N3", row[f"nmse_{prefix}_N3"], full["means"][arm][3]), (f"nmse_{prefix}_N9", row[f"nmse_{prefix}_N9"], full["means"][arm][9])]
        for pref, name in (("G39_x", "G39_x"), ("G39_y", "G39_y"), ("Delta39", "Delta39")):
            keys = ("mean", "ci95_t_low", "ci95_t_high", "p_t", "p_signflip") + (("boot_ci_low", "boot_ci_high", "boot_support_pos", "boot_support_neg") if pref == "Delta39" else ())
            for k in keys:
                vals_check.append((f"{pref}_{k}", row[f"{pref}_{k}"], st[name][k]))
        for pref in ("regret_x_to_y_p", "regret_y_to_x_p"):
            for k in ("mean", "ci95_t_low", "ci95_t_high", "p_t", "p_signflip"):
                vals_check.append((f"{pref}_{k}", row[f"{pref}_{k}"], st[pref][k]))
        vals_check += [("regret_x_to_y_global", row["regret_x_to_y_global"], full["regret_x_to_y"]),
                       ("regret_y_to_x_global", row["regret_y_to_x_global"], full["regret_y_to_x"]),
                       ("max_rel_regret_global", row["max_rel_regret_global"], full["max_rel_regret"])]
        for lab in (3, 9):
            vals_check += [(f"boot_pref_rate_x_N{lab}", row[f"boot_pref_rate_x_N{lab}"], bp_x["rates"][lab]),
                           (f"boot_pref_rate_y_N{lab}", row[f"boot_pref_rate_y_N{lab}"], bp_y["rates"][lab])]
        pi_x = (3, 9).index(full["prefs"]["A"]); pi_y = (3, 9).index(full["prefs"]["C"])
        vals_check += [("boot_disagreement_rate", row["boot_disagreement_rate"], float(np.mean(bp_x["idx"] != bp_y["idx"]))),
                       ("boot_observed_pref_pair_rate", row["boot_observed_pref_pair_rate"], float(np.mean((bp_x["idx"] == pi_x) & (bp_y["idx"] == pi_y)))),
                       ("boot_reverse_pref_pair_rate", row["boot_reverse_pref_pair_rate"], float(np.mean((bp_x["idx"] == pi_y) & (bp_y["idx"] == pi_x))))]
        for key, val in (("loo_Delta39_min", subset["Delta39"]["loo_min"]), ("loo_Delta39_max", subset["Delta39"]["loo_max"]),
                         ("loo_Delta39_sign_reversal_count", subset["Delta39"]["loo_sign_reversal_count"]),
                         ("lofo_Delta39_min", subset["Delta39"]["lofo_min"]), ("lofo_Delta39_max", subset["Delta39"]["lofo_max"]),
                         ("lofo_Delta39_sign_reversal_count", subset["Delta39"]["lofo_sign_reversal_count"]),
                         ("loo_pref_change_x_count", sum(1 for e in loo_e if e["prefs"]["A"] != full["prefs"]["A"])),
                         ("loo_pref_change_y_count", sum(1 for e in loo_e if e["prefs"]["C"] != full["prefs"]["C"])),
                         ("fold_pref_change_x_count", sum(1 for e in fold_e.values() if e["prefs"]["A"] != full["prefs"]["A"])),
                         ("fold_pref_change_y_count", sum(1 for e in fold_e.values() if e["prefs"]["C"] != full["prefs"]["C"]))):
            vals_check.append((key, row[key], val))
        for key, rowval, val in vals_check:
            if isinstance(val, int):
                ok = int(float(rowval)) == int(val)
            elif isinstance(val, float):
                ok = abs(float(rowval) - val) <= max(TOL_NUM, TOL_NUM * abs(val))
            else:
                ok = str(rowval) == str(val)
            if not ok:
                p6c_all_ok = False
        for cname in vec:
            crow = p6c_cmap.get((pid, cname))
            if crow is None:
                p6c_all_ok = False; continue
            for k in ("mean", "ci95_t_low", "ci95_t_high", "p_t", "p_signflip", "boot_ci_low", "boot_ci_high", "boot_support_pos", "boot_support_neg"):
                tol = TOL_P if k in ("p_t", "p_signflip") else TOL_NUM
                if abs(float(crow[k]) - float(st[cname][k])) > max(tol, tol * abs(float(st[cname][k]))):
                    p6c_all_ok = False
    chk("p6c_24_pairs_and_120_contrasts_independently_match", p6c_all_ok)

    # 7 ds007216 independent recomputation
    cv_csv = list(csv.DictReader((HERE / "R20C_DS007216_PER_SEED.csv").open(encoding="utf-8")))
    cv_map = {int(r["seed"]): r for r in cv_csv}
    cv_sum = load_json(HERE / "R20C_DS007216_SUMMARY.json")
    cv_json_r20b = load_json(R20B / "R20B_CV_RESULTS_V2.json")
    cv_pub = {int(r["seed"]): r for r in csv.DictReader((R20B / "R20B_CV_PER_SEED_METRICS.csv").open(encoding="utf-8"))}
    cv_ok = True
    seed_stats = {"d69": [], "d36": [], "G39": []}
    seed_prefs = {"N3": 0, "N6": 0, "N9": 0}
    pair69 = {"N6": 0, "N9": 0}; pair36 = {"N3": 0, "N6": 0}
    boot_pref_rates = {"N3": [], "N6": [], "N9": []}
    seed_margins = []; margins69 = []; margins36 = []
    cond_sum = {"d69": {"ci_pos": 0, "ci_neg": 0, "boot_ci_pos": 0, "boot_ci_neg": 0, "support_pos_gt": 0, "psf_lt": 0}, "d36": {"ci_pos": 0, "ci_neg": 0, "boot_ci_pos": 0, "boot_ci_neg": 0, "support_pos_gt": 0, "psf_lt": 0}, "G39": {"ci_pos": 0, "ci_neg": 0, "boot_ci_pos": 0, "boot_ci_neg": 0, "support_pos_gt": 0, "psf_lt": 0}}
    all_boot_support_pos = {"d69": [], "d36": [], "G39": []}
    for s in range(5001, 5031):
        fp = R20B_PRIV / "cv_ckpts" / f"cv_only_seed{s}_F1.npz"
        with np.load(fp, allow_pickle=False) as zz:
            pm = np.asarray(zz["pm_nmse"], dtype=np.float64)
        pub = cv_pub[s]
        means = [float(pm[i].mean()) for i in range(3)]
        for i, lab in enumerate(("N3", "N6", "N9")):
            if abs(means[i] - float(pub[f"nmse_{lab}_mean"])) > TOL_ID:
                cv_ok = False
        d69 = pm[1] - pm[2]; d36 = pm[0] - pm[1]; G = pm[0] - pm[2]
        if np.max(np.abs(G - (d69 + d36))) > 1e-12:
            cv_ok = False
        st69, st36, stG = stat_vec(d69, 13), stat_vec(d36, 13), stat_vec(G, 13)
        seed_stats["d69"].append(float(d69.mean())); seed_stats["d36"].append(float(d36.mean())); seed_stats["G39"].append(float(G.mean()))
        for key, arr in (("d69", d69), ("d36", d36), ("G39", G)):
            st = {"d69": st69, "d36": st36, "G39": stG}[key]
            if st["ci95_t_low"] > 0: cond_sum[key]["ci_pos"] += 1
            if st["ci95_t_high"] < 0: cond_sum[key]["ci_neg"] += 1
            if st["boot_ci_low"] > 0: cond_sum[key]["boot_ci_pos"] += 1
            if st["boot_ci_high"] < 0: cond_sum[key]["boot_ci_neg"] += 1
            if st["boot_support_pos"] > 0.5: cond_sum[key]["support_pos_gt"] += 1
            if st["p_signflip"] < 0.05: cond_sum[key]["psf_lt"] += 1
            all_boot_support_pos[key].append(st["boot_support_pos"])
        full_pref = min(("N3", "N6", "N9"), key=lambda lab: ({"N3": means[0], "N6": means[1], "N9": means[2]}[lab], lab))
        seed_prefs[full_pref] += 1
        marg = float(sorted(means)[1] - sorted(means)[0]); seed_margins.append(marg)
        w69 = "N6" if means[1] <= means[2] else "N9"; pair69[w69] += 1
        w36 = "N3" if means[0] <= means[1] else "N6"; pair36[w36] += 1
        margins69.append(abs(means[1] - means[2])); margins36.append(abs(means[0] - means[1]))
        # bootstrap prefs
        bm = [BOOT[13] @ pm[i] / 13.0 for i in range(3)]
        idx = np.argmin(np.vstack(bm), axis=0)
        rates = {"N3": float(np.mean(idx == 0)), "N6": float(np.mean(idx == 1)), "N9": float(np.mean(idx == 2))}
        for k in rates: boot_pref_rates[k].append(rates[k])
        r69 = float(np.mean(bm[1] <= bm[2])); r9 = float(np.mean(bm[2] < bm[1])); r3_36 = float(np.mean(bm[0] <= bm[1]))
        # LOO
        l69, l36, lpref = [], [], []
        for i in range(13):
            ix = np.delete(np.arange(13), i)
            mm = [float(pm[k][ix].mean()) for k in range(3)]
            l69.append(mm[1] - mm[2]); l36.append(mm[0] - mm[1])
            lpref.append(min(("N3", "N6", "N9"), key=lambda lab: ({"N3": mm[0], "N6": mm[1], "N9": mm[2]}[lab], lab)))
        row = cv_map.get(s)
        if row is None:
            cv_ok = False; continue
        rv = [("pref", full_pref), ("preference_margin", marg),
              ("nmse_N3", means[0]), ("nmse_N6", means[1]), ("nmse_N9", means[2]),
              ("pairwise_winner_N6_vs_N9", w69), ("pairwise_margin_N6_N9", abs(means[1] - means[2])),
              ("pairwise_winner_N3_vs_N6", w36), ("pairwise_margin_N3_N6", abs(means[0] - means[1])),
              ("boot_pref_rate_N3", rates["N3"]), ("boot_pref_rate_N6", rates["N6"]), ("boot_pref_rate_N9", rates["N9"]),
              ("boot_pairwise_N6_win_rate", r69), ("boot_pairwise_N9_win_rate", r9), ("boot_pairwise_N3_win_rate", r3_36),
              ("loo_d69_min", min(l69)), ("loo_d69_max", max(l69)), ("loo_d69_sign_reversal_count", sign_rev(float(d69.mean()), l69)),
              ("loo_d36_min", min(l36)), ("loo_d36_max", max(l36)), ("loo_d36_sign_reversal_count", sign_rev(float(d36.mean()), l36)),
              ("loo_pref_change_count", sum(1 for p in lpref if p != full_pref))]
        for key, val in rv:
            if isinstance(val, int):
                ok = int(float(row[key])) == val
            elif isinstance(val, float):
                ok = abs(float(row[key]) - val) <= max(TOL_NUM, TOL_NUM * abs(val))
            else:
                ok = str(row[key]) == str(val)
            if not ok:
                cv_ok = False
        for col_pref, st in (("d69", st69), ("d36", st36), ("G39", stG)):
            keys = ["mean", "p_t", "ci95_t_low", "ci95_t_high", "p_signflip", "boot_ci_low", "boot_ci_high", "boot_support_pos", "boot_support_neg"]
            if col_pref in ("d69", "d36"):
                keys += ["median", "sd_sample", "se", "t"]
            for k in keys:
                col = f"{col_pref}_{k}"
                tol = TOL_P if k in ("p_t", "p_signflip") else TOL_NUM
                if abs(float(row[col]) - float(st[k])) > max(tol, tol * abs(float(st[k]))):
                    cv_ok = False
    chk("ds007216_30_seed_rows_independently_match", bool(len(cv_csv) == 30 and set(cv_map) == set(range(5001, 5031)) and cv_ok))
    # summary key comparisons
    new_sum = cv_sum["new_30_seeds"]
    sum_ok = True
    if new_sum["pref_counts"] != seed_prefs or new_sum["pairwise_N6_vs_N9_winner_counts"] != pair69 or new_sum["pairwise_N3_vs_N6_winner_counts"] != pair36:
        sum_ok = False
    for key in ("d69", "d36", "G39"):
        vm = new_sum["seed_level_variability"][f"{key}_mean"]
        a = np.array(seed_stats[key])
        for k, val in (("mean", float(a.mean())), ("sd_sample", float(a.std(ddof=1))), ("median", float(np.median(a))), ("min", float(a.min())), ("max", float(a.max()))):
            if abs(float(vm[k]) - val) > max(TOL_NUM, TOL_NUM * abs(val)):
                sum_ok = False
        cb = new_sum["conditional_bootstrap_per_seed_summary"][key]
        if (cb["n_seeds_boot_ci_low_gt_0"] != cond_sum[key]["boot_ci_pos"] or
            cb["n_seeds_boot_ci_high_lt_0"] != cond_sum[key]["boot_ci_neg"] or
            cb["n_seeds_t_ci_low_gt_0"] != cond_sum[key]["ci_pos"] or
            cb["n_seeds_t_ci_high_lt_0"] != cond_sum[key]["ci_neg"] or
            cb["n_seeds_boot_support_pos_gt_0.5"] != cond_sum[key]["support_pos_gt"] or
            cb["n_seeds_p_signflip_lt_0.05_descriptive"] != cond_sum[key]["psf_lt"]):
            sum_ok = False
    for lab in ("N3", "N6", "N9"):
        vm = new_sum["conditional_bootstrap_preferences_across_seeds"][f"boot_pref_rate_{lab}"]
        if abs(float(vm["median"]) - float(np.median(boot_pref_rates[lab]))) > TOL_NUM or abs(float(vm["mean"]) - float(np.mean(boot_pref_rates[lab]))) > TOL_NUM:
            sum_ok = False
    for key, vals in (("preference_margin", seed_margins), ("pairwise_margin_N6_N9", margins69), ("pairwise_margin_N3_N6", margins36)):
        vm = new_sum["seed_level_variability"][key]
        if abs(float(vm["mean"]) - float(np.mean(vals))) > TOL_NUM or abs(float(vm["sd_sample"]) - float(np.std(vals, ddof=1))) > TOL_NUM:
            sum_ok = False
    # historical
    hist = cv_sum["historical_comparison"]
    hm = cv_json_r20b["historical_comparison"]["nmse_means"]
    hist_d69 = float(hm["N6"]) - float(hm["N9"]); hist_d36 = float(hm["N3"]) - float(hm["N6"])
    if abs(float(hist["historical_d69"]) - hist_d69) > TOL_ID or abs(float(hist["historical_d36"]) - hist_d36) > TOL_ID:
        sum_ok = False
    fig_rows = list(csv.DictReader(FIG1_CSV.open(encoding="utf-8")))
    fig_orig = {r["allocation"]: r for r in fig_rows if r["mode"] == "orig" and r["arm"] == "A"}
    if abs(float(hist["historical_conditional_bootstrap_N9_preference_stability"]) - float(fig_orig["N9"]["boot_pref_stability"])) > 1e-12:
        sum_ok = False
    if int(hist["new_30_seeds_d69_positive_favors_N9"]) != sum(1 for v in seed_stats["d69"] if v > 0) or int(hist["new_30_seeds_d36_positive_favors_N6"]) != sum(1 for v in seed_stats["d36"] if v > 0):
        sum_ok = False
    if int(hist["n_new_seeds_boot_pref_N9_rate_ge_historical_0.9128"]) != sum(1 for v in boot_pref_rates["N9"] if v >= float(fig_orig["N9"]["boot_pref_stability"]) - 1e-12):
        sum_ok = False
    chk("ds007216_summary_counts_contrasts_bootstrap_historical_independently_match", bool(sum_ok))
    # results json summary key counts
    res = load_json(HERE / "R20C_RESULTS.json")
    chk("results_json_key_counts_and_audit_true", bool(
        res["p6b1"]["eligible_pair_count"] == 8 and res["p6c"]["matched_seed_comparison_count"] == 40 and
        res["p6c"]["matched_macro_block_count"] == 8 and res["p6c"]["arm_pair_count"] == 24 and
        res["p6c"]["all_alloc_useful_pair_count"] == 19 and res["p6c"]["useful_strict_reversal_pair_count"] == 5 and
        res["ds007216"]["pref_counts"] == seed_prefs and all(bool(v) for v in res["audit_checks"].values()) and res["claim_matrix_rows"] == 12
    ))

    # 8 claim matrix + tables
    claims = list(csv.DictReader((HERE / "R20C_CLAIM_MATRIX.csv").open(encoding="utf-8")))
    need_ids = {f"C{i:02d}" for i in range(1, 13)}
    claim_ok = len(claims) == 12 and {c["claim_id"][:3] for c in claims} == need_ids
    claim_by = {c["claim_id"][:3]: c for c in claims}
    if claim_ok:
        if "432/96/28" not in claim_by["C01"]["estimate_or_count"] or "556" not in claim_by["C01"]["estimate_or_count"]:
            claim_ok = False
        if "8 pairs" not in claim_by["C02"]["estimate_or_count"] or "4 base" not in claim_by["C02"]["claim_text"]:
            claim_ok = False
        if "19" not in claim_by["C06"]["denominator_and_scope"] or "5 of 19" not in claim_by["C06"]["denominator_and_scope"]:
            claim_ok = False
        if "0/25/5" not in claim_by["C08"]["estimate_or_count"]:
            claim_ok = False
        if "108" not in claim_by["C10"]["estimate_or_count"] or "540" not in claim_by["C10"]["estimate_or_count"]:
            claim_ok = False
    chk("claim_matrix_12_rows_key_denominators_present", bool(claim_ok))
    tables_txt = (HERE / "R20C_MANUSCRIPT_TABLES.md").read_text(encoding="utf-8")
    chk("manuscript_tables_contain_required_sections_and_denominators", bool("Table 1" in tables_txt and "Table 2" in tables_txt and "Table 3" in tables_txt and "Table 4" in tables_txt and "556" in tables_txt and "540" in tables_txt and "two-endpoint" in tables_txt.lower()))

    # 9 resource / safety / preserved edits
    rl = load_json(HERE / "R20C_RESOURCE_LEDGER.json")
    chk("resource_caps_within_3_core_hours_8_workers_0_gpu_0_downloads", bool(float(rl["caps"]["cpu_core_hours_max"]) <= 3.0 and float(rl["analysis_script"]["cpu_core_hours"]) <= 3.0 and int(rl["caps"]["max_workers"]) <= 8 and float(rl["caps"]["gpu_hours_max"]) == 0.0 and int(rl["caps"]["downloads_bytes_max"]) == 0))
    # public-safety scan (all R20C public files incl scripts)
    pat = re.compile(r"/" + r"panfs/|/" + r"home/|sub" + r"\d+-scan\d+|\b" + "pass" + r"word\b|\bsec" + r"ret\b|BEGIN .*PRIVATE " + "KEY")
    hits = []
    for fp in sorted(HERE.iterdir()):
        if fp.is_file() and fp.suffix in (".json", ".csv", ".md", ".py", ".txt"):
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            if pat.search(txt):
                hits.append(fp.name)
    chk("public_safety_scan_no_private_paths_ids_secrets", len(hits) == 0, f"hits={hits}")
    # git modified tracked files: preserved manuscript/figures only (plus records allowed)
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=str(WT), capture_output=True, text=True, check=True).stdout
        modified = {line[3:].strip() for line in out.splitlines() if line.strip()}
        allowed_modified = {
            "paper/icme2027/main.tex", "paper/icme2027/render_r19a_figures.py",
            "paper/icme2027/figures/fig3_temporal_and_delta_d.pdf", "paper/icme2027/figures/fig3_temporal_and_delta_d.png", "paper/icme2027/figures/fig3_temporal_and_delta_d.svg",
            "paper/icme2027/figures/fig4_synthetic_reversals.pdf", "paper/icme2027/figures/fig4_synthetic_reversals.png", "paper/icme2027/figures/fig4_synthetic_reversals.svg",
            "CURRENT_STAGE.md", "MEMORY.md",
        }
        extra = modified - allowed_modified
        chk("no_protected_extra_tracked_modifications_beyond_preexisting_dirty_and_records", len(extra) == 0, f"extra={sorted(extra)}")
    except Exception as e:
        chk("git_status_check", False, str(e))

    cpu_h = (time.process_time() - c0) / 3600.0
    wall_s = time.time() - t0
    n_pass = sum(1 for c in checks if c["pass"])
    n_fail = len(checks) - n_pass
    receipt = {
        "schema": "icme-r20c-independent-verification-receipt-v1",
        "stage": "ICME-R20C",
        "status": "PASS" if n_fail == 0 else "FAIL",
        "n_checks": len(checks),
        "n_pass": n_pass,
        "n_fail": n_fail,
        "failures": fail_msgs,
        "checks": checks,
        "verification_scope": "fresh independent recomputation from existing authorized R20B/P6/CV artifacts; no fitting/scoring; public-safe aggregates only",
        "resource": {
            "cpu_core_hours_verifier": float(cpu_h),
            "wall_s": float(wall_s),
            "workers": 1,
            "gpu_hours": 0.0,
            "downloads_bytes": 0,
        },
        "notes": [
            "Verifier uses the frozen R20C public-safe outputs and private R20B scored arrays/checkpoints only.",
            "Verifier recomputes paired-t CIs, exact sign-flips, paired bootstrap CIs/preferences/disagreement, regret, LOO/fold sensitivity, matched P6C random/pretrained comparisons, and ds007216 contrasts independently.",
            "No production script functions are imported; only P6-B1 frozen metadata helper is used to map participant slots to held folds without emitting identifiers.",
        ],
    }
    OUT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"RESULT: {n_pass}/{len(checks)} PASS, {n_fail} FAIL", flush=True)
    for m in fail_msgs[:20]:
        print(" FAIL:", m, flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
