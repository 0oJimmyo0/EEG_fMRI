"""ICME-R2B-R4 E4 independent complete-matrix replay.

This verifier is implemented from scratch without importing e4_temporal_block
or p6b1_fitting for curve fitting/prediction arithmetic. It independently
re-derives the frozen allocation manifest, re-fits every one of the 576 frozen
outer states (Arm A nested-alpha + Arm C fixed-df), and compares:
  * selected alpha, achieved df, inner curves;
  * held predictions (Arm A and C) against the stored private E4 records;
  * condition-level metrics against public TEMPORAL_BLOCK_RESULTS.csv and
    ICME_R2B_R4_E4_RESULTS.json.

Writes a public-safe independent replay receipt. Exits nonzero on failure.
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
HERE_PARENT = HERE.parents[2]  # worktree
P6B1_DIR = HERE_PARENT / "pilot/transfer/p6/p6b1"
P6B0_MANIFEST = HERE_PARENT / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json"
SUPPORT_START = 33
SUPPORT_STOP = 533
SUPPORT_COUNT = 501
BUDGET = 720
ALPHA_GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
RHO = 0.01
POSITIONS = ("early", "middle", "late")
STARTS = {"early": 43, "middle": 210, "late": 377}
BLOCK_LEN = 80
VARIANTS = {"C1": ("C1_ordered", 380), "C2": ("C2_ordered", 1140), "F1": ("F1_ordered", 800), "F2": ("F2_ordered", 800)}
METRICS = ("common_reference_nmse", "raw_mse", "pearson_r", "r2_eval", "bias", "prediction_variance", "target_variance")


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def private_root() -> Path:
    v = os.environ.get("ICME_INTERNAL_PRIVATE_ROOT")
    if not v:
        raise RuntimeError("ICME_INTERNAL_PRIVATE_ROOT required")
    return Path(v).resolve()


def p6b1_root() -> Path:
    v = os.environ.get("P6B1_PRIVATE_ROOT")
    if not v:
        raise RuntimeError("P6B1_PRIVATE_ROOT required")
    return Path(v).resolve()


def data_root() -> Path:
    v = os.environ.get("NEUROBOLT_DATA")
    if not v:
        raise RuntimeError("NEUROBOLT_DATA required")
    return Path(v).resolve()


def independent_rebuild_public_manifest() -> dict:
    m = load_json(P6B0_MANIFEST)
    inner = m["inner_partitions"]
    by_id = {a["allocation_id"]: a for a in m["allocations"]}
    entries = []
    for u in range(4):
        for d in range(12):
            src = by_id[f"u{u}-d{d:02d}-B720-N3"]
            slots = [int(x) for x in src["sorted_slots"]]
            src_seg = {int(x["slot"]): x for x in src["slot_segments"]}
            a_segs = []
            for s in slots:
                st = int(src_seg[s]["start"])
                a_segs.append({"slot": s, "blocks": [
                    {"position": "contiguous", "start": st, "end_exclusive": st + 240, "length": 240,
                     "support_row_start": 33 + st, "support_row_end_inclusive": 33 + st + 239}
                ]})
            b_segs = []
            for s in slots:
                blocks = []
                for pos in POSITIONS:
                    st = STARTS[pos]
                    blocks.append({"position": pos, "start": st, "end_exclusive": st + 80, "length": 80,
                                   "support_row_start": 33 + st, "support_row_end_inclusive": 33 + st + 79})
                b_segs.append({"slot": s, "blocks": blocks})
            c_segs = []
            for s in range(9):
                pos = POSITIONS[(s + d) % 3]
                st = STARTS[pos]
                c_segs.append({"slot": s, "blocks": [
                    {"position": pos, "start": st, "end_exclusive": st + 80, "length": 80,
                     "support_row_start": 33 + st, "support_row_end_inclusive": 33 + st + 79}
                ]})
            n9key = f"u{u}:0-1-2-3-4-5-6-7-8"
            for cond, segs, n, ipk in (("A", a_segs, 3, src["inner_partition_key"]),
                                       ("B", b_segs, 3, src["inner_partition_key"]),
                                       ("C", c_segs, 9, n9key)):
                entries.append({
                    "condition": cond,
                    "allocation_id": f"E4-{cond}|u{u}|d{d:02d}|B720|N{n}",
                    "universe": u, "draw": d, "budget": 720, "n_participants": n,
                    "frames_per_participant": 720 // n,
                    "sorted_slots": [x["slot"] for x in segs],
                    "slot_blocks": segs,
                    "total_frames": 720,
                    "inner_partition_key": ipk,
                    "source_p6b0_allocation_id": src["allocation_id"],
                })
    return {"allocations": entries}


def standardize(X):
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd = np.where(sd <= 0.0, 1.0, sd)
    return (X - mean) / sd, mean, sd


def factorization(X, Y):
    Xs, xmean, xsd = standardize(X)
    Xc = Xs - Xs.mean(axis=0)
    Y = np.asarray(Y, dtype=np.float64)
    ymean = Y.mean(axis=0)
    Yc = Y - ymean
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    proj = U.T @ Yc
    return {"xm": Xs.mean(axis=0), "xmean": xmean, "xsd": xsd, "ymean": ymean, "s": s, "Vt": Vt, "proj": proj, "n": X.shape[0]}


def params_from_fact(fac, alpha_actual):
    s = fac["s"]
    fac_t = s / (s * s + alpha_actual)
    beta = fac["Vt"].T @ (fac_t[:, None] * fac["proj"])
    intercept = fac["ymean"] - fac["xm"] @ beta
    return beta, intercept


def predict(X, fac, beta, intercept):
    Xs = (np.asarray(X, dtype=np.float64) - fac["xmean"]) / fac["xsd"]
    return Xs @ beta + intercept


def effective_df(s, alpha_actual):
    s2 = s * s
    return float(np.sum(s2 / (s2 + alpha_actual)))


def solve_fixed_df(s, target):
    s2 = s * s
    lo, hi = 0.0, 1.0
    while float(np.sum(s2 / (s2 + hi))) > target:
        hi *= 4.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if float(np.sum(s2 / (s2 + mid))) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def scaled_nmse(pred, y, var):
    return float(np.mean(np.mean((y - pred) ** 2, axis=0) / var))


def scan_metrics(pred, y, ref_var):
    P = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(y, dtype=np.float64)
    V = np.asarray(ref_var, dtype=np.float64)
    err = Y - P
    mse_roi = np.mean(err * err, axis=0)
    yvar = np.var(Y, axis=0, ddof=0)
    pvar = np.var(P, axis=0, ddof=0)
    r_list, r2_list = [], []
    for k in range(64):
        if pvar[k] <= 1e-24:
            r = 0.0
        else:
            pc = P[:, k] - P[:, k].mean()
            yc = Y[:, k] - Y[:, k].mean()
            r = float(np.sum(pc * yc) / math.sqrt(float(np.sum(pc * pc) * np.sum(yc * yc))))
        r2 = float(1.0 - np.sum(err[:, k] ** 2) / np.sum((Y[:, k] - Y[:, k].mean()) ** 2))
        r_list.append(r)
        r2_list.append(r2)
    return {
        "common_reference_nmse": float(np.mean(mse_roi / V)),
        "raw_mse": float(np.mean(mse_roi)),
        "pearson_r": float(np.mean(r_list)),
        "r2_eval": float(np.mean(r2_list)),
        "bias": float(np.mean(np.mean(P - Y, axis=0))),
        "prediction_variance": float(np.mean(pvar)),
        "target_variance": float(np.mean(yvar)),
    }


def main() -> int:
    t0 = time.time()
    failures = []
    checks = 0
    def ck(name, cond, detail=""):
        nonlocal checks
        checks += 1
        if not cond:
            failures.append({"check": name, "detail": str(detail)})
            print("FAIL", name, detail)

    cfg = load_json(HERE / "ICME_R2B_R4_E4_FROZEN_CONFIG.json")
    pub_manifest = load_json(HERE / "ICME_R2B_R4_E4_ALLOCATIONS.json")
    serv = pub_manifest["allocations"]
    rebuilt = independent_rebuild_public_manifest()["allocations"]
    ck("independent_manifest_exact_rederivation", serv == rebuilt, "allocation entries differ")
    ck("entry_count_144", len(serv) == 144)
    priv = private_root()
    p6root = p6b1_root()
    binding = load_json(priv / "e4_allocation_private_binding.json")
    scan_to_part = binding["scan_alias_to_participant_alias"]
    part_names = sorted(binding["participant_aliases_sorted"])
    part_idx = {p: i for i, p in enumerate(part_names)}
    manifest = load_json(P6B0_MANIFEST)
    inner_defs = manifest["inner_partitions"]
    # Load features independently with meta hash check.
    all_aliases = sorted({a for u in binding["universes"].values() for a in u["fit_scans"] + u["held_scans"]})
    features = {}
    for alias in all_aliases:
        d = p6root / "full" / "features" / alias
        features[alias] = {}
        for job in ("conventional", "f1f2"):
            meta = load_json(d / f"{job}.meta.json")
            npz = d / f"{job}.npz"
            ck(f"cache_hash_{alias}_{job}", sha256_file(npz) == meta["sha256"])
            with np.load(npz) as z:
                for fam, (var, dim) in VARIANTS.items():
                    if var in z.files:
                        arr = np.asarray(z[var])
                        ck(f"cache_shape_{alias}_{var}", arr.shape == (501, dim) and np.isfinite(arr).all())
                        features[alias][var] = arr
    # Load targets via historical verified loader (data integrity only).
    sys.path.insert(0, str(P6B1_DIR))
    import p6b1_full_common as fc  # type: ignore
    import p6b1_targets as tgt  # type: ignore
    pre = fc.load_full_predeclaration(p6root)
    rb = fc.verify_full_role_binding(pre)
    targets = {}
    for alias in all_aliases:
        sid = rb["scan_alias_to_id"][alias]
        res = tgt.load_training_target_support(pre, role_binding=rb, scan_id=sid, timing=None, data_root=data_root())
        targets[alias] = np.asarray(res["support_target"], dtype=np.float64)
    refs = {}
    for u in range(4):
        fs = binding["universes"][str(u)]["fit_scans"]
        joined = np.concatenate([targets[a] for a in sorted(fs)], axis=0)
        var = joined.var(axis=0, ddof=0)
        ck(f"ref_var_positive_{u}", bool(np.all(var > 1e-12)))
        refs[u] = var
    # Replay all records.
    arrays = {m: {c: {v: {arm: np.full((12, 12), np.nan) for arm in ("A", "C")}
                       for v in [x[0] for x in VARIANTS.values()]} for c in ("A", "B", "C")} for m in METRICS}
    max_pred_abs = 0.0
    max_pred_rel = 0.0
    max_curve_abs = 0.0
    max_df_abs = 0.0
    max_alpha_rel = 0.0
    n_states = 0
    for ent in serv:
        cond = ent["condition"]
        u = ent["universe"]
        d = ent["draw"]
        slots = [int(s) for s in ent["sorted_slots"]]
        slot_to_alias = {int(x["slot"]): x["fit_scan_alias"] for x in binding["universes"][str(u)]["slots"]}
        held = sorted(binding["universes"][str(u)]["held_scans"])
        held_set = set(held)
        fit_set = set(binding["universes"][str(u)]["fit_scans"])
        ck(f"leakage_{ent['allocation_id']}", not (set(slot_to_alias[s] for s in slots) & held_set) and
           set(slot_to_alias[s] for s in slots) <= fit_set)
        inner = inner_defs[ent["inner_partition_key"]]
        ck(f"inner_slots_{ent['allocation_id']}", [int(x) for x in inner["sorted_slots"]] == slots)
        for fam, (variant, dim) in VARIANTS.items():
            # Build segments independently.
            segs = {}
            for seg in ent["slot_blocks"]:
                slot = int(seg["slot"])
                alias = slot_to_alias[slot]
                xs = [np.asarray(features[alias][variant][int(b["start"]):int(b["end_exclusive"])], dtype=np.float64) for b in seg["blocks"]]
                ys = [targets[alias][int(b["start"]):int(b["end_exclusive"])] for b in seg["blocks"]]
                segs[slot] = {"x": np.concatenate(xs, axis=0), "y": np.concatenate(ys, axis=0)}
            ck(f"segment_total_{ent['allocation_id']}_{variant}", sum(s["x"].shape[0] for s in segs.values()) == 720)
            # Inner nested selection.
            per_alpha = {a: [] for a in ALPHA_GRID}
            for fold in inner["folds"]:
                fslots = sorted(int(x) for x in fold["fit_slots"])
                vslots = [int(x) for x in fold["validation_slots"]]
                Xf = np.concatenate([segs[s]["x"] for s in fslots], axis=0)
                Yf = np.concatenate([segs[s]["y"] for s in fslots], axis=0)
                ck(f"inner_fit_rows_{ent['allocation_id']}_{variant}", Xf.shape[0] == 480)
                fac = factorization(Xf, Yf)
                vin = Yf.var(axis=0, ddof=0)
                ck(f"inner_var_positive_{ent['allocation_id']}_{variant}", bool(np.all(vin > 1e-12)))
                for a in ALPHA_GRID:
                    beta, inter = params_from_fact(fac, a * fac["n"])
                    vals = []
                    for s in vslots:
                        pred = predict(segs[s]["x"], fac, beta, inter)
                        vals.append(scaled_nmse(pred, segs[s]["y"], vin))
                    per_alpha[a].append(float(np.mean(vals)))
            curve = {a: float(np.mean(per_alpha[a])) for a in ALPHA_GRID}
            sel_a = min(ALPHA_GRID, key=lambda a: (curve[a], a))
            Xo = np.concatenate([segs[s]["x"] for s in sorted(segs)], axis=0)
            Yo = np.concatenate([segs[s]["y"] for s in sorted(segs)], axis=0)
            ck(f"outer_rows_{ent['allocation_id']}_{variant}", Xo.shape[0] == 720)
            fac_o = factorization(Xo, Yo)
            beta_a, int_a = params_from_fact(fac_o, sel_a * fac_o["n"])
            df_a = effective_df(fac_o["s"], sel_a * fac_o["n"])
            target = RHO * fac_o["n"]
            alpha_c = solve_fixed_df(fac_o["s"], target)
            beta_c, int_c = params_from_fact(fac_o, alpha_c)
            df_c = effective_df(fac_o["s"], alpha_c)
            # Load stored private record and compare.
            rec_meta_path = priv / "e4" / "records" / cond / variant / f"u{u}_d{d:02d}.json"
            rec_meta = load_json(rec_meta_path)
            with np.load(priv / "e4" / "records" / cond / variant / f"u{u}_d{d:02d}.npz") as z:
                pred_a = z["pred_A"]
                pred_c = z["pred_C"]
            ck(f"replay_alpha_exact_{ent['allocation_id']}_{variant}",
               float(sel_a) == float(rec_meta["selected_alpha_normalized_A"]) and
               float(sel_a) == float(rec_meta["selected_alpha_normalized_A"]))
            cdiff = max(abs(curve[a] - float(rec_meta["inner_curves_extended"][str(a)])) for a in ALPHA_GRID)
            max_curve_abs = max(max_curve_abs, cdiff)
            ck(f"replay_curves_{ent['allocation_id']}_{variant}", cdiff <= 1e-6, f"max={cdiff:.3e}")
            ddf = max(abs(df_a - float(rec_meta["achieved_df_A"])), abs(df_c - float(rec_meta["achieved_df_C"])))
            max_df_abs = max(max_df_abs, ddf)
            ck(f"replay_df_{ent['allocation_id']}_{variant}", ddf <= 1e-8, f"diff={ddf:.3e}")
            arel = abs(alpha_c / 720.0 - float(rec_meta["alpha_normalized_C"])) / max(abs(float(rec_meta["alpha_normalized_C"])), 1e-12)
            max_alpha_rel = max(max_alpha_rel, arel)
            ck(f"replay_alpha_c_{ent['allocation_id']}_{variant}", arel <= 1e-7, f"rel={arel:.3e}")
            # Predict held scans and compare, plus metric arrays.
            for arm, beta, inter in (("A", beta_a, int_a), ("C", beta_c, int_c)):
                stored = pred_a if arm == "A" else pred_c
                preds = {}
                for hi, alias in enumerate(held):
                    Xh = np.asarray(features[alias][variant], dtype=np.float64)
                    P = predict(Xh, fac_o, beta, inter)
                    stored_arr = np.asarray(stored[hi], dtype=np.float64)
                    preds[alias] = stored_arr
                    diff = float(np.max(np.abs(P - stored_arr)))
                    rel = float(np.max(np.abs(P - stored_arr) / np.maximum(np.abs(P), 1e-12)))
                    max_pred_abs = max(max_pred_abs, diff)
                    max_pred_rel = max(max_pred_rel, rel)
                    if diff > 1e-5 or rel > 1e-5:
                        ck(f"replay_pred_{ent['allocation_id']}_{variant}_{arm}_{alias}", False, f"abs={diff:.3e} rel={rel:.3e}")
                    else:
                        checks += 1
                    m = scan_metrics(stored_arr, targets[alias], refs[u])
                    stored_m = rec_meta["arm_scan_metrics"][arm][alias]
                    md = max(abs(m[k] - float(stored_m[k])) for k in METRICS)
                    if md > 1e-8:
                        ck(f"replay_metric_{ent['allocation_id']}_{variant}_{arm}_{alias}", False, f"max={md:.3e}")
                    else:
                        checks += 1
                # Fill participant arrays grouped by participant.
                by_p = {}
                for alias in held:
                    pa = scan_to_part[alias]
                    by_p.setdefault(pa, []).append(scan_metrics(preds[alias], targets[alias], refs[u]))
                for pa, vals in by_p.items():
                    pi = part_idx[pa]
                    for metric in METRICS:
                        arrays[metric][cond][variant][arm][d, pi] = float(np.mean([v[metric] for v in vals]))
            n_states += 1
            if n_states % 48 == 0:
                print(f"replay progress {n_states}/576", flush=True)
    ck("replay_states_count", n_states == 576, f"n={n_states}")
    for metric in METRICS:
        for cond in ("A", "B", "C"):
            for variant in VARIANTS.values():
                for arm in ("A", "C"):
                    ck(f"replay_array_complete_{metric}_{cond}_{variant}_{arm}",
                       bool(np.isfinite(arrays[metric][cond][variant[0]][arm]).all()))
    # Verify public results/J CSV summaries against replayed arrays.
    results_pub = load_json(HERE / "ICME_R2B_R4_E4_RESULTS.json")
    max_public_mean_diff = 0.0
    with (HERE / "TEMPORAL_BLOCK_RESULTS.csv").open(encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    ck("public_csv_rows_present", len(csv_rows) > 0)
    # Check all condition rows.
    cond_rows = [r for r in csv_rows if r["row_type"] == "condition"]
    expected_condition_rows = 3 * 4 * 2 * len(METRICS)
    ck("public_csv_condition_row_count", len(cond_rows) == expected_condition_rows,
       f"got={len(cond_rows)} expected={expected_condition_rows}")
    for r in cond_rows:
        cond, variant, arm, metric = r["condition_or_gain"], r["variant"], r["arm"], r["metric"]
        arr = arrays[metric][cond][variant][arm]
        mean_replay = float(arr.mean())
        d0 = abs(mean_replay - float(r["mean"]))
        max_public_mean_diff = max(max_public_mean_diff, d0)
        if d0 > 1e-10:
            ck(f"public_condition_mean_{cond}_{variant}_{arm}_{metric}", False, f"diff={d0:.3e}")
        else:
            checks += 1
        pub_json_mean = float(results_pub["condition_summaries"][f"{cond}|{variant}|{arm}"][metric]["mean"])
        if abs(pub_json_mean - mean_replay) > 1e-10:
            ck(f"public_json_mean_{cond}_{variant}_{arm}_{metric}", False, f"diff={abs(pub_json_mean-mean_replay):.3e}")
        else:
            checks += 1
    # Check gain and interaction rows.
    for r in csv_rows:
        if r["row_type"] == "gain":
            p1, p2 = r["condition_or_gain"].split("-")
            variant, arm, metric = r["variant"], r["arm"], r["metric"]
            gain_mean = float((arrays[metric][p1][variant][arm] - arrays[metric][p2][variant][arm]).mean())
            d0 = abs(gain_mean - float(r["mean"]))
            max_public_mean_diff = max(max_public_mean_diff, d0)
            if d0 > 1e-10:
                ck(f"public_gain_mean_{r['condition_or_gain']}_{variant}_{arm}_{metric}", False, f"diff={d0:.3e}")
            else:
                checks += 1
        elif r["row_type"] == "interaction_vs_C1":
            p1, p2 = r["condition_or_gain"].split("-")
            variant, arm, metric = r["variant"], r["arm"], r["metric"]
            d1 = arrays[metric][p1][variant][arm] - arrays[metric][p2][variant][arm]
            d0r = arrays[metric][p1]["C1_ordered"][arm] - arrays[metric][p2]["C1_ordered"][arm]
            imean = float((d1 - d0r).mean())
            diff = abs(imean - float(r["mean"]))
            max_public_mean_diff = max(max_public_mean_diff, diff)
            if diff > 1e-10:
                ck(f"public_interaction_mean_{r['condition_or_gain']}_{variant}_{arm}_{metric}", False, f"diff={diff:.3e}")
            else:
                checks += 1
    # Check expected gains/interactions present in JSON.
    ck("public_gain_count_json", len(results_pub["gains"]) == len(METRICS) * 4 * 2 * 3)
    ck("public_interaction_count_json", len(results_pub["interactions_vs_C1"]) == len(METRICS) * 3 * 3 * 2)
    cpu_s = float(time.process_time())
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    wall = float(time.time() - t0)
    receipt = {
        "schema": "icme-r2b-r4-e4-independent-replay-receipt-v1",
        "stage": "ICME-R2B-R4_E4",
        "decision": "E4_INDEPENDENT_REPLAY_PASS" if not failures else "E4_INDEPENDENT_REPLAY_FAIL",
        "verification_passed": len(failures) == 0,
        "checks_total": checks,
        "failures_total": len(failures),
        "failures": failures[:50],
        "counts": {
            "outer_fit_states_replayed": n_states,
            "arm_configurations_replayed": n_states * 2,
            "inner_partitions_replayed": n_states * 3,
            "ridge_solves_or_equivalent": n_states * 3 * len(ALPHA_GRID) + n_states * 2,
            "public_csv_rows_checked": len(csv_rows),
        },
        "max_differences": {
            "held_prediction_abs": max_pred_abs,
            "held_prediction_rel": max_pred_rel,
            "inner_curve_abs": max_curve_abs,
            "achieved_df_abs": max_df_abs,
            "arm_c_alpha_normalized_rel": max_alpha_rel,
            "public_summary_mean_abs": max_public_mean_diff,
        },
        "runtime": {"wall_seconds": wall, "process_cpu_seconds": cpu_s, "max_rss_kb": rss},
    }
    (HERE / "ICME_R2B_R4_E4_INDEPENDENT_REPLAY_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": receipt["decision"], "checks_total": checks, "failures_total": len(failures),
                      "wall_seconds": wall}))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
