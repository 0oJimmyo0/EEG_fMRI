"""ICME-R6 R6.6 independent complete-matrix replay and public-result verification.

Independent implementation (does not import r6_e4_random_common,
e4_temporal_block, e4_run, or p6b1_fitting/p6b1_targets). Re-fits all 1440
frozen states from P6-C random feature caches and independently decoded targets,
compares stored predictions/alpha/df/curves for every state, recomputes condition
arrays, and verifies every row of E4_RANDOM_CONTROL_RESULTS.csv.
Writes R6_E4_RANDOM_INDEPENDENT_REPLAY_RECEIPT.json.
"""
from __future__ import annotations
import csv, hashlib, json, math, multiprocessing as mp, os, resource, sys, time
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
OLD = WT / "pilot/transfer/icme_internal"
SEEDS = (11, 23, 47, 89, 137)
ENCODERS = tuple(f"{a}_random_seed{s}" for a in ("F1", "F2") for s in SEEDS)
CONDITIONS = ("A", "B", "C")
ARMS = ("A", "C")
GAINS = (("A-B", "A", "B"), ("B-C", "B", "C"), ("A-C", "A", "C"))
GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
METRICS = ("common_reference_nmse", "raw_mse", "pearson_r", "r2_eval")
SEED = 20261223
N_RESAMPLES = 10000


def sha256_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_targets_independently(p6priv, data_root, aliases):
    pre = load_json(Path(p6priv) / "full_predeclaration.json")
    rm = load_json(Path(pre["release_metadata"]["path"]))
    by_name = {s["rfilename"]: s for s in rm["siblings"]}
    alias_to_scan = {r["alias"]: r["scan_id"] for r in pre["scan_bindings"]}
    scan_bind = {r["alias"]: r for r in pre["scan_bindings"]}
    import pandas as pd
    out = {}
    for alias in sorted(aliases):
        sid = alias_to_scan[alias]
        fname = f"fMRI_difumo64/{sid}_difumo64_roi.pkl"
        p = Path(data_root) / "fMRI_difumo" / f"{sid}_difumo64_roi.pkl"
        if sha256_file(p) != by_name[fname]["lfs"]["sha256"]:
            raise RuntimeError("target checksum mismatch")
        frame = pd.read_pickle(p)
        roi = frame.drop(columns=["global signal clean", "global signal raw"])
        out[alias] = roi.iloc[41:542].to_numpy(dtype=np.float64)
    return out


def load_features_encoder(p6croot, alias, enc):
    meta = load_json(Path(p6croot) / "features" / alias / f"{enc}.meta.json")
    npz = Path(p6croot) / "features" / alias / f"{enc}.npz"
    if (meta.get("encoder_id") != enc or meta.get("alias") != alias or meta.get("schema") != "p6c-random-feature-cache-v1"
            or meta.get("shape") != [501, 800] or meta.get("support_frames_first_last") != [33, 533]
            or meta.get("target_source_opened") is not False or meta.get("checkpoint_loaded") is not False
            or meta.get("pretrained_state_loaded") is not False or sha256_file(npz) != meta.get("sha256")):
        raise RuntimeError("random cache meta/hash mismatch")
    with np.load(npz, allow_pickle=False) as z:
        feat = np.asarray(z["features"]); sup = np.asarray(z["support_frames"])
        if feat.shape != (501, 800) or feat.dtype != np.float32 or not np.isfinite(feat).all():
            raise RuntimeError("random feature array invalid")
        if not np.array_equal(sup, np.arange(33, 534, dtype=np.int64)):
            raise RuntimeError("random support frames invalid")
    return feat


def standardize(X):
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0); sd = X.std(axis=0, ddof=0); sd = np.where(sd <= 0.0, 1.0, sd)
    return (X - mean) / sd, mean, sd


def factorization(X, Y):
    Xs, xmean, xsd = standardize(X)
    Xc = Xs - Xs.mean(axis=0)
    Y = np.asarray(Y, dtype=np.float64); ymean = Y.mean(axis=0); Yc = Y - ymean
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    proj = U.T @ Yc
    return {"xm": Xs.mean(axis=0), "xmean": xmean, "xsd": xsd, "ymean": ymean, "s": s, "Vt": Vt, "proj": proj, "n": X.shape[0]}


def params_from_fact(fac, alpha_actual):
    s = fac["s"]; factors = s / (s * s + alpha_actual)
    beta = fac["Vt"].T @ (factors[:, None] * fac["proj"])
    intercept = fac["ymean"] - fac["xm"] @ beta
    return beta, intercept


def predict(X, fac, beta, intercept):
    Xs = (np.asarray(X, dtype=np.float64) - fac["xmean"]) / fac["xsd"]
    return Xs @ beta + intercept


def effective_df(s, alpha_actual):
    s2 = s * s
    return float(np.sum(s2 / (s2 + alpha_actual)))


def solve_fixed_df(s, target):
    s2 = s * s; lo, hi = 0.0, 1.0
    while float(np.sum(s2 / (s2 + hi))) > target: hi *= 4.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi: break
        if float(np.sum(s2 / (s2 + mid))) > target: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)


def scaled_nmse(pred, y, var):
    return float(np.mean(np.mean((y - pred) ** 2, axis=0) / var))


def scan_metrics(pred, y, ref_var):
    P = np.asarray(pred, dtype=np.float64); Y = np.asarray(y, dtype=np.float64); V = np.asarray(ref_var, dtype=np.float64)
    err = Y - P; mse_roi = np.mean(err * err, axis=0); yvar = np.var(Y, axis=0, ddof=0); pvar = np.var(P, axis=0, ddof=0)
    r_list = []; r2_list = []
    for k in range(64):
        if pvar[k] <= 1e-24: r = 0.0
        else:
            pc = P[:, k] - P[:, k].mean(); yc = Y[:, k] - Y[:, k].mean()
            r = float(np.sum(pc * yc) / math.sqrt(float(np.sum(pc * pc) * np.sum(yc * yc))))
        r2 = float(1.0 - np.sum(err[:, k] ** 2) / np.sum((Y[:, k] - Y[:, k].mean()) ** 2))
        r_list.append(r); r2_list.append(r2)
    return {"common_reference_nmse": float(np.mean(mse_roi / V)), "raw_mse": float(np.mean(mse_roi)),
            "pearson_r": float(np.mean(r_list)), "r2_eval": float(np.mean(r2_list))}


def _worker(args):
    enc, p6croot, r6_priv, e4_priv, p6priv, data_root = args
    binding = load_json(Path(e4_priv) / "e4_allocation_private_binding.json")
    entries = load_json(OLD / "ICME_R2B_R4_E4_ALLOCATIONS.json")["allocations"]
    p6b0 = load_json(WT / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json")
    aliases = sorted(binding["scan_alias_to_participant_alias"])
    targets = load_targets_independently(p6priv, data_root, aliases)
    features = {a: load_features_encoder(p6croot, a, enc) for a in aliases}
    refs = {}
    for u in range(4):
        fs = sorted(binding["universes"][str(u)]["fit_scans"])
        refs[u] = np.concatenate([targets[a] for a in fs], axis=0).var(axis=0, ddof=0)
    part_names = sorted(binding["participant_aliases_sorted"]); pid = {p: i for i, p in enumerate(part_names)}
    scan_to_part = binding["scan_alias_to_participant_alias"]
    arrays = {(m, cond, arm): np.full((12, 12), np.nan) for m in METRICS for cond in CONDITIONS for arm in ARMS}
    max_pred_abs = max_pred_rel = max_curve = max_df = max_alpha_rel = max_target_rel = 0.0
    alpha_exact_fail = 0; n_states = 0
    for ent in entries:
        cond = ent["condition"]; u = int(ent["universe"]); d = int(ent["draw"]); slots = [int(x) for x in ent["sorted_slots"]]
        slot_to_alias = {int(x["slot"]): x["fit_scan_alias"] for x in binding["universes"][str(u)]["slots"]}
        held = sorted(binding["universes"][str(u)]["held_scans"])
        inner = p6b0["inner_partitions"][ent["inner_partition_key"]]
        segs = {}
        for seg in ent["slot_blocks"]:
            slot = int(seg["slot"]); alias = slot_to_alias[slot]
            xs = [features[alias][int(b["start"]):int(b["end_exclusive"])] for b in seg["blocks"]]
            ys = [targets[alias][int(b["start"]):int(b["end_exclusive"])] for b in seg["blocks"]]
            segs[slot] = {"x": np.concatenate(xs, axis=0), "y": np.concatenate(ys, axis=0)}
        per_alpha = {a: [] for a in GRID}
        for fold in inner["folds"]:
            fs = sorted(int(x) for x in fold["fit_slots"]); vs = [int(x) for x in fold["validation_slots"]]
            Xf = np.concatenate([segs[s]["x"] for s in fs], axis=0); Yf = np.concatenate([segs[s]["y"] for s in fs], axis=0)
            fac = factorization(Xf, Yf); vin = Yf.var(axis=0, ddof=0)
            for a in GRID:
                beta, inter = params_from_fact(fac, a * fac["n"])
                vals = [scaled_nmse(predict(segs[s]["x"], fac, beta, inter), segs[s]["y"], vin) for s in vs]
                per_alpha[a].append(float(np.mean(vals)))
        curve = {a: float(np.mean(per_alpha[a])) for a in GRID}
        sel_a = min(GRID, key=lambda a: (curve[a], a))
        Xo = np.concatenate([segs[s]["x"] for s in sorted(segs)], axis=0); Yo = np.concatenate([segs[s]["y"] for s in sorted(segs)], axis=0)
        fac_o = factorization(Xo, Yo); beta_a, int_a = params_from_fact(fac_o, sel_a * fac_o["n"]); df_a = effective_df(fac_o["s"], sel_a * fac_o["n"])
        alpha_c = solve_fixed_df(fac_o["s"], 0.01 * fac_o["n"]); beta_c, int_c = params_from_fact(fac_o, alpha_c); df_c = effective_df(fac_o["s"], alpha_c)
        meta = load_json(Path(r6_priv) / "e4_random/records" / enc / cond / f"u{u}_d{d:02d}.json")
        npz = Path(r6_priv) / "e4_random/records" / enc / cond / f"u{u}_d{d:02d}.npz"
        with np.load(npz, allow_pickle=False) as z:
            stored = {"A": np.asarray(z["pred_A"], dtype=np.float64), "C": np.asarray(z["pred_C"], dtype=np.float64)}
        if float(sel_a) != float(meta["selected_alpha_normalized_A"]):
            alpha_exact_fail += 1
        max_curve = max(max_curve, max(abs(curve[a] - float(meta["inner_curves_extended"][str(a)])) for a in GRID))
        max_df = max(max_df, abs(df_a - float(meta["achieved_df_A"])), abs(df_c - float(meta["achieved_df_C"])))
        max_alpha_rel = max(max_alpha_rel, abs(alpha_c / 720.0 - float(meta["alpha_normalized_C"])) / max(abs(float(meta["alpha_normalized_C"])), 1e-12))
        max_target_rel = max(max_target_rel, abs(df_c - 7.2) / 7.2)
        for arm, beta, inter in (("A", beta_a, int_a), ("C", beta_c, int_c)):
            by_part = {}
            for hi, alias in enumerate(held):
                P = predict(features[alias], fac_o, beta, inter)
                diff = float(np.max(np.abs(P - stored[arm][hi])))
                rel = float(np.max(np.abs(P - stored[arm][hi]) / np.maximum(np.abs(P), 1e-12)))
                max_pred_abs = max(max_pred_abs, diff); max_pred_rel = max(max_pred_rel, rel)
                m = scan_metrics(stored[arm][hi], targets[alias], refs[u])
                pa = scan_to_part[alias]
                by_part.setdefault(pa, []).append(m)
            for pa, ms in by_part.items():
                pi = pid[pa]
                for metric in METRICS:
                    arrays[(metric, cond, arm)][d, pi] = float(np.mean([x[metric] for x in ms]))
        n_states += 1
    return {"encoder": enc, "n_states": n_states, "alpha_exact_fail": alpha_exact_fail,
            "max_pred_abs": max_pred_abs, "max_pred_rel": max_pred_rel, "max_curve": max_curve,
            "max_df": max_df, "max_alpha_rel": max_alpha_rel, "max_target_rel": max_target_rel,
            "arrays": {f"{m}|{c}|{a}": arr for (m, c, a), arr in arrays.items()}}


def summary(vals):
    v = np.sort(np.asarray(vals, dtype=np.float64)); n = v.size
    rng = np.random.default_rng(SEED); idx = rng.integers(0, n, size=(N_RESAMPLES, n)); boot = v[idx].mean(axis=1)
    return {"mean": float(v.mean()), "sd_sample": float(v.std(ddof=1)) if n > 1 else 0.0,
            "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5)),
            "negative_count": int(np.sum(v < 0)), "positive_count": int(np.sum(v > 0)), "zero_count": int(np.sum(v == 0))}


def main():
    t0 = time.time(); checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": str(name), "passed": bool(cond), "detail": str(detail)})
        if not cond: print("FAIL", name, detail)
    cfg = load_json(HERE / "R6_E4_RANDOM_FROZEN_CONFIG.json")
    ck("frozen_r6_manifest_hash", sha256_file(HERE / "R6_E4_RANDOM_MANIFEST.json") == cfg["bindings"]["r6_manifest_sha256"])
    p6croot = os.environ["P6C_PRIVATE_ROOT"]
    priv_root = os.environ["ICME_R6_PRIVATE_ROOT"]
    e4_priv = os.environ["ICME_INTERNAL_PRIVATE_ROOT"]
    p6priv = os.environ["P6B1_PRIVATE_ROOT"]
    data_root = os.environ["NEUROBOLT_DATA"]
    workers = min(8, int(os.environ.get("R6_WORKERS", "8")), os.cpu_count() or 1)
    print(f"R6.6 independent replay: 10 encoders x 144 states; workers={workers}", flush=True)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=workers) as pool:
        results = pool.map(_worker, [(enc, p6croot, priv_root, e4_priv, p6priv, data_root) for enc in ENCODERS])
    # Replay arrays: enc -> metric|cond|arm -> (12,12)
    rep = {r["encoder"]: r for r in results}
    ck("replay_1440_states_10_encoders", len(results) == 10 and all(r["n_states"] == 144 for r in results))
    max_pred_abs = max(r["max_pred_abs"] for r in results); max_pred_rel = max(r["max_pred_rel"] for r in results)
    max_curve = max(r["max_curve"] for r in results); max_df = max(r["max_df"] for r in results)
    max_alpha_rel = max(r["max_alpha_rel"] for r in results); max_target_rel = max(r["max_target_rel"] for r in results)
    ck("replay_alpha_exact_all_1440", all(r["alpha_exact_fail"] == 0 for r in results))
    ck("replay_curve_diff_le_1e-6", max_curve <= 1e-6, f"max={max_curve:.3e}")
    ck("replay_df_diff_le_1e-8", max_df <= 1e-8, f"max={max_df:.3e}")
    ck("replay_alpha_c_rel_le_1e-7", max_alpha_rel <= 1e-7, f"max={max_alpha_rel:.3e}")
    ck("replay_target_rel_le_1e-6", max_target_rel <= 1e-6, f"max={max_target_rel:.3e}")
    ck("replay_pred_abs_le_1e-5", max_pred_abs <= 1e-5, f"max={max_pred_abs:.3e}")
    ck("replay_pred_rel_le_1e-5", max_pred_rel <= 1e-5, f"max={max_pred_rel:.3e}")

    def arr_rep(enc, metric, cond, arm):
        return np.asarray(rep[enc]["arrays"][f"{metric}|{cond}|{arm}"], dtype=np.float64)

    def cond_part(metric, enc_or_variant, cond, arm):
        if enc_or_variant in ENCODERS:
            a = arr_rep(enc_or_variant, metric, cond, arm)
            ck(f"replay_array_complete_{metric}_{enc_or_variant}_{cond}_{arm}", bool(np.isfinite(a).all()))
            return a.mean(axis=0)
        return np.asarray(e4arr[f"{metric}|{cond}|{enc_or_variant}|{arm}"], dtype=np.float64).mean(axis=0)

    # Existing E4 private arrays for pretrained/ref baselines (already verified in R2B-R5).
    v = os.environ.get("ICME_INTERNAL_PRIVATE_ROOT")
    e4arr = np.load(Path(v).resolve() / "e4/e4_condition_arrays_private.npz", allow_pickle=False)
    pub = list(csv.DictReader((HERE / "E4_RANDOM_CONTROL_RESULTS.csv").open(encoding="utf-8")))
    ck("public_csv_rows_present", len(pub) > 0)
    max_pub_diff = 0.0; count_diff = 0; seed_json_diff = 0
    # Build expected summary map keyed row tuple.
    def compare_row(row, s, seed_means=None):
        nonlocal max_pub_diff, count_diff, seed_json_diff
        for k in ("mean", "sd_sample", "ci_low", "ci_high"):
            d = abs(float(row[k]) - float(s[k])); max_pub_diff = max(max_pub_diff, d)
        for k in ("negative_count", "positive_count", "zero_count"):
            if int(row[k]) != int(s[k]): count_diff += 1
        if seed_means is not None:
            got = json.loads(row["seed_means_json"])
            if len(got) != len(seed_means): seed_json_diff += 1
            else:
                for a, b in zip(got, seed_means):
                    max_pub_diff = max(max_pub_diff, abs(float(a) - float(b)))
            sm = np.array(seed_means)
            max_pub_diff_local = abs(float(row["seed_mean_sd"]) - float(np.std(sm, ddof=1)))
            max_pub_diff = max(max_pub_diff, max_pub_diff_local)
            max_pub_diff = max(max_pub_diff, abs(float(row["seed_mean_range"]) - float(sm.max() - sm.min())))
    for row in pub:
        rt = row["record_type"]
        if rt == "encoder_condition":
            enc = row["encoder_id"]; metric = row["metric"]; cond = row["condition"]; arm = row["arm"]
            s = summary(cond_part(metric, enc, cond, arm)); s["n_participants"] = 12
            compare_row(row, s)
        elif rt == "encoder_gain":
            enc = row["encoder_id"]; arm = row["arm"]; gname = row["gain_name"]
            c1, c2 = next((a, b) for g, a, b in GAINS if g == gname)
            vals = cond_part("common_reference_nmse", enc, c1, arm) - cond_part("common_reference_nmse", enc, c2, arm)
            compare_row(row, summary(vals))
        elif rt == "seed_mean_condition":
            arch = row["architecture"]; encs = [e for e in ENCODERS if e.startswith(arch + "_")]
            metric = row["metric"]; cond = row["condition"]; arm = row["arm"]
            seed_parts = np.stack([cond_part(metric, e, cond, arm) for e in encs], axis=0)
            s = summary(seed_parts.mean(axis=0))
            seed_means = [float(cond_part(metric, e, cond, arm).mean()) for e in encs]
            compare_row(row, s, seed_means)
        elif rt == "seed_mean_gain":
            arch = row["architecture"]; encs = [e for e in ENCODERS if e.startswith(arch + "_")]
            arm = row["arm"]; c1, c2 = next((a, b) for g, a, b in GAINS if g == row["gain_name"])
            sp = np.stack([cond_part("common_reference_nmse", e, c1, arm) - cond_part("common_reference_nmse", e, c2, arm) for e in encs], axis=0)
            s = summary(sp.mean(axis=0))
            seed_means = [float((cond_part("common_reference_nmse", e, c1, arm) - cond_part("common_reference_nmse", e, c2, arm)).mean()) for e in encs]
            compare_row(row, s, seed_means)
        elif rt in ("J_seed", "J_mean_seed"):
            arch = row["architecture"]; encs = [e for e in ENCODERS if e.startswith(arch + "_")]
            arm = row["arm"]; c1, c2 = next((a, b) for g, a, b in GAINS if g == row["gain_name"])
            gp = cond_part("common_reference_nmse", f"{arch}_ordered", c1, arm) - cond_part("common_reference_nmse", f"{arch}_ordered", c2, arm)
            rseed = np.stack([cond_part("common_reference_nmse", e, c1, arm) - cond_part("common_reference_nmse", e, c2, arm) for e in encs], axis=0)
            if rt == "J_seed":
                idx_s = [e for e in encs].index(row["encoder_id"])
                vals = gp - rseed[idx_s]
                compare_row(row, summary(vals))
            else:
                vals = gp - rseed.mean(axis=0)
                seed_means = [float((gp - rseed[i]).mean()) for i in range(5)]
                compare_row(row, summary(vals), seed_means)
        elif rt in ("random_vs_ref_seed", "random_vs_ref_mean_seed"):
            ref_lab = row["comparison_reference"]; ref = f"{ref_lab}_ordered"; arm = row["arm"]
            gref = cond_part("common_reference_nmse", ref, "B", arm) - cond_part("common_reference_nmse", ref, "C", arm)
            if rt == "random_vs_ref_seed":
                enc = row["encoder_id"]
                gr = cond_part("common_reference_nmse", enc, "B", arm) - cond_part("common_reference_nmse", enc, "C", arm)
                compare_row(row, summary(gr - gref))
            else:
                arch = row["architecture"]; encs = [e for e in ENCODERS if e.startswith(arch + "_")]
                sp = np.stack([(cond_part("common_reference_nmse", e, "B", arm) - cond_part("common_reference_nmse", e, "C", arm)) - gref for e in encs], axis=0)
                seed_means = [float(x.mean()) for x in sp]
                compare_row(row, summary(sp.mean(axis=0)), seed_means)
        else:
            ck(f"unknown_public_row_type_{rt}", False)
    ck("public_csv_all_rows_verified", max_pub_diff <= 1e-8 and count_diff == 0 and seed_json_diff == 0,
       f"max_diff={max_pub_diff:.3e} count_diff={count_diff} seed_json_diff={seed_json_diff}")
    ru_self = resource.getrusage(resource.RUSAGE_SELF); ru_ch = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = float(ru_self.ru_utime + ru_self.ru_stime + ru_ch.ru_utime + ru_ch.ru_stime)
    rss = int(max(ru_self.ru_maxrss, ru_ch.ru_maxrss)); wall = float(time.time() - t0)
    failures = sum(1 for c in checks if not c["passed"])
    receipt = {
        "schema": "icme-r6-e4-random-independent-replay-receipt-v1", "stage": "ICME-R6", "task": "R6.6",
        "decision": "R6_6_INDEPENDENT_REPLAY_PASS" if failures == 0 else "R6_6_INDEPENDENT_REPLAY_FAIL",
        "verification_passed": failures == 0, "checks_total": len(checks), "failures_total": failures,
        "counts": {"outer_fit_states_replayed": 1440, "arm_configurations_replayed": 2880,
                   "encoders": 10, "public_csv_rows_verified": len(pub)},
        "max_differences": {"stored_prediction_abs": max_pred_abs, "stored_prediction_rel": max_pred_rel,
                            "inner_curve_abs": max_curve, "achieved_df_abs": max_df,
                            "arm_c_alpha_normalized_rel": max_alpha_rel, "arm_c_target_rel": max_target_rel,
                            "public_summary_numeric_abs": max_pub_diff},
        "runtime": {"wall_seconds": wall, "process_cpu_seconds": cpu_s, "max_rss_kb": rss, "workers": workers},
        "checks": checks,
    }
    (HERE / "R6_E4_RANDOM_INDEPENDENT_REPLAY_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": receipt["decision"], "checks_total": len(checks), "failures_total": failures,
                      "max_pred_abs": max_pred_abs, "max_pub_diff": max_pub_diff, "wall_seconds": wall}))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
