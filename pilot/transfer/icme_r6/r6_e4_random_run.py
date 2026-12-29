"""ICME-R6 R6.6 production: E4 matched-temporal-block extension for P6-C random encoders.

Fits all 10 existing P6-C random encoders (F1/F2 x 5 seeds) on the exact frozen
E4 B720 conditions A/B/C, 4 outer folds, 12 draws, Arms A/C, using existing
verified features/targets only. No new feature extraction/random init.
Writes public-safe R6 outputs under pilot/transfer/icme_r6/ and private
predictions/arrays under ICME_R6_PRIVATE_ROOT.
"""
from __future__ import annotations

import csv
import json
import math
import multiprocessing as mp
import os
import resource
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import numpy as np
import r6_e4_random_common as C  # noqa: E402

SEED = 20261223
N_RESAMPLES = 10000
METRICS = ("common_reference_nmse", "raw_mse", "pearson_r", "r2_eval")
ALL_ARR_METRICS = ("common_reference_nmse", "raw_mse", "pearson_r", "r2_eval", "bias", "prediction_variance", "target_variance")
CONDITIONS = ("A", "B", "C")
ARMS = ("A", "C")
GAINS = (("A-B", "A", "B"), ("B-C", "B", "C"), ("A-C", "A", "C"))

CSV_FIELDS = [
    "record_type", "encoder_id", "architecture", "seed", "condition", "gain_name", "metric",
    "comparison_reference", "arm", "n_participants", "n_seeds", "mean", "sd_sample",
    "ci_low", "ci_high", "negative_count", "positive_count", "zero_count",
    "seed_means_json", "seed_mean_sd", "seed_mean_range", "notes",
]


def _summary(vals):
    v = np.sort(np.asarray(vals, dtype=np.float64))
    n = v.size
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(N_RESAMPLES, n))
    boot = v[idx].mean(axis=1)
    return {
        "mean": float(v.mean()), "sd_sample": float(v.std(ddof=1)) if n > 1 else 0.0,
        "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5)),
        "negative_count": int(np.sum(v < 0)), "positive_count": int(np.sum(v > 0)),
        "zero_count": int(np.sum(v == 0)), "n_participants": int(n),
    }


_G = {}


def _init_globals(g):
    global _G
    _G = g


def _worker_encoder(enc_id):
    features = _G["features"]; targets = _G["targets"]; refs = _G["refs"]
    binding = _G["binding"]; hist = _G["hist"]; entries = _G["entries"]
    manifest_hash = _G["cfg"]["bindings"]["e4_public_manifest_sha256"]
    priv = Path(_G["priv"])
    scan_to_part = binding["scan_alias_to_participant_alias"]
    fit = hist["fitting"]
    e4 = C.e4
    arch = enc_id.split("_")[0]; seed = int(enc_id.split("seed")[1])
    executed = 0; resumed = 0
    states = []
    root = priv / "e4_random"
    for ent in entries:
        cond = ent["condition"]; u = int(ent["universe"]); d = int(ent["draw"])
        out_dir = root / "records" / enc_id / cond
        out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        npz_path = out_dir / f"u{u}_d{d:02d}.npz"
        meta_path = out_dir / f"u{u}_d{d:02d}.json"
        held = sorted(binding["universes"][str(u)]["held_scans"])
        if npz_path.is_file() and meta_path.is_file() and not npz_path.is_symlink():
            meta = C.load_json(meta_path)
            if (meta.get("encoder_id") != enc_id or meta.get("condition") != cond or int(meta.get("universe", -1)) != u
                    or int(meta.get("draw", -1)) != d or meta.get("frozen_e4_manifest_sha256") != manifest_hash):
                raise RuntimeError("existing R6 record metadata mismatch")
            with np.load(npz_path, allow_pickle=False) as z:
                if set(z.files) != {"pred_A", "pred_C"}:
                    raise RuntimeError("existing R6 record arrays invalid")
                stored = {}
                for arm in ARMS:
                    arr = z[f"pred_{arm}"]
                    if arr.dtype != np.float32 or arr.shape != (len(held), 501, 64) or not np.isfinite(arr).all():
                        raise RuntimeError("existing R6 record prediction invalid")
                    stored[arm] = arr
            resumed += 1
            # recompute scan metrics from stored predictions for aggregation
            preds = {arm: {a: stored[arm][i] for i, a in enumerate(held)} for arm in ARMS}
        else:
            res = e4.fit_and_predict_entry(ent, enc_id, features=features, targets=targets,
                                           private_binding=binding, hist=hist, return_state=False)
            meta = dict(res["meta"])
            preds = res["predictions"]
            # stack in held order; validate shape
            pa = np.stack([np.asarray(preds["A"][a], dtype=np.float32) for a in held], axis=0)
            pc = np.stack([np.asarray(preds["C"][a], dtype=np.float32) for a in held], axis=0)
            if pa.shape != (len(held), 501, 64) or pc.shape != (len(held), 501, 64):
                raise RuntimeError("stacked predictions shape invalid")
            np.savez_compressed(npz_path, pred_A=pa, pred_C=pc)
            os.chmod(npz_path, 0o600)
            meta.update({
                "r6_schema": "icme-r6-e4-random-record-meta-v1",
                "encoder_id": enc_id, "architecture": arch, "seed": seed,
                "frozen_e4_manifest_sha256": manifest_hash,
            })
            C.e4.write_json(meta_path, meta, mode=0o600)
            executed += 1
        # compute per-participant scan metric means for each arm
        arm_part_metrics = {}
        for arm in ARMS:
            by_part = {}
            for alias in held:
                P = np.asarray(preds[arm][alias], dtype=np.float64)
                Y = np.asarray(targets[alias], dtype=np.float64)
                m = fit.scan_metrics(P, Y, refs[u])
                mapped = {
                    "common_reference_nmse": float(m["common_reference_nmse_roi_macro"]),
                    "raw_mse": float(m["raw_mse"]),
                    "pearson_r": float(m["pearson_r_roi_macro"]),
                    "r2_eval": float(m["r2_eval_roi_macro"]),
                    "bias": float(m["bias"]),
                    "prediction_variance": float(m["prediction_variance"]),
                    "target_variance": float(m["target_variance"]),
                }
                by_part.setdefault(scan_to_part[alias], []).append(mapped)
            arm_part_metrics[arm] = {
                pa: {k: float(np.mean([x[k] for x in ms])) for k in ALL_ARR_METRICS}
                for pa, ms in by_part.items()
            }
        states.append({"condition": cond, "universe": u, "draw": d, "arm_part_metrics": arm_part_metrics})
    return {"encoder_id": enc_id, "executed": executed, "resumed": resumed, "states": states}


def main() -> int:
    t0 = time.time()
    cfg = C.load_json(HERE / "R6_E4_RANDOM_FROZEN_CONFIG.json")
    man_path = HERE / "R6_E4_RANDOM_MANIFEST.json"
    if C.e4.sha256_file(man_path) != cfg["bindings"]["r6_manifest_sha256"]:
        raise RuntimeError("R6 extension manifest hash mismatch")
    if C.e4.sha256_file(HERE / "r6_e4_random_run.py") != cfg["bindings"]["implementation_sha256"]["r6_e4_random_run.py"]:
        raise RuntimeError("R6 run implementation hash mismatch")
    qual = C.load_json(HERE / "R6_E4_RANDOM_QUALIFICATION_RECEIPT.json")
    if qual.get("decision") != "R6_E4_RANDOM_QUALIFICATION_PASS" or qual.get("failures_total") != 0:
        raise RuntimeError("R6 qualification gate not PASS")
    synth = C.load_json(HERE / "R6_E4_RANDOM_SYNTHETIC_TEST_REPORT.json")
    if not synth.get("verification_passed") or synth.get("failures_total") != 0:
        raise RuntimeError("R6 synthetic tests not PASS")
    priv = C.r6_private_root(create=True)
    for sub in ("e4_random/records", "e4_random/attempts", "e4_random/logs", "receipts"):
        (priv / sub).mkdir(parents=True, exist_ok=True, mode=0o700)
    e4man = C.load_e4_public_manifest()
    entries = e4man["allocations"]
    if len(entries) != 144:
        raise RuntimeError("E4 manifest entry count invalid")
    binding = C.load_private_binding()
    aliases = sorted(binding["scan_alias_to_participant_alias"])
    # validate all E4 entries with frozen e4 helper before fitting
    for ent in entries:
        C.e4.validate_entry(ent, e4man, binding, C.e4.entry_slot_to_alias(ent, binding))
    features, cache_summary = C.load_random_feature_caches(aliases)
    hist, reb, targets, refs = C.load_targets_and_reference_variances(binding)
    # verify all encoders present and exactly 10
    if sorted(features[aliases[0]]) != sorted(C.ENCODER_IDS):
        raise RuntimeError("random encoder set mismatch")
    workers = int(os.environ.get("R6_WORKERS", "8"))
    workers = max(1, min(workers, 8, os.cpu_count() or 1))
    g = {"features": features, "targets": targets, "refs": refs, "binding": binding,
         "hist": hist, "entries": entries, "cfg": cfg, "priv": str(priv)}
    print(f"R6.6 production starting: 10 encoders x 144 entries = 1440 fit states; workers={workers}", flush=True)
    _G.clear(); _G.update(g)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=workers) as pool:
        results = pool.map(_worker_encoder, list(C.ENCODER_IDS))
    # Parent aggregation arrays: metric x encoder x cond x arm (12,12)
    arrays = {(m, enc, cond, arm): np.full((12, 12), np.nan, dtype=np.float64)
              for m in METRICS for enc in C.ENCODER_IDS for cond in CONDITIONS for arm in ARMS}
    part_names = sorted(binding["participant_aliases_sorted"])
    part_idx = {p: i for i, p in enumerate(part_names)}
    n_states = 0; executed_total = 0; resumed_total = 0
    for res_enc in results:
        enc = res_enc["encoder_id"]
        executed_total += res_enc["executed"]; resumed_total += res_enc["resumed"]
        for st in res_enc["states"]:
            cond = st["condition"]; u = st["universe"]; d = st["draw"]
            for arm in ARMS:
                pm = st["arm_part_metrics"][arm]
                if sorted(pm) != sorted(binding["universes"][str(u)]["held_participants"]):
                    raise RuntimeError("held participant metrics mismatch")
                for pa, md in pm.items():
                    pi = part_idx[pa]
                    for m in METRICS:
                        if np.isfinite(arrays[(m, enc, cond, arm)][d, pi]):
                            raise RuntimeError("duplicate participant/draw fill")
                        arrays[(m, enc, cond, arm)][d, pi] = md[m]
            n_states += 1
    if n_states != 1440:
        raise RuntimeError(f"expected 1440 states, got {n_states}")
    for key, arr in arrays.items():
        if not np.isfinite(arr).all():
            raise RuntimeError(f"incomplete condition array {key}")
    # Existing E4 private condition arrays (pretrained F1/F2 and C1/C2) for J/interactions.
    v = os.environ.get("ICME_INTERNAL_PRIVATE_ROOT")
    if not v:
        raise RuntimeError("ICME_INTERNAL_PRIVATE_ROOT required")
    e4arr = np.load(Path(v).resolve() / "e4/e4_condition_arrays_private.npz", allow_pickle=False)

    def cond_part_vals(metric, enc_or_variant, cond, arm):
        if enc_or_variant in C.ENCODER_IDS:
            return arrays[(metric, enc_or_variant, cond, arm)].mean(axis=0)
        return np.asarray(e4arr[f"{metric}|{cond}|{enc_or_variant}|{arm}"], dtype=np.float64).mean(axis=0)

    rows = []
    def add_row(**kw):
        base = {k: None for k in CSV_FIELDS}
        base.update(kw)
        rows.append(base)
    # encoder condition absolute metrics
    for enc in C.ENCODER_IDS:
        arch = enc.split("_")[0]; seed = int(enc.split("seed")[1])
        for cond in CONDITIONS:
            for arm in ARMS:
                for metric in METRICS:
                    s = _summary(cond_part_vals(metric, enc, cond, arm))
                    add_row(record_type="encoder_condition", encoder_id=enc, architecture=arch, seed=seed,
                            condition=cond, metric=metric, arm=arm, **s,
                            notes="existing P6-C random encoder; independent seed retained")
    # encoder gains NMSE
    for enc in C.ENCODER_IDS:
        arch = enc.split("_")[0]; seed = int(enc.split("seed")[1])
        for gname, c1, c2 in GAINS:
            for arm in ARMS:
                vals = cond_part_vals("common_reference_nmse", enc, c1, arm) - cond_part_vals("common_reference_nmse", enc, c2, arm)
                s = _summary(vals)
                add_row(record_type="encoder_gain", encoder_id=enc, architecture=arch, seed=seed,
                        gain_name=gname, metric="common_reference_nmse", arm=arm, **s,
                        notes=f"gain={c1}-{c2} NMSE; positive means {c2} lower NMSE")
    # seed-mean absolute metrics (average seeds within participant first) + initialization variability
    for arch in C.ARCHS:
        encs = [e for e in C.ENCODER_IDS if e.startswith(arch + "_")]
        for cond in CONDITIONS:
            for arm in ARMS:
                for metric in METRICS:
                    seed_part = np.stack([cond_part_vals(metric, e, cond, arm) for e in encs], axis=0)  # 5 x 12
                    mean_part = seed_part.mean(axis=0)
                    s = _summary(mean_part)
                    seed_means = [float(cond_part_vals(metric, e, cond, arm).mean()) for e in encs]
                    add_row(record_type="seed_mean_condition", architecture=arch, condition=cond, metric=metric, arm=arm,
                            n_seeds=5, **s,
                            seed_means_json=json.dumps(seed_means),
                            seed_mean_sd=float(np.std(seed_means, ddof=1)),
                            seed_mean_range=float(max(seed_means) - min(seed_means)),
                            notes="seeds averaged within participant first; all five seeds retained in encoder rows and seed_means_json")
    # seed-mean gains
    for arch in C.ARCHS:
        encs = [e for e in C.ENCODER_IDS if e.startswith(arch + "_")]
        for gname, c1, c2 in GAINS:
            for arm in ARMS:
                seed_part = np.stack([cond_part_vals("common_reference_nmse", e, c1, arm) - cond_part_vals("common_reference_nmse", e, c2, arm) for e in encs], axis=0)
                s = _summary(seed_part.mean(axis=0))
                seed_means = [float((cond_part_vals("common_reference_nmse", e, c1, arm) - cond_part_vals("common_reference_nmse", e, c2, arm)).mean()) for e in encs]
                add_row(record_type="seed_mean_gain", architecture=arch, gain_name=gname, metric="common_reference_nmse", arm=arm,
                        n_seeds=5, **s,
                        seed_means_json=json.dumps(seed_means),
                        seed_mean_sd=float(np.std(seed_means, ddof=1)),
                        seed_mean_range=float(max(seed_means) - min(seed_means)),
                        notes=f"seed-mean gain={c1}-{c2}; positive means {c2} lower NMSE; seeds averaged within participant first")
    # J = G_pretrained - mean_seed(G_random): primary G is matched-block B-C gain; also report A-B and A-C supplementary
    for arch in C.ARCHS:
        encs = [e for e in C.ENCODER_IDS if e.startswith(arch + "_")]
        pretrained_variant = f"{arch}_ordered"
        for gname, c1, c2 in GAINS:
            for arm in ARMS:
                gp = cond_part_vals("common_reference_nmse", pretrained_variant, c1, arm) - cond_part_vals("common_reference_nmse", pretrained_variant, c2, arm)
                rand_seed = np.stack([cond_part_vals("common_reference_nmse", e, c1, arm) - cond_part_vals("common_reference_nmse", e, c2, arm) for e in encs], axis=0)
                mean_rand = rand_seed.mean(axis=0)
                j_p = gp - mean_rand
                s = _summary(j_p)
                j_seed_means = []
                for idx_s, e in enumerate(encs):
                    j_seed_p = gp - rand_seed[idx_s]
                    js = _summary(j_seed_p)
                    j_seed_means.append(js["mean"])
                    add_row(record_type="J_seed", encoder_id=e, architecture=arch, seed=int(e.split("seed")[1]),
                            gain_name=gname, metric="common_reference_nmse", arm=arm, **js,
                            notes="J_seed=G_pretrained-G_random_seed on same gain; positive means pretrained G larger")
                add_row(record_type="J_mean_seed", architecture=arch, gain_name=gname, metric="common_reference_nmse",
                        arm=arm, n_seeds=5, **s,
                        seed_means_json=json.dumps(j_seed_means),
                        seed_mean_sd=float(np.std(j_seed_means, ddof=1)),
                        seed_mean_range=float(max(j_seed_means) - min(j_seed_means)),
                        notes="J=G_pretrained-mean_seed(G_random); seeds averaged within participant first; B-C is primary E4 matched-block gain; A-B/A-C supplementary")
    # Random vs C1 and C2 interactions (matched-block B-C gain by default)
    for ref in ("C1_ordered", "C2_ordered"):
        ref_lab = "C1" if ref.startswith("C1") else "C2"
        for arm in ARMS:
            gref = cond_part_vals("common_reference_nmse", ref, "B", arm) - cond_part_vals("common_reference_nmse", ref, "C", arm)
            for enc in C.ENCODER_IDS:
                arch = enc.split("_")[0]; seed = int(enc.split("seed")[1])
                gr = cond_part_vals("common_reference_nmse", enc, "B", arm) - cond_part_vals("common_reference_nmse", enc, "C", arm)
                s = _summary(gr - gref)
                add_row(record_type="random_vs_ref_seed", encoder_id=enc, architecture=arch, seed=seed,
                        gain_name="B-C", metric="common_reference_nmse", comparison_reference=ref_lab,
                        arm=arm, **s,
                        notes=f"I_random_vs_{ref_lab}=G_BC_random-G_BC_{ref_lab}; negative means smaller matched-block gain than reference")
            for arch in C.ARCHS:
                encs = [e for e in C.ENCODER_IDS if e.startswith(arch + "_")]
                seed_part = []
                seed_means = []
                for e in encs:
                    gr = cond_part_vals("common_reference_nmse", e, "B", arm) - cond_part_vals("common_reference_nmse", e, "C", arm)
                    inter = gr - gref
                    seed_part.append(inter)
                    seed_means.append(float(inter.mean()))
                s = _summary(np.stack(seed_part, axis=0).mean(axis=0))
                add_row(record_type="random_vs_ref_mean_seed", architecture=arch, gain_name="B-C",
                        metric="common_reference_nmse", comparison_reference=ref_lab, arm=arm,
                        n_seeds=5, **s,
                        seed_means_json=json.dumps(seed_means),
                        seed_mean_sd=float(np.std(seed_means, ddof=1)),
                        seed_mean_range=float(max(seed_means) - min(seed_means)),
                        notes="seeds averaged within participant first; initialization variability retained")
    with (HERE / "E4_RANDOM_CONTROL_RESULTS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in CSV_FIELDS})
    # Private condition arrays
    flat = {f"{m}|{enc}|{cond}|{arm}": arrays[(m, enc, cond, arm)]
            for m in METRICS for enc in C.ENCODER_IDS for cond in CONDITIONS for arm in ARMS}
    priv_npz = priv / "e4_random" / "e4_random_condition_arrays_private.npz"
    np.savez_compressed(priv_npz, **flat)
    os.chmod(priv_npz, 0o600)
    # Public results JSON concise metadata + summary tables counts
    priv_bytes = sum(p.stat().st_size for p in (priv / "e4_random").rglob("*") if p.is_file())
    ru_self = resource.getrusage(resource.RUSAGE_SELF)
    ru_child = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = float(ru_self.ru_utime + ru_self.ru_stime + ru_child.ru_utime + ru_child.ru_stime)
    rss = int(max(ru_self.ru_maxrss, ru_child.ru_maxrss))
    wall = float(time.time() - t0)
    results_json = {
        "schema": "icme-r6-e4-random-results-v1",
        "stage": "ICME-R6",
        "task": "R6.6",
        "status": "R6_6_PRODUCTION_COMPLETE_PENDING_INDEPENDENT_REPLAY",
        "public_safe_results": True,
        "config_sha256": C.e4.sha256_file(HERE / "R6_E4_RANDOM_FROZEN_CONFIG.json"),
        "r6_manifest_sha256": C.e4.sha256_file(man_path),
        "e4_public_manifest_sha256": C.E4_PUBLIC_MANIFEST_SHA256,
        "counts": {"encoders": 10, "fit_states": n_states, "arm_configurations": n_states * 2,
                   "seeds_per_architecture": 5, "fits_executed_this_invocation": executed_total,
                   "records_resumed": resumed_total, "bootstrap_seed": SEED, "bootstrap_resamples": N_RESAMPLES},
        "cache_verification": {k: cache_summary[k] for k in ("scans", "encoders", "files", "bytes", "architectures", "seeds")},
        "outputs": {"results_csv": "E4_RANDOM_CONTROL_RESULTS.csv", "rows": len(rows)},
        "limitations": [
            "Exploratory discovery-cohort matched-random extension; no new feature extraction/random init; seeds are repeated initialization controls, not participants.",
            "J and interactions use matched-block B-C gain as primary E4 G; A-B/A-C J supplementary; no equivalence-from-small-point-estimate claim.",
            "Shared training cores, overlapping outer-fold universes, participant subset/block dependence and full-record preprocessing dependence from E4 apply.",
        ],
    }
    C.e4.write_json(HERE / "R6_E4_RANDOM_RESULTS.json", results_json)
    receipt = {
        "schema": "icme-r6-e4-random-execution-receipt-v1",
        "decision": "R6_6_PRODUCTION_COMPLETE_PENDING_INDEPENDENT_REPLAY",
        "counts": results_json["counts"],
        "qualification_gate_verified": True,
        "runtime": {"wall_seconds": wall, "process_cpu_seconds": cpu_s, "max_rss_kb": rss,
                    "workers": workers, "private_e4_random_apparent_bytes": priv_bytes},
        "public_outputs": ["E4_RANDOM_CONTROL_RESULTS.csv", "R6_E4_RANDOM_RESULTS.json"],
    }
    C.e4.write_json(HERE / "R6_E4_RANDOM_EXECUTION_RECEIPT.json", receipt)
    print(json.dumps({"decision": receipt["decision"], "states": n_states, "executed": executed_total,
                      "resumed": resumed_total, "rows": len(rows), "wall_seconds": wall,
                      "cpu_seconds": cpu_s, "private_bytes": priv_bytes}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
