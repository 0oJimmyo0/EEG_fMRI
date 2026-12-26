#!/usr/bin/env python3
"""PB-ASY1 independent verification without production recurrence/model/metric imports."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import math
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import indep_core_pbasy1 as ic  # noqa: E402

REGIMES = ic.REGIMES
SEEDS = ic.SEEDS
ARMS = list(range(1, 8))
METRICS_PERF = ["macro_f1_19", "ce", "accuracy", "transition_f1"]
BENCH_MAP = {"latency_mean_ms": "mean_ms", "latency_p50_ms": "p50_ms", "latency_p95_ms": "p95_ms",
             "latency_p99_ms": "p99_ms", "throughput_updates_per_sec": "throughput_updates_per_sec",
             "peak_cuda_allocated_bytes": "peak_cuda_allocated_bytes", "parameter_bytes": "parameter_bytes",
             "host_feature_bytes_per_update": "host_feature_bytes_per_update"}
METRICS = METRICS_PERF + list(BENCH_MAP.keys()) + ["replay_speedup_over_method5"]


def tol_close(a, b, atol=1e-5, rtol=1e-4):
    x = np.asarray(a, dtype=np.float64); y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        return {"shape_match": False, "max_abs": float("inf"), "violations": int(x.size + y.size)}
    d = np.abs(x - y); t = atol + rtol * np.abs(y)
    return {"shape_match": True, "max_abs": float(d.max()) if d.size else 0.0,
            "violations": int(np.count_nonzero(d > t))}


def plain_close(a, b, atol=1e-10):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= atol + 1e-12 * abs(float(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    t0 = time.time()
    checks = []; failures = []; max_errors = {}
    def recmax(k, v):
        max_errors[k] = max(max_errors.get(k, 0.0), float(v))
    def check(name, ok, detail=""):
        checks.append({"name": name, "passed": bool(ok), "detail": str(detail)})
        if not ok:
            failures.append(f"{name}: {detail}")
        return bool(ok)
    check("protocol_sha256", ic.sha256_file(ic.PROTOCOL_PATH) == ic.PROTOCOL_SHA, ic.PROTOCOL_SHA)
    # ---- 1. Checkpoint metadata/split/recipe verification.
    ck_ok = True
    ck_detail = []
    n_ck = 0
    param_counts = {}
    for method in range(1, 6):
        param_counts[method] = ic.own_model_param_count(method)
        for r in range(4):
            eval_ids = set(ic.GROUPS[f"G{r}"]); fit_ids = set(ic.GROUPS[f"G{(r+1)%4}"])
            train_ids = sorted(set(ic.GROUPS[f"G{j}"]) for j in [0])  # placeholder
            all_train = sorted([x for g in (f"G{(r+2)%4}", f"G{(r+3)%4}") for x in ic.GROUPS[g]], key=ic.pnum)
            for seed in SEEDS:
                p = os.path.join(ic.PRIVATE, "checkpoints", f"method{method}_rotation{r}_seed{seed}.pt")
                mp = p.replace(".pt", "_meta.json")
                n_ck += 1
                if not (os.path.isfile(p) and os.path.isfile(mp)):
                    ck_ok = False; ck_detail.append(f"missing {p}"); continue
                meta = json.load(open(mp, encoding="utf-8"))
                if meta.get("protocol_sha256") != ic.PROTOCOL_SHA: ck_ok = False
                if int(meta.get("method", -1)) != method or int(meta.get("rotation", -1)) != r or int(meta.get("seed", -1)) != seed: ck_ok = False
                if int(meta.get("epochs", -1)) != 20 or int(meta.get("seed", -1)) != seed: ck_ok = False
                if sorted(meta.get("backbone_train_participants", []), key=ic.pnum) != all_train: ck_ok = False
                if set(meta.get("backbone_train_participants", [])) & (eval_ids | fit_ids): ck_ok = False
                exp_updates = 20 * sum(int(math.ceil(ic.EXPECTED_T[ic.pnum(x)] / 128.0)) for x in all_train)
                if int(meta.get("updates", -1)) != exp_updates: ck_ok = False
                if int(meta.get("parameter_count", -1)) != param_counts[method]: ck_ok = False
                if meta.get("checkpoint_sha256") != ic.sha256_file(p): ck_ok = False
                if len(meta.get("epoch_losses", [])) != 20 or not all(math.isfinite(x) for x in meta.get("epoch_losses", [])): ck_ok = False
    check("training_checkpoints_100_recipe_split_hashes", ck_ok and n_ck == 100, ck_detail[:3] or f"n={n_ck}")
    # ---- 2. Load eval docs and verify ledgers/metrics from stored logits.
    evals = {}
    ledger_ok = True; metric_ok = True; metric_max = 0.0; logit_sha_ok = True
    n_eval_rows = 0
    for r in range(4):
        for seed in SEEDS:
            for reg in REGIMES:
                d = os.path.join(ic.PRIVATE, "eval", f"rotation{r}", f"seed{seed}")
                jp = os.path.join(d, f"regime_{reg}.json")
                if not os.path.isfile(jp):
                    ledger_ok = False; metric_ok = False; continue
                doc = json.load(open(jp, encoding="utf-8"))
                evals[(r, seed, reg)] = doc
                npz_path = os.path.join(d, f"logits_{reg}.npz")
                if not os.path.isfile(npz_path) or doc.get("logits_sha256") != ic.sha256_file(npz_path):
                    logit_sha_ok = False
                z = np.load(npz_path, allow_pickle=False)
                for p in doc["evaluation_participants"]:
                    T = int(ic.EXPECTED_T[ic.pnum(p)])
                    delays = ic.own_trace(reg, r, p, T)
                    tsha = ic.own_trace_sha(delays)
                    sched = ic.own_schedule(delays)
                    n_arr = int(sched["n_arrivals"])
                    counts = np.zeros(T, dtype=np.int64)
                    if len(sched["arrivals"]):
                        np.add.at(counts, sched["arrivals"], 1)
                    csha = __import__("hashlib").sha256(counts.tobytes()).hexdigest()
                    led = doc["arrival_ledgers"][p]
                    if led.get("trace_sha256") != tsha or int(led.get("T")) != T: ledger_ok = False
                    if not led.get("availability_equal_methods_3_to_7", False): ledger_ok = False
                    if not led.get("counts_equal_methods_3_to_6", False): ledger_ok = False
                    for m in range(1, 8):
                        la = led["arms"][str(m)]
                        if m == 1:
                            if not (la.get("n_arrivals") == 0 and la.get("visual_rows_read") == 0): ledger_ok = False
                        elif m == 2:
                            if not (la.get("n_arrivals") == T and la.get("visual_rows_read") == T): ledger_ok = False
                        else:
                            if int(la.get("n_arrivals", -1)) != n_arr: ledger_ok = False
                            if int(la.get("visual_rows_read", -1)) != n_arr: ledger_ok = False
                            if int(la.get("n_never_arrived", -1)) != T - n_arr: ledger_ok = False
                            if la.get("trace_sha256") != tsha: ledger_ok = False
                            if la.get("counts_by_row_sha256") != csha: ledger_ok = False
                    labels = ic.own_labels(p, T)
                    for m in range(1, 8):
                        key = f"m{m}_{p}"
                        if key not in z.files:
                            metric_ok = False; continue
                        lg = z[key]
                        calc = ic.own_metrics(lg, labels)
                        stored = doc["per_participant"][p][str(m)]
                        for mk in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18", "transition_f1"):
                            got = calc.get(mk); exp = stored.get(mk)
                            if got is None or exp is None:
                                if got != exp: metric_ok = False
                            else:
                                dm = abs(float(got) - float(exp)); metric_max = max(metric_max, dm)
                                if dm > 1e-10: metric_ok = False
                        n_eval_rows += 1
                del z
    recmax("stored_logit_metric_reconstruction_max_abs", metric_max)
    check("logit_npz_sha256_140", logit_sha_ok, "all 140 configs")
    check("arrival_ledgers_traces_availability_counts", ledger_ok, "all 140 configs/participants/arms")
    check("stored_logit_metric_reconstruction_1e-10", metric_ok, f"max={metric_max:.3e}")

    # ---- 3. Representative full trajectories independent reconstruction + state/corruption.
    rep_ok = True; rep_max = 0.0; parity_ok = True; parity_max = 0.0; corr_ok = True
    corruption_max = 0.0
    rep_count = 0
    model_cache = {}
    for r in range(4):
        eval_ids = sorted(ic.GROUPS[f"G{r}"], key=ic.pnum)
        rep = eval_ids[0]
        inert_cpu, vis_cpu, labels_np, T = ic.own_load_features(r, rep)
        for seed in SEEDS:
            key_models = (r, seed)
            if key_models not in model_cache:
                models = {}
                for m in range(1, 6):
                    mod, _ = ic.own_build_load(m, r, seed, device)
                    models[m] = mod
                model_cache[key_models] = models
                if len(model_cache) > 2:
                    # free oldest GPU model set
                    old = next(iter(model_cache))
                    if old != key_models:
                        del model_cache[old]; torch.cuda.empty_cache()
            models = model_cache[key_models]
            for reg in REGIMES:
                doc = evals[(r, seed, reg)]
                npz_path = os.path.join(ic.PRIVATE, "eval", f"rotation{r}", f"seed{seed}", f"logits_{reg}.npz")
                z = np.load(npz_path, allow_pickle=False)
                delays = ic.own_trace(reg, r, rep, T)
                sched = ic.own_schedule(delays)
                base_logits = {}
                for method in ARMS:
                    lg, led = ic.own_infer(method, models, inert_cpu, vis_cpu, delays, device)
                    own_np = lg.detach().cpu().numpy().astype(np.float64)
                    stored_np = np.asarray(z[f"m{method}_{rep}"], dtype=np.float64)
                    res = tol_close(own_np, stored_np, 1e-5, 1e-4)
                    rep_max = max(rep_max, res["max_abs"])
                    if not res["shape_match"] or res["violations"] > 0:
                        rep_ok = False
                    base_logits[method] = lg
                    # ledger exact counts from own infer
                    if method == 1:
                        if not (led["n_arrivals"] == 0 and led["visual_rows_read"] == 0): parity_ok = False
                    elif method == 2:
                        if not (led["n_arrivals"] == T and led["visual_rows_read"] == T): parity_ok = False
                    else:
                        if not (led["n_arrivals"] == int(sched["n_arrivals"]) and led["visual_rows_read"] == int(sched["n_arrivals"])):
                            parity_ok = False
                # method5 vs method7 equivalence independent
                d57 = tol_close(base_logits[7].detach().cpu().numpy(), base_logits[5].detach().cpu().numpy(), 1e-5, 1e-4)
                parity_max = max(parity_max, d57["max_abs"])
                if d57["violations"] > 0: parity_ok = False
                recmax("independent_rep_logits_max_abs", rep_max)
                recmax("independent_m5_vs_m7_max_abs", parity_max)
                # corruption invariance at tcut = T//2 for methods 1/2/3/5/6/7
                tcut = T // 2
                inert_c = inert_cpu.clone(); inert_c[tcut + 1:] += 1e4
                arrival_map = {int(o): int(a) for o, a in zip(sched["origins"], sched["arrivals"])}
                vis_c = vis_cpu.clone()
                vc_np = vis_c.numpy(); mask_pending = np.array([arrival_map.get(s, T + 1) > tcut for s in range(T)])
                vc_np[mask_pending] += 7777.0; vis_c = torch.as_tensor(vc_np)
                for method in (1, 2, 3, 5, 6, 7):
                    lg_i, _ = ic.own_infer(method, models, inert_c, vis_cpu, delays, device)
                    dm = float(torch.max(torch.abs(lg_i[:tcut + 1] - base_logits[method][:tcut + 1])).item())
                    corruption_max = max(corruption_max, dm)
                    if dm > 1e-5: corr_ok = False
                    if method in (3, 5, 6, 7):
                        lg_v, _ = ic.own_infer(method, models, inert_cpu, vis_c, delays, device)
                        dm2 = float(torch.max(torch.abs(lg_v[:tcut + 1] - base_logits[method][:tcut + 1])).item())
                        corruption_max = max(corruption_max, dm2)
                        if dm2 > 1e-5: corr_ok = False
                rep_count += 1
                del z
                if rep_count % 20 == 0:
                    print(f"ASY1_CHECK_REP {rep_count}/140 rep_max={rep_max:.2e} corr_max={corruption_max:.2e}", flush=True)
                # free stored tensors
                del base_logits
        torch.cuda.empty_cache()
    recmax("independent_corruption_invariance_max_abs", corruption_max)
    check("representative_full_trajectories_140x7", rep_ok and rep_count == 140, f"count={rep_count} max_abs={rep_max:.3e}")
    check("independent_arrival_ledger_counts_and_m5_m7_parity", parity_ok, f"max_abs={parity_max:.3e}")
    check("no_leakage_corruption_invariance", corr_ok, f"max_abs={corruption_max:.3e}")

    # ---- 4. Benchmark reconstruction.
    bench_ok = True; bench_max = 0.0; bench_details = []
    for r in range(4):
        for seed in SEEDS:
            bp = os.path.join(ic.PRIVATE, "benchmark", f"rotation{r}", f"seed{seed}", "benchmark.json")
            sp = os.path.join(ic.PRIVATE, "benchmark", f"rotation{r}", f"seed{seed}", "latency_samples.npz")
            if not (os.path.isfile(bp) and os.path.isfile(sp)):
                bench_ok = False; continue
            bd = json.load(open(bp, encoding="utf-8"))
            z = np.load(sp, allow_pickle=False)
            for reg in REGIMES:
                for m in range(1, 7):
                    key = f"{reg}__m{m}"
                    if key not in z.files:
                        bench_ok = False; continue
                    lat = np.asarray(z[key], dtype=np.float64)
                    bm = bd["methods"][reg][str(m)]
                    got = {"mean_ms": float(np.mean(lat) * 1000.0),
                           "p50_ms": float(np.percentile(lat * 1000.0, 50, method="linear")),
                           "p95_ms": float(np.percentile(lat * 1000.0, 95, method="linear")),
                           "p99_ms": float(np.percentile(lat * 1000.0, 99, method="linear")),
                           "throughput_updates_per_sec": float(1024.0 / np.sum(lat))}
                    for k, v in got.items():
                        if not plain_close(v, bm.get(k), 1e-10):
                            bench_ok = False
                            if len(bench_details) < 5: bench_details.append((r, seed, reg, m, k, v, bm.get(k)))
                        bench_max = max(bench_max, abs(v - float(bm.get(k, 0.0))))
                    if len(lat) != 1024: bench_ok = False
                # replay speedup recompute from stored samples
                rs = bd["replay_speedup"][reg]
                online = np.asarray(z[f"{reg}__m5"], dtype=np.float64)[:64]
                repl = np.asarray(z[f"{reg}__replay_latency"], dtype=np.float64)
                if len(repl) != 64: bench_ok = False
                om = float(np.mean(online) * 1000.0); rm = float(np.mean(repl) * 1000.0)
                for k, v in (("online_method5_mean_ms", om), ("literal_replay_mean_ms", rm),
                             ("speedup_replay_over_online", rm / max(om, 1e-12))):
                    if not plain_close(v, rs.get(k), 1e-10):
                        bench_ok = False; bench_max = max(bench_max, abs(v - rs.get(k, 0.0)))
    recmax("benchmark_reconstruction_max_abs", bench_max)
    check("benchmark_quantiles_throughput_replay_recompute_1e-10", bench_ok, bench_details or f"max={bench_max:.3e}")

    # ---- 5. Public aggregate reconstruction (arm summaries + pairwise).
    pub = json.load(open(os.path.join(ic.PUBLIC, "pbasy1", "CMJ_PBASY1_RESULTS.json"), encoding="utf-8"))
    idx = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42]))).integers(0, 17, size=(10000, 17))
    parts = sorted([f"sbj_{i}" for i in range(1, 18)], key=ic.pnum)
    agg_ok = True; agg_max = 0.0; agg_bad = []
    # recompute participant values from private docs similar to aggregation
    for reg in REGIMES:
        raw = {m: {p: {mk: [] for mk in METRICS} for p in parts} for m in ARMS}
        for r in range(4):
            eval_ids = ic.GROUPS[f"G{r}"]
            for seed in SEEDS:
                doc = evals[(r, seed, reg)]
                for p in eval_ids:
                    pd = doc["per_participant"][p]
                    for m in ARMS:
                        md = pd[str(m)]
                        for mk in METRICS_PERF:
                            raw[m][p][mk].append(None if md.get(mk) is None else float(md[mk]))
                bd = json.load(open(os.path.join(ic.PRIVATE, "benchmark", f"rotation{r}", f"seed{seed}", "benchmark.json"), encoding="utf-8"))
                for m in range(1, 7):
                    bm = bd["methods"][reg][str(m)]
                    for mk, bk in BENCH_MAP.items():
                        for p in eval_ids: raw[m][p][mk].append(float(bm[bk]))
                rs = bd["replay_speedup"][reg]
                sp = float(rs["speedup_replay_over_online"])
                for p in eval_ids:
                    raw[5][p]["replay_speedup_over_method5"].append(sp)
                    raw[7][p]["replay_speedup_over_method5"].append(sp)
                    raw[7][p]["latency_mean_ms"].append(float(rs["literal_replay_mean_ms"]))
                    for mk in ("latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "throughput_updates_per_sec",
                               "peak_cuda_allocated_bytes", "parameter_bytes", "host_feature_bytes_per_update"):
                        raw[7][p][mk].append(None)
        pvals = {}
        for m in ARMS:
            pvals[m] = {}
            for p in parts:
                pvals[m][p] = {}
                for mk in METRICS:
                    vs = [x for x in raw[m][p][mk] if x is not None]
                    pvals[m][p][mk] = float(np.mean(vs)) if vs else None
        pubreg = pub["regime_results"][reg]
        # arm summaries
        for m in ARMS:
            for mk in METRICS:
                vals = [pvals[m][p][mk] for p in parts]
                defs = [v for v in vals if v is not None]
                if not defs: continue
                st = pubreg["arms"][str(m)]["metrics"].get(mk)
                if st is None: agg_ok = False; continue
                got = float(np.mean(defs))
                if not plain_close(got, st["mean"]):
                    agg_ok = False
                    if len(agg_bad) < 5: agg_bad.append(("mean", reg, m, mk, got, st["mean"]))
                agg_max = max(agg_max, abs(got - float(st["mean"])))
                if len(defs) == 17:
                    lo = float(np.percentile(np.asarray(defs)[idx].mean(axis=1), 2.5, method="linear"))
                    hi = float(np.percentile(np.asarray(defs)[idx].mean(axis=1), 97.5, method="linear"))
                    for g, e in ((lo, st.get("ci95_low")), (hi, st.get("ci95_high"))):
                        if e is None or not plain_close(g, e):
                            agg_ok = False
                        if e is not None: agg_max = max(agg_max, abs(g - float(e)))
        # pairwise contrasts all pairs
        pw = pubreg["pairwise_contrasts"]
        for i, a in enumerate(ARMS):
            for b in ARMS[i+1:]:
                key = f"{a}_vs_{b}"
                pdoc = pw.get(key)
                if pdoc is None: continue
                for mk in METRICS:
                    va = [pvals[a][p][mk] for p in parts]; vb = [pvals[b][p][mk] for p in parts]
                    diffs = [x - y for x, y in zip(va, vb) if x is not None and y is not None]
                    if not diffs: continue
                    st = pdoc.get(mk)
                    if st is None:
                        agg_ok = False; continue
                    dv = np.asarray(diffs, dtype=np.float64)
                    for g, e in ((float(np.mean(dv)), st.get("mean_difference")),
                                 (int(np.count_nonzero(dv > 0)), st.get("positive_count"))):
                        if e is None or not plain_close(g, e):
                            agg_ok = False
                            if len(agg_bad) < 5: agg_bad.append(("pair", reg, key, mk, g, e))
                        if e is not None: agg_max = max(agg_max, abs(g - float(e)))
                    if len(diffs) == 17:
                        lo = float(np.percentile(dv[idx].mean(axis=1), 2.5, method="linear"))
                        hi = float(np.percentile(dv[idx].mean(axis=1), 97.5, method="linear"))
                        for g, e in ((lo, st.get("ci95_low")), (hi, st.get("ci95_high"))):
                            if e is None or not plain_close(g, e):
                                agg_ok = False
                            if e is not None: agg_max = max(agg_max, abs(g - float(e)))
    recmax("public_aggregate_reconstruction_max_abs", agg_max)
    check("public_L1B_all_arm_pairwise_aggregate_1e-10", agg_ok, agg_bad or f"max={agg_max:.3e}")
    # public privacy
    pubtext = open(os.path.join(ic.PUBLIC, "PB_ASY0_PB_ASY1_RESULTS.json"), encoding="utf-8").read()
    check("public_results_no_participant_ids", "sbj_" not in pubtext, "no sbj_ tokens")
    # precheck receipt existence
    pre = os.path.join(ic.PUBLIC, "pbasy1", "CMJ_PBASY1_PRECHECK_RECEIPT.json")
    check("training_precheck_receipt_present", os.path.isfile(pre), pre)
    elapsed = time.time() - t0
    passed = sum(1 for c in checks if c["passed"])
    receipt = {
        "schema": "cmj-pbasy1-independent-verification-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": ic.PROTOCOL_SHA,
        "checker_imports_production": False,
        "status": "VERIFIED" if not failures else "FAILED",
        "checks_total": len(checks), "checks_passed": passed, "failure_count": len(failures),
        "failures": failures,
        "max_errors": max_errors,
        "coverage": {"representative_trajectories": rep_count,
                     "arms": 7, "regimes": len(REGIMES), "seeds": len(SEEDS), "rotations": 4,
                     "eval_metric_reconstructions": n_eval_rows,
                     "checkpoint_count": n_ck},
        "elapsed_seconds": elapsed, "device": str(device),
    }
    out = os.path.join(ic.PUBLIC, "pbasy1", "CMJ_PBASY1_INDEPENDENT_VERIFICATION_RECEIPT.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(receipt, open(out, "w"), indent=2)
    priv_dir = os.path.join(ic.PRIVATE, "verification")
    os.makedirs(priv_dir, exist_ok=True)
    json.dump({"checks": checks, "max_errors": max_errors, "failures": failures}, open(os.path.join(priv_dir, "pbasy1_checker_details.json"), "w"), indent=2)
    print(json.dumps({"status": receipt["status"], "checks_passed": passed, "checks_total": len(checks),
                      "failure_count": len(failures), "elapsed_seconds": elapsed,
                      "max_errors": max_errors, "failures_preview": failures[:5]}, indent=2))
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
