#!/usr/bin/env python3
"""PB-N6C independent artifact verification (no production policy/target/metric imports)."""
from __future__ import annotations
import hashlib, json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn6"
ANNOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3a/annotations/60fps/wear_split_1.json"
EXPECTED_T = {1: 5554, 2: 7126, 3: 8340, 4: 6381, 5: 4299, 6: 5005, 7: 5704, 8: 4988, 9: 4330,
              10: 7968, 11: 4442, 12: 6538, 13: 7954, 14: 6400, 15: 5204, 16: 7018, 17: 6180}
GROUPS = {0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"], 1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
          2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"], 3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"]}
ROTS = [0, 1, 2, 3]; SEEDS = [2027, 2028, 2029]; KS = [5, 10]; ARMS = ["C1", "C2", "C3"]
ATOL = 1e-10


def labels_for(participant, T):
    raw = json.load(open(ANNOT))
    entry = raw["database"][participant]
    intervals = [(float(a["segment"][0]), float(a["segment"][1]), int(a["label_id"]) + 1) for a in entry["annotations"]]
    lab = np.zeros(T, dtype=np.int64)
    for i in range(T):
        mid = 0.5 * i + 0.5
        for s, e, c in intervals:
            if s <= mid < e:
                lab[i] = c; break
    return lab


def indep_metrics(logits, labels):
    x = np.asarray(logits, dtype=np.float64); y = np.asarray(labels, dtype=np.int64)
    m = x.max(axis=1, keepdims=True); sh = x - m
    logp = sh - np.log(np.exp(sh).sum(axis=1, keepdims=True))
    ce = float(-np.mean(logp[np.arange(y.size), y]))
    pred = np.argmax(x, axis=1)
    acc = float(np.mean(pred == y))
    cm = np.zeros((19, 19), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    def macro(ids):
        vals = []
        for c in ids:
            tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
            den = 2 * tp + fp + fn
            vals.append(2 * tp / den if den > 0 else 0.0)
        return float(np.mean(vals))
    return {"ce": ce, "accuracy": acc, "macro_f1_19": macro(range(19)),
            "foreground_macro_f1_18": macro(range(1, 19)), "n_rows": int(y.size)}


def main():
    t0 = time.time()
    failures = []; max_metric_err = 0.0
    receipts = {}
    for r in ROTS:
        for s in SEEDS:
            fp = os.path.join(PRIV, "receipts", f"N6C_rotation{r}_seed{s}.json")
            if not os.path.isfile(fp):
                failures.append(f"missing receipt {r}/{s}"); continue
            receipts[(r, s)] = json.load(open(fp))
    for r in ROTS:
        for s in SEEDS:
            if (r, s) not in receipts: continue
            rec = receipts[(r, s)]
            fit_ids = sorted(GROUPS[(r + 1) % 4], key=lambda x: int(x.split("_")[1]))
            eval_ids = sorted(GROUPS[r], key=lambda x: int(x.split("_")[1]))
            fit_pnums = [int(x.split("_")[1]) for x in fit_ids]
            for K in KS:
                b = rec["budgets"][str(K)]
                if b["policy_fit_participants"] != fit_ids or b["evaluation_participants"] != eval_ids:
                    failures.append(f"participant sets mismatch {r}/{s}/{K}")
                labels_cache = {}
                for arm in ARMS:
                    ar = b["arm_results"].get(arm)
                    if ar is None: failures.append(f"missing arm {arm} {r}/{s}/{K}"); continue
                    bundle_path = ar["bundle_path"]
                    if not os.path.isfile(bundle_path) or hashlib.sha256(open(bundle_path, "rb").read()).hexdigest() != ar["bundle_sha256"]:
                        failures.append(f"bundle hash mismatch {arm} {r}/{s}/{K}")
                    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
                    if len(bundle["final_models"]) != K - 1:
                        failures.append(f"final model count {arm} {r}/{s}/{K}")
                    for t, m in enumerate(bundle["final_models"]):
                        if int(m["meta"]["t"]) != t:
                            failures.append(f"final model time metadata {arm} {r}/{s}/{K}/{t}")
                        if m["output_dim"] != (K - 1 - t if arm == "C1" else 1):
                            failures.append(f"output dim mismatch {arm} {r}/{s}/{K}/{t}")
                    if arm in ("C2", "C3"):
                        fm = bundle["fold_membership"]
                        if sorted(fm.keys()) != fit_pnums:
                            failures.append(f"fold keys mismatch {arm} {r}/{s}/{K}")
                        for pn in fit_pnums:
                            ax = [x for x in fit_pnums if x != pn]
                            if sorted(fm[pn]["aux_fit_participant_nums"]) != ax or fm[pn]["held_out_in_aux"]:
                                failures.append(f"fold membership isolation fail {arm} {r}/{s}/{K}/{pn}")
                            if sorted(bundle["aux_models"][pn].keys()) != list(range(K - 1)):
                                failures.append(f"aux model times fail {arm} {r}/{s}/{K}/{pn}")
                            for t in range(K - 1):
                                am = bundle["aux_models"][pn][t]
                                if sorted(am["meta"]["fit_participants"]) != ax or am["meta"]["fold_excluded_participant_num"] != pn:
                                    failures.append(f"aux model meta isolation fail {arm} {r}/{s}/{K}/{pn}/{t}")
                                if am["type"] == "mlp_scalar" and (am["meta"]["aux_key"] != pn or am["model_seed_key"] != [6304, s, r, K, 3, t, pn]):
                                    failures.append(f"aux mlp key fail {arm} {r}/{s}/{K}/{pn}/{t}")
                        if bundle["final_models"][0]["type"] == "mlp_scalar":
                            for t in range(K - 1):
                                m = bundle["final_models"][t]
                                if m["meta"]["aux_key"] != 0 or m["model_seed_key"] != [6304, s, r, K, 3, t, 0]:
                                    failures.append(f"final mlp key fail {arm} {r}/{s}/{K}/{t}")
                        # OOF targets file hash and shape
                        if not os.path.isfile(ar["oof_targets_path"]) or hashlib.sha256(open(ar["oof_targets_path"], "rb").read()).hexdigest() != ar["oof_targets_sha256"]:
                            failures.append(f"oof hash fail {arm} {r}/{s}/{K}")
                        z = np.load(ar["oof_targets_path"])
                        nfit = int(sum((EXPECTED_T[int(p.split("_")[1])] // K) for p in fit_ids))
                        for t in range(K - 1):
                            if z[f"t{t}"].shape != (nfit,) or not np.isfinite(z[f"t{t}"]).all():
                                failures.append(f"oof target shape/finite fail {arm} {r}/{s}/{K}/{t}")
                    for p in eval_ids:
                        pp = ar["per_participant"].get(p)
                        if pp is None: failures.append(f"missing participant {arm} {r}/{s}/{K}/{p}"); continue
                        cl = pp["closed_loop"]; fr = pp["fixed_reference"]
                        T_keep = (EXPECTED_T[int(p.split("_")[1])] // K) * K
                        B = T_keep // K
                        if p not in labels_cache: labels_cache[p] = labels_for(p, EXPECTED_T[int(p.split("_")[1])])[:T_keep]
                        logits = np.load(cl["logits_path"], allow_pickle=False)
                        if logits.shape != (T_keep, 19): failures.append(f"logits shape {arm}/{r}/{s}/{K}/{p}")
                        if hashlib.sha256(open(cl["logits_path"], "rb").read()).hexdigest() != cl["logits_sha256"]:
                            failures.append(f"logits hash {arm}/{r}/{s}/{K}/{p}")
                        m = indep_metrics(logits, labels_cache[p])
                        for k in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18"):
                            err = abs(float(m[k]) - float(cl["metrics"][k]))
                            max_metric_err = max(max_metric_err, err)
                            if err > ATOL: failures.append(f"metric mismatch {arm}/{r}/{s}/{K}/{p}/{k} {err}")
                        if int(m["n_rows"]) != int(cl["metrics"]["n_rows"]):
                            failures.append("n_rows mismatch")
                        actions = np.asarray(cl["actions"], dtype=np.int64)
                        if actions.shape != (B,) or np.any((actions < 0) | (actions >= K)):
                            failures.append(f"actions invalid {arm}/{r}/{s}/{K}/{p}")
                        actions_file = np.load(cl["actions_path"], allow_pickle=False)
                        if not np.array_equal(actions_file, actions):
                            failures.append(f"actions file mismatch {arm}/{r}/{s}/{K}/{p}")
                        counts = np.bincount(actions, minlength=K).astype(np.int64)
                        if counts.tolist() != cl["offset_counts"]:
                            failures.append("offset count mismatch")
                        if not np.allclose(counts.astype(float) / B, cl["offset_distribution"], atol=1e-12):
                            failures.append("offset distribution mismatch")
                        if abs(counts[K - 1] / B - cl["forced_final_fraction"]) > 1e-12:
                            failures.append("forced final mismatch")
                        if cl["visual_count"] != B or cl["n_rows"] != T_keep or cl["metrics"]["n_rows"] != T_keep:
                            failures.append("support count mismatch")
                        sa = cl["sparse_accounting"]
                        if sa["visual_count"] != B or sa["visual_rows_fetched"] != B or sa["visual_feature_bytes_fetched"] != B * 2048 * 4 or not sa["fetch_indices_authorized_exact"] or sa["projection_rows"] != B:
                            failures.append(f"sparse accounting mismatch {arm}/{r}/{s}/{K}/{p}")
                        if fr["visual_count"] != B or fr["n_rows"] != T_keep or sum(fr["offset_counts"]) != B:
                            failures.append(f"fixed ref support mismatch {arm}/{r}/{s}/{K}/{p}")
                        if fr["forced_final_fraction"] != fr["offset_counts"][K - 1] / B:
                            failures.append("fixed forced fraction mismatch")
    ok = len(failures) == 0
    rec = {
        "schema": "cmj-pbn6c-verification-receipt-v1",
        "stage": "PB-N6C — Sequential acquisition policies",
        "status": "VERIFIED" if ok else "FAILED",
        "no_production_policy_target_metric_imports": True,
        "checks": {
            "all_24_budget_receipts_and_arms_present": bool(len(receipts) == 12 and not any("missing receipt" in f or "missing arm" in f for f in failures)),
            "metrics_recomputed_from_private_logits": bool(max_metric_err <= ATOL),
            "actions_offsets_forced_final_and_support_counts": bool(not any(x in f for f in failures for x in ("actions", "offset", "forced", "support", "n_rows"))),
            "sparse_authorization_accounting": bool(not any("sparse" in f for f in failures)),
            "bundle_hashes_final_model_shapes_and_fold_isolation": bool(not any(x in f for f in failures for x in ("bundle", "final model", "output dim", "fold", "aux model", "mlp key", "oof"))),
        },
        "max_metric_reconstruction_abs_diff": float(max_metric_err),
        "failure_count": len(failures),
        "failure_examples_redacted_count": min(5, len(failures)),
        "wall_seconds": time.time() - t0,
        "note": "Stage-level artifact verification; PB-N6E independent checker additionally samples trajectories and regenerates OOF targets from raw legal inputs.",
    }
    out = os.path.join(HERE, "CMJ_PBN6C_VERIFICATION_RECEIPT.json")
    with open(out, "w") as f: json.dump(rec, f, indent=2); f.write("\n")
    print("N6C_VERIFY", rec["status"], "metric_err", max_metric_err, "failures", len(failures), "wall", round(rec["wall_seconds"], 2))
    if failures: print("FAIL_EXAMPLES", failures[:5])
    if not ok: raise SystemExit(1)


if __name__ == "__main__":
    main()
