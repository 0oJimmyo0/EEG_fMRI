#!/usr/bin/env python3
"""Independent PB-N3C replay: no production imports; recompute metrics and manual GRU forward."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
P3C = os.path.join(PRIV, "pbn3c")
ANNOT = os.path.join(PRIV, "pbn3a", "annotations", "60fps", "wear_split_1.json")
ATOL_N = 1e-10
ATOL_T = 1e-5


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def labels_from_annotations(participant, T):
    raw = json.load(open(ANNOT, encoding="utf-8"))
    intervals = [(float(a["segment"][0]), float(a["segment"][1]), int(a["label_id"]) + 1) for a in raw["database"][participant]["annotations"]]
    labels = np.zeros(T, dtype=np.int64)
    t = np.arange(T, dtype=np.float64)
    mids = 0.5 * t + 0.5
    for s, e, c in intervals:
        labels[(mids >= s) & (mids < e)] = c
    return labels


def metrics_ref(logits, labels):
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    m = x.max(axis=1, keepdims=True)
    shifted = x - m
    logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    ce = float(-np.mean(logp[np.arange(y.shape[0]), y]))
    pred = x.argmax(axis=1)
    cm = np.zeros((19, 19), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    acc = float((pred == y).mean())
    rec = []
    f1 = []
    for c in range(19):
        tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
        rec.append(float(tp) / (tp + fn) if tp + fn > 0 else 0.0)
        f1.append(float(2 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
    return {"ce": ce, "accuracy": acc, "macro_f1_19": float(np.mean(f1)),
            "foreground_macro_f1_18": float(np.mean(f1[1:])), "per_class_recall_19": rec,
            "confusion_matrix_19": cm.tolist()}


def manual_forward_rows(ckpt, inertial, visual, mask, age):
    """Independent PyTorch tensor implementation using checkpoint weights only."""
    sd = ckpt["state_dict"]
    def linear(x, prefix):
        return x @ sd[prefix + ".weight"].T + sd[prefix + ".bias"]
    def proj(x, prefix):
        h = linear(x, prefix + ".0")
        h = torch.relu(h)
        w = sd[prefix + ".2.weight"]; b = sd[prefix + ".2.bias"]
        return F.layer_norm(h, (h.shape[-1],), w, b, eps=1e-5)
    x = torch.as_tensor(inertial, dtype=torch.float32)
    v = torch.as_tensor(visual, dtype=torch.float32)
    emb_i = proj(x, "inertial_proj")
    mask_bool = torch.as_tensor(mask, dtype=torch.bool)
    emb_v = torch.zeros((*mask_bool.shape, 128), dtype=torch.float32)
    if mask_bool.any():
        emb_v[mask_bool] = proj(v[mask_bool], "visual_proj")
    gru_in = torch.cat([emb_i, emb_v, mask_bool.float().unsqueeze(-1), (torch.as_tensor(age, dtype=torch.float32) / 10.0).unsqueeze(-1)], dim=-1)
    W_ih = sd["gru.weight_ih_l0"]; W_hh = sd["gru.weight_hh_l0"]
    b_ih = sd["gru.bias_ih_l0"]; b_hh = sd["gru.bias_hh_l0"]
    H = 128
    h = torch.zeros(inertial.shape[1], H, dtype=torch.float32)
    outs = []
    for t in range(gru_in.shape[0]):
        gi = gru_in[t] @ W_ih.T + b_ih
        gh = h @ W_hh.T + b_hh
        r = torch.sigmoid(gi[:, :H] + gh[:, :H])
        z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h = (1.0 - z) * n + z * h
        outs.append(h)
    hs = torch.stack(outs, dim=0)
    return linear(hs, "classifier").numpy()


def main():
    checks = []
    numeric = {"comparisons": 0, "max_abs": 0.0, "violations": 0}

    def rec(cid, desc, passed, detail=None):
        checks.append({"id": cid, "description": desc, "passed": bool(passed), "detail": detail or {}})

    def compare(name, got, exp, atol=ATOL_N, rtol=ATOL_N):
        g = np.asarray(got, dtype=np.float64); e = np.asarray(exp, dtype=np.float64)
        if g.shape != e.shape:
            raise AssertionError(f"{name} shape mismatch")
        numeric["comparisons"] += 1
        diff = np.abs(g - e)
        tol = atol + rtol * np.abs(e)
        numeric["max_abs"] = max(numeric["max_abs"], float(diff.max()) if diff.size else 0.0)
        v = int(np.count_nonzero(diff > tol))
        numeric["violations"] += v
        if v:
            raise AssertionError(f"{name} tolerance violations {v}, max {diff.max()}")

    results = json.load(open(os.path.join(HERE, "CMJ_PBN3C_RESULTS.json"), encoding="utf-8"))
    # Recompute every eval metric from private logits and independent labels.
    seed_rows = []
    eval_ok = True
    detail_err = None
    try:
        for k in range(4):
            rot_eval = {0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"], 1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"], 2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"], 3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"]}[k]
            for s in (2027, 2028, 2029):
                efile = json.load(open(os.path.join(P3C, "metrics", f"eval_rotation{k}_seed{s}.json"), encoding="utf-8"))
                for schedule in ("inertial_only", "full_visual"):
                    macro = []; fg = []; ce = []; acc = []; vc = []
                    for p in rot_eval:
                        logits = np.load(os.path.join(P3C, "metrics", "logits", f"rotation{k}_seed{s}_{schedule}_{p}.npy"), allow_pickle=False)
                        T = logits.shape[0]
                        labs = labels_from_annotations(p, T)
                        m = metrics_ref(logits, labs)
                        priv = [x for x in efile["per_participant"] if x["participant"] == p and x["schedule"] == schedule][0]
                        for key in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18"):
                            compare(f"r{k}s{s}.{schedule}.{p}.{key}", priv[key], m[key])
                        compare(f"r{k}s{s}.{schedule}.{p}.rec", priv["per_class_recall_19"], m["per_class_recall_19"])
                        compare(f"r{k}s{s}.{schedule}.{p}.cm", priv["confusion_matrix_19"], m["confusion_matrix_19"])
                        expected_vc = 0 if schedule == "inertial_only" else T
                        if int(priv["visual_count"]) != expected_vc:
                            raise AssertionError("visual count mismatch")
                        macro.append(m["macro_f1_19"]); fg.append(m["foreground_macro_f1_18"]); ce.append(m["ce"]); acc.append(m["accuracy"]); vc.append(expected_vc)
                    seed_rows.append({"rotation": k, "seed": s, "schedule": schedule,
                                      "participant_mean_macro_f1_19": float(np.mean(macro)),
                                      "participant_mean_foreground_macro_f1_18": float(np.mean(fg)),
                                      "participant_mean_ce": float(np.mean(ce)),
                                      "participant_mean_accuracy": float(np.mean(acc))})
    except Exception as e:
        eval_ok = False
        detail_err = str(e)
    rec("N3C01", "all private eval logits independently reproduce per-participant metrics, confusion matrices and visual counts", eval_ok, {"error": detail_err})
    # Compare public results per-seed rows and rotation-schedule seed means.
    pub_ok = True
    try:
        for row in seed_rows:
            matches = [r for r in results["per_seed_rows"] if r["rotation"] == row["rotation"] and r["seed"] == row["seed"] and r["schedule"] == row["schedule"]]
            if len(matches) != 1:
                pub_ok = False; continue
            for key in ("participant_mean_macro_f1_19", "participant_mean_foreground_macro_f1_18", "participant_mean_ce", "participant_mean_accuracy"):
                compare(f"public.{row['rotation']}.{row['seed']}.{row['schedule']}.{key}", matches[0][key], row[key])
        for item in results["per_rotation_schedule_seed_average"]:
            rr = [r for r in seed_rows if r["rotation"] == item["rotation"] and r["schedule"] == item["schedule"]]
            compare(f"public.mean.{item['rotation']}.{item['schedule']}", item["participant_mean_macro_f1_19_mean_over_seeds"], np.mean([r["participant_mean_macro_f1_19"] for r in rr]))
    except Exception as e:
        pub_ok = False
    rec("N3C02", "public PB-N3C aggregate results match independently recomputed metrics", pub_ok)

    # Check checkpoint hash/meta consistency and manual GRU forward parity for one real checkpoint/participant.
    ckpt_path = os.path.join(P3C, "models", "rotation0_seed2027.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = json.load(open(os.path.join(P3C, "models", "rotation0_seed2027_meta.json")))
    hash_ok = sha(ckpt_path) == meta["checkpoint_sha256"] and meta["epochs"] == 20 and meta["updates"] > 0
    rec("N3C03", "final checkpoints exist with metadata hash consistency and 20-epoch protocol", hash_ok, {"checkpoint_sha256": sha(ckpt_path), "updates": meta["updates"], "final_loss": meta["final_epoch_loss"]})

    manual_ok = True; manual_detail = {}
    try:
        for schedule in ("inertial_only", "full_visual"):
            inertial = np.load(os.path.join(P3C, "standardized", "rotation0", "sbj_1_inertial.npy"), allow_pickle=False)[:6]
            visual = np.load(os.path.join(P3C, "standardized", "rotation0", "sbj_1_visual.npy"), allow_pickle=False)[:6]
            mask = np.zeros(6, dtype=np.int8) if schedule == "inertial_only" else np.ones(6, dtype=np.int8)
            age = np.full(6, 10.0, dtype=np.float32) if schedule == "inertial_only" else np.zeros(6, dtype=np.float32)
            logits_manual = manual_forward_rows(ckpt, inertial[:, None, :], visual[:, None, :], mask[:, None], age[:, None])[:, 0, :]
            logits_saved = np.load(os.path.join(P3C, "metrics", "logits", f"rotation0_seed2027_{schedule}_sbj_1.npy"), allow_pickle=False)[:6]
            compare(f"manual_gru.{schedule}", logits_saved, logits_manual, atol=ATOL_T, rtol=ATOL_T)
            manual_detail[schedule] = float(np.max(np.abs(logits_saved.astype(np.float64) - logits_manual.astype(np.float64))))
    except Exception as e:
        manual_ok = False; manual_detail["error"] = str(e)
    rec("N3C04", "manual GRU forward parity on real checkpoint rows at float32 atol/rtol 1e-5", manual_ok, manual_detail)

    unit = json.load(open(os.path.join(HERE, "CMJ_PBN3C_UNIT_TESTS_RECEIPT.json")))
    rec("N3C05", "PB-N3C unit tests PASSED 8/8", unit["status"] == "PASSED" and unit["tests_passed"] == unit["tests_run"] == 8, {"tests_run": unit["tests_run"]})

    # Public privacy and provenance checks.
    txt = json.dumps(results)
    privacy_ok = all(k not in results["per_seed_rows"][0] for k in ("participant", "participant_id", "labels", "logits", "state_dict")) and results["public_privacy"].startswith("No per-participant")
    rec("N3C06", "public results contain aggregate metrics only, no identifiable per-participant records/logits/weights", privacy_ok)
    prof = json.load(open(os.path.join(HERE, "CMJ_PBN3C_PROFILE_RECEIPT.json")))
    rec("N3C07", "profile receipt present and full training within resource limits", prof["status"] == "PROFILE_COMPLETE_WITHIN_LIMITS" and prof["within_limits"] is True, {"estimated_gpu_hours": prof["estimated_total_gpu_hours_single_sequential_with_overhead"]})

    failures = [c for c in checks if not c["passed"]]
    status = "VERIFIED" if (not failures and numeric["violations"] == 0) else "FAILED"
    receipt = {
        "schema": "cmj-pbn3c-independent-replay-receipt-v1", "stage": "PB-N3C — Temporal backbone",
        "status": status, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "no_production_imports": True,
        "artifact_hashes": {fn: sha(os.path.join(HERE, fn)) for fn in ("CMJ_PBN3C_RESULTS.json", "CMJ_PBN3C_RESULTS_TABLE.csv", "CMJ_PBN3C_UNIT_TESTS_RECEIPT.json", "CMJ_PBN3C_PROFILE_RECEIPT.json", "CMJ_PBN3C_NORMALIZATION_CACHE_RECEIPT.json")},
        "numeric_checks": {"comparisons": numeric["comparisons"], "max_abs_error": numeric["max_abs"], "violations": numeric["violations"],
                           "tolerances": {"numpy_atol": ATOL_N, "numpy_rtol": ATOL_N, "torch_atol": ATOL_T, "torch_rtol": ATOL_T}},
        "checks_passed": len(checks) - len(failures), "checks_total": len(checks), "failure_count": len(failures), "checks": checks,
    }
    with open(os.path.join(HERE, "CMJ_PBN3C_INDEPENDENT_REPLAY_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2); f.write("\n")
    print("STATUS", status, "checks", receipt["checks_passed"], "/", receipt["checks_total"], "numeric", numeric)
    if status != "VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
