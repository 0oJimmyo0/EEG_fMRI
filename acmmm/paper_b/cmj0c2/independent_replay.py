#!/usr/bin/env python3
"""CMJ-0C2 independent replay: standalone verification without importing production implementations."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def softmax_np(x):
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


def f1_bin(y, p, c):
    y = np.asarray(y); p = np.asarray(p)
    tp = int(np.sum((y == c) & (p == c))); fp = int(np.sum((y != c) & (p == c))); fn = int(np.sum((y == c) & (p != c)))
    den = 2 * tp + fp + fn
    return float(2.0 * tp / den) if den > 0 else 0.0


def subj_metrics(y, p):
    present = sorted(int(c) for c in np.unique(y))
    per = [f1_bin(y, p, c) for c in range(5)]
    rec = [float(np.sum((y == c) & (p == c)) / max(1, np.sum(y == c))) for c in present]
    return {"primary": float(np.mean([per[c] for c in present])) if present else 0.0,
            "fixed5": float(np.mean(per)), "balanced": float(np.mean(rec)) if rec else 0.0,
            "accuracy": float(np.mean(y == p)), "n1": per[1] if 1 in present else None, "per_class": per}


def js_div(p, q, eps=1e-12):
    p = np.asarray(p, float); q = np.asarray(q, float)
    p = p / max(p.sum(), eps); q = q / max(q.sum(), eps); m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], eps))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def pred_entropy(probs):
    p = np.clip(probs, 1e-12, 1.0)
    return float(np.mean(-np.sum(p * np.log2(p), axis=-1)))


def auroc_auprc(sp, sn):
    sp = np.asarray(sp, dtype=np.float64).reshape(-1); sn = np.asarray(sn, dtype=np.float64).reshape(-1)
    y = np.concatenate([np.ones(len(sp)), np.zeros(len(sn))]); s = np.concatenate([sp, sn])
    order = np.argsort(-s, kind="mergesort"); ss = s[order]; ys = y[order]
    pos = float(len(sp)); neg = float(len(sn))
    if pos == 0 or neg == 0:
        return 0.0, 0.0
    b = np.flatnonzero(np.diff(ss) != 0) + 1
    starts = np.concatenate([[0], b]); ends = np.concatenate([b, [len(ss)]])
    tpr = [0.0]; fpr = [0.0]; rec = []; prec = []; tp = 0.0; fp = 0.0
    for i, j in zip(starts, ends):
        yg = ys[i:j]; gp = float(np.sum(yg == 1)); tp += gp; fp += float(j - i) - gp
        tpr.append(tp / pos); fpr.append(fp / neg); rec.append(tp / pos); prec.append(tp / (tp + fp) if tp + fp > 0 else 1.0)
    auc = float(np.trapezoid(np.asarray(tpr), np.asarray(fpr)))
    prev = 0.0; ap = 0.0
    for r, pr in zip(rec, prec):
        ap += float(r - prev) * float(pr); prev = float(r)
    return auc, float(ap)


def boot_ci(vals, idx):
    vals = np.asarray(vals, float); boot = vals[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975], method="linear")
    return float(vals.mean()), [float(lo), float(hi)]


def independent_quality(x):
    x = np.asarray(x, dtype=np.float64)
    B, C, L = x.shape
    flat = x.reshape(B, C * L)
    mean = flat.mean(1); var = ((flat - mean[:, None]) ** 2).mean(1); std = np.sqrt(var)
    mean_abs = np.abs(flat).mean(1); rms = np.sqrt((flat * flat).mean(1)); max_abs = np.abs(flat).max(1)
    zero = (np.abs(flat) <= 1e-8).mean(1); clip = (np.abs(flat) >= 20.0).mean(1)
    centered = flat - mean[:, None]; fourth = (centered ** 4).mean(1)
    kurt = np.where(var > 1e-12, fourth / np.where(var > 1e-12, var * var, 1.0) - 3.0, 0.0)
    ll = np.abs(x[:, :, 1:] - x[:, :, :-1]).mean(axis=(1, 2))
    return np.stack([zero, mean, std, mean_abs, rms, max_abs, kurt, ll, clip], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-cmj0c2", default=str(_HERE))
    ap.add_argument("--private-root", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0c2")
    ap.add_argument("--cache-root", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/cache")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    repo = Path(args.repo_cmj0c2).resolve(); root = repo.parents[2]; priv = Path(args.private_root).resolve()
    cache = Path(args.cache_root)
    checks = []; failures = []
    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)[:2000]})
        if not ok:
            failures.append(f"{name}: {str(detail)[:500]}")
    proto_path = repo / "CMJ_0C2_PROTOCOL_FROZEN.json"; proto = json.loads(proto_path.read_text())
    proto_sha = sha256_file(proto_path)
    check("protocol_schema_status", proto.get("schema") == "cmj0c2-protocol-frozen-v1"
          and proto.get("status") == "FROZEN_BEFORE_SOURCE_FEATURE_EXTRACTION_AND_PREDICTOR_FITTING", proto_sha)
    fv = json.loads((repo / "CMJ_0C2_PROTOCOL_FREEZE_VERIFICATION.json").read_text())
    check("protocol_freeze_verification", fv.get("status") == "VERIFIED" and fv.get("failure_count") == 0
          and fv.get("protocol_sha256") == proto_sha, f"checks={fv.get('check_count')}")
    bad_code = []
    for rel, h in proto.get("code_hashes", {}).items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != h:
            bad_code.append(rel)
    check("frozen_code_hashes", not bad_code, f"bad={bad_code}")
    # Self-import isolation.
    import ast
    tree = ast.parse(Path(__file__).read_text()); imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names: imports.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    forbidden = {"cmj0c2_common", "cmj0c2_train", "normalization", "extract_embeddings", "extract_quality_features",
                 "fit_predictors", "extract_supervised_source", "fit_supervised_detector", "freeze_models",
                 "score_validation", "analyze_validation", "model", "tta", "metrics", "stream_engine", "cmj0b_access"}
    check("independent_replay_import_isolation", not (imports & forbidden), f"imports={sorted(imports)}")
    # Role manifest reconstruction.
    manifest_path = root / "acmmm/paper_b/cmj0a/HMC_FROZEN_PARTITION_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    src_ids = sorted(manifest["partitions"]["source_train"]["subject_ids"])
    val_ids = sorted(manifest["partitions"]["validation"]["subject_ids"])
    sealed = set(manifest["partitions"]["sealed_final_test"]["subject_ids"])
    perm = np.random.Generator(np.random.PCG64(2041)).permutation(np.array(src_ids, dtype=object))
    rm = json.loads((repo / "CMJ_0C2_ROLE_MANIFEST.json").read_text())
    role_ok = (rm["fit"] == [str(x) for x in perm[:54]] and rm["select"] == [str(x) for x in perm[54:72]]
               and rm["calibrate"] == [str(x) for x in perm[72:90]] and rm["validation"] == val_ids
               and len(set(rm["fit"])) == 54 and len(set(rm["select"])) == 18 and len(set(rm["calibrate"])) == 18
               and not (set(rm["fit"]) & set(rm["select"]) or set(rm["fit"]) & set(rm["calibrate"]) or set(rm["select"]) & set(rm["calibrate"]))
               and not ((set(src_ids) | set(val_ids)) & sealed))
    check("role_manifest_reconstruction_isolation", role_ok and sha256_file(repo / "CMJ_0C2_ROLE_MANIFEST.json") == proto["role_manifest"]["sha256"],
          f"counts={rm.get('counts')}")
    # Checkpoints, profile fixture, historical prep.
    ck_bad = []
    for seed in proto["source_provenance"]["checkpoint_hashes"]:
        p = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/checkpoints") / f"source_seed{seed}.pt"
        pe = proto["source_provenance"]["checkpoint_hashes"][seed]
        if not p.is_file() or sha256_file(p) != pe["sha256"] or p.stat().st_size != int(pe["bytes"]): ck_bad.append(seed)
    check("checkpoint_hashes", not ck_bad, f"bad={ck_bad}")
    prof = json.loads((repo / "CMJ_0C2_WORKLOAD_PROFILE.json").read_text())
    check("profile_receipt_within80", sha256_file(repo / "CMJ_0C2_WORKLOAD_PROFILE.json") == proto["profile_receipt"]["sha256"]
          and prof.get("within_80pct_all_caps") is True
          and prof["projected"]["gpu_hours"] <= 0.8 * prof["caps"]["aggregate_gpu_hours_max"]
          and prof["projected"]["cpu_core_hours"] <= 0.8 * prof["caps"]["cpu_core_hours_max"]
          and prof["projected"]["storage_bytes"] <= 0.8 * prof["caps"]["storage_bytes_max"],
          f"projected={prof.get('projected')}")
    p2 = repo / "CMJ_0C2_PREPARATION_VERIFICATION_V2.json"
    check("preparation_v2_preserved", p2.is_file() and sha256_file(p2) == proto["preparation_verification_v2"]["sha256"]
          and json.loads(p2.read_text()).get("status") == "VERIFIED")
    # ---- fixtures independent numerics ----
    fr = proto["fixture_receipt"]; fj = Path(fr["json_path"]); fn = Path(fr["npz_path"])
    ferrors = []
    if not fj.is_file() or not fn.is_file():
        ferrors.append("missing_fixture")
    else:
        if sha256_file(fj) != fr["json_sha256"] or sha256_file(fn) != fr["npz_sha256"]:
            ferrors.append("fixture_hash")
        fx = np.load(fn, allow_pickle=False); fm = json.loads(fj.read_text())
        # extraction/gated fusion algebra
        emb = fx["extract_emb"].astype(np.float64)
        gs = fx["extract_gate_scores"].astype(np.float64); gw = fx["extract_gate_weights"].astype(np.float64)
        gw0 = fx["gate_net0_w"].astype(np.float64); gb0 = fx["gate_net0_b"].astype(np.float64)
        gw2 = fx["gate_net2_w"].astype(np.float64)
        scores_ref = np.stack([np.tanh(emb[:, i, :] @ gw0[i].T + gb0[i]) @ gw2[i] for i in range(4)], axis=1)
        w_ref = softmax_np(scores_ref)
        fused = sum(w_ref[:, i:i + 1] * emb[:, i, :] for i in range(4))
        logits_ref = fused @ fx["classifier_w"].astype(np.float64).T + fx["classifier_b"].astype(np.float64)
        if np.max(np.abs(scores_ref - gs)) > 1e-5 or np.max(np.abs(w_ref - gw)) > 1e-6 or np.max(np.abs(logits_ref - fx["extract_logits"])) > 1e-5:
            ferrors.append("extraction_fusion_algebra")
        if fm["extraction_parity"]["max_abs_logit_diff"] > 1e-6 or fm["extraction_parity"]["max_abs_gate_weight_diff"] > 1e-6 or fm["extraction_parity"]["argmax_mismatch"] != 0:
            ferrors.append("extraction_parity_record")
        # quality formulas incl constant kurtosis=0
        for k in ("generic", "constant", "zero", "dropout", "noise"):
            inp = fx[f"quality_in_{k}"].astype(np.float64); out = fx[f"quality_out_{k}"].astype(np.float64)
            ref = independent_quality(inp)
            if not np.isfinite(ref).all() or np.max(np.abs(ref - out)) > 1e-5:
                ferrors.append(f"quality_{k}")
        if abs(float(independent_quality(fx["quality_in_constant"])[0, 6])) > 1e-12:
            ferrors.append("constant_kurtosis_nonzero")
        # ridge closed form & tie
        X = fx["ridge_X"].astype(np.float64); Y = fx["ridge_Y"].astype(np.float64)
        xm = X.mean(0); xs = np.sqrt(((X - xm) ** 2).mean(0) + 1e-16)
        ym = Y.mean(0); ys = np.sqrt(((Y - ym) ** 2).mean(0) + 1e-16)
        Xs = (X - xm) / (xs + 1e-8); Ys = (Y - ym) / (ys + 1e-8)
        mx = Xs.mean(0); my = Ys.mean(0); Xc = Xs - mx; Yc = Ys - my
        for lam in (0.01, 1.0, 100.0):
            Wref = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ Yc)
            bref = my - mx @ Wref
            if np.max(np.abs(Wref - fx[f"ridge_W_{lam}"])) > 1e-4 or np.max(np.abs(bref - fx[f"ridge_b_{lam}"])) > 1e-4:
                ferrors.append(f"ridge_{lam}")
        if abs(fm["ridge_tie"]["selected_lambda"] - 0.1) > 1e-12:
            ferrors.append("ridge_tie")
        # tiny MLP and linear forward
        xt = fx["tiny_mlp_x"].astype(np.float64)
        h = np.maximum(0.0, xt @ fx["tiny_mlp_w0"].astype(np.float64).T + fx["tiny_mlp_b0"])
        yt = h @ fx["tiny_mlp_w1"].astype(np.float64).T + fx["tiny_mlp_b1"]
        if np.max(np.abs(yt - fx["tiny_mlp_y"])) > 1e-5: ferrors.append("tiny_mlp")
        yr = fx["rem_x"].astype(np.float64) @ fx["rem_w"].astype(np.float64).T + fx["rem_b"].astype(np.float64)
        if np.max(np.abs(yr - fx["rem_y"])) > 1e-5: ferrors.append("tiny_linear")
        # recovery semantics independent fusion formulas
        obs = fx["rec_obs"].astype(np.float64); rw0 = fx["rec_gate_w"].astype(np.float64); rb0 = fx["rec_gate_b"].astype(np.float64)
        def gate_f(em):
            sc = np.stack([em[:, i, :] @ rw0[i] + rb0[i] for i in range(4)], axis=1)
            return sc
        def full_f(em):
            w = softmax_np(gate_f(em)); fused = sum(w[:, i:i + 1] * em[:, i, :] for i in range(4))
            return fused @ fx["rec_classifier_w"].astype(np.float64).T + fx["rec_classifier_b"].astype(np.float64)
        if np.max(np.abs(full_f(obs) - fx["rec_full_logits"])) > 1e-5: ferrors.append("recovery_full")
        for m in range(4):
            keep = [i for i in range(4) if i != m]
            sc = gate_f(obs)[:, keep]; w = softmax_np(sc)
            fused = sum(w[:, k:k + 1] * obs[:, keep[k], :] for k in range(3))
            ml = fused @ fx["rec_classifier_w"].astype(np.float64).T + fx["rec_classifier_b"].astype(np.float64)
            if np.max(np.abs(ml - fx["rec_masked_logits"][:, m, :])) > 1e-5: ferrors.append(f"recovery_masked_{m}")
            o = obs.copy(); o[:, m, :] = fx["rec_pred_latent"][m]; 
            if np.max(np.abs(full_f(o) - fx["rec_pred_logits"][:, m, :])) > 1e-5: ferrors.append(f"recovery_pred_{m}")
            o = obs.copy(); o[:, m, :] = fx["rec_source_mean"][:, m]
            if np.max(np.abs(full_f(o) - fx["rec_mean_logits"][:, m, :])) > 1e-5: ferrors.append(f"recovery_mean_{m}")
            o = obs.copy(); o[:, m, :] = fx["rec_clean_target"]
            if np.max(np.abs(full_f(o) - fx["rec_clean_logits"][:, m, :])) > 1e-5: ferrors.append(f"recovery_clean_{m}")
        ratios = fx["policy_ratios"].astype(np.float64); maxr = ratios.max(axis=1)
        pred = ratios.argmax(axis=1); trig = maxr > 1.0
        if not (np.array_equal(trig, fx["policy_trigger"]) and np.array_equal(pred, fx["policy_pred_mi"])):
            ferrors.append("policy_tie_or_strict")
    check("fixture_independent_recomputation", not ferrors, f"errors={ferrors}")
    # ---- extraction/quality/model freeze/provenance ----
    freeze = json.loads((repo / "CMJ_0C2_MODEL_FREEZE_RECEIPT.json").read_text())
    score_rec = json.loads((repo / "CMJ_0C2_SCORE_FREEZE_RECEIPT.json").read_text())
    check("model_and_score_freeze_receipts",
          freeze.get("status") == "FROZEN_BEFORE_VALIDATION_SCORING" and freeze.get("protocol_sha256") == proto_sha
          and freeze.get("role_manifest_sha256") == proto["role_manifest"]["sha256"]
          and freeze.get("validation_scored") is False
          and score_rec.get("status") == "SCORES_FROZEN_BEFORE_LABELS"
          and score_rec.get("protocol_sha256") == proto_sha
          and score_rec.get("labels_loaded_during_scoring") is False,
          "freeze flags")
    mh_bad = []
    for rel, info in freeze["fitted_models_and_calibration_hashes"].items():
        p = priv / "models" / rel
        if not p.is_file() or sha256_file(p) != info["sha256"]: mh_bad.append(rel)
    check("frozen_model_file_hashes", not mh_bad, f"bad={mh_bad}")
    ff_bad = []
    for rel, info in freeze.get("private_feature_hashes", {}).items():
        p = priv / rel
        if not p.is_file() or sha256_file(p) != info["sha256"] or p.stat().st_size != int(info["bytes"]): ff_bad.append(rel)
    check("frozen_feature_file_hashes", not ff_bad, f"bad={ff_bad}")
    ext = json.loads((priv / "features/extraction_metadata_v1.json").read_text())
    cerrors = []
    if ext.get("protocol_sha256") != proto_sha or ext.get("source_train_subject_ids") != src_ids or ext.get("validation_subject_ids") != val_ids:
        cerrors.append("extraction_meta")
    if ext.get("labels_loaded_during_extraction") is not False or ext.get("dev_test_or_sealed_accessed") is not False:
        cerrors.append("extraction_labels_flag")
    for key in ("source_clean", "validation_clean"):
        for s in [str(x) for x in ext["seeds"]]:
            r = ext["parity"][key][s]
            if r["max_abs_logit"] > 1e-6 or r["max_abs_gate_weight"] > 1e-6 or r["argmax_mismatch"] != 0:
                cerrors.append(f"parity_{key}_{s}")
    for s, meta in ext["seed_summaries"].items():
        if meta["state_immutable"] is not True: cerrors.append(f"state_{s}")
        if sha256_file(priv / "features" / f"source_train_embeddings_s{s}.npz") != meta["source_sha256"]: cerrors.append(f"src_hash_{s}")
        if sha256_file(priv / "features" / f"validation_embeddings_s{s}.npz") != meta["validation_sha256"]: cerrors.append(f"val_hash_{s}")
    check("extraction_metadata_and_parity_hashes", not cerrors, f"errors={cerrors}")
    # Quality calibration isolation recompute from source compact features.
    qmet = json.loads((priv / "quality/quality_metadata_v1.json").read_text())
    qsrc = np.load(priv / "quality/source_quality_features_v1.npz", allow_pickle=False)
    qcal = np.load(priv / "models/quality_calibration.npz", allow_pickle=False)
    qerr = []
    cal_ids = set(rm["calibrate"])
    cal_idx = []
    off = np.asarray(ext["source_train_offsets"], dtype=int)
    for i, sid in enumerate(ext["source_train_subject_ids"]):
        if sid in cal_ids: cal_idx.extend(range(off[i], off[i + 1]))
    cal_idx = np.asarray(cal_idx)
    if set(rm["calibrate"]) & set(rm["validation"]): qerr.append("role_overlap")
    for mi, mod in enumerate(["EEG", "EOG", "EMG", "ECG"]):
        ind = qsrc["clean"][cal_idx, mi, :].astype(np.float64)
        mu = ind.mean(0); sd = np.sqrt(((ind - mu) ** 2).mean(0) + 1e-16)
        sc = np.sqrt(np.mean(((ind - mu) / (sd + 1e-6)) ** 2, axis=1))
        th = float(np.quantile(sc, 0.99, method="linear"))
        if np.max(np.abs(mu - qcal[f"quality_{mod}_mean"])) > 1e-4 or np.max(np.abs(sd - qcal[f"quality_{mod}_std"])) > 1e-4 or abs(th - float(qcal[f"quality_{mod}_threshold"])) > 1e-4:
            qerr.append(mod)
    check("quality_calibration_isolated_recompute", not qerr and qmet.get("constant_signal_kurtosis_zero_fixture") is True
          and qmet.get("zero_signal_fixture") is True, f"errors={qerr}")
    # Representative residual calibration isolation recompute: ridge seed2027 EEG and MLP seed2027 EEG on calibrate role.
    rcal_err = []
    cal_npz = np.load(priv / "models/residual_calibration.npz", allow_pickle=False)
    for seed in (2027,):
        src = np.load(priv / "features" / f"source_train_embeddings_s{seed}.npz", allow_pickle=False)["clean"]
        mods = ["EEG", "EOG", "EMG", "ECG"]
        # ridge EEG
        mi = 0; other = [1, 2, 3]
        X = src[cal_idx][:, other, :].reshape(len(cal_idx), 384).astype(np.float32); Y = src[cal_idx][:, 0, :].astype(np.float32)
        rn = np.load(priv / "models/ridge_predictors.npz", allow_pickle=False)
        Xs = (X - rn["s2027_EEG_xmean"][None, :]) / (rn["s2027_EEG_xstd"][None, :] + 1e-8)
        pred = (Xs @ rn["s2027_EEG_W"] + rn["s2027_EEG_b"]) * rn["s2027_EEG_ystd"][None, :] + rn["s2027_EEG_ymean"][None, :]
        resid = Y - pred
        mu = resid.mean(0); sd = np.sqrt(((resid - mu) ** 2).mean(0) + 1e-16)
        sc = np.sqrt(np.mean(((resid - mu) / (sd + 1e-6)) ** 2, axis=1)); th = float(np.quantile(sc, 0.99, method="linear"))
        if np.max(np.abs(mu - cal_npz["ridge_s2027_EEG_mean"])) > 1e-3 or np.max(np.abs(sd - cal_npz["ridge_s2027_EEG_std"])) > 1e-3 or abs(th - float(cal_npz["ridge_s2027_EEG_threshold"])) > 1e-3:
            rcal_err.append("ridge_s2027_EEG")
        # MLP EEG (torch CPU)
        mlp = torch.load(priv / "models/mlp_predictors_s2027.pt", map_location="cpu", weights_only=False)["EEG"]
        model = torch.nn.Sequential(torch.nn.Linear(384, 256), torch.nn.ReLU(), torch.nn.Linear(256, 128)).eval()
        model.load_state_dict(mlp["state_dict"], strict=True)
        Xs2 = (X - np.asarray(mlp["xmean"], np.float32)[None, :]) / (np.asarray(mlp["xstd"], np.float32)[None, :] + 1e-8)
        with torch.no_grad():
            outs = [model(torch.from_numpy(Xs2[i:i + 4096])) for i in range(0, len(Xs2), 4096)]
        ps = torch.cat(outs, 0).numpy()
        pred2 = ps * np.asarray(mlp["ystd"], np.float32)[None, :] + np.asarray(mlp["ymean"], np.float32)[None, :]
        resid2 = Y - pred2
        mu2 = resid2.mean(0); sd2 = np.sqrt(((resid2 - mu2) ** 2).mean(0) + 1e-16)
        sc2 = np.sqrt(np.mean(((resid2 - mu2) / (sd2 + 1e-6)) ** 2, axis=1)); th2 = float(np.quantile(sc2, 0.99, method="linear"))
        if np.max(np.abs(mu2 - cal_npz["mlp_s2027_EEG_mean"])) > 1e-3 or np.max(np.abs(sd2 - cal_npz["mlp_s2027_EEG_std"])) > 1e-3 or abs(th2 - float(cal_npz["mlp_s2027_EEG_threshold"])) > 1e-3:
            rcal_err.append("mlp_s2027_EEG")
    check("residual_calibration_isolated_recompute_representative", not rcal_err, f"errors={rcal_err} (ridge+MLP seed2027 EEG on calibrate role)")
    # ---- score outputs shapes/hashes/no labels ----
    serr = []
    for fname, info in score_rec.get("outputs", {}).items():
        p = priv / "evaluation" / fname
        if not p.is_file() or sha256_file(p) != info["sha256"]: serr.append(fname)
    smeta = json.loads((priv / "evaluation/validation_score_metadata_v1.json").read_text())
    if smeta.get("protocol_sha256") != proto_sha or smeta.get("labels_loaded_during_scoring") is not False or smeta.get("clean_latent_oracle_parity_max_abs", 1.0) > 1e-6:
        serr.append("smeta_flags")
    arm_names = smeta["arms"]; streams = smeta["streams"]; seeds = smeta["seeds"]
    for fnm, expected_key in (("validation_arm_logits_v1.npz", "logits"), ("validation_detection_ratios_v1.npz", "ratios"),
                              ("validation_supervised_logits_v1.npz", "logits"), ("validation_probe_logits_v1.npz", "logits")):
        if set(np.load(priv / "evaluation" / fnm, allow_pickle=False).files) != {expected_key}:
            serr.append(f"unexpected_keys:{fnm}")
    arm_logits = np.load(priv / "evaluation/validation_arm_logits_v1.npz", allow_pickle=False)["logits"]
    det_ratios = np.load(priv / "evaluation/validation_detection_ratios_v1.npz", allow_pickle=False)["ratios"]
    sup_logits = np.load(priv / "evaluation/validation_supervised_logits_v1.npz", allow_pickle=False)["logits"]
    probe_logits = np.load(priv / "evaluation/validation_probe_logits_v1.npz", allow_pickle=False)["logits"]
    offsets = np.asarray(smeta["validation_offsets"], dtype=int); n_sub = len(val_ids); N = int(offsets[-1])
    if arm_logits.shape != (len(arm_names), 9, len(seeds), N, 5) or not np.isfinite(arm_logits).all(): serr.append("arm_shape_finite")
    if det_ratios.shape != (3, len(seeds), 9, N, 4) or not np.isfinite(det_ratios).all(): serr.append("det_shape_finite")
    if sup_logits.shape != (2, len(seeds), 9, N, 9) or not np.isfinite(sup_logits).all(): serr.append("sup_shape_finite")
    if probe_logits.shape[1:] != (len(seeds), 4, 3, N, 5) or probe_logits.shape[0] != 3: serr.append("probe_shape")
    check("score_outputs_shapes_hashes_flags", not serr, f"errors={serr}")
    # Validation labels read only now for independent metric replay.
    y_all = np.concatenate([np.load(cache / "validation/labels" / f"{sid}.npy", allow_pickle=False).astype(np.int64) for sid in val_ids])
    true_props = np.bincount(y_all, minlength=5).astype(float) / N
    pub = json.loads((repo / "CMJ_0C2_VALIDATION_RESULTS.json").read_text())
    priv_an = json.loads((priv / "evaluation/validation_analysis_private_v1.json").read_text())
    idx = np.random.Generator(np.random.PCG64(2030)).integers(0, n_sub, size=(10000, n_sub))
    # Recompute classification aggregates and primary participant arrays independently.
    primary = np.zeros((len(arm_names), 9, len(seeds), n_sub))
    agg_err = []
    src_idx = arm_names.index("source_only")
    for ai, arm in enumerate(arm_names):
        for sti, stream in enumerate(streams):
            rows = []
            for sdi, seed in enumerate(seeds):
                probs = softmax_np(arm_logits[ai, sti, sdi]); pred = probs.argmax(-1)
                for si in range(n_sub):
                    a, b = int(offsets[si]), int(offsets[si + 1])
                    primary[ai, sti, sdi, si] = subj_metrics(y_all[a:b], pred[a:b])["primary"]
                pp = np.bincount(pred, minlength=5).astype(float) / N
                pc = [f1_bin(y_all, pred, c) for c in range(5)]
                rows.append({"primary": subj_metrics(y_all[:1], pred[:1]) if False else float(primary[ai, sti, sdi].mean()),
                             "fixed5": float(np.mean([subj_metrics(y_all[int(offsets[si]):int(offsets[si+1])], pred[int(offsets[si]):int(offsets[si+1])])["fixed5"] for si in range(n_sub)])),
                             "balanced": float(np.mean([subj_metrics(y_all[int(offsets[si]):int(offsets[si+1])], pred[int(offsets[si]):int(offsets[si+1])])["balanced"] for si in range(n_sub)])),
                             "acc": float(np.mean([subj_metrics(y_all[int(offsets[si]):int(offsets[si+1])], pred[int(offsets[si]):int(offsets[si+1])])["accuracy"] for si in range(n_sub)])),
                             "pc": pc, "pp": pp.tolist(), "js": js_div(pp, true_props), "ent": pred_entropy(probs),
                             "flip": float(np.mean(pred != arm_logits[src_idx, sti, sdi].argmax(-1))),
                             "n2bias": float(pp[2] - true_props[2]), "maxpp": float(pp.max())})
            pa = pub["aggregates_main"][arm][stream]
            exp = {"primary_subject_macro_f1_mean_across_seeds": float(np.mean([r["primary"] for r in rows])),
                   "fixed5_subject_macro_f1_mean_across_seeds": float(np.mean([r["fixed5"] for r in rows])),
                   "balanced_accuracy_mean_across_seeds": float(np.mean([r["balanced"] for r in rows])),
                   "accuracy_mean_across_seeds": float(np.mean([r["acc"] for r in rows])),
                   "js_divergence_pred_vs_true_mean_across_seeds": float(np.mean([r["js"] for r in rows])),
                   "prediction_entropy_mean_mean_across_seeds": float(np.mean([r["ent"] for r in rows])),
                   "flip_rate_vs_source_only_mean_across_seeds": float(np.mean([r["flip"] for r in rows])),
                   "n2_prediction_bias_mean_across_seeds": float(np.mean([r["n2bias"] for r in rows])),
                   "max_predicted_class_proportion_mean_across_seeds": float(np.mean([r["maxpp"] for r in rows]))}
            for k, v in exp.items():
                if abs(v - float(pa[k])) > 1e-8: agg_err.append(f"{arm}:{stream}:{k}:{v}!={pa[k]}")
            if np.max(np.abs(np.mean([r["pc"] for r in rows], axis=0) - np.asarray(pa["per_class_f1_pooled_mean_across_seeds"]))) > 1e-8:
                agg_err.append(f"{arm}:{stream}:perclass")
            if np.max(np.abs(np.mean([r["pp"] for r in rows], axis=0) - np.asarray(pa["predicted_class_proportions_mean_across_seeds"]))) > 1e-8:
                agg_err.append(f"{arm}:{stream}:props")
    check("classification_metrics_independent_recompute", not agg_err, f"errors={agg_err[:8]}")
    # Detection independent metrics and localization.
    det_err = []; loc_err = []; det_part = {}
    policies = ["residual_ridge", "residual_mlp", "quality"]
    for pi, pol in enumerate(policies):
        det_part[pol] = {}
        smax = det_ratios[pi].max(axis=-1)
        for ci, cond in enumerate(streams[1:]):
            auc_arr = np.zeros((len(seeds), n_sub)); ap_arr = np.zeros_like(auc_arr)
            for sdi in range(len(seeds)):
                for si in range(n_sub):
                    a, b = int(offsets[si]), int(offsets[si + 1])
                    auc, ap = auroc_auprc(smax[sdi, 1 + ci, a:b], smax[sdi, 0, a:b])
                    auc_arr[sdi, si] = auc; ap_arr[sdi, si] = ap
            auc_sa = auc_arr.mean(0); ap_sa = ap_arr.mean(0)
            pt, ci95 = boot_ci(auc_sa, idx); ppt, pci = boot_ci(ap_sa, idx)
            pc = pub["detection_primary"][pol]["conditions"][cond]["auroc_participant_level"]
            if abs(pt - pc["point_estimate"]) > 1e-8 or abs(ci95[0] - pc["ci_95"][0]) > 1e-8 or abs(ci95[1] - pc["ci_95"][1]) > 1e-8:
                det_err.append(f"auroc:{pol}:{cond}")
            if abs(ppt - pub["detection_primary"][pol]["conditions"][cond]["auprc_participant_level"]["point_estimate"]) > 1e-8:
                det_err.append(f"auprc:{pol}:{cond}")
            det_part[pol][cond] = up = {"auc": auc_sa, "ap": ap_sa}
            # localization
            true_mi = ["EEG", "EOG", "EMG", "ECG"].index(cond.split("_")[0])
            locs = {k: np.zeros((len(seeds), n_sub)) for k in ("correct_localization", "missed_detection", "wrong_modality_intervention")}
            for sdi in range(len(seeds)):
                rat = det_ratios[pi, sdi, 1 + ci]; maxr = rat.max(1); pm = rat.argmax(1); tr = maxr > 1.0
                for si in range(n_sub):
                    a, b = int(offsets[si]), int(offsets[si + 1])
                    locs["correct_localization"][sdi, si] = float(np.mean(tr[a:b] & (pm[a:b] == true_mi)))
                    locs["missed_detection"][sdi, si] = float(np.mean(~tr[a:b]))
                    locs["wrong_modality_intervention"][sdi, si] = float(np.mean(tr[a:b] & (pm[a:b] != true_mi)))
            for k, arr in locs.items():
                pv = pub["localization"][pol]["conditions"][cond][k]
                pt2, ci2 = boot_ci(arr.mean(0), idx)
                if abs(pt2 - pv["point_estimate"]) > 1e-8 or abs(ci2[0] - pv["ci_95"][0]) > 1e-8 or abs(ci2[1] - pv["ci_95"][1]) > 1e-8:
                    loc_err.append(f"{k}:{pol}:{cond}")
        # clean FP
        fp = np.zeros((len(seeds), n_sub))
        for sdi in range(len(seeds)):
            max0 = det_ratios[pi, sdi, 0].max(1)
            for si in range(n_sub):
                a, b = int(offsets[si]), int(offsets[si + 1]); fp[sdi, si] = float(np.mean(max0[a:b] > 1.0))
        pt, ci95 = boot_ci(fp.mean(0), idx); pf = pub["localization"][pol]["clean_false_positive"]
        if abs(pt - pf["point_estimate"]) > 1e-8 or abs(ci95[0] - pf["ci_95"][0]) > 1e-8: loc_err.append(f"clean_fp:{pol}")
    check("detection_auroc_auprc_independent_recompute", not det_err, f"errors={det_err[:8]}")
    check("localization_independent_recompute", not loc_err, f"errors={loc_err[:8]}")
    # superivsed known-corruption classification independent recompute (public mean keys)
    sup_err = []
    for fi, fname in enumerate(["residual", "quality"]):
        accs = []; macros = []
        for sdi in range(len(seeds)):
            probs = np.stack([softmax_np(sup_logits[fi, sdi, sti]) for sti in range(9)], axis=0)
            pred = probs.argmax(-1).reshape(-1); y = np.repeat(np.arange(9), N)
            accs.append(float(np.mean(y == pred))); macros.append(float(np.mean([f1_bin(y, pred, c) for c in range(9)])))
        pms = pub["supervised_known_corruption_secondary"][fname]["mean_across_seeds"]
        if abs(np.mean(accs) - pms["known_corruption_9class_accuracy"]) > 1e-8 or abs(np.mean(macros) - pms["known_corruption_9class_macro_f1"]) > 1e-8:
            sup_err.append(fname)
    check("supervised_known_corruption_classification_recompute", not sup_err, f"errors={sup_err}")
    # probe recompute primary F1/accuracy and logit MSE/cos for all probes inputs/targets/scope.
    probe_err = []
    scope_names = smeta["probe_scope_stream_names_by_target"]
    for pti, ptype in enumerate(["observed", "predicted_ridge", "predicted_mlp"]):
        for mi, mod in enumerate(["EEG", "EOG", "EMG", "ECG"]):
            for sci, sname in enumerate(scope_names[mod]):
                f1s = np.zeros((len(seeds), n_sub)); accs = np.zeros_like(f1s); mses = np.zeros_like(f1s); coss = np.zeros_like(f1s)
                for sdi in range(len(seeds)):
                    ref = probe_logits[0, sdi, mi, 0].astype(np.float64); cur = probe_logits[pti, sdi, mi, sci].astype(np.float64)
                    pred = cur.argmax(-1)
                    for si in range(n_sub):
                        a, b = int(offsets[si]), int(offsets[si + 1])
                        mm = subj_metrics(y_all[a:b], pred[a:b]); f1s[sdi, si] = mm["primary"]; accs[sdi, si] = mm["accuracy"]
                        diff = cur[a:b] - ref[a:b]; mses[sdi, si] = float(np.mean(diff * diff))
                        dot = np.sum(cur[a:b] * ref[a:b], axis=1)
                        coss[sdi, si] = float(np.mean(dot / (np.linalg.norm(cur[a:b], axis=1) * np.linalg.norm(ref[a:b], axis=1) + 1e-12)))
                pv = pub["task_probe"][ptype][mod][sname]
                if (abs(f1s.mean() - pv["probe_primary_macro_f1"]) > 1e-8 or abs(accs.mean() - pv["probe_accuracy"]) > 1e-8
                        or abs(mses.mean() - pv["probe_logit_mse_vs_clean_target_probe"]) > 1e-8 or abs(coss.mean() - pv["probe_logit_cosine_vs_clean_target_probe"]) > 1e-8):
                    probe_err.append(f"{ptype}:{mod}:{sname}")
    check("task_probe_independent_recompute", not probe_err, f"errors={probe_err[:8]}")
    # Latent metrics independent recompute for target EEG clean target ridge+MLP/source-mean/mismatch controls.
    lat_err = []
    latent_raw = json.loads((priv / "evaluation/validation_latent_metrics_v1.json").read_text())
    for seed in seeds:
        clean = np.load(priv / "features" / f"validation_embeddings_s{seed}.npz", allow_pickle=False)["clean"]
        y = clean[:, 0, :].astype(np.float32)
        ctx = clean[:, [1, 2, 3], :].reshape(N, 384).astype(np.float32)
        rn = np.load(priv / "models/ridge_predictors.npz", allow_pickle=False)
        Xs = (ctx - rn[f"s{seed}_EEG_xmean"][None, :]) / (rn[f"s{seed}_EEG_xstd"][None, :] + 1e-8)
        pred_r = ((Xs @ rn[f"s{seed}_EEG_W"] + rn[f"s{seed}_EEG_b"]) * rn[f"s{seed}_EEG_ystd"][None, :] + rn[f"s{seed}_EEG_ymean"][None, :]).astype(np.float32)
        mlp = torch.load(priv / "models/mlp_predictors_s{seed}.pt".replace("{seed}", str(seed)), map_location="cpu", weights_only=False)["EEG"]
        mm = torch.nn.Sequential(torch.nn.Linear(384, 256), torch.nn.ReLU(), torch.nn.Linear(256, 128)).eval(); mm.load_state_dict(mlp["state_dict"], strict=True)
        Xm = (ctx - np.asarray(mlp["xmean"], np.float32)[None, :]) / (np.asarray(mlp["xstd"], np.float32)[None, :] + 1e-8)
        with torch.no_grad():
            outs = [mm(torch.from_numpy(Xm[i:i + 4096])) for i in range(0, len(Xm), 4096)]
        ps = torch.cat(outs, 0).numpy()
        pred_m = (ps * np.asarray(mlp["ystd"], np.float32)[None, :] + np.asarray(mlp["ymean"], np.float32)[None, :]).astype(np.float32)
        smean = np.load(priv / "models/source_means.npz", allow_pickle=False)
        mu_fit = np.asarray(smean[f"s{seed}_EEG"], np.float32); fit_var = float(np.asarray(smean[f"s{seed}_EEG_fit_var"]).item())
        mu_ho = y.mean(axis=0)
        # independent MSE per participant for sync/source mean and recompute stored values + R2s
        def per_part_mse(pred):
            out = []
            for si in range(n_sub):
                a, b = int(offsets[si]), int(offsets[si + 1])
                d = y[a:b].astype(np.float64) - pred[a:b].astype(np.float64)
                out.append(float(np.mean(d * d)))
            return np.asarray(out)
        def per_part_metrics(pred):
            out = []
            for si in range(n_sub):
                a, b = int(offsets[si]), int(offsets[si + 1])
                yp = y[a:b].astype(np.float64); pp = pred[a:b].astype(np.float64); d = yp - pp
                sse = float(np.sum(d * d)); n = b - a
                mse = sse / (n * 128)
                sst_fit = float(np.sum((yp - mu_fit.astype(np.float64)[None, :]) ** 2))
                sst_ho = float(np.sum((yp - mu_ho.astype(np.float64)[None, :]) ** 2))
                out.append({"mse": mse, "r2_fit_source_mean": 1.0 - sse / sst_fit if sst_fit > 1e-12 else 0.0,
                            "r2_heldout_clean_mean": 1.0 - sse / sst_ho if sst_ho > 1e-12 else 0.0,
                            "normalized_mse": mse / fit_var if fit_var > 1e-12 else 0.0})
            return out
        for pname, pred in (("ridge", pred_r), ("mlp", pred_m), ("source_mean_control", np.broadcast_to(mu_fit[None, :], y.shape))):
            stored = latent_raw[str(seed)]["clean"]["EEG"][pname]
            refm = per_part_metrics(pred)
            for si in range(n_sub):
                for k in ("mse", "r2_fit_source_mean", "r2_heldout_clean_mean", "normalized_mse"):
                    if abs(refm[si][k] - stored[si][k]) > 1e-4 * max(1.0, abs(refm[si][k])):
                        lat_err.append(f"{seed}:{pname}:{si}:{k}")
        # mismatch controls recompute stored MSE via shifted clean context
        lengths = [int(offsets[i + 1] - offsets[i]) for i in range(n_sub)]
        for off, sign in ((64, "plus64"), (-64, "minus64")):
            don = np.zeros(N, dtype=np.int64); st = 0
            for n in lengths:
                t = np.arange(n); don[st:st + n] = st + ((t + off) % n); st += n
            ctx_s = ctx[don]
            Xss = (ctx_s - rn[f"s{seed}_EEG_xmean"][None, :]) / (rn[f"s{seed}_EEG_xstd"][None, :] + 1e-8)
            prs = ((Xss @ rn[f"s{seed}_EEG_W"] + rn[f"s{seed}_EEG_b"]) * rn[f"s{seed}_EEG_ystd"][None, :] + rn[f"s{seed}_EEG_ymean"][None, :]).astype(np.float32)
            stored = latent_raw[str(seed)]["clean"]["EEG"][f"temporal_mismatch_{sign}_ridge"]
            refm = per_part_metrics(prs)
            for si in range(n_sub):
                if abs(refm[si]["mse"] - stored[si]["mse"]) > 1e-4 * max(1.0, abs(refm[si]["mse"])):
                    lat_err.append(f"{seed}:mismatch_{sign}_ridge:{si}")
            Xms = (ctx_s - np.asarray(mlp["xmean"], np.float32)[None, :]) / (np.asarray(mlp["xstd"], np.float32)[None, :] + 1e-8)
            with torch.no_grad():
                outs2 = [mm(torch.from_numpy(Xms[i:i + 4096])) for i in range(0, len(Xms), 4096)]
            ps2 = torch.cat(outs2, 0).numpy()
            prm = (ps2 * np.asarray(mlp["ystd"], np.float32)[None, :] + np.asarray(mlp["ymean"], np.float32)[None, :]).astype(np.float32)
            stored_m = latent_raw[str(seed)]["clean"]["EEG"][f"temporal_mismatch_{sign}_mlp"]
            refm_m = per_part_metrics(prm)
            for si in range(n_sub):
                if abs(refm_m[si]["mse"] - stored_m[si]["mse"]) > 1e-4 * max(1.0, abs(refm_m[si]["mse"])):
                    lat_err.append(f"{seed}:mismatch_{sign}_mlp:{si}")
        # P gate independent participant diff for ridge
        # stored values already verified against recomputed; use recomputed per_part arrays for ridge/mismatch/source
        # (recomputed arrays stored implicitly via MSE function)
    # Independent P gate from recomputed errors using participant diffs for ridge; need recompute per seed arrays aggregated.
    # Build from latent_raw values (verified above for EEG clean primary keys) to compute gate independent of production analyzer.
    for family in ("ridge", "mlp"):
        sync = np.mean([np.array([d["mse"] for d in latent_raw[str(seed)]["clean"]["EEG"][family]]) for seed in seeds], axis=0)
        ctrls = {"source_mean_control": "source_mean_control",
                 f"temporal_mismatch_plus64_{family}": f"temporal_mismatch_plus64_{family}",
                 f"temporal_mismatch_minus64_{family}": f"temporal_mismatch_minus64_{family}"}
        for cname, ckey in ctrls.items():
            carr = np.mean([np.array([d["mse"] for d in latent_raw[str(seed)]["clean"]["EEG"][ckey]]) for seed in seeds], axis=0)
            pt, ci95 = boot_ci(carr - sync, idx)
            pg = pub["gate_P_prediction_skill"][family]["control_contrasts_control_minus_sync"][cname]
            if abs(pt - pg["point_estimate"]) > 1e-8 or abs(ci95[0] - pg["ci_95"][0]) > 1e-8 or abs(ci95[1] - pg["ci_95"][1]) > 1e-8:
                lat_err.append(f"gateP:{family}:{cname}")
    check("latent_metrics_and_gateP_independent_recompute", not lat_err, f"errors={lat_err[:8]}")
    # Gate decisions independent recompute from independently recomputed classification/detection/localization.
    def f1_point(arm, stream):
        ai = arm_names.index(arm); sti = streams.index(stream)
        return float(primary[ai, sti].mean(axis=0).mean())
    gate_err = []
    # R
    for family, arm in (("ridge", "predicted_latent_ridge_oracle"), ("mlp", "predicted_latent_mlp_oracle")):
        for cond in ("EEG_dropout", "EEG_noise"):
            ctrls = ["source_only", "masked_fusion_oracle", "mean_imputation_oracle"]
            scores = {c: f1_point(c, cond) for c in ctrls}
            strongest = sorted(ctrls, key=lambda c: (-scores[c], ctrls.index(c)))[0]
            gain = f1_point(arm, cond) - f1_point(strongest, cond)
            pv = pub["gate_R_oracle_reconstruction"][family]["conditions"][cond]["gain_vs_strongest_control"]
            if abs(gain - pv["point_estimate"]) > 1e-8: gate_err.append(f"R:{family}:{cond}")
        expected_pass = all(f1_point(arm, c) - max(f1_point(x, c) for x in ["source_only", "masked_fusion_oracle", "mean_imputation_oracle"]) >= 0.03 for c in ("EEG_dropout", "EEG_noise"))
        if expected_pass != pub["gate_R_oracle_reconstruction"][family]["pass"]: gate_err.append(f"Rpass:{family}")
    # D
    d_means = {}
    for cond in streams[1:]:
        d_means[cond] = float(det_part["residual_ridge"][cond]["auc"].mean())
    mean_auc = float(np.mean([det_part["residual_ridge"][c]["auc"] for c in streams[1:]], axis=0).mean())
    d_pass = d_means["EEG_dropout"] >= 0.80 and d_means["EEG_noise"] >= 0.80 and mean_auc >= 0.80
    if abs(d_means["EEG_dropout"] - pub["gate_D_detection"]["auroc_by_condition"]["EEG_dropout"]["point_estimate"]) > 1e-8 or d_pass != pub["gate_D_detection"]["pass"]:
        gate_err.append("D")
    # L
    # recompute correct localization from det ratios (already computed in loc step pub; recompute quick)
    def loc_correct(pol, cond):
        pi = policies.index(pol); ci = streams[1:].index(cond); true_mi = ["EEG", "EOG", "EMG", "ECG"].index(cond.split("_")[0])
        arr = np.zeros((len(seeds), n_sub))
        for sdi in range(len(seeds)):
            rat = det_ratios[pi, sdi, 1 + ci]; mx = rat.max(1); pm = rat.argmax(1); tr = mx > 1.0
            for si in range(n_sub):
                a, b = int(offsets[si]), int(offsets[si + 1]); arr[sdi, si] = float(np.mean(tr[a:b] & (pm[a:b] == true_mi)))
        return float(arr.mean())
    lpass = loc_correct("residual_ridge", "EEG_dropout") >= 0.80 and loc_correct("residual_ridge", "EEG_noise") >= 0.80
    if lpass != pub["gate_L_localization"]["pass"]: gate_err.append("Lpass")
    # E/S
    prop = "predicted_latent_ridge_residual_ridge_guided"
    ctrls = ["source_only", "masked_fusion_residual_ridge_guided", "mean_imputation_residual_ridge_guided",
             "masked_fusion_quality_guided", "mean_imputation_quality_guided", "predicted_latent_ridge_quality_guided"]
    gains = {}
    for cond in streams[1:]:
        sc = {c: f1_point(c, cond) for c in ctrls}
        strongest = sorted(ctrls, key=lambda c: (-sc[c], ctrls.index(c)))[0]
        gains[cond] = f1_point(prop, cond) - f1_point(strongest, cond)
        pv = pub["gate_E_detection_guided_recovery"]["conditions"].get(cond)
        if pv is not None and abs(gains[cond] - pv["gain_vs_strongest_control"]["point_estimate"]) > 1e-8:
            gate_err.append(f"E:{cond}")
    deficit = f1_point("source_only", "clean") - f1_point(prop, "clean")
    e_pass = gains["EEG_dropout"] >= 0.03 and gains["EEG_noise"] >= 0.03 and deficit <= 0.01
    if abs(deficit - pub["gate_E_detection_guided_recovery"]["clean_deficit_source_only_minus_arm"]["point_estimate"]) > 1e-8 or e_pass != pub["gate_E_detection_guided_recovery"]["pass"]:
        gate_err.append("Epass")
    s_mean = float(np.mean([gains[c] for c in ("EEG_dropout", "EEG_noise", "EOG_dropout", "EOG_noise")]))
    s_pass = s_mean >= 0.03 and all(gains[c] >= -0.02 for c in streams[1:])
    if abs(s_mean - pub["gate_S_condition_span_gain"]["mean_gain_four_conditions"]["point_estimate"]) > 1e-8 or s_pass != pub["gate_S_condition_span_gain"]["pass"]:
        gate_err.append("Spass")
    check("gate_decisions_independent_recompute", not gate_err, f"errors={gate_err[:8]}")
    # Remaining-modality contrasts public consistency vs independently recomputed primary.
    rem_err = []
    for arm, per_stream in pub.get("remaining_modality_classifier_contrasts", {}).items():
        for stream, info in per_stream.items():
            if abs(f1_point(arm, stream) - info["primary_f1"]) > 1e-8:
                rem_err.append(f"{arm}:{stream}")
    check("remaining_modality_contrasts_recompute", not rem_err, f"errors={rem_err[:8]}")
    # Resource receipt/caps/storage.
    rec_path = repo / "CMJ_0C2_RESOURCE_CONSUMPTION_RECEIPT.json"
    res_ok = False; res_detail = "missing"
    if rec_path.is_file():
        rec = json.loads(rec_path.read_text())
        caps = rec.get("caps", {}); act = rec.get("actuals", {})
        caps_ok = (caps.get("aggregate_gpu_hours") == 2.0 and caps.get("cpu_core_hours") == 8.0
                   and caps.get("storage_bytes") == 2000000000 and caps.get("max_concurrent_gpus") == 2
                   and caps.get("new_dataset_acquisition_bytes") == 0)
        act_ok = (float(act.get("gpu_hours", 1e9)) <= 2.0 and float(act.get("cpu_core_hours", 1e9)) <= 8.0
                  and int(act.get("storage_bytes", 10**18)) <= 2000000000
                  and int(act.get("new_dataset_acquisition_bytes", -1)) == 0)
        res_ok = caps_ok and act_ok; res_detail = json.dumps({"caps": caps, "actuals": act})
    check("resource_receipt_caps_actuals", res_ok, res_detail)
    priv_bytes = sum(os.path.getsize(os.path.join(b, f)) for b, _, fs in os.walk(priv) for f in fs)
    pub_bytes = sum(os.path.getsize(os.path.join(b, f)) for b, _, fs in os.walk(repo) for f in fs)
    check("storage_within_2GB", priv_bytes + pub_bytes <= 2000000000, f"private={priv_bytes} public={pub_bytes} total={priv_bytes+pub_bytes}")
    out = {
        "schema": "cmj0c2-independent-replay-v1", "status": "VERIFIED" if not failures else "FAILED",
        "check_count": len(checks), "failure_count": len(failures), "failures": failures, "checks": checks,
        "protocol_sha256": proto_sha, "private_root_apparent_bytes": priv_bytes,
        "public_apparent_bytes": pub_bytes,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if args.output:
        op = Path(args.output); op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"status": out["status"], "check_count": out["check_count"], "failure_count": out["failure_count"],
                      "failures": failures, "private_bytes": priv_bytes, "public_bytes": pub_bytes}, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
