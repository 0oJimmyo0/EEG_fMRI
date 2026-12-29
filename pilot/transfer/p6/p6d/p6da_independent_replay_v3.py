#!/usr/bin/env python3
"""P6-D-A independent complete-matrix replay and verification.

Reimplements loaders, transductive/UBM fitting math, scoring metrics,
intervention analysis and Task-1 diagnostic recomputation without calling the
production fitting/scoring/Task-1 oracle. Independently refits all 4,320
scan-specific transductive models and all 192 UBM alternative-scaler outer
models from sealed feature/target sources, verifies scaler provenance/sample
unions, independently re-scores all 28 condition groups, checks analysis
outputs, and independently recomputes Task-1 diagnostics from verified P6-B1/
P6-C caches/artifacts/scoring arrays/prediction shards.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import multiprocessing as mp
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
for _d in (str(HERE), str(WORKTREE / "pilot/transfer/p6/p6b1"), str(WORKTREE / "pilot/transfer/p6/p6a1")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6da_common import (ALL_REPS, BUDGETS, NS, PRIMARY_DIMS, PRIMARY_VARIANTS, RANDOM_IDS, REP_DIMS,
                         SUPPORT_COUNT, P6DA_CONFIG_PATH, P6DAError, append_p6da_resource_event,
                         load_json, load_p6da_predeclaration, measure_storage, now, p6d_allocations,
                         sha256_file, verify_p6da_config, verify_p6da_preaccess_freeze,
                         verify_p6da_role_binding, write_json)

METRIC_NAMES = ["common_reference_nmse", "raw_mse", "pearson_r", "r2_eval", "bias",
                "prediction_variance", "target_variance", "budget_local_nmse",
                "B2_var", "A2_var", "U_var", "S2_var", "R_var"]
COUNT_DIAG_NAMES = ["constant_prediction_roi_count", "near_constant_prediction_roi_count", "weak_pearson_roi_count"]
CALIB_DIAG_NAMES = ["calibration_slope_pred_on_target", "calibration_intercept_pred_on_target"]
DIAG_NAMES = COUNT_DIAG_NAMES + CALIB_DIAG_NAMES


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rp_view(mm: np.memmap, entry: Mapping[str, Any], label: str) -> np.ndarray:
    dtype = np.dtype(entry["dtype"]); shape = tuple(int(x) for x in entry["shape"])
    off = int(entry["offset"]); nb = int(entry["nbytes"])
    if off < 0 or nb <= 0 or off + nb > mm.shape[0] or int(np.prod(shape)) * dtype.itemsize != nb:
        raise P6DAError(f"independent replay invalid array view {label}")
    return np.frombuffer(mm[off:off + nb], dtype=dtype, count=int(np.prod(shape))).reshape(shape)


def _rp_view_file(path: Path, entry: Mapping[str, Any], label: str) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.dtype(entry["dtype"]), count=int(np.prod(entry["shape"])), offset=int(entry["offset"]))
    return arr.reshape(tuple(int(x) for x in entry["shape"]))


# ======================= independent loaders =======================
def rp_load_targets(pre: Mapping[str, Any], rb: Mapping[str, Any], aliases: Sequence[str] | None = None) -> dict[str, np.ndarray]:
    import pandas as pd
    data_root = Path(os.environ["NEUROBOLT_DATA"]).resolve()
    meta = load_json(Path(pre["release_metadata"]["path"]))
    if meta.get("sha") != "dcec0d2c7fb2e8902b54f5b0245e847667937ea4":
        raise P6DAError("release metadata revision mismatch")
    sib = {row["rfilename"]: row for row in meta["siblings"]}
    out: dict[str, np.ndarray] = {}
    for alias in (rb["all_scan_aliases"] if aliases is None else aliases):
        sid = rb["scan_alias_to_id"][alias]
        key = f"fMRI_difumo64/{sid}_difumo64_roi.pkl"
        if key not in sib:
            raise P6DAError("target release metadata entry missing")
        p = data_root / "fMRI_difumo" / f"{sid}_difumo64_roi.pkl"
        if p.is_symlink() or not p.is_file() or sha256_file(p) != sib[key]["lfs"]["sha256"]:
            raise P6DAError("target source missing/symlink/checksum mismatch")
        frame = pd.read_pickle(p)
        cols_all = list(frame.columns)
        if not isinstance(frame, pd.DataFrame) or cols_all.count("global signal clean") != 1 or cols_all.count("global signal raw") != 1 or len(cols_all) != 66:
            raise P6DAError("target columns invalid")
        roi = frame.drop(columns=["global signal clean", "global signal raw"])
        cols = [str(c) for c in roi.columns]
        if len(cols) != 64 or len(set(cols)) != 64:
            raise P6DAError("target ROI count invalid")
        if hashlib.sha256(json.dumps(cols, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest() != "4dfb892b76d3564ae72f39788dfc2d59d0952a3336ffc0089c94cd51664ea443":
            raise P6DAError("target ROI digest mismatch")
        if len(frame) != 575:
            raise P6DAError("target row count invalid")
        arr = roi.iloc[41:542].to_numpy(dtype=np.float64)
        if arr.shape != (SUPPORT_COUNT, 64) or not np.isfinite(arr).all():
            raise P6DAError("support target shape/finiteness invalid")
        out[alias] = arr
    return out


def rp_load_p6b1_features(pre: Mapping[str, Any], rb: Mapping[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    root = Path(pre["pretrained_reuse"]["p6b1_feature_root"])
    files = pre["pretrained_reuse"]["files"]
    out: dict[str, dict[str, np.ndarray]] = {v: {} for v in PRIMARY_VARIANTS}
    for alias in rb["all_scan_aliases"]:
        for job in ("conventional", "f1f2", "m1", "m2"):
            role = f"p6b1_feature:{alias}:{job}"
            info = files.get(role)
            if not isinstance(info, dict):
                raise P6DAError(f"independent P6-B1 feature binding missing {role}")
            p = Path(info["path"])
            if p.is_symlink() or not p.is_file() or p.resolve() != (root / alias / f"{job}.npz").resolve():
                raise P6DAError("independent P6-B1 feature path invalid")
            if sha256_file(p) != info["sha256"]:
                raise P6DAError("independent P6-B1 feature hash mismatch")
            mp = p.with_suffix(".meta.json")
            if not mp.is_file() or mp.is_symlink():
                raise P6DAError("independent P6-B1 meta missing")
            meta = load_json(mp)
            if (meta.get("schema") != "p6b1-full-feature-partial-v1" or meta.get("job") != job or meta.get("alias") != alias
                    or meta.get("target_source_opened") is not False or meta.get("sha256") != info["sha256"]
                    or int(meta.get("bytes", -1)) != p.stat().st_size):
                raise P6DAError("independent P6-B1 feature meta invalid")
            with np.load(p, allow_pickle=False) as z:
                if not np.array_equal(z["support_frames"], np.arange(33, 534, dtype=np.int64)):
                    raise P6DAError("independent P6-B1 support frames invalid")
                for v in PRIMARY_VARIANTS:
                    if v not in z.files:
                        continue
                    arr = np.asarray(z[v])
                    if arr.shape != (SUPPORT_COUNT, PRIMARY_DIMS[v]) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                        raise P6DAError(f"independent P6-B1 array invalid {alias}/{v}")
                    if alias in out[v]:
                        raise P6DAError("independent duplicate P6-B1 variant")
                    out[v][alias] = arr
    for v in PRIMARY_VARIANTS:
        if len(out[v]) != 15:
            raise P6DAError(f"independent P6-B1 variant coverage {v} != 15")
    return out


def rp_load_p6c_features(pre: Mapping[str, Any], rb: Mapping[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    root = Path(pre["pretrained_reuse"]["p6c_feature_root"])
    files = pre["pretrained_reuse"]["files"]
    expected_fp = pre.get("expected_p6c_encoder_fingerprints", {})
    out: dict[str, dict[str, np.ndarray]] = {eid: {} for eid in RANDOM_IDS}
    seen_hashes = set()
    for alias in rb["all_scan_aliases"]:
        for eid in RANDOM_IDS:
            role = f"p6c_feature:{alias}:{eid}"
            info = files.get(role)
            if not isinstance(info, dict):
                raise P6DAError("independent P6-C feature binding missing")
            p = Path(info["path"])
            if p.is_symlink() or not p.is_file() or p.resolve() != (root / alias / f"{eid}.npz").resolve():
                raise P6DAError("independent P6-C feature path invalid")
            h = sha256_file(p)
            if h != info["sha256"] or h in seen_hashes:
                raise P6DAError("independent P6-C feature hash mismatch/duplicate")
            seen_hashes.add(h)
            mp = p.with_suffix(".meta.json"); meta = load_json(mp)
            arch, _, seed_s = eid.partition("_random_seed")
            if (meta.get("schema") != "p6c-random-feature-cache-v1" or meta.get("alias") != alias or meta.get("encoder_id") != eid
                    or meta.get("architecture") != arch or int(meta.get("seed", -1)) != int(seed_s)
                    or meta.get("variant") != f"{arch}_ordered" or meta.get("checkpoint_loaded") is not False
                    or meta.get("pretrained_state_loaded") is not False or meta.get("target_source_opened") is not False
                    or meta.get("sha256") != h or int(meta.get("bytes", -1)) != p.stat().st_size
                    or meta.get("shape") != [SUPPORT_COUNT, 800]):
                raise P6DAError("independent P6-C feature meta invalid")
            if expected_fp and meta.get("state_fingerprint_sha256") != expected_fp.get(eid):
                raise P6DAError("independent P6-C fingerprint mismatch")
            with np.load(p, allow_pickle=False) as z:
                if set(z.files) != {"support_frames", "features"} or not np.array_equal(z["support_frames"], np.arange(33, 534, dtype=np.int64)):
                    raise P6DAError("independent P6-C support frames/keys invalid")
                arr = np.asarray(z["features"])
                if arr.shape != (SUPPORT_COUNT, 800) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                    raise P6DAError("independent P6-C feature array invalid")
                out[eid][alias] = arr
    if len(seen_hashes) != 150:
        raise P6DAError("independent P6-C feature file count != 150")
    return out


def rp_load_alpha_maps(pre: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    files = pre["pretrained_reuse"]["files"]
    out: dict[str, dict[str, float]] = {v: {} for v in PRIMARY_VARIANTS}
    for v in PRIMARY_VARIANTS:
        for u in range(4):
            role = f"p6b1_shard:{v}:{u}:artifact_index"
            info = files.get(role)
            if not isinstance(info, dict):
                raise P6DAError("independent alpha artifact index binding missing")
            p = Path(info["path"])
            if p.is_symlink() or not p.is_file() or sha256_file(p) != info["sha256"]:
                raise P6DAError("independent alpha artifact index hash mismatch")
            idx = load_json(p)
            if idx.get("schema") != "p6b1-full-artifact-shard-index-v1" or idx.get("task_id") != v or int(idx.get("universe", -1)) != u:
                raise P6DAError("independent alpha artifact index identity invalid")
            cnt = 0
            for rec in idx.get("records", []):
                if str(rec.get("arm")) != "A" or rec.get("pca_rank") is not None or str(rec.get("variant")) != v or str(rec.get("group")) != "primary":
                    continue
                aid = str(rec["allocation_id"])
                sel_a = float(rec["selected_alpha_A"]); sel_n = float(rec["selected_alpha_normalized"])
                if sel_a != sel_n or not np.isfinite(sel_a) or sel_a <= 0.0 or aid in out[v]:
                    raise P6DAError("independent alpha value invalid/duplicate")
                out[v][aid] = sel_n; cnt += 1
            if cnt != 108:
                raise P6DAError(f"independent alpha count {cnt} != 108 for {v}/u{u}")
    return out


# ======================= independent fitting math =======================
def rp_trans_fit_predict(X_train: np.ndarray, Y_train: np.ndarray, X_eval: np.ndarray, alpha_norm: float) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    Xtr = np.asarray(X_train, dtype=np.float64); Y = np.asarray(Y_train, dtype=np.float64); Xev = np.asarray(X_eval, dtype=np.float64)
    if Xtr.ndim != 2 or Y.ndim != 2 or Xev.ndim != 2 or Xtr.shape[0] != Y.shape[0] or Xtr.shape[1] != Xev.shape[1]:
        raise P6DAError("independent transductive matrix invalid")
    if not (np.isfinite(Xtr).all() and np.isfinite(Y).all() and np.isfinite(Xev).all()):
        raise P6DAError("independent transductive nonfinite input")
    mean = Xev.mean(axis=0)
    var = ((Xev - mean[None, :]) ** 2).mean(axis=0)
    scale = np.sqrt(var)
    zero_var = scale <= 0.0
    scale = np.where(zero_var, 1.0, scale)
    Z = (Xtr - mean[None, :]) / scale[None, :]
    dmean = Z.mean(axis=0); tmean = Y.mean(axis=0)
    Zc = Z - dmean[None, :]; Yc = Y - tmean[None, :]
    U, s, Vt = np.linalg.svd(Zc, full_matrices=False)
    proj = U.T @ Yc
    alpha_actual = float(alpha_norm) * float(Xtr.shape[0])
    beta = Vt.T @ ((s / (s * s + alpha_actual))[:, None] * proj)
    intercept = tmean - dmean @ beta
    pred = ((Xev - mean[None, :]) / scale[None, :]) @ beta + intercept[None, :]
    arrays = {"feature_mean": mean, "feature_scale": scale, "singular_values": s, "coef": beta, "intercept": intercept}
    info = {"n_fit_rows": int(Xtr.shape[0]), "n_features": int(Xtr.shape[1]), "rank": int(np.sum(s > 0.0)),
            "scaler_zero_variance_count": int(np.sum(zero_var)), "alpha_actual": alpha_actual}
    return arrays, np.asarray(pred, dtype=np.float32), info


def rp_ubm_fit_predict(X_train: np.ndarray, Y_train: np.ndarray, held_features: np.ndarray, alpha_norm: float):
    Xtr = np.asarray(X_train, dtype=np.float64); Y = np.asarray(Y_train, dtype=np.float64); Xev = np.asarray(held_features, dtype=np.float64)
    mean = Xtr.mean(axis=0); scale = Xtr.std(axis=0, ddof=0); zv = scale <= 0.0; scale = np.where(zv, 1.0, scale)
    Z = (Xtr - mean[None, :]) / scale[None, :]
    dmean = Z.mean(axis=0); tmean = Y.mean(axis=0)
    U, s, Vt = np.linalg.svd(Z - dmean[None, :], full_matrices=False)
    proj = U.T @ (Y - tmean[None, :])
    alpha_actual = float(alpha_norm) * float(Xtr.shape[0])
    beta = Vt.T @ ((s / (s * s + alpha_actual))[:, None] * proj)
    intercept = tmean - dmean @ beta
    preds = np.empty((Xev.shape[0], SUPPORT_COUNT, 64), dtype=np.float32)
    for hi in range(Xev.shape[0]):
        preds[hi] = (((Xev[hi] - mean[None, :]) / scale[None, :]) @ beta + intercept[None, :]).astype(np.float32)
    arrays = {"feature_mean": mean, "feature_scale": scale, "singular_values": s, "coef": beta, "intercept": intercept}
    info = {"n_fit_rows": int(Xtr.shape[0]), "rank": int(np.sum(s > 0.0)), "feature_zero_variance_count": int(np.sum(zv)),
            "alpha_actual": alpha_actual}
    return arrays, preds, info


# ======================= global state for forked workers =======================
_G = {}


def rp_get_fit_targets(u: int) -> dict[str, np.ndarray]:
    cache = _G.setdefault("worker_fit_targets", {})
    if u in cache:
        return cache[u]
    pre = _G["pre"]; rb = _G["rb"]
    fit_aliases = sorted({str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]})
    held = set(rb["folds_by_universe"][str(u)]["held_scans"])
    if len(fit_aliases) != 9 or set(fit_aliases) & held:
        raise P6DAError("independent fit target scope invalid")
    tg = rp_load_targets(pre, rb, aliases=fit_aliases)
    if set(tg) != set(fit_aliases):
        raise P6DAError("independent fit target load mismatch")
    cache[u] = tg
    return tg


def rp_trans_worker(variant: str, u: int) -> dict[str, Any]:
    root = Path(_G["root"]); rb = _G["rb"]; manifest = _G["manifest"]
    features = _G["primary_features"][variant]
    fit_targets = rp_get_fit_targets(u)
    allocs = sorted([a for a in p6d_allocations(manifest) if int(a["universe"]) == int(u)], key=lambda a: a["allocation_id"])
    slot_map = {int(s["slot"]): str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]}
    held_scans = list(rb["folds_by_universe"][str(u)]["held_scans"])
    idir = root / "artifacts" / "transductive" / variant; pdir = root / "predictions" / "transductive" / variant
    idx = load_json(idir / f"u{u}.index.json")
    art_mm = np.memmap(idir / f"u{u}.bin", dtype=np.uint8, mode="r")
    pred_mm = np.memmap(pdir / f"u{u}.bin", dtype=np.uint8, mode="r")
    rec_by = {(str(r["allocation_id"]), str(r["held_scan_alias"])): r for r in idx["records"]}
    maxd = {"scaler_mean": 0.0, "scaler_scale": 0.0, "singular_values": 0.0, "coef": 0.0, "intercept": 0.0,
            "pred_abs": 0.0, "pred_rel": 0.0}
    failures: list[str] = []; count = 0
    try:
        for alloc in allocs:
            aid = str(alloc["allocation_id"])
            if aid not in _G["alpha_maps"][variant]:
                failures.append(f"alpha missing {variant}/{aid}"); continue
            alpha_norm = float(_G["alpha_maps"][variant][aid])
            slots = [int(s) for s in alloc["sorted_slots"]]
            seg_by_slot = {int(s["slot"]): s for s in alloc["slot_segments"]}
            chunks = []; ychunks = []
            for s in slots:
                alias = slot_map[s]; seg = seg_by_slot[s]
                st, en = int(seg["start"]), int(seg["end_exclusive"])
                if alias not in fit_targets:
                    raise P6DAError("independent fit target alias missing")
                chunks.append(np.asarray(features[alias][st:en], dtype=np.float64))
                ychunks.append(np.asarray(fit_targets[alias][st:en], dtype=np.float64))
            Xtr = np.concatenate(chunks, axis=0); Ytr = np.concatenate(ychunks, axis=0)
            if Xtr.shape != (int(alloc["budget"]), PRIMARY_DIMS[variant]) or Ytr.shape != (int(alloc["budget"]), 64):
                raise P6DAError("independent transductive training shape invalid")
            for h in held_scans:
                key = (aid, h)
                if key not in rec_by:
                    failures.append(f"production record missing {variant}/u{u}/{key}"); continue
                rec = rec_by[key]
                if str(rec.get("variant")) != variant or int(rec.get("universe", -1)) != u or int(rec.get("budget", -1)) != int(alloc["budget"]):
                    failures.append(f"production record identity mismatch {variant}/u{u}/{key}")
                if float(rec.get("selected_alpha_normalized", -1.0)) != alpha_norm:
                    failures.append(f"production alpha mismatch {variant}/{aid}/{h}")
                if int(rec.get("n_fit_rows", -1)) != int(alloc["budget"]) or int(rec.get("n_features", -1)) != PRIMARY_DIMS[variant]:
                    failures.append(f"production shape meta mismatch {variant}/{aid}/{h}")
                Xev = np.asarray(features[h], dtype=np.float64)
                own_arr, own_pred, own_info = rp_trans_fit_predict(Xtr, Ytr, Xev, alpha_norm)
                for nm, own_arr_val in own_arr.items():
                    if nm not in rec.get("artifact_arrays", {}):
                        failures.append(f"production array missing {nm} {variant}/{aid}/{h}"); continue
                    prod = _rp_view(art_mm, rec["artifact_arrays"][nm], f"{variant}/{aid}/{h}/{nm}")
                    if not np.isfinite(prod).all():
                        failures.append(f"production array nonfinite {variant}/{aid}/{h}/{nm}")
                    d = float(np.max(np.abs(prod.astype(np.float64) - own_arr_val)))
                    keymap = {"feature_mean": "scaler_mean", "feature_scale": "scaler_scale", "singular_values": "singular_values",
                              "coef": "coef", "intercept": "intercept"}
                    maxd[keymap[nm]] = max(maxd[keymap[nm]], d)
                prod_pred = _rp_view(pred_mm, rec["prediction"], f"{variant}/{aid}/{h}/prediction")
                if prod_pred.shape != (SUPPORT_COUNT, 64) or prod_pred.dtype != np.float32 or not np.isfinite(prod_pred).all():
                    failures.append(f"production prediction invalid {variant}/{aid}/{h}")
                d_abs = float(np.max(np.abs(prod_pred.astype(np.float64) - own_pred.astype(np.float64))))
                d_rel = float(np.max(np.abs(prod_pred.astype(np.float64) - own_pred.astype(np.float64)) / np.maximum(np.abs(prod_pred.astype(np.float64)), 1e-12)))
                maxd["pred_abs"] = max(maxd["pred_abs"], d_abs); maxd["pred_rel"] = max(maxd["pred_rel"], d_rel)
                count += 1
    finally:
        del art_mm, pred_mm
    return {"variant": variant, "universe": u, "records_compared": count, "max_differences": maxd,
            "failures": failures[:20], "failure_count": len(failures)}


def rp_ubm_worker(u: int) -> dict[str, Any]:
    root = Path(_G["root"]); rb = _G["rb"]; manifest = _G["manifest"]
    from sklearn.preprocessing import RobustScaler
    fit_targets = rp_get_fit_targets(u)
    allocs = sorted([a for a in p6d_allocations(manifest) if int(a["universe"]) == int(u)], key=lambda a: a["allocation_id"])
    held_scans = list(rb["folds_by_universe"][str(u)]["held_scans"])
    slot_map = {int(s["slot"]): str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]}
    maxd = {"scaler_mean": 0.0, "scaler_scale": 0.0, "singular_values": 0.0, "coef": 0.0, "intercept": 0.0,
            "pred_abs": 0.0, "pred_rel": 0.0, "ubm_input_scaler_center": 0.0, "ubm_input_scaler_scale": 0.0}
    failures: list[str] = []; count = 0; scaler_checks = 0
    for alloc in allocs:
        aid = str(alloc["allocation_id"])
        npz_path = root / "features" / "ubm_alternative" / f"{aid}.npz"
        meta_path = root / "features" / "ubm_alternative" / f"{aid}.meta.json"
        if not npz_path.is_file() or npz_path.is_symlink() or not meta_path.is_file() or meta_path.is_symlink():
            failures.append(f"feature cache missing {aid}"); continue
        fmeta = load_json(meta_path)
        if (fmeta.get("schema") != "p6da-ubm-alternative-feature-cache-v1" or fmeta.get("allocation_id") != aid
                or fmeta.get("variant") != "M1_ordered" or int(fmeta.get("universe", -1)) != u
                or fmeta.get("target_source_opened") is not False or fmeta.get("held_target_opened") is not False
                or sha256_file(npz_path) != fmeta.get("sha256") or npz_path.stat().st_size != int(fmeta.get("bytes", -1))
                or fmeta.get("encoder_loaded_state_sha256") != "d61dcf1789cf7ff17e59cba000a9c5246cd9d63703c6c1f2a0b04d7d5921373a"
                or fmeta.get("encoder_checkpoint_sha256") != "43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83"
                or fmeta.get("encoder_source_revision") != "8bb91c7dfe6336eb3839436aee4568d4b9bad0ed"
                or int(fmeta.get("batch_frames", -1)) != 8 or float(fmeta.get("clamp", -1.0)) != 20.0
                or int(fmeta.get("windows_per_frame", -1)) != 2 or int(fmeta.get("half_samples", -1)) != 1600):
            failures.append(f"feature cache meta invalid {aid}")
        slot_items = fmeta.get("slot_items", [])
        exp_slot_items = []
        for s in [int(x) for x in alloc["sorted_slots"]]:
            seg = next(x for x in alloc["slot_segments"] if int(x["slot"]) == s)
            exp_slot_items.append({"slot": int(s), "alias": slot_map[s], "start": int(seg["start"]), "end": int(seg["end_exclusive"])})
        if slot_items != exp_slot_items or list(fmeta.get("held_aliases", [])) != held_scans:
            failures.append(f"feature cache slot/held identity invalid {aid}")
        if set(x["alias"] for x in slot_items) & set(held_scans):
            failures.append(f"feature cache includes held scan {aid}")
        # Independent scaler provenance from filtered/resampled bases.
        masks: dict[str, np.ndarray] = {}
        raw_total = 0; sample_blocks = []
        for alias in sorted(set(x["alias"] for x in slot_items)):
            base = _G["filtered_bases"][alias]; n_samp = base.shape[1]
            mask = np.zeros(n_samp, dtype=bool); raw_alias = 0
            for item in slot_items:
                if item["alias"] != alias:
                    continue
                for j in range(int(item["start"]), int(item["end"])):
                    e = int(_G["filtered_ends"][alias][j])
                    if e - 3200 < 0 or e > n_samp:
                        raise P6DAError("independent UBM allocated window outside filtered base")
                    mask[e - 3200:e - 1600] = True; mask[e - 1600:e] = True; raw_alias += 3200
            uniq = int(mask.sum())
            if uniq <= 0 or raw_alias < uniq:
                failures.append(f"independent union count invalid {aid}/{alias}")
            masks[alias] = mask
            sample_blocks.append(base[:, mask].T.astype(np.float64, copy=False))
            raw_total += raw_alias
        samples_ind = np.concatenate(sample_blocks, axis=0) if len(sample_blocks) > 1 else sample_blocks[0]
        unique_total = int(sum(int(m.sum()) for m in masks.values()))
        if samples_ind.shape != (unique_total, 19) or not np.isfinite(samples_ind).all():
            failures.append(f"independent scaler sample matrix invalid {aid}")
        rs = RobustScaler().fit(samples_ind)
        center_ind = np.asarray(rs.center_, dtype=np.float64); scale_ind = np.asarray(rs.scale_, dtype=np.float64)
        meta_center = np.asarray(fmeta.get("scaler_center", []), dtype=np.float64)
        meta_scale = np.asarray(fmeta.get("scaler_scale", []), dtype=np.float64)
        if meta_center.shape != (19,) or meta_scale.shape != (19,):
            failures.append(f"feature meta scaler shape invalid {aid}")
        else:
            maxd["ubm_input_scaler_center"] = max(maxd["ubm_input_scaler_center"], float(np.max(np.abs(meta_center - center_ind))))
            maxd["ubm_input_scaler_scale"] = max(maxd["ubm_input_scaler_scale"], float(np.max(np.abs(meta_scale - scale_ind))))
        diag = fmeta.get("scaler_diagnostics", {})
        if (int(diag.get("unique_sample_count", -1)) != unique_total or int(diag.get("overlap_duplicates_removed", -1)) != raw_total - unique_total
                or int(diag.get("allocated_frames", -1)) != sum(int(x["end"]) - int(x["start"]) for x in slot_items)):
            failures.append(f"feature meta scaler diagnostics mismatch {aid}")
        ind_digest = hashlib.sha256(samples_ind.astype(np.float64).tobytes()).hexdigest()
        if ind_digest != fmeta.get("scaler_fit_sample_sha256_private"):
            failures.append(f"feature meta sample digest mismatch {aid}")
        scaler_checks += 1
        # Independent outer ridge refit on cached target-free UBM alternative features + fit targets only.
        with np.load(npz_path, allow_pickle=False) as z:
            if set(z.files) != {"train_features", "held_features"}:
                failures.append(f"feature npz keys invalid {aid}"); continue
            Xtr = np.asarray(z["train_features"]); Xhe = np.asarray(z["held_features"])
        if Xtr.shape != (int(alloc["budget"]), 1536) or Xhe.shape != (len(held_scans), SUPPORT_COUNT, 1536) or Xtr.dtype != np.float32 or Xhe.dtype != np.float32:
            failures.append(f"feature npz shape/dtype invalid {aid}")
        ychunks = []
        for item in slot_items:
            al = item["alias"]; seg = next(x for x in alloc["slot_segments"] if int(x["slot"]) == int(item["slot"]))
            ychunks.append(np.asarray(fit_targets[al][int(seg["start"]):int(seg["end_exclusive"])], dtype=np.float64))
        Ytr = np.concatenate(ychunks, axis=0)
        if Ytr.shape != (int(alloc["budget"]), 64):
            failures.append(f"training target shape invalid {aid}")
        alpha_norm = float(_G["alpha_maps"]["M1_ordered"][aid])
        own_arr, own_pred, own_info = rp_ubm_fit_predict(Xtr, Ytr, Xhe, alpha_norm)
        idir = root / "artifacts" / "ubm_alternative" / aid; pdir = root / "predictions" / "ubm_alternative" / aid
        idx = load_json(idir / f"u{u}.index.json"); rec = idx["records"][0]
        if idx.get("variant") != aid or int(idx.get("universe", -1)) != u or str(rec.get("allocation_id")) != aid:
            failures.append(f"production UBM shard identity mismatch {aid}")
        if float(rec.get("selected_alpha_normalized", -1.0)) != alpha_norm:
            failures.append(f"production UBM alpha mismatch {aid}")
        art_mm = np.memmap(idir / f"u{u}.bin", dtype=np.uint8, mode="r")
        pred_mm = np.memmap(pdir / f"u{u}.bin", dtype=np.uint8, mode="r")
        try:
            for nm, own_arr_val in own_arr.items():
                prod = _rp_view(art_mm, rec["artifact_arrays"][nm], f"ubm/{aid}/{nm}")
                d = float(np.max(np.abs(prod.astype(np.float64) - own_arr_val)))
                keymap = {"feature_mean": "scaler_mean", "feature_scale": "scaler_scale", "singular_values": "singular_values",
                          "coef": "coef", "intercept": "intercept"}
                maxd[keymap[nm]] = max(maxd[keymap[nm]], d)
            prod_pred = _rp_view(pred_mm, rec["prediction"], f"ubm/{aid}/prediction")
            if prod_pred.shape != (len(held_scans), SUPPORT_COUNT, 64) or prod_pred.dtype != np.float32 or not np.isfinite(prod_pred).all():
                failures.append(f"production UBM prediction invalid {aid}")
            d_abs = float(np.max(np.abs(prod_pred.astype(np.float64) - own_pred.astype(np.float64))))
            d_rel = float(np.max(np.abs(prod_pred.astype(np.float64) - own_pred.astype(np.float64)) / np.maximum(np.abs(prod_pred.astype(np.float64)), 1e-12)))
            maxd["pred_abs"] = max(maxd["pred_abs"], d_abs); maxd["pred_rel"] = max(maxd["pred_rel"], d_rel)
            count += 1
        finally:
            del art_mm, pred_mm
    return {"universe": u, "records_compared": count, "scaler_provenance_checks": scaler_checks,
            "max_differences": maxd, "failures": failures[:20], "failure_count": len(failures)}


# ======================= independent scoring replay =======================
def rp_scan_metrics(P: np.ndarray, Y: np.ndarray, ref_var: np.ndarray, fit_var: np.ndarray):
    P = np.asarray(P, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    if P.shape != (SUPPORT_COUNT, 64) or Y.shape != (SUPPORT_COUNT, 64) or not (np.isfinite(P).all() and np.isfinite(Y).all()):
        raise P6DAError("independent scoring prediction/target invalid")
    ref = np.asarray(ref_var, dtype=np.float64); fitv = np.asarray(fit_var, dtype=np.float64)
    err = Y - P; mse_roi = np.mean(err * err, axis=0)
    mu_p = P.mean(axis=0); mu_y = Y.mean(axis=0)
    dp = P - mu_p[None, :]; dy = Y - mu_y[None, :]
    var_p = np.mean(dp * dp, axis=0); var_y = np.mean(dy * dy, axis=0)
    if np.any(var_y <= 1e-12):
        raise P6DAError("independent scoring target variance too small")
    cov = np.mean(dp * dy, axis=0)
    sp = np.sqrt(var_p); sy = np.sqrt(var_y)
    mask = (sp > 0.0) & (sy > 0.0)
    rho = np.zeros(64, dtype=np.float64)
    rho[mask] = cov[mask] / (sp[mask] * sy[mask])
    rho = np.clip(rho, -1.0, 1.0)
    pear = np.where(var_p <= 1e-24, 0.0, np.where(mask, cov / np.where(mask, sp * sy, 1.0), 0.0))
    pear = np.clip(pear, -1.0, 1.0)
    r2 = 1.0 - np.sum(err * err, axis=0) / np.sum(dy * dy, axis=0)
    bias = mu_p - mu_y
    b2 = float(np.mean(bias * bias / ref)); a2 = float(np.mean((sp - rho * sy) ** 2 / ref))
    u = float(np.mean(var_y * (1.0 - rho * rho) / ref)); s2 = float(np.mean((sp - sy) ** 2 / ref))
    rterm = float(np.mean(2.0 * sp * sy * (1.0 - rho) / ref))
    nmse_roi = mse_roi / ref; nmse = float(np.mean(nmse_roi))
    if abs(b2 + a2 + u - nmse) > 1e-8 or abs(b2 + s2 + rterm - nmse) > 1e-8:
        raise P6DAError("independent decomposition closure failure")
    md = {"common_reference_nmse": nmse, "raw_mse": float(np.mean(mse_roi)),
          "pearson_r": float(np.mean(pear)), "r2_eval": float(np.mean(r2)),
          "bias": float(np.mean(bias)), "prediction_variance": float(np.mean(var_p)),
          "target_variance": float(np.mean(var_y)), "budget_local_nmse": float(np.mean(mse_roi / fitv)),
          "B2_var": b2, "A2_var": a2, "U_var": u, "S2_var": s2, "R_var": rterm}
    vy_safe = np.where(var_y > 0.0, var_y, 1.0)
    slope = np.where(var_y > 0.0, cov / vy_safe, 0.0); intercept = mu_p - slope * mu_y
    dg = {"constant_prediction_roi_count": float(np.sum(var_p <= 1e-24)),
          "near_constant_prediction_roi_count": float(np.sum(var_p <= 1e-12)),
          "weak_pearson_roi_count": float(np.sum(np.abs(pear) < 0.05)),
          "calibration_slope_pred_on_target": float(np.mean(slope)),
          "calibration_intercept_pred_on_target": float(np.mean(intercept))}
    return md, dg


def rp_score_all(root: Path, pre: Mapping[str, Any], rb: Mapping[str, Any], manifest: Mapping[str, Any], targets: Mapping[str, np.ndarray]):
    allocs = p6d_allocations(manifest); alloc_by_id = {str(a["allocation_id"]): a for a in allocs}
    ref_var_by_u = {}; ref_summary = {}
    for u in range(4):
        fit_aliases = rb["folds_by_universe"][str(u)]["fit_scans"]
        joined = np.concatenate([targets[a] for a in fit_aliases], axis=0)
        var = joined.var(axis=0, ddof=0)
        if not np.isfinite(var).all() or np.any(var <= 1e-12):
            raise P6DAError("independent common-reference variance invalid")
        ref_var_by_u[u] = var
        ref_summary[str(u)] = {"fit_scan_count": len(fit_aliases), "fit_participant_count": 9,
                               "support_frames": SUPPORT_COUNT, "joined_frames": int(len(joined)),
                               "variance_ddof": 0, "variance_sha256_private": _sha_bytes(var.tobytes())}
    budget_fit_var = {}
    for alloc in allocs:
        u = int(alloc["universe"]); aid = str(alloc["allocation_id"])
        slot_map = {int(s["slot"]): str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]}
        segs = []
        for seg in alloc["slot_segments"]:
            al = slot_map[int(seg["slot"])]; st, en = int(seg["start"]), int(seg["end_exclusive"])
            segs.append(targets[al][st:en])
        joined = np.concatenate(segs, axis=0)
        var = joined.var(axis=0, ddof=0)
        if not np.isfinite(var).all() or np.any(var <= 1e-12):
            raise P6DAError("independent budget-local variance invalid")
        budget_fit_var[aid] = var
    p_index = {pa: i for i, pa in enumerate(sorted(rb["participant_alias_to_id"].keys()))}
    participant_universe = {}
    for u in range(4):
        for pa in rb["folds_by_universe"][str(u)]["held_participants"]:
            participant_universe[p_index[pa]] = u
    trans_keys = [{"group": "transductive", "variant": v, "arm": "A", "pca_rank": None, "budget": int(b), "n_participants": int(n)}
                  for v in PRIMARY_VARIANTS for b in BUDGETS for n in NS]
    ubm_keys = [{"group": "ubm_alternative", "variant": "M1_ordered", "arm": "A", "pca_rank": None, "budget": int(b), "n_participants": int(n)}
                for b in BUDGETS for n in NS]
    group_keys = trans_keys + ubm_keys
    gidx = {(k["group"], k["variant"], k["arm"], k["pca_rank"], int(k["budget"]), int(k["n_participants"])): i for i, k in enumerate(group_keys)}
    metric_arrays = {m: np.full((28, 12, 12), np.nan, dtype=np.float64) for m in METRIC_NAMES}
    diag_arrays = {d: np.full((28, 12, 12), np.nan, dtype=np.float64) for d in DIAG_NAMES}
    # Transductive scoring from production predictions.
    for v in PRIMARY_VARIANTS:
        for u in range(4):
            idir = root / "artifacts" / "transductive" / v; pdir = root / "predictions" / "transductive" / v
            idx = load_json(idir / f"u{u}.index.json")
            pmm = np.memmap(pdir / f"u{u}.bin", dtype=np.uint8, mode="r")
            expected_pidx = {p_index[pa] for pa in rb["folds_by_universe"][str(u)]["held_participants"]}
            buckets: dict[str, dict[int, dict[str, list[float]]]] = {}
            try:
                for rec in idx["records"]:
                    aid = str(rec["allocation_id"]); h = str(rec["held_scan_alias"])
                    pred = _rp_view(pmm, rec["prediction"], "replay trans prediction")
                    md, dg = rp_scan_metrics(pred, targets[h], ref_var_by_u[u], budget_fit_var[aid])
                    pa = rb["scan_alias_to_participant_alias"][h]; pidx = p_index[pa]
                    bkt = buckets.setdefault(aid, {}).setdefault(pidx, {m: [] for m in METRIC_NAMES + DIAG_NAMES})
                    for m in METRIC_NAMES:
                        bkt[m].append(md[m])
                    for dn in DIAG_NAMES:
                        bkt[dn].append(dg[dn])
            finally:
                del pmm
            for aid, pb in buckets.items():
                alloc = alloc_by_id[aid]
                if set(pb) != expected_pidx:
                    raise P6DAError("independent transductive participant coverage mismatch")
                gi = gidx[("transductive", v, "A", None, int(alloc["budget"]), int(alloc["n_participants"]))]
                draw = int(alloc["draw"])
                for pidx in expected_pidx:
                    for m in METRIC_NAMES:
                        metric_arrays[m][gi, draw, pidx] = float(np.mean(pb[pidx][m]))
                    for dn in DIAG_NAMES:
                        diag_arrays[dn][gi, draw, pidx] = float(np.mean(pb[pidx][dn]))
    # UBM alternative scoring from production predictions.
    for alloc in allocs:
        aid = str(alloc["allocation_id"]); u = int(alloc["universe"])
        idir = root / "artifacts" / "ubm_alternative" / aid; pdir = root / "predictions" / "ubm_alternative" / aid
        idx = load_json(idir / f"u{u}.index.json"); rec = idx["records"][0]
        pmm = np.memmap(pdir / f"u{u}.bin", dtype=np.uint8, mode="r")
        expected_pidx = {p_index[pa] for pa in rb["folds_by_universe"][str(u)]["held_participants"]}
        try:
            pred = _rp_view(pmm, rec["prediction"], "replay ubm prediction")
            if pred.shape != (len(rec["held_scan_aliases"]), SUPPORT_COUNT, 64):
                raise P6DAError("independent UBM prediction shape invalid")
            per_p = {}
            for hi, h in enumerate(rec["held_scan_aliases"]):
                md, dg = rp_scan_metrics(pred[hi], targets[h], ref_var_by_u[u], budget_fit_var[aid])
                pidx = p_index[rb["scan_alias_to_participant_alias"][h]]
                bkt = per_p.setdefault(pidx, {m: [] for m in METRIC_NAMES + DIAG_NAMES})
                for m in METRIC_NAMES:
                    bkt[m].append(md[m])
                for dn in DIAG_NAMES:
                    bkt[dn].append(dg[dn])
        finally:
            del pmm
        if set(per_p) != expected_pidx:
            raise P6DAError("independent UBM participant coverage mismatch")
        gi = gidx[("ubm_alternative", "M1_ordered", "A", None, int(alloc["budget"]), int(alloc["n_participants"]))]
        draw = int(alloc["draw"])
        for pidx in expected_pidx:
            for m in METRIC_NAMES:
                metric_arrays[m][gi, draw, pidx] = float(np.mean(per_p[pidx][m]))
            for dn in DIAG_NAMES:
                diag_arrays[dn][gi, draw, pidx] = float(np.mean(per_p[pidx][dn]))
    for m in METRIC_NAMES:
        if not np.isfinite(metric_arrays[m]).all():
            raise P6DAError(f"independent metric array incomplete {m}")
    for dn in DIAG_NAMES:
        if not np.isfinite(diag_arrays[dn]).all():
            raise P6DAError(f"independent diag array incomplete {dn}")
    return metric_arrays, diag_arrays, group_keys, gidx, ref_var_by_u, ref_summary, budget_fit_var, participant_universe


# ======================= independent summary / analysis comparisons =======================
def rp_summ(v: Any, include_values: bool = False) -> dict[str, Any]:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return {"mean": None, "sd_population": None, "sd_sample": None, "median": None, "min": None, "max": None,
                "q25": None, "q75": None, "n": 0}
    out = {"mean": float(np.mean(a)), "sd_population": float(np.std(a, ddof=0)),
           "sd_sample": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
           "median": float(np.median(a)), "min": float(np.min(a)), "max": float(np.max(a)),
           "q25": float(np.percentile(a, 25)), "q75": float(np.percentile(a, 75)),
           "negative_count": int(np.sum(a < 0.0)), "positive_count": int(np.sum(a > 0.0)), "n": int(a.size)}
    if include_values:
        out["sorted_anonymized_values"] = [float(x) for x in sorted(a.tolist())]
    return out


class _Compare:
    def __init__(self):
        self.max_abs = 0.0; self.max_rel = 0.0; self.checks = 0; self.failures: list[str] = []

    def num(self, path: str, prod: Any, own: float, atol: float = 1e-8, rtol: float = 1e-8) -> None:
        self.checks += 1
        if prod is None or own is None or not isinstance(prod, (int, float, np.floating, np.integer)) or not np.isfinite(float(prod)) or not np.isfinite(float(own)):
            self.failures.append(f"bad numeric at {path}: prod={prod!r} own={own!r}"); return
        d = abs(float(prod) - float(own)); r = d / max(abs(float(prod)), 1e-12)
        self.max_abs = max(self.max_abs, d); self.max_rel = max(self.max_rel, r)
        if not np.isclose(float(prod), float(own), atol=atol, rtol=rtol):
            self.failures.append(f"mismatch at {path}: prod={prod} own={own} diff={d}")

    def vec(self, path: str, prod: Any, own: np.ndarray, atol: float = 1e-8) -> None:
        self.checks += 1
        pa = np.asarray(prod, dtype=np.float64); oa = np.asarray(own, dtype=np.float64)
        if pa.shape != oa.shape:
            self.failures.append(f"shape mismatch at {path}: {pa.shape} vs {oa.shape}"); return
        d = float(np.max(np.abs(pa - oa))) if pa.size else 0.0
        self.max_abs = max(self.max_abs, d)
        if d > atol:
            self.failures.append(f"vector mismatch at {path}: max_abs={d}")

    def tree(self, path: str, prod: Any, own: Any, atol: float = 1e-10, rtol: float = 1e-10) -> None:
        if isinstance(prod, dict):
            if not isinstance(own, dict):
                self.failures.append(f"tree type mismatch at {path}: prod dict own {type(own).__name__}"); return
            if set(prod) != set(own):
                self.failures.append(f"tree key mismatch at {path}: missing={sorted(set(prod)-set(own))[:4]} extra={sorted(set(own)-set(prod))[:4]}"); return
            for k in sorted(prod, key=str):
                self.tree(f"{path}/{k}", prod[k], own[k], atol, rtol)
            return
        if isinstance(prod, list):
            if not isinstance(own, list) or len(prod) != len(own):
                self.failures.append(f"tree list mismatch at {path}: prod len {len(prod)} own {len(own) if isinstance(own,list) else type(own).__name__}"); return
            for i, (pv, ov) in enumerate(zip(prod, own)):
                self.tree(f"{path}[{i}]", pv, ov, atol, rtol)
            return
        if prod is None or own is None:
            self.checks += 1
            if prod is not None or own is not None:
                self.failures.append(f"tree null mismatch at {path}: {prod!r} vs {own!r}")
            return
        if isinstance(prod, (bool, str)) or isinstance(own, (bool, str)):
            self.checks += 1
            if prod != own:
                self.failures.append(f"tree scalar mismatch at {path}: {prod!r} vs {own!r}")
            return
        self.num(path, prod, own, atol, rtol)


def rp_compare_intervention_analysis(cmp: _Compare, prod: Mapping[str, Any], metric_arrays: Mapping[str, np.ndarray],
                                     diag_arrays: Mapping[str, np.ndarray], group_keys: list[dict[str, Any]],
                                     gidx: Mapping[tuple, int], b1_arr: Mapping[str, np.ndarray], b1_res: Mapping[str, Any],
                                     participant_universe: Mapping[int, int], tol_p: float) -> None:
    b1_gidx = {}
    for i, k in enumerate(b1_res["group_keys"]):
        b1_gidx[(k.get("group"), k.get("variant"), k.get("arm"), k.get("pca_rank"), int(k.get("budget", -1)), int(k.get("n_participants", -1)))] = i
    def b1i(v: str, arm: str, b: int, n: int) -> int:
        return b1_gidx[("primary", v, arm, None, int(b), int(n))]
    # Condition summaries.
    for i, k in enumerate(group_keys):
        ck = f"{k['group']}|{k['variant']}|{k['arm']}|{k['pca_rank']}|B{k['budget']}|N{k['n_participants']}"
        p = prod["condition_summaries"][ck]; nm = metric_arrays["common_reference_nmse"][i]
        cmp.num(f"cond/{ck}/nmse_mean", p["condition_nmse_mean"], float(nm.mean()))
        cmp.num(f"cond/{ck}/nmse_sd", p["condition_nmse_participant_sd_sample"], float(np.std(nm.mean(axis=0), ddof=1)))
        cmp.vec(f"cond/{ck}/per_draw", p["per_draw_condition_mean"], nm.mean(axis=1), tol_p)
        cmp.vec(f"cond/{ck}/sorted_part", p["condition_nmse_participant_values_sorted_anonymized"], np.sort(nm.mean(axis=0)), tol_p)
        for m in METRIC_NAMES:
            cmp.num(f"cond/{ck}/{m}", p["metric_means"][m], float(metric_arrays[m][i].mean()))
        for dn in DIAG_NAMES:
            dd = p["diagnostic_summaries"][dn]; arr = diag_arrays[dn][i]
            if dn in CALIB_DIAG_NAMES:
                cmp.num(f"diag/{ck}/{dn}/mean", dd["mean"], float(np.mean(arr)))
                cmp.num(f"diag/{ck}/{dn}/median", dd["median"], float(np.median(arr)))
            else:
                cmp.num(f"diag/{ck}/{dn}/mean", dd["mean_per_scan_roi_count"], float(np.mean(arr)))
                cmp.num(f"diag/{ck}/{dn}/sum", dd["sum_across_draws_participants"], float(np.sum(arr)))
    # Condition change helper checks.
    def check_change(prod_block: Mapping[str, Any], prefix: str, gi: int, bi: int) -> None:
        for m in METRIC_NAMES:
            tp = metric_arrays[m][gi].mean(axis=0); bp = b1_arr[m][bi].mean(axis=0); dl = tp - bp
            for tag, vals, inc in (("intervention", tp, False), ("baseline", bp, False), ("delta", dl, True)):
                own = rp_summ(vals, include_values=inc); pp = prod_block[m][tag]
                for key in ("mean", "sd_population", "median", "min", "max", "negative_count", "positive_count"):
                    cmp.num(f"{prefix}/{m}/{tag}/{key}", pp[key], own[key])
                if inc:
                    cmp.vec(f"{prefix}/{m}/{tag}/values", pp["sorted_anonymized_values"], np.asarray(own["sorted_anonymized_values"]), tol_p)
    for v in PRIMARY_VARIANTS:
        for b in BUDGETS:
            for n in NS:
                gi = gidx[("transductive", v, "A", None, int(b), int(n))]; bi = b1i(v, "A", int(b), int(n))
                check_change(prod["transductive_condition_change_vs_baseline_ArmA"][f"{v}|B{b}|N{n}"],
                             f"trans_change/{v}/B{b}/N{n}", gi, bi)
    # Transductive interactions.
    for fam in ("C2", "F1", "F2", "M1", "M2"):
        rv = next(v for v in PRIMARY_VARIANTS if v.startswith(fam))
        for b in (1440, 720):
            key = f"{fam}|B{b}"; pb = prod["transductive_interaction_contrasts_vs_C1"][key]
            it3 = gidx[("transductive", rv, "A", None, int(b), 3)]; it9 = gidx[("transductive", rv, "A", None, int(b), 9)]
            ic3 = gidx[("transductive", "C1_ordered", "A", None, int(b), 3)]; ic9 = gidx[("transductive", "C1_ordered", "A", None, int(b), 9)]
            ib_t3 = b1i(rv, "A", int(b), 3); ib_t9 = b1i(rv, "A", int(b), 9)
            ib_c3 = b1i("C1_ordered", "A", int(b), 3); ib_c9 = b1i("C1_ordered", "A", int(b), 9)
            for m in METRIC_NAMES:
                Gt_b = b1_arr[m][ib_t3].mean(0) - b1_arr[m][ib_t9].mean(0)
                Gc_b = b1_arr[m][ib_c3].mean(0) - b1_arr[m][ib_c9].mean(0)
                Gt_t = metric_arrays[m][it3].mean(0) - metric_arrays[m][it9].mean(0)
                Gc_t = metric_arrays[m][ic3].mean(0) - metric_arrays[m][ic9].mean(0)
                I_b = Gt_b - Gc_b; I_t = Gt_t - Gc_t
                # baseline/transductive fold-draw summary core fields
                for regime in ("baseline", "transductive"):
                    if regime == "baseline":
                        G_t_p, G_r_p = Gt_b, Gc_b
                        draw_vals = np.asarray([float((b1_arr[m][ib_t3, d].mean() - b1_arr[m][ib_t9, d].mean()) - (b1_arr[m][ib_c3, d].mean() - b1_arr[m][ib_c9, d].mean())) for d in range(12)])
                    else:
                        G_t_p, G_r_p = Gt_t, Gc_t
                        draw_vals = np.asarray([float((metric_arrays[m][it3, d].mean() - metric_arrays[m][it9, d].mean()) - (metric_arrays[m][ic3, d].mean() - metric_arrays[m][ic9, d].mean())) for d in range(12)])
                    I_p = G_t_p - G_r_p
                    pr = pb[regime][m]
                    cmp.num(f"trans_I/{key}/{m}/{regime}/G_target", pr["G_target"]["mean"], float(np.mean(G_t_p)))
                    cmp.num(f"trans_I/{key}/{m}/{regime}/G_ref_C1", pr["G_ref_C1"]["mean"], float(np.mean(G_r_p)))
                    cmp.num(f"trans_I/{key}/{m}/{regime}/I_mean", pr["I"]["mean"], float(np.mean(I_p)))
                    cmp.vec(f"trans_I/{key}/{m}/{regime}/I_values", pr["I"]["sorted_anonymized_values"], np.sort(I_p), tol_p)
                    fold_means = [float(np.mean([I_p[p] for p in range(12) if participant_universe[p] == u])) for u in range(4)]
                    cmp.vec(f"trans_I/{key}/{m}/{regime}/fold", pr["I_fold_means_u0_to_u3"], np.asarray(fold_means), tol_p)
                    cmp.vec(f"trans_I/{key}/{m}/{regime}/draw", pr["I_per_draw"], draw_vals, tol_p)
                pe = pb["delta_and_reference_sensitivity"][m]
                cmp.num(f"trans_delta/{key}/{m}/base_Gt", pe["baseline_G_target"]["mean"], float(np.mean(Gt_b)))
                cmp.num(f"trans_delta/{key}/{m}/base_Gc", pe["baseline_G_ref_C1"]["mean"], float(np.mean(Gc_b)))
                cmp.num(f"trans_delta/{key}/{m}/trans_Gt", pe["transductive_G_target"]["mean"], float(np.mean(Gt_t)))
                cmp.num(f"trans_delta/{key}/{m}/trans_Gc", pe["transductive_G_ref_C1"]["mean"], float(np.mean(Gc_t)))
                cmp.num(f"trans_delta/{key}/{m}/base_I", pe["baseline_I"]["mean"], float(np.mean(I_b)))
                cmp.num(f"trans_delta/{key}/{m}/trans_I", pe["transductive_I"]["mean"], float(np.mean(I_t)))
                cmp.num(f"trans_delta/{key}/{m}/delta_Gt", pe["delta_G_target"]["mean"], float(np.mean(Gt_t - Gt_b)))
                cmp.num(f"trans_delta/{key}/{m}/delta_Gc", pe["delta_G_ref_C1"]["mean"], float(np.mean(Gc_t - Gc_b)))
                cmp.num(f"trans_delta/{key}/{m}/delta_I", pe["delta_I_within_regime"]["mean"], float(np.mean(I_t - I_b)))
                cmp.num(f"trans_delta/{key}/{m}/cross_ref", pe["cross_reference_transductive_target_vs_baseline_C1"]["mean"], float(np.mean(Gt_t - Gc_b)))
                cmp.num(f"trans_delta/{key}/{m}/sign_flips", pe["delta_I_sign_flip_count"], float(np.sum(np.sign(I_t) != np.sign(I_b))))
    # UBM condition changes and interactions.
    for b in BUDGETS:
        for n in NS:
            gi = gidx[("ubm_alternative", "M1_ordered", "A", None, int(b), int(n))]
            pb = prod["ubm_alternative_condition_change_vs_baseline_ArmA"][f"M1_ordered|B{b}|N{n}"]
            check_change(pb["vs_baseline_M1_ordered"], f"ubm_change_M1/{b}/{n}", gi, b1i("M1_ordered", "A", int(b), int(n)))
            check_change(pb["vs_baseline_C1_ordered"], f"ubm_change_C1/{b}/{n}", gi, b1i("C1_ordered", "A", int(b), int(n)))
    for b in (1440, 720):
        key = f"M1_ordered|B{b}"; pb = prod["ubm_alternative_interaction_contrasts_vs_C1"][key]
        it3 = gidx[("ubm_alternative", "M1_ordered", "A", None, int(b), 3)]; it9 = gidx[("ubm_alternative", "M1_ordered", "A", None, int(b), 9)]
        ib_t3 = b1i("M1_ordered", "A", int(b), 3); ib_t9 = b1i("M1_ordered", "A", int(b), 9)
        ib_c3 = b1i("C1_ordered", "A", int(b), 3); ib_c9 = b1i("C1_ordered", "A", int(b), 9)
        for m in METRIC_NAMES:
            Gt_b = b1_arr[m][ib_t3].mean(0) - b1_arr[m][ib_t9].mean(0)
            Gc_b = b1_arr[m][ib_c3].mean(0) - b1_arr[m][ib_c9].mean(0)
            Gt_a = metric_arrays[m][it3].mean(0) - metric_arrays[m][it9].mean(0)
            I_b = Gt_b - Gc_b; I_a = Gt_a - Gc_b
            for regime, I_p in (("baseline", I_b), ("ubm_alternative", I_a)):
                pr = pb[regime][m]
                cmp.num(f"ubm_I/{key}/{m}/{regime}/I", pr["I"]["mean"], float(np.mean(I_p)))
                cmp.vec(f"ubm_I/{key}/{m}/{regime}/values", pr["I"]["sorted_anonymized_values"], np.sort(I_p), tol_p)
                fold_means = [float(np.mean([I_p[p] for p in range(12) if participant_universe[p] == u])) for u in range(4)]
                cmp.vec(f"ubm_I/{key}/{m}/{regime}/fold", pr["I_fold_means_u0_to_u3"], np.asarray(fold_means), tol_p)
            pe = pb["delta_and_reference_sensitivity"][m]
            cmp.num(f"ubm_delta/{key}/{m}/base_Gt", pe["baseline_G_target"]["mean"], float(np.mean(Gt_b)))
            cmp.num(f"ubm_delta/{key}/{m}/base_Gc", pe["baseline_G_ref_C1"]["mean"], float(np.mean(Gc_b)))
            cmp.num(f"ubm_delta/{key}/{m}/alt_Gt", pe["ubm_alternative_G_target"]["mean"], float(np.mean(Gt_a)))
            cmp.num(f"ubm_delta/{key}/{m}/base_I", pe["baseline_I"]["mean"], float(np.mean(I_b)))
            cmp.num(f"ubm_delta/{key}/{m}/alt_I", pe["ubm_alternative_I"]["mean"], float(np.mean(I_a)))
            cmp.num(f"ubm_delta/{key}/{m}/delta_Gt", pe["delta_G_target"]["mean"], float(np.mean(Gt_a - Gt_b)))
            cmp.num(f"ubm_delta/{key}/{m}/delta_I", pe["delta_I_within_fixed_C1_reference"]["mean"], float(np.mean(I_a - I_b)))
            cmp.num(f"ubm_delta/{key}/{m}/sign_flips", pe["delta_I_sign_flip_count"], float(np.sum(np.sign(I_a) != np.sign(I_b))))


# ======================= independent Task-1 verification =======================
def rp_spec_metrics(s: np.ndarray, n_fit: int, d: int) -> dict[str, Any]:
    s = np.asarray(s, dtype=np.float64).reshape(-1); s = s[np.isfinite(s)]
    pos = s > 0.0; rank = int(np.sum(pos)); rank_cap = int(min(d, max(n_fit - 1, 0)))
    lam = (s * s) / float(max(n_fit - 1, 1)); tot = float(np.sum(lam))
    if rank == 0 or tot <= 0.0:
        return {"rank": 0, "nullity": int(d), "rank_cap": rank_cap, "participation_ratio": 0.0, "entropy_effective_rank": 0.0,
                "rank90_count": 0, "rank90_fraction": 0.0, "rank95_count": 0, "rank95_fraction": 0.0,
                "rank99_count": 0, "rank99_fraction": 0.0, "condition_number": None, "leading_variance_fraction": 0.0,
                "top5_variance_fraction": 0.0, "smallest_positive_s": None, "largest_s": 0.0}
    lam_pos = lam[pos]; q = lam_pos / tot
    pr = float((lam_pos.sum() ** 2) / np.sum(lam_pos * lam_pos))
    er = float(np.exp(-np.sum(q * np.log(q))))
    cum = np.cumsum(lam_pos) / tot
    def rk(th: float) -> int:
        return int(min(int(np.searchsorted(cum, th, side="left")) + 1, len(cum)))
    r90, r95, r99 = rk(0.90), rk(0.95), rk(0.99)
    sp = s[pos]; smax = float(np.max(sp)); smin = float(np.min(sp))
    return {"rank": rank, "nullity": int(max(d - rank, 0)), "rank_cap": rank_cap,
            "participation_ratio": pr, "entropy_effective_rank": er,
            "rank90_count": r90, "rank90_fraction": r90 / float(d),
            "rank95_count": r95, "rank95_fraction": r95 / float(d),
            "rank99_count": r99, "rank99_fraction": r99 / float(d),
            "condition_number": float(smax / smin) if smin > 0 else None,
            "leading_variance_fraction": float(lam_pos[0] / tot), "top5_variance_fraction": float(lam_pos[:5].sum() / tot),
            "smallest_positive_s": smin, "largest_s": smax}


def rp_autocorr(x: np.ndarray, ks=(5, 10, 20)) -> dict[str, Any]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    T = arr.shape[0]; c = arr - arr.mean(axis=0, keepdims=True); den = np.sum(c * c, axis=0)
    const = den <= 1e-30; den_safe = np.where(const, 1.0, den); maxK = max(ks)
    rho = np.zeros((maxK, arr.shape[1]), dtype=np.float64)
    for k in range(1, maxK + 1):
        rho[k - 1] = np.where(const, 0.0, np.sum(c[:T - k] * c[k:], axis=0) / den_safe)
    out: dict[str, Any] = {"constant_roi_count": int(np.sum(const)), "constant_roi_fraction": float(np.mean(const))}
    nc = ~const
    for K in ks:
        w = np.asarray([1.0 - k / (K + 1.0) for k in range(1, K + 1)])
        tau_raw = 1.0 + 2.0 * (w[:, None] * rho[:K]).sum(axis=0)
        tau_clamped = np.maximum(1.0, tau_raw)
        ess_raw = T / np.maximum(tau_raw, 1e-12); ess_clamped = T / tau_clamped
        out[f"K{K}"] = {
            "tau_raw_mean": float(np.mean(tau_raw[nc])) if np.any(nc) else None,
            "tau_raw_median": float(np.median(tau_raw[nc])) if np.any(nc) else None,
            "tau_raw_min": float(np.min(tau_raw[nc])) if np.any(nc) else None,
            "tau_raw_max": float(np.max(tau_raw[nc])) if np.any(nc) else None,
            "tau_raw_q25": float(np.percentile(tau_raw[nc], 25)) if np.any(nc) else None,
            "tau_raw_q75": float(np.percentile(tau_raw[nc], 75)) if np.any(nc) else None,
            "tau_clamped_mean": float(np.mean(tau_clamped[nc])) if np.any(nc) else None,
            "tau_clamped_median": float(np.median(tau_clamped[nc])) if np.any(nc) else None,
            "tau_clamped_q25": float(np.percentile(tau_clamped[nc], 25)) if np.any(nc) else None,
            "tau_clamped_q75": float(np.percentile(tau_clamped[nc], 75)) if np.any(nc) else None,
            "ess_clamped_mean": float(np.mean(ess_clamped[nc])) if np.any(nc) else None,
            "ess_median": float(np.median(ess_clamped[nc])) if np.any(nc) else None,
            "ess_q25": float(np.percentile(ess_clamped[nc], 25)) if np.any(nc) else None,
            "ess_q75": float(np.percentile(ess_clamped[nc], 75)) if np.any(nc) else None,
            "ess_min": float(np.min(ess_clamped[nc])) if np.any(nc) else None,
            "ess_max": float(np.max(ess_clamped[nc])) if np.any(nc) else None,
            "ess_raw_mean": float(np.mean(ess_raw[nc])) if np.any(nc) else None,
            "ess_over_T_mean": float(np.mean(ess_clamped[nc] / T)) if np.any(nc) else None,
            "ess_over_T_median": float(np.median(ess_clamped[nc] / T)) if np.any(nc) else None,
            "rho_lag_means_nonconstant": [float(np.mean(rho[j, nc])) if np.any(nc) else None for j in range(K)],
        }
    ips = []
    for j in range(arr.shape[1]):
        if const[j]:
            ips.append(None); continue
        s_acc = 0.0
        for k in range(1, maxK + 1):
            if rho[k - 1, j] <= 0:
                break
            s_acc += rho[k - 1, j]
        tau = 1.0 + 2.0 * s_acc; ips.append((tau, T / max(1.0, tau)))
    valid = [v for v in ips if v is not None]
    out["secondary_ips_K20"] = {"n_nonconstant": len(valid),
                                 "tau_raw_mean": float(np.mean([v[0] for v in valid])) if valid else None,
                                 "tau_clamped_mean": float(np.mean([max(1.0, v[0]) for v in valid])) if valid else None,
                                 "ess_clamped_mean": float(np.mean([v[1] for v in valid])) if valid else None,
                                 "ess_over_T_mean": float(np.mean([v[1] / T for v in valid])) if valid else None}
    return out


def rp_verify_task1_fit_geometry(cmp: _Compare, pre: Mapping[str, Any], public_t1: Mapping[str, Any], manifest: Mapping[str, Any]) -> int:
    files = pre["pretrained_reuse"]["files"]
    fit_count = 0
    pub_rep = public_t1["fit_geometry"]["representations"]
    for kind, ids, dims in (("p6b1", PRIMARY_VARIANTS, PRIMARY_DIMS), ("p6c", RANDOM_IDS, {e: 800 for e in RANDOM_IDS})):
        for rep in ids:
            ms = []
            for u in range(4):
                role_i = f"{kind}_shard:{rep}:{u}:artifact_index"
                role_b = f"{kind}_shard:{rep}:{u}:artifact_bin"
                ip = Path(files[role_i]["path"]); bp = Path(files[role_b]["path"])
                if sha256_file(ip) != files[role_i]["sha256"]:
                    cmp.failures.append(f"task1 fit geometry index hash mismatch {role_i}")
                idx = load_json(ip)
                mm = np.memmap(bp, dtype=np.uint8, mode="r")
                try:
                    for rec in idx["records"]:
                        if str(rec.get("arm")) != "A" or rec.get("pca_rank") is not None:
                            continue
                        if kind == "p6b1" and (str(rec.get("variant")) != rep or str(rec.get("group")) != "primary"):
                            continue
                        if kind == "p6c" and str(rec.get("encoder_id")) != rep:
                            continue
                        s = _rp_view(mm, rec["artifact_arrays"]["singular_values"], f"t1sv/{kind}/{rep}/{u}").astype(np.float64)
                        m = rp_spec_metrics(s, int(rec["n_fit_rows"]), dims[rep])
                        m.update({"budget": int(rec["budget"]), "n_participants": int(rec["n_participants"]),
                                  "feature_zero_variance_count": int(rec.get("feature_zero_variance_count", -1))})
                        ms.append(m); fit_count += 1
                finally:
                    del mm
            exp_n = 432 if kind == "p6b1" else 192
            cmp.num(f"t1_fitgeom/{rep}/n_fits", pub_rep[rep]["n_fits_total"], float(len(ms)))
            cmp.num(f"t1_fitgeom/{rep}/nominal_d", pub_rep[rep]["nominal_dimension"], float(dims[rep]))
            if len(ms) != exp_n:
                cmp.failures.append(f"task1 fit geometry count mismatch {rep}: {len(ms)} != {exp_n}")
            ov = pub_rep[rep]["overall"]
            for pubk, mk in (("PR", "participation_ratio"), ("entropy_erank", "entropy_effective_rank"), ("rank", "rank"),
                             ("rank90_fraction", "rank90_fraction"), ("rank95_fraction", "rank95_fraction"), ("rank99_fraction", "rank99_fraction")):
                cmp.num(f"t1_fitgeom/{rep}/overall/{pubk}", ov[pubk]["mean"], float(np.mean([m[mk] for m in ms])))
            sum_bn = {}
            for m in ms:
                sum_bn.setdefault(f"B{m['budget']}_N{m['n_participants']}", []).append(m)
            for bn, sub in sum_bn.items():
                pb = pub_rep[rep]["by_budget_N"][bn]
                cmp.num(f"t1_fitgeom/{rep}/{bn}/n", pb["n_fits"], float(len(sub)))
                cmp.num(f"t1_fitgeom/{rep}/{bn}/PR", pb["PR"]["mean"], float(np.mean([m["participation_ratio"] for m in sub])))
                cmp.num(f"t1_fitgeom/{rep}/{bn}/erank", pb["entropy_erank"]["mean"], float(np.mean([m["entropy_effective_rank"] for m in sub])))
                cmp.num(f"t1_fitgeom/{rep}/{bn}/rank90_frac", pb["rank90_fraction"]["mean"], float(np.mean([m["rank90_fraction"] for m in sub])))
                cmp.num(f"t1_fitgeom/{rep}/{bn}/nullity", pb["nullity"]["mean"], float(np.mean([m["nullity"] for m in sub])))
                cmp.num(f"t1_fitgeom/{rep}/{bn}/lead1", pb["leading_variance_fraction"]["mean"], float(np.mean([m["leading_variance_fraction"] for m in sub])))
                cvals = [m["condition_number"] for m in sub if m["condition_number"] is not None]
                if cvals:
                    cmp.num(f"t1_fitgeom/{rep}/{bn}/cond_mean", pb["condition_number"]["mean"], float(np.mean(cvals)))
                cmp.num(f"t1_fitgeom/{rep}/{bn}/zero_var_mean", pb["feature_zero_variance_count"]["mean"], float(np.mean([m["feature_zero_variance_count"] for m in sub])))
    return fit_count


def rp_verify_task1_alpha(cmp: _Compare, pre: Mapping[str, Any], public_t1: Mapping[str, Any]) -> int:
    files = pre["pretrained_reuse"]["files"]; total = 0
    pub_reps = public_t1["alpha_df_boundary_near_tie"]["representations"]
    from p6b1_common import ALPHA_GRID_EXTENDED
    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal total
        total += len(rows)
        alphas = np.asarray([r["sel"] for r in rows]); dfs = np.asarray([r["df"] for r in rows])
        fracs = np.asarray([r["frac"] for r in rows]); actual = np.asarray([r["act"] for r in rows])
        ac_rels = [r["crel"] for r in rows if r["crel"] is not None]
        gaps = [r["gap"] for r in rows if r["gap"] is not None]
        return {
            "n_fits": len(rows),
            "selected_alpha_mean": float(np.mean(alphas)), "selected_alpha_median": float(np.median(alphas)),
            "selected_alpha_min": float(np.min(alphas)), "selected_alpha_max": float(np.max(alphas)),
            "achieved_df_mean": float(np.mean(dfs)), "achieved_df_median": float(np.median(dfs)),
            "achieved_df_fraction_mean": float(np.mean(fracs)),
            "alpha_actual_mean": float(np.mean(actual)),
            "arm_c_target_rel_error_max": (float(max(ac_rels)) if ac_rels else None),
            "boundary_lower_1e-7_count": int(np.sum(alphas == 1e-7)),
            "historical_1e3": int(np.sum(alphas == 1e3)), "intermediate_1e4": int(np.sum(alphas == 1e4)),
            "extended_1e5": int(np.sum(alphas == 1e5)),
            "interior_count": int(np.sum(~((alphas == 1e-7) | (alphas == 1e3) | (alphas == 1e4) | (alphas == 1e5)))),
            "boundary_any_hit_count": int(np.sum((alphas == 1e-7) | (alphas == 1e3) | (alphas == 1e4) | (alphas == 1e5))),
            "boundary_plus_interior_count": int(len(rows)),
            "boundary_plus_interior_equals_n_fits": bool(np.sum((alphas == 1e-7) | (alphas == 1e3) | (alphas == 1e4) | (alphas == 1e5)) + np.sum(~((alphas == 1e-7) | (alphas == 1e3) | (alphas == 1e4) | (alphas == 1e5))) == len(rows)),
            "second_best_relative_gap_zero_count": int(sum(1 for g in gaps if g == 0.0)) if gaps else 0,
            "gap_le_0.005_count": int(sum(1 for g in gaps if g <= 0.005)) if gaps else 0,
            "exact_tie_ge2_count": int(sum(1 for r in rows if r.get("tie") is not None and int(r["tie"]) >= 2)),
        }
    # Primary P6-B1.
    pub_rep = pub_reps
    for v in PRIMARY_VARIANTS:
        rows = []
        for u in range(4):
            role_i = f"p6b1_shard:{v}:{u}:artifact_index"
            idx = load_json(Path(files[role_i]["path"]))
            if sha256_file(Path(files[role_i]["path"])) != files[role_i]["sha256"]:
                cmp.failures.append(f"task1 alpha index hash mismatch {role_i}")
            for rec in idx["records"]:
                if rec.get("pca_rank") is not None or str(rec.get("group")) != "primary" or str(rec.get("variant")) != v:
                    continue
                curves = rec.get("inner_curves_extended")
                if curves is not None:
                    vals = np.asarray([float(curves[str(a)]) for a in ALPHA_GRID_EXTENDED], dtype=np.float64)
                    order = np.sort(vals); best = float(order[0]); gap = (float(order[1]) - best) / max(abs(best), 1e-12)
                else:
                    gap = None
                sel = float(rec["selected_alpha_normalized"]); df = float(rec["achieved_df"]); nfit = int(rec["n_fit_rows"])
                crel = abs(float(rec["arm_c_mapping"]["target_rel_error"])) if rec.get("arm_c_mapping") else None
                rows.append({"sel": sel, "df": df, "frac": df / nfit, "act": float(rec["alpha_actual"]), "crel": crel, "gap": gap,
                             "arm": str(rec["arm"]),
                             "tie": (int(np.sum(np.asarray([float(curves[str(a)]) for a in ALPHA_GRID_EXTENDED]) == np.min(np.asarray([float(curves[str(a)]) for a in ALPHA_GRID_EXTENDED])))) if curves is not None else None)})
        own = summarize(rows)
        pub = pub_rep[v]["overall"]
        cmp.num(f"t1_alpha/{v}/n_fits", pub["n_fits"], float(own["n_fits"]))
        cmp.num(f"t1_alpha/{v}/alpha_mean", pub["selected_alpha"]["mean"], own["selected_alpha_mean"])
        cmp.num(f"t1_alpha/{v}/df_mean", pub["achieved_df"]["mean"], own["achieved_df_mean"])
        cmp.num(f"t1_alpha/{v}/df_frac_mean", pub["achieved_df_fraction"]["mean"], own["achieved_df_fraction_mean"])
        for pk, ok in (("boundary_lower_1e-7_count", "boundary_lower_1e-7_count"),
                       ("boundary_historical_upper_1e3_count", "historical_1e3"),
                       ("boundary_intermediate_1e4_count", "intermediate_1e4"),
                       ("boundary_extended_upper_1e5_count", "extended_1e5"),
                       ("boundary_any_hit_count", "boundary_any_hit_count"),
                       ("interior_count", "interior_count"),
                       ("second_best_relative_gap_zero_count", "second_best_relative_gap_zero_count"),
                       ("best_to_second_relative_gap_le_0.005_count", "gap_le_0.005_count"),
                       ("exact_tie_ge2_count", "exact_tie_ge2_count")):
            cmp.num(f"t1_alpha/{v}/{pk}", pub[pk], float(own[ok]))
        if not pub.get("boundary_plus_interior_equals_n_fits"):
            cmp.failures.append(f"task1 alpha public boundary/interior reconciliation false {v}")
        for arm in ("A", "H", "C"):
            pb_arm = pub_rep[v]["by_arm"][arm]
            rows_arm = [r for r in rows if r["arm"] == arm]
            own_arm = summarize(rows_arm)
            cmp.num(f"t1_alpha/{v}/{arm}/n_fits", pb_arm["n_fits"], float(own_arm["n_fits"]))
            cmp.num(f"t1_alpha/{v}/{arm}/alpha_mean", pb_arm["selected_alpha"]["mean"], own_arm["selected_alpha_mean"])
            cmp.num(f"t1_alpha/{v}/{arm}/df_mean", pb_arm["achieved_df"]["mean"], own_arm["achieved_df_mean"])
            for pk, ok in (("boundary_lower_1e-7_count", "boundary_lower_1e-7_count"),
                           ("boundary_historical_upper_1e3_count", "historical_1e3"),
                           ("boundary_intermediate_1e4_count", "intermediate_1e4"),
                           ("boundary_extended_upper_1e5_count", "extended_1e5"),
                           ("boundary_any_hit_count", "boundary_any_hit_count"),
                           ("interior_count", "interior_count"),
                           ("best_to_second_relative_gap_le_0.005_count", "gap_le_0.005_count"),
                           ("exact_tie_ge2_count", "exact_tie_ge2_count")):
                cmp.num(f"t1_alpha/{v}/{arm}/{pk}", pb_arm[pk], float(own_arm[ok]))
            if not pb_arm.get("boundary_plus_interior_equals_n_fits") or int(own_arm["n_fits"]) != 432:
                cmp.failures.append(f"task1 alpha arm reconciliation failed {v}/{arm}")
        recon = public_t1["alpha_df_boundary_near_tie"]["denominator_reconciliation"][v]
        if not (recon["all_arm_denominators_match_expected"] and recon["sum_by_arm_n_fits_equals_overall"]
                and recon["sum_by_budget_N_arm_n_fits_equals_overall"] and recon["sum_by_universe_arm_n_fits_equals_overall"]
                and recon["sum_by_draw_arm_n_fits_equals_overall"] and recon["overall_boundary_plus_interior_equals_n_fits"]
                and recon["all_cells_boundary_plus_interior_equal_n_fits"]):
            cmp.failures.append(f"task1 alpha denominator reconciliation failed {v}")
        if own["arm_c_target_rel_error_max"] is None:
            cmp.checks += 1
            if pub.get("arm_c_target_rel_error_max") is not None:
                cmp.failures.append(f"t1 alpha arm C rel mismatch {v}")
        else:
            cmp.num(f"t1_alpha/{v}/arm_c_rel_max", pub["arm_c_target_rel_error_max"], own["arm_c_target_rel_error_max"])
    # Random P6-C.
    for eid in RANDOM_IDS:
        rows = []
        for u in range(4):
            role_i = f"p6c_shard:{eid}:{u}:artifact_index"
            idx = load_json(Path(files[role_i]["path"]))
            if sha256_file(Path(files[role_i]["path"])) != files[role_i]["sha256"]:
                cmp.failures.append(f"task1 alpha index hash mismatch {role_i}")
            for rec in idx["records"]:
                if rec.get("pca_rank") is not None or str(rec.get("encoder_id")) != eid:
                    continue
                curves = rec.get("inner_curves_extended")
                vals = np.asarray([float(curves[str(a)]) for a in ALPHA_GRID_EXTENDED], dtype=np.float64)
                order = np.sort(vals); best = float(order[0]); gap = (float(order[1]) - best) / max(abs(best), 1e-12)
                sel = float(rec["selected_alpha_normalized"]); df = float(rec["achieved_df"]); nfit = int(rec["n_fit_rows"])
                crel = abs(float(rec["arm_c_mapping"]["target_rel_error"])) if rec.get("arm_c_mapping") else None
                rows.append({"sel": sel, "df": df, "frac": df / nfit, "act": float(rec["alpha_actual"]), "crel": crel, "gap": gap,
                             "arm": str(rec["arm"]),
                             "tie": (int(np.sum(np.asarray([float(curves[str(a)]) for a in ALPHA_GRID_EXTENDED]) == np.min(np.asarray([float(curves[str(a)]) for a in ALPHA_GRID_EXTENDED])))) if curves is not None else None)})
        own = summarize(rows)
        pub = pub_rep[eid]["overall"]
        cmp.num(f"t1_alpha/{eid}/n_fits", pub["n_fits"], float(own["n_fits"]))
        cmp.num(f"t1_alpha/{eid}/alpha_mean", pub["selected_alpha"]["mean"], own["selected_alpha_mean"])
        cmp.num(f"t1_alpha/{eid}/df_mean", pub["achieved_df"]["mean"], own["achieved_df_mean"])
        cmp.num(f"t1_alpha/{eid}/df_frac_mean", pub["achieved_df_fraction"]["mean"], own["achieved_df_fraction_mean"])
        for pk, ok in (("boundary_lower_1e-7_count", "boundary_lower_1e-7_count"),
                       ("boundary_historical_upper_1e3_count", "historical_1e3"),
                       ("boundary_intermediate_1e4_count", "intermediate_1e4"),
                       ("boundary_extended_upper_1e5_count", "extended_1e5"),
                       ("boundary_any_hit_count", "boundary_any_hit_count"),
                       ("interior_count", "interior_count"),
                       ("second_best_relative_gap_zero_count", "second_best_relative_gap_zero_count"),
                       ("best_to_second_relative_gap_le_0.005_count", "gap_le_0.005_count"),
                       ("exact_tie_ge2_count", "exact_tie_ge2_count")):
            cmp.num(f"t1_alpha/{eid}/{pk}", pub[pk], float(own[ok]))
        if not pub.get("boundary_plus_interior_equals_n_fits"):
            cmp.failures.append(f"task1 alpha public boundary/interior reconciliation false {eid}")
        for arm in ("A", "C"):
            pb_arm = pub_rep[eid]["by_arm"][arm]
            rows_arm = [r for r in rows if r["arm"] == arm]
            own_arm = summarize(rows_arm)
            cmp.num(f"t1_alpha/{eid}/{arm}/n_fits", pb_arm["n_fits"], float(own_arm["n_fits"]))
            cmp.num(f"t1_alpha/{eid}/{arm}/alpha_mean", pb_arm["selected_alpha"]["mean"], own_arm["selected_alpha_mean"])
            cmp.num(f"t1_alpha/{eid}/{arm}/df_mean", pb_arm["achieved_df"]["mean"], own_arm["achieved_df_mean"])
            for pk, ok in (("boundary_lower_1e-7_count", "boundary_lower_1e-7_count"),
                           ("boundary_historical_upper_1e3_count", "historical_1e3"),
                           ("boundary_intermediate_1e4_count", "intermediate_1e4"),
                           ("boundary_extended_upper_1e5_count", "extended_1e5"),
                           ("boundary_any_hit_count", "boundary_any_hit_count"),
                           ("interior_count", "interior_count"),
                           ("best_to_second_relative_gap_le_0.005_count", "gap_le_0.005_count"),
                           ("exact_tie_ge2_count", "exact_tie_ge2_count")):
                cmp.num(f"t1_alpha/{eid}/{arm}/{pk}", pb_arm[pk], float(own_arm[ok]))
            if not pb_arm.get("boundary_plus_interior_equals_n_fits") or int(own_arm["n_fits"]) != 192:
                cmp.failures.append(f"task1 alpha arm reconciliation failed {eid}/{arm}")
        recon = public_t1["alpha_df_boundary_near_tie"]["denominator_reconciliation"][eid]
        if not (recon["all_arm_denominators_match_expected"] and recon["sum_by_arm_n_fits_equals_overall"]
                and recon["sum_by_budget_N_arm_n_fits_equals_overall"] and recon["sum_by_universe_arm_n_fits_equals_overall"]
                and recon["sum_by_draw_arm_n_fits_equals_overall"] and recon["overall_boundary_plus_interior_equals_n_fits"]
                and recon["all_cells_boundary_plus_interior_equal_n_fits"]):
            cmp.failures.append(f"task1 alpha denominator reconciliation failed {eid}")
        if own["arm_c_target_rel_error_max"] is not None:
            cmp.num(f"t1_alpha/{eid}/arm_c_rel_max", pub["arm_c_target_rel_error_max"], own["arm_c_target_rel_error_max"])
    return total


def rp_verify_task1_standardization(cmp: _Compare, public_t1: Mapping[str, Any], manifest: Mapping[str, Any],
                                     all_features: Mapping[str, Mapping[str, np.ndarray]], pre: Mapping[str, Any], rb: Mapping[str, Any]) -> int:
    rows = []
    for rep in ALL_REPS:
        d = REP_DIMS[rep]
        for alias in rb["all_scan_aliases"]:
            X = np.asarray(all_features[alias][rep], dtype=np.float64)
            s_raw = np.linalg.svd(X - X.mean(0, keepdims=True), full_matrices=False, compute_uv=False)
            rawm = rp_spec_metrics(s_raw, SUPPORT_COUNT, d)
            mean = X.mean(0); scale = X.std(0, ddof=0); zv = scale <= 0.0; scale = np.where(zv, 1.0, scale)
            Z = (X - mean[None, :]) / scale[None, :]
            s_std = np.linalg.svd(Z, full_matrices=False, compute_uv=False)
            stdm = rp_spec_metrics(s_std, SUPPORT_COUNT, d)
            rows.append({"rep": rep, "raw_PR": rawm["participation_ratio"], "std_PR": stdm["participation_ratio"],
                         "raw_erank": rawm["entropy_effective_rank"], "std_erank": stdm["entropy_effective_rank"],
                         "raw_rank90": rawm["rank90_fraction"], "std_rank90": stdm["rank90_fraction"],
                         "raw_cond": rawm["condition_number"], "std_cond": stdm["condition_number"],
                         "raw_lead1": rawm["leading_variance_fraction"], "std_lead1": stdm["leading_variance_fraction"]})
    pub = public_t1["standardization_sensitivity_scan_level"]
    for pk, mk in (("raw_PR_summary", "raw_PR"), ("std_PR_summary", "std_PR"), ("raw_erank_summary", "raw_erank"),
                   ("std_erank_summary", "std_erank")):
        vals = [r[mk] for r in rows]
        cmp.num(f"t1_std_scan/{pk}/mean", pub[pk]["mean"], float(np.mean(vals)))
        cmp.num(f"t1_std_scan/{pk}/min", pub[pk]["min"], float(np.min(vals)))
        cmp.num(f"t1_std_scan/{pk}/max", pub[pk]["max"], float(np.max(vals)))
    cmp.num("t1_std_scan/n_fits", pub["n_fits"], float(len(rows)))
    for pk, mk in (("raw_condition_summary", "raw_cond"), ("std_condition_summary", "std_cond")):
        vals = [r[mk] for r in rows if r[mk] is not None]
        # Condition numbers on near-rank-deficient centered scans are ~1e14-1e16 and
        # numerically sensitive to SVD/BLAS rounding (observed rel. mean <=0.16%, max <=1.84%).
        # Definition is verified exactly on synthetic fixtures; production numeric comparison
        # uses rel tol 0.05 for these ill-conditioned diagnostic extrema only.
        cmp.num(f"t1_std_scan/{pk}/mean", pub[pk]["mean"], float(np.mean(vals)), atol=1e6, rtol=0.05)
        cmp.num(f"t1_std_scan/{pk}/min", pub[pk]["min"], float(np.min(vals)), atol=1e6, rtol=0.05)
        cmp.num(f"t1_std_scan/{pk}/max", pub[pk]["max"], float(np.max(vals)), atol=1e6, rtol=0.05)
    for rep in ALL_REPS:
        sub = [r for r in rows if r["rep"] == rep]; pb = pub["by_representation"][rep]
        cmp.num(f"t1_std_scan/{rep}/raw_PR_mean", pb["raw_PR_mean"], float(np.mean([r["raw_PR"] for r in sub])))
        cmp.num(f"t1_std_scan/{rep}/std_PR_mean", pb["std_PR_mean"], float(np.mean([r["std_PR"] for r in sub])))
        cmp.num(f"t1_std_scan/{rep}/raw_erank_mean", pb["raw_erank_mean"], float(np.mean([r["raw_erank"] for r in sub])))
        cmp.num(f"t1_std_scan/{rep}/std_erank_mean", pb["std_erank_mean"], float(np.mean([r["std_erank"] for r in sub])))
        cmp.num(f"t1_std_scan/{rep}/raw_rank90", pb["raw_rank90_fraction_mean"], float(np.mean([r["raw_rank90"] for r in sub])))
        cmp.num(f"t1_std_scan/{rep}/std_rank90", pb["std_rank90_fraction_mean"], float(np.mean([r["std_rank90"] for r in sub])))
    # Representative allocation standardization sensitivity.
    allocs = p6d_allocations(manifest); alloc_by_id = {str(a["allocation_id"]): a for a in allocs}
    rep_alloc_ids = list(public_t1["standardization_sensitivity_representative_allocations"]["allocation_ids_public_manifest"])
    rep_rows = []
    for aid in rep_alloc_ids:
        alloc = alloc_by_id[aid]; u = int(alloc["universe"])
        slot_map = {int(s["slot"]): str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]}
        seg_by = {int(s["slot"]): s for s in alloc["slot_segments"]}
        for rep in ALL_REPS:
            chunks = []
            for s in [int(x) for x in alloc["sorted_slots"]]:
                seg = seg_by[s]; al = slot_map[s]
                chunks.append(np.asarray(all_features[al][rep][int(seg["start"]):int(seg["end_exclusive"])], dtype=np.float64))
            X = np.concatenate(chunks, axis=0); d = REP_DIMS[rep]
            rawm = rp_spec_metrics(np.linalg.svd(X - X.mean(0, keepdims=True), full_matrices=False, compute_uv=False), X.shape[0], d)
            mean = X.mean(0); sc = X.std(0, ddof=0); sc = np.where(sc <= 0.0, 1.0, sc)
            Z = (X - mean[None, :]) / sc[None, :]
            stdm = rp_spec_metrics(np.linalg.svd(Z, full_matrices=False, compute_uv=False), X.shape[0], d)
            rep_rows.append({"rep": rep, "raw_PR": rawm["participation_ratio"], "std_PR": stdm["participation_ratio"],
                             "raw_erank": rawm["entropy_effective_rank"], "std_erank": stdm["entropy_effective_rank"]})
    pub_r = public_t1["standardization_sensitivity_representative_allocations"]
    cmp.num("t1_std_rep/n_fits", pub_r["n_fits"], float(len(rep_rows)))
    for pk, mk in (("raw_PR_summary", "raw_PR"), ("std_PR_summary", "std_PR"), ("raw_erank_summary", "raw_erank"), ("std_erank_summary", "std_erank")):
        cmp.num(f"t1_std_rep/{pk}/mean", pub_r[pk]["mean"], float(np.mean([r[mk] for r in rep_rows])))
    for rep in ALL_REPS:
        sub = [r for r in rep_rows if r["rep"] == rep]; pb = pub_r["by_representation"][rep]
        cmp.num(f"t1_std_rep/{rep}/raw_PR_mean", pb["raw_PR_mean"], float(np.mean([r["raw_PR"] for r in sub])))
        cmp.num(f"t1_std_rep/{rep}/std_PR_mean", pb["std_PR_mean"], float(np.mean([r["std_PR"] for r in sub])))
        cmp.num(f"t1_std_rep/{rep}/raw_erank_mean", pb["raw_erank_mean"], float(np.mean([r["raw_erank"] for r in sub])))
        cmp.num(f"t1_std_rep/{rep}/std_erank_mean", pb["std_erank_mean"], float(np.mean([r["std_erank"] for r in sub])))
    return len(rows) + len(rep_rows)


def rp_verify_task1_decomposition(cmp: _Compare, pre: Mapping[str, Any], public_t1: Mapping[str, Any], participant_universe: Mapping[int, int]) -> dict[str, Any]:
    files = pre["pretrained_reuse"]["files"]
    def load_scores(prefix: str):
        ri = files[f"scoring_results:{prefix}"]; ai = files[f"scoring_arrays:{prefix}"]
        rp = Path(ri["path"]); ap = Path(ai["path"])
        if sha256_file(rp) != ri["sha256"] or sha256_file(ap) != ai["sha256"]:
            raise P6DAError(f"independent task1 scoring binding hash mismatch {prefix}")
        res = load_json(rp)
        with np.load(ap, allow_pickle=False) as z:
            arrs = {m: np.asarray(z[m], dtype=np.float64) for m in METRIC_NAMES}
        return res, arrs
    b1_res, b1_arr = load_scores("p6b1"); c_res, c_arr = load_scores("p6c")
    pub = public_t1["mse_decomposition"]
    c1 = float(np.max(np.abs(b1_arr["B2_var"] + b1_arr["A2_var"] + b1_arr["U_var"] - b1_arr["common_reference_nmse"])))
    c2 = float(np.max(np.abs(b1_arr["B2_var"] + b1_arr["S2_var"] + b1_arr["R_var"] - b1_arr["common_reference_nmse"])))
    c3 = float(np.max(np.abs(c_arr["B2_var"] + c_arr["A2_var"] + c_arr["U_var"] - c_arr["common_reference_nmse"])))
    c4 = float(np.max(np.abs(c_arr["B2_var"] + c_arr["S2_var"] + c_arr["R_var"] - c_arr["common_reference_nmse"])))
    cmp.num("t1_decomp/closure_b1_bau", pub["closure_max_abs"]["P6-B1_BAU"], c1)
    cmp.num("t1_decomp/closure_b1_bsr", pub["closure_max_abs"]["P6-B1_BSR"], c2)
    cmp.num("t1_decomp/closure_c_bau", pub["closure_max_abs"]["P6-C_BAU"], c3)
    cmp.num("t1_decomp/closure_c_bsr", pub["closure_max_abs"]["P6-C_BSR"], c4)
    b1i = {}
    for i, k in enumerate(b1_res["group_keys"]):
        b1i[(k.get("group"), k.get("variant"), k.get("arm"), k.get("pca_rank"), int(k.get("budget", -1)), int(k.get("n_participants", -1)))] = i
    ci = {}
    for i, k in enumerate(c_res["group_keys"]):
        ci[(k.get("group"), k.get("variant"), k.get("arm"), k.get("pca_rank"), int(k.get("budget", -1)), int(k.get("n_participants", -1)))] = i
    for arm in ("A", "H", "C"):
        for fam in ("C2", "F1", "F2", "M1", "M2"):
            rv = next(v for v in PRIMARY_VARIANTS if v.startswith(fam))
            for b in BUDGETS:
                pb = pub["primary_decomposition_contrasts"][f"{fam}|{arm}|B{b}"]
                ir3 = b1i[("primary", "C1_ordered", arm, None, b, 3)]; ir9 = b1i[("primary", "C1_ordered", arm, None, b, 9)]
                it3 = b1i[("primary", rv, arm, None, b, 3)]; it9 = b1i[("primary", rv, arm, None, b, 9)]
                for m in METRIC_NAMES:
                    G_ref = b1_arr[m][ir3].mean(0) - b1_arr[m][ir9].mean(0)
                    G_tar = b1_arr[m][it3].mean(0) - b1_arr[m][it9].mean(0)
                    I_vec = G_tar - G_ref
                    cmp.num(f"t1_decomp/primary/{fam}/{arm}/B{b}/{m}/Gtar", pb[m]["G_target"]["mean"], float(np.mean(G_tar)))
                    cmp.num(f"t1_decomp/primary/{fam}/{arm}/B{b}/{m}/Gref", pb[m]["G_ref_C1"]["mean"], float(np.mean(G_ref)))
                    cmp.num(f"t1_decomp/primary/{fam}/{arm}/B{b}/{m}/I", pb[m]["I"]["mean"], float(np.mean(I_vec)))
                    cmp.num(f"t1_decomp/primary/{fam}/{arm}/B{b}/{m}/neg", pb[m]["participant_negative_count"], float(np.sum(I_vec < 0.0)))
    rand_metrics = ["common_reference_nmse", "pearson_r", "r2_eval", "B2_var", "A2_var", "U_var", "S2_var", "R_var"]
    for arm in ("A", "C"):
        for eid in RANDOM_IDS:
            for b in BUDGETS:
                pb = pub["random_encoder_interaction_contrasts"][f"{eid}|{arm}|B{b}"]
                ir3 = b1i[("primary", "C1_ordered", arm, None, b, 3)]; ir9 = b1i[("primary", "C1_ordered", arm, None, b, 9)]
                it3 = ci[("random", eid, arm, None, b, 3)]; it9 = ci[("random", eid, arm, None, b, 9)]
                for m in rand_metrics:
                    G_ref = b1_arr[m][ir3].mean(0) - b1_arr[m][ir9].mean(0)
                    G_tar = c_arr[m][it3].mean(0) - c_arr[m][it9].mean(0)
                    I_vec = G_tar - G_ref
                    cmp.num(f"t1_decomp/random/{eid}/{arm}/B{b}/{m}/Gtar", pb[m]["G_target"]["mean"], float(np.mean(G_tar)))
                    cmp.num(f"t1_decomp/random/{eid}/{arm}/B{b}/{m}/Gref", pb[m]["G_ref_C1"]["mean"], float(np.mean(G_ref)))
                    cmp.num(f"t1_decomp/random/{eid}/{arm}/B{b}/{m}/I", pb[m]["I"]["mean"], float(np.mean(I_vec)))
    # Audit metric-specific interaction signs with explicit optimization orientation.
    # NMSE/raw_mse/decomposition error terms: lower is better. Pearson r/R2: higher is better,
    # so their error-oriented interaction is -I_metric. Genuine metric disagreement is
    # recorded only when oriented signs conflict (or raw_mse vs NMSE conflict), not merely
    # because lower-is-better and higher-is-better metrics have opposite raw signs.
    sign_audit: dict[str, Any] = {"orientation": {"lower_is_better": ["common_reference_nmse", "raw_mse"],
                                                   "higher_is_better_sign_flipped": ["pearson_r", "r2_eval"]},
                                   "primary": {"n_cells": 0, "nmse_negative_count": 0, "raw_mse_same_sign_as_nmse_count": 0,
                                               "oriented_r2_agree_count": 0, "oriented_r2_disagree_count": 0,
                                               "oriented_pearson_agree_count": 0, "oriented_pearson_disagree_count": 0,
                                               "genuine_disagreements": []},
                                   "random": {"n_cells": 0, "nmse_negative_count": 0, "oriented_r2_agree_count": 0,
                                              "oriented_r2_disagree_count": 0, "oriented_pearson_agree_count": 0,
                                              "oriented_pearson_disagree_count": 0, "genuine_disagreements": []}}
    for arm in ("A", "H", "C"):
        for fam in ("C2", "F1", "F2", "M1", "M2"):
            for b in BUDGETS:
                key = f"{fam}|{arm}|B{b}"; pb = pub["primary_decomposition_contrasts"][key]
                n = float(pb["common_reference_nmse"]["I"]["mean"]); raw = float(pb["raw_mse"]["I"]["mean"])
                r = float(pb["pearson_r"]["I"]["mean"]); r2 = float(pb["r2_eval"]["I"]["mean"])
                pa_s = sign_audit["primary"]; pa_s["n_cells"] += 1
                if n < 0.0: pa_s["nmse_negative_count"] += 1
                if (n < 0.0) == (raw < 0.0): pa_s["raw_mse_same_sign_as_nmse_count"] += 1
                else: pa_s["genuine_disagreements"].append({"cell": key, "metrics": ["common_reference_nmse", "raw_mse"], "values": [n, raw]})
                if (n < 0.0) == ((-r2) < 0.0): pa_s["oriented_r2_agree_count"] += 1
                else:
                    pa_s["oriented_r2_disagree_count"] += 1
                    pa_s["genuine_disagreements"].append({"cell": key, "metrics": ["common_reference_nmse", "r2_eval"], "values": [n, r2]})
                if (n < 0.0) == ((-r) < 0.0): pa_s["oriented_pearson_agree_count"] += 1
                else:
                    pa_s["oriented_pearson_disagree_count"] += 1
                    pa_s["genuine_disagreements"].append({"cell": key, "metrics": ["common_reference_nmse", "pearson_r"], "values": [n, r]})
    for arm in ("A", "C"):
        for eid in RANDOM_IDS:
            for b in BUDGETS:
                key = f"{eid}|{arm}|B{b}"; pb = pub["random_encoder_interaction_contrasts"][key]
                n = float(pb["common_reference_nmse"]["I"]["mean"]); r = float(pb["pearson_r"]["I"]["mean"]); r2 = float(pb["r2_eval"]["I"]["mean"])
                ra_s = sign_audit["random"]; ra_s["n_cells"] += 1
                if n < 0.0: ra_s["nmse_negative_count"] += 1
                if (n < 0.0) == ((-r2) < 0.0): ra_s["oriented_r2_agree_count"] += 1
                else:
                    ra_s["oriented_r2_disagree_count"] += 1
                    ra_s["genuine_disagreements"].append({"cell": key, "metrics": ["common_reference_nmse", "r2_eval"], "values": [n, r2]})
                if (n < 0.0) == ((-r) < 0.0): ra_s["oriented_pearson_agree_count"] += 1
                else:
                    ra_s["oriented_pearson_disagree_count"] += 1
                    ra_s["genuine_disagreements"].append({"cell": key, "metrics": ["common_reference_nmse", "pearson_r"], "values": [n, r]})
    # Verify metric-association summary tables independently.
    def _gmeans(prefix: str, variant: str, arm: str, metric: str) -> float:
        arrs = b1_arr if prefix == "P6-B1" else c_arr
        idxs = []
        for i, k in enumerate(b1_res["group_keys"] if prefix == "P6-B1" else c_res["group_keys"]):
            if k.get("group") == "primary" and k.get("variant") == variant and k.get("arm") == arm and k.get("pca_rank") is None:
                idxs.append(i)
        return float(np.mean([arrs[metric][i].mean() for i in idxs]))
    for fam in ("C1", "C2", "F1", "F2", "M1", "M2"):
        v = next(x for x in PRIMARY_VARIANTS if x.startswith(fam))
        for arm in ("A", "H", "C"):
            pb = pub["metric_associations_by_family_arm"][f"{fam}|{arm}"]
            for key_out, metric in (("nmse_mean", "common_reference_nmse"), ("pearson_r_mean", "pearson_r"),
                                    ("r2_eval_mean", "r2_eval"), ("B2_var_mean", "B2_var"), ("A2_var_mean", "A2_var"),
                                    ("U_var_mean", "U_var"), ("S2_var_mean", "S2_var"), ("R_var_mean", "R_var"),
                                    ("prediction_variance_mean", "prediction_variance"), ("target_variance_mean", "target_variance")):
                cmp.num(f"t1_decomp/assoc/{fam}/{arm}/{key_out}", pb[key_out], _gmeans("P6-B1", v, arm, metric))
    uds = public_t1["universe_draw_sensitivity"]["primary_interaction_contrasts"]
    for arm in ("A", "H", "C"):
        for fam in ("C2", "F1", "F2", "M1", "M2"):
            rv = next(v for v in PRIMARY_VARIANTS if v.startswith(fam))
            for b in BUDGETS:
                ir3 = b1i[("primary", "C1_ordered", arm, None, b, 3)]; ir9 = b1i[("primary", "C1_ordered", arm, None, b, 9)]
                it3 = b1i[("primary", rv, arm, None, b, 3)]; it9 = b1i[("primary", rv, arm, None, b, 9)]
                for m in METRIC_NAMES:
                    pb_m = uds[f"{fam}|{arm}|B{b}"][m]
                    I_m_p = (b1_arr[m][it3].mean(0) - b1_arr[m][it9].mean(0)) - (b1_arr[m][ir3].mean(0) - b1_arr[m][ir9].mean(0))
                    cmp.num(f"t1_decomp/uds/{fam}/{arm}/B{b}/{m}/I", pb_m["I"]["mean"], float(np.mean(I_m_p)))
                    if m == "common_reference_nmse":
                        fold_means = [float(np.mean([I_m_p[p] for p in range(12) if participant_universe[p] == u])) for u in range(4)]
                        draw_vals = np.asarray([float((b1_arr[m][it3, d].mean() - b1_arr[m][it9, d].mean()) - (b1_arr[m][ir3, d].mean() - b1_arr[m][ir9, d].mean())) for d in range(12)])
                        loo = [float(np.mean(np.delete(I_m_p, i))) for i in range(12)]
                        cmp.vec(f"t1_decomp/uds/{fam}/{arm}/B{b}/fold", pb_m["I_fold_means_u0_to_u3"], np.asarray(fold_means), 1e-10)
                        cmp.vec(f"t1_decomp/uds/{fam}/{arm}/B{b}/draw", pb_m["I_per_draw_values"], draw_vals, 1e-10)
                        cmp.vec(f"t1_decomp/uds/{fam}/{arm}/B{b}/loo", pb_m["leave_one_participant_out_means"], np.asarray(loo), 1e-10)
                        cmp.num(f"t1_decomp/uds/{fam}/{arm}/B{b}/neg", pb_m["negative_participant_count"], float(np.sum(I_m_p < 0.0)))
    return sign_audit


def rp_verify_task1_prediction_covariance(cmp: _Compare, pre: Mapping[str, Any], rb: Mapping[str, Any], targets: Mapping[str, np.ndarray], public_t1: Mapping[str, Any]) -> int:
    files = pre["pretrained_reuse"]["files"]
    pub = public_t1["prediction_target_covariance"]["conditions"]
    scan_pred_contributions = 0
    for cond_label, cond_b, cond_n in (("primary_B1440_N9_A", 1440, 9), ("sensitivity_B1440_N3_A", 1440, 3)):
        for rep in ALL_REPS:
            kind = "p6b1" if rep in PRIMARY_VARIANTS else "p6c"
            sums: dict[str, np.ndarray] = {}; counts: dict[str, int] = {}
            for u in range(4):
                role_i = f"{kind}_shard:{rep}:{u}:artifact_index"; role_p = f"{kind}_shard:{rep}:{u}:pred_bin"
                ip = Path(files[role_i]["path"]); pp = Path(files[role_p]["path"])
                if sha256_file(ip) != files[role_i]["sha256"]:
                    cmp.failures.append(f"t1 cov index hash mismatch {role_i}")
                idx = load_json(ip); mm = np.memmap(pp, dtype=np.uint8, mode="r")
                try:
                    for rec in idx["records"]:
                        if str(rec.get("arm")) != "A" or rec.get("pca_rank") is not None:
                            continue
                        if int(rec.get("budget", -1)) != cond_b or int(rec.get("n_participants", -1)) != cond_n:
                            continue
                        arr = _rp_view(mm, rec["prediction"], f"t1cov/{rep}/{u}").astype(np.float64)
                        held = list(rec["held_scan_aliases"])
                        if arr.shape != (len(held), SUPPORT_COUNT, 64):
                            raise P6DAError("independent covariance prediction shape invalid")
                        for hi, h in enumerate(held):
                            if h not in sums:
                                sums[h] = np.zeros((SUPPORT_COUNT, 64), dtype=np.float64); counts[h] = 0
                            sums[h] += arr[hi]; counts[h] += 1; scan_pred_contributions += 1
                finally:
                    del mm
            if set(sums) != set(rb["all_scan_aliases"]) or any(counts[a] != 12 for a in rb["all_scan_aliases"]):
                cmp.failures.append(f"t1 covariance prediction aggregation counts invalid {rep}/{cond_label}")
                continue
            cos_vals = []; frob_vals = []; pv_vals = []; tv_vals = []; slope_vals = []; int_vals = []; sub_vals = []
            for a in rb["all_scan_aliases"]:
                Pm = sums[a] / 12.0; Ym = targets[a]
                Cp = np.cov(Pm, rowvar=False, ddof=0); Ct = np.cov(Ym, rowvar=False, ddof=0)
                npn = float(np.sqrt(np.sum(Cp * Cp))); ntn = float(np.sqrt(np.sum(Ct * Ct)))
                cos_vals.append(float(np.sum(Cp * Ct) / max(npn * ntn, 1e-300)))
                frob_vals.append(float(np.sqrt(max(np.sum((Cp / max(np.trace(Cp), 1e-300) - Ct / max(np.trace(Ct), 1e-300)) ** 2), 0.0))))
                pv_vals.append(float(np.mean(np.var(Pm, axis=0, ddof=0)))); tv_vals.append(float(np.mean(np.var(Ym, axis=0, ddof=0))))
                mu_p = Pm.mean(0); mu_y = Ym.mean(0); vy = np.var(Ym, axis=0, ddof=0); cpy = np.mean((Pm - mu_p) * (Ym - mu_y), axis=0)
                sl = np.where(vy > 0.0, cpy / np.where(vy > 0.0, vy, 1.0), 0.0); ic = mu_p - sl * mu_y
                slope_vals.append(float(np.mean(sl))); int_vals.append(float(np.mean(ic)))
                ep, up = np.linalg.eigh(Cp); ep = np.clip(ep, 0, None); et, ut = np.linalg.eigh(Ct); et = np.clip(et, 0, None)
                if np.sum(ep > max(np.trace(Cp), 1e-300) * 1e-12) >= 8 and np.sum(et > max(np.trace(Ct), 1e-300) * 1e-12) >= 8:
                    sv = np.clip(np.linalg.svd(up[:, -8:].T @ ut[:, -8:], compute_uv=False), 0, 1)
                    sub_vals.append(float(np.mean(sv)))
            pr = pub[cond_label]["representations"][rep]
            cmp.num(f"t1_cov/{cond_label}/{rep}/cos", pr["covariance_cosine"]["mean"], float(np.mean(cos_vals)))
            cmp.num(f"t1_cov/{cond_label}/{rep}/frob", pr["trace_normalized_frobenius_distance"]["mean"], float(np.mean(frob_vals)))
            cmp.num(f"t1_cov/{cond_label}/{rep}/pv", pr["prediction_variance_mean"]["mean"], float(np.mean(pv_vals)))
            cmp.num(f"t1_cov/{cond_label}/{rep}/tv", pr["target_variance_mean"]["mean"], float(np.mean(tv_vals)))
            cmp.num(f"t1_cov/{cond_label}/{rep}/slope", pr["calibration_slope_pred_on_target_mean"]["mean"], float(np.mean(slope_vals)))
            cmp.num(f"t1_cov/{cond_label}/{rep}/intercept", pr["calibration_intercept_pred_on_target_mean"]["mean"], float(np.mean(int_vals)))
            if sub_vals:
                cmp.num(f"t1_cov/{cond_label}/{rep}/subk8", pr["subspace"]["k8"]["mean_canonical_correlation"]["mean"], float(np.mean(sub_vals)))
    return scan_pred_contributions


def _rp_t1_summ(v: Any) -> dict[str, Any]:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    return {"mean": float(np.mean(a)), "sd_population": float(np.std(a, ddof=0)),
            "sd_sample": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
            "median": float(np.median(a)), "min": float(np.min(a)), "max": float(np.max(a)),
            "q25": float(np.percentile(a, 25)), "q75": float(np.percentile(a, 75)), "n": int(a.size)}


def _rp_ess_summary(rows: list[dict[str, Any]], which: str) -> dict[str, Any]:
    out: dict[str, Any] = {"n_scan_predictions": len(rows)}
    keys = ("tau_raw_mean", "tau_raw_median", "tau_raw_q25", "tau_raw_q75", "tau_raw_min", "tau_raw_max",
            "tau_clamped_mean", "tau_clamped_median", "tau_clamped_q25", "tau_clamped_q75",
            "ess_clamped_mean", "ess_median", "ess_q25", "ess_q75", "ess_min", "ess_max",
            "ess_raw_mean", "ess_over_T_mean", "ess_over_T_median")
    for k in (5, 10, 20):
        for key in keys:
            vals = [r[which][f"K{k}"][key] for r in rows if r[which][f"K{k}"][key] is not None]
            out[f"K{k}_{key}"] = (_rp_t1_summ(vals) if vals else None)
    out["constant_roi_fraction_mean"] = float(np.mean([r[which]["constant_roi_fraction"] for r in rows]))
    for key in ("tau_raw_mean", "tau_clamped_mean", "ess_clamped_mean", "ess_over_T_mean"):
        vals = [r[which]["secondary_ips_K20"][key] for r in rows if r[which]["secondary_ips_K20"][key] is not None]
        out[f"secondary_ips_K20_{key}"] = (_rp_t1_summ(vals) if vals else None)
    return out


def rp_verify_task1_ess(cmp: _Compare, pre: Mapping[str, Any], rb: Mapping[str, Any], targets: Mapping[str, np.ndarray], public_t1: Mapping[str, Any]) -> int:
    files = pre["pretrained_reuse"]["files"]
    pub = public_t1["temporal_autocorrelation_ess"]
    for a in rb["all_scan_aliases"]:
        own = rp_autocorr(targets[a])
        cmp.tree(f"t1_ess/target/{a}", pub["target_by_scan"][a], own, 1e-10, 1e-10)
    scan_contrib = 0
    for rep in ALL_REPS:
        kind = "p6b1" if rep in PRIMARY_VARIANTS else "p6c"
        rows_by_cond: dict[str, list[dict[str, Any]]] = {}
        all_rows: list[dict[str, Any]] = []
        for u in range(4):
            role_i = f"{kind}_shard:{rep}:{u}:artifact_index"; role_p = f"{kind}_shard:{rep}:{u}:pred_bin"
            ip = Path(files[role_i]["path"]); pp = Path(files[role_p]["path"])
            if sha256_file(ip) != files[role_i]["sha256"]:
                cmp.failures.append(f"t1 ess index hash mismatch {role_i}")
            idx = load_json(ip); mm = np.memmap(pp, dtype=np.uint8, mode="r")
            try:
                for rec in idx["records"]:
                    if str(rec.get("arm")) != "A" or rec.get("pca_rank") is not None:
                        continue
                    if int(rec.get("budget", -1)) not in BUDGETS or int(rec.get("n_participants", -1)) not in NS:
                        continue
                    arr = _rp_view(mm, rec["prediction"], f"t1ess/{rep}/{u}").astype(np.float64)
                    held = list(rec["held_scan_aliases"])
                    if arr.shape != (len(held), SUPPORT_COUNT, 64):
                        raise P6DAError("independent ESS prediction shape invalid")
                    ck = f"B{int(rec['budget'])}_N{int(rec['n_participants'])}_{str(rec.get('arm'))}"
                    for hi, h in enumerate(held):
                        P = arr[hi]; R = targets[h] - P
                        eP = rp_autocorr(P, (5, 10, 20)); eR = rp_autocorr(R, (5, 10, 20))
                        pa = rb["scan_alias_to_participant_alias"][h]
                        row = {"allocation_id": str(rec["allocation_id"]), "scan_alias": h, "participant_alias": pa,
                               "prediction": eP, "residual": eR}
                        all_rows.append(row); rows_by_cond.setdefault(ck, []).append(row); scan_contrib += 1
            finally:
                del mm
        rep_sum: dict[str, Any] = {"overall_prediction": _rp_ess_summary(all_rows, "prediction"),
                                   "overall_residual": _rp_ess_summary(all_rows, "residual"),
                                   "by_condition": {}, "by_participant": {}}
        for ck, rows in sorted(rows_by_cond.items()):
            rep_sum["by_condition"][ck] = {"prediction": _rp_ess_summary(rows, "prediction"),
                                           "residual": _rp_ess_summary(rows, "residual"), "n_scan_predictions": len(rows)}
        for pa in sorted(set(r["participant_alias"] for r in all_rows)):
            prow = [r for r in all_rows if r["participant_alias"] == pa]
            rep_sum["by_participant"][pa] = {"prediction": _rp_ess_summary(prow, "prediction"),
                                             "residual": _rp_ess_summary(prow, "residual"), "n_scan_predictions": len(prow)}
        cmp.tree(f"t1_ess/prediction_residual/{rep}", pub["prediction_residual_by_representation"][rep], rep_sum, 1e-9, 1e-9)
    return scan_contrib


def rp_verify_task1_cross_geometry(cmp: _Compare, public_t1: Mapping[str, Any], all_features: Mapping[str, Mapping[str, np.ndarray]], rb: Mapping[str, Any]) -> int:
    """Independently recompute all 15x16 standardized scan covariances and 105 pairs/representation."""
    aliases = list(rb["all_scan_aliases"]); k_grid = (4, 8, 16, 32, 64)
    pub_rep_all = public_t1["cross_participant_covariance_subspace"]["representations"]
    pair_total = 0
    for rep in ALL_REPS:
        Zs: dict[str, np.ndarray] = {}; Gs: dict[str, np.ndarray] = {}; norms: dict[str, float] = {}; traces: dict[str, float] = {}
        bases: dict[str, dict[int, np.ndarray | None]] = {}; spectra = []
        for a in aliases:
            X = np.asarray(all_features[a][rep], dtype=np.float64)
            mean = X.mean(0); scale = X.std(0, ddof=0); scale = np.where(scale <= 0.0, 1.0, scale)
            Z = (X - mean[None, :]) / scale[None, :]
            T = Z.shape[0]; G = (Z @ Z.T) / float(T)
            vals, vecs = np.linalg.eigh(G); order = np.argsort(vals)[::-1]
            vals = np.clip(vals[order], 0.0, None); vecs = vecs[:, order]; tot = float(np.sum(vals))
            pos = vals[vals > 0]; 
            if tot > 0 and pos.size:
                q = pos / tot; er = float(np.exp(-np.sum(q * np.log(q)))); pr = float((pos.sum() ** 2) / np.sum(pos ** 2))
            else:
                pr = er = 0.0
            rank_tol = int(np.sum(vals > max(tot, 1e-300) * 1e-12))
            bases[a] = {}
            for k in k_grid:
                if rank_tol < k or tot <= 0 or np.any(vals[:k] <= 0):
                    bases[a][k] = None; continue
                B = (Z.T @ vecs[:, :k]) / np.sqrt(float(T) * vals[:k])[None, :]
                Q, _ = np.linalg.qr(B); bases[a][k] = Q
            Zs[a] = Z; Gs[a] = G; norms[a] = float(np.sqrt(max(np.sum(G * G), 0.0))); traces[a] = tot
            spectra.append({"PR": pr, "erank": er, "rank_tol": rank_tol})
        within = []; between = []
        for i, a in enumerate(aliases):
            for j in range(i + 1, len(aliases)):
                b = aliases[j]
                G12 = (Zs[a] @ Zs[b].T) / float(Zs[a].shape[0])
                cos = float(np.sum(G12 * G12) / max(norms[a] * norms[b], 1e-300))
                frob = float(np.sqrt(max(np.sum((Gs[a] / max(traces[a], 1e-300) - Gs[b] / max(traces[b], 1e-300)) ** 2), 0.0)))
                rec = {"cos": float(np.clip(cos, -1.0, 1.0)), "frob": frob}
                for k in k_grid:
                    B1 = bases[a][k]; B2 = bases[b][k]
                    if B1 is None or B2 is None:
                        rec[f"k{k}"] = None; continue
                    sv = np.clip(np.linalg.svd(B1.T @ B2, compute_uv=False), 0.0, 1.0)
                    angles = np.arccos(sv)
                    rec[f"k{k}"] = (float(np.mean(sv)), float(np.min(sv)), float(np.max(angles)))
                (within if rb["scan_alias_to_participant_alias"][a] == rb["scan_alias_to_participant_alias"][b] else between).append(rec)
                pair_total += 1
        pb = pub_rep_all[rep]
        for label, pairs in (("within_participant", within), ("between_participant", between)):
            pp = pb[label]
            cmp.num(f"t1_cross/{rep}/{label}/n_pairs", pp["n_pairs"], float(len(pairs)))
            cmp.num(f"t1_cross/{rep}/{label}/cos_mean", pp["covariance_cosine"]["mean"], float(np.mean([x["cos"] for x in pairs])))
            cmp.num(f"t1_cross/{rep}/{label}/cos_min", pp["covariance_cosine"]["min"], float(np.min([x["cos"] for x in pairs])))
            cmp.num(f"t1_cross/{rep}/{label}/frob_mean", pp["trace_normalized_frobenius_distance"]["mean"], float(np.mean([x["frob"] for x in pairs])))
            cmp.num(f"t1_cross/{rep}/{label}/frob_max", pp["trace_normalized_frobenius_distance"]["max"], float(np.max([x["frob"] for x in pairs])))
            for k in k_grid:
                defined = [x[f"k{k}"] for x in pairs if x[f"k{k}"] is not None]
                ps = pp[f"subspace_k{k}"]
                cmp.num(f"t1_cross/{rep}/{label}/k{k}/n_def", ps.get("n_defined", 0), float(len(defined)))
                if defined:
                    cmp.num(f"t1_cross/{rep}/{label}/k{k}/mean_corr", ps["mean_canonical_correlation"]["mean"], float(np.mean([x[0] for x in defined])))
                    cmp.num(f"t1_cross/{rep}/{label}/k{k}/min_corr_mean", ps["min_canonical_correlation"]["mean"], float(np.mean([x[1] for x in defined])))
                    cmp.num(f"t1_cross/{rep}/{label}/k{k}/max_angle_mean", ps["max_principal_angle_rad"]["mean"], float(np.mean([x[2] for x in defined])))
                else:
                    cmp.num(f"t1_cross/{rep}/{label}/k{k}/n_def", ps.get("n_defined", 0), 0.0)
        ps = pb["scan_spectrum"]
        cmp.num(f"t1_cross/{rep}/scan_PR_mean", ps["PR"]["mean"], float(np.mean([x["PR"] for x in spectra])))
        cmp.num(f"t1_cross/{rep}/scan_erank_mean", ps["entropy_erank"]["mean"], float(np.mean([x["erank"] for x in spectra])))
        cmp.num(f"t1_cross/{rep}/scan_rank_mean", ps["rank_positive_excluding_numeric_null"]["mean"], float(np.mean([x["rank_tol"] for x in spectra])))
    return pair_total


def _verify_run_shards(root: Path, run: Mapping[str, Any], expected_count: int, label: str) -> None:
    srs = run.get("shard_receipts", [])
    if len(srs) != expected_count:
        raise P6DAError(f"{label} shard receipt count invalid")
    total_records = 0
    for sr in srs:
        if sr.get("schema") != "p6da-shard-receipt-v1":
            raise P6DAError(f"{label} shard receipt schema invalid")
        for relk, hk in (("artifact_index_relative", "index_sha256"), ("artifact_bin_relative", "artifact_sha256"),
                         ("prediction_index_relative", "prediction_index_sha256"), ("prediction_bin_relative", "prediction_sha256")):
            rel = str(sr.get(relk)); p = root / rel
            if Path(rel).is_absolute() or ".." in Path(rel).parts or not p.is_file() or p.is_symlink():
                raise P6DAError(f"{label} shard relative path invalid/missing")
            if sha256_file(p) != sr.get(hk):
                raise P6DAError(f"{label} shard file hash mismatch")
        total_records += int(sr.get("record_count", -1))
    if total_records != (4320 if label == "transductive" else 192):
        raise P6DAError(f"{label} shard receipt total record count mismatch")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    if args.workers < 1:
        raise P6DAError("workers must be >= 1")
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ.get("P6DA_PRIVATE_ROOT") or os.environ["P6D_PRIVATE_ROOT"]).resolve()
    success = False; err_msg = None
    try:
        cfg = verify_p6da_config(); verify_p6da_preaccess_freeze()
        pre = load_p6da_predeclaration(root); rb = verify_p6da_role_binding(pre, verify_reuse_hashes=False)
        manifest = load_json(WORKTREE / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json")
        cfg_sha = sha256_file(P6DA_CONFIG_PATH); freeze_sha = sha256_file(HERE / "P6DA_PREACCESS_FREEZE.json")
        tol = cfg["verification_tolerances"]
        # Production receipts and sealed scoring files.
        trans_path = root / "results" / "transductive_run_private.json"
        ubm_path = root / "results" / "ubm_alternative_run_private.json"
        score_path = root / "results" / "task2_interventions_private.json"
        arrays_path = root / "results" / "task2_scoring_arrays_private.npz"
        pub_int_path = HERE / "P6DA_INTERVENTION_RESULTS.json"
        pub_t1_path = HERE / "P6DA_GEOMETRY_RESULTS.json"
        for p in (trans_path, ubm_path, score_path, arrays_path, pub_int_path, pub_t1_path):
            if not p.is_file() or p.is_symlink():
                raise P6DAError(f"required P6-D-A production artifact missing: {p.name}")
        trans = load_json(trans_path); ubm = load_json(ubm_path); score_priv = load_json(score_path)
        pub_int = load_json(pub_int_path); pub_t1 = load_json(pub_t1_path)
        if (trans.get("schema") != "p6da-transductive-run-private-v1" or trans.get("config_sha256") != cfg_sha
                or trans.get("preaccess_freeze_sha256") != freeze_sha or int(trans.get("outer_model_count", -1)) != 4320):
            raise P6DAError("replay transductive run receipt invalid")
        if (ubm.get("schema") != "p6da-ubm-alternative-run-private-v1" or ubm.get("config_sha256") != cfg_sha
                or ubm.get("preaccess_freeze_sha256") != freeze_sha or int(ubm.get("outer_model_count", -1)) != 192):
            raise P6DAError("replay UBM run receipt invalid")
        if (score_priv.get("schema") != "p6da-task2-scoring-private-v1" or score_priv.get("config_sha256") != cfg_sha
                or score_priv.get("preaccess_freeze_sha256") != freeze_sha
                or score_priv.get("transductive_run_receipt_sha256") != sha256_file(trans_path)
                or score_priv.get("ubm_alternative_run_receipt_sha256") != sha256_file(ubm_path)
                or score_priv.get("scoring_arrays_private_sha256") != sha256_file(arrays_path)):
            raise P6DAError("replay scoring private receipt binding invalid")
        if (pub_int.get("schema") != "p6da-intervention-results-v1" or pub_int.get("config_sha256") != cfg_sha
                or pub_int.get("preaccess_freeze_sha256") != freeze_sha or pub_int.get("public_safe_results") is not True
                or pub_int.get("analysis_results") != score_priv.get("analysis_results")
                or pub_int.get("group_keys") != score_priv.get("group_keys")):
            raise P6DAError("replay public intervention results binding invalid")
        if pub_t1.get("schema") != "p6da-geometry-and-readout-diagnostics-v1" or pub_t1.get("config_sha256") != cfg_sha:
            raise P6DAError("replay public Task-1 geometry results binding invalid")
        _verify_run_shards(root, trans, 24, "transductive")
        _verify_run_shards(root, ubm, 192, "ubm_alternative")
        with np.load(arrays_path, allow_pickle=False) as z:
            prod_metric = {m: np.asarray(z[m], dtype=np.float64) for m in METRIC_NAMES}
            prod_diag = {d: np.asarray(z[d], dtype=np.float64) for d in DIAG_NAMES}
        for m in METRIC_NAMES:
            if prod_metric[m].shape != (28, 12, 12) or not np.isfinite(prod_metric[m]).all():
                raise P6DAError("replay production metric array invalid")
        for dn in DIAG_NAMES:
            if prod_diag[dn].shape != (28, 12, 12) or not np.isfinite(prod_diag[dn]).all():
                raise P6DAError("replay production diagnostic array invalid")
        # Load primary features, alpha maps, filtered bases for independent refits.
        primary_features = rp_load_p6b1_features(pre, rb)
        alpha_maps = rp_load_alpha_maps(pre)
        files = pre["pretrained_reuse"]["files"]
        filtered_bases = {}; filtered_ends = {}
        for alias in rb["all_scan_aliases"]:
            npth = root / "features" / "ubm_filtered_base" / f"{alias}.npy"
            mpth = root / "features" / "ubm_filtered_base" / f"{alias}.meta.json"
            if not npth.is_file() or npth.is_symlink() or not mpth.is_file() or mpth.is_symlink():
                raise P6DAError("replay filtered base missing")
            fmeta = load_json(mpth)
            if (fmeta.get("schema") != "p6da-ubm-filtered-base-v1" or fmeta.get("alias") != alias
                    or fmeta.get("target_source_opened") is not False or sha256_file(npth) != fmeta.get("sha256")
                    or npth.stat().st_size != int(fmeta.get("bytes", -1))):
                raise P6DAError("replay filtered base meta/hash invalid")
            arr = np.load(npth, allow_pickle=False)
            if arr.shape != tuple(fmeta["shape"]) or arr.dtype != np.float64 or fmeta.get("dtype") != "float64" or not np.isfinite(arr).all():
                raise P6DAError("replay filtered base array invalid (requires official-domain float64 base)")
            e = np.asarray(fmeta["support_ends_200hz_samples"], dtype=np.int64)
            if e.shape != (501,):
                raise P6DAError("replay filtered base ends invalid")
            filtered_bases[alias] = arr; filtered_ends[alias] = e
        _G.clear()
        _G.update({"root": str(root), "pre": pre, "rb": rb, "manifest": manifest,
                   "primary_features": primary_features, "alpha_maps": alpha_maps,
                   "filtered_bases": filtered_bases, "filtered_ends": filtered_ends, "worker_fit_targets": {}})
        # ---------------- Independent complete Task-2 matrix refits ----------------
        units = [(v, u) for v in PRIMARY_VARIANTS for u in range(4)]
        trans_stats = []; trans_failures = []
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
            futs = {ex.submit(rp_trans_worker, v, u): (v, u) for v, u in units}
            for fut in as_completed(futs):
                v, u = futs[fut]
                res = fut.result(); trans_stats.append(res)
                trans_failures.extend(res["failures"])
                print(f"replay transductive unit complete variant={v} universe={u} records={res['records_compared']} failures={res['failure_count']}", flush=True)
        trans_maxd = {"scaler_mean": 0.0, "scaler_scale": 0.0, "singular_values": 0.0, "coef": 0.0, "intercept": 0.0, "pred_abs": 0.0, "pred_rel": 0.0}
        trans_records = 0
        for st in trans_stats:
            trans_records += int(st["records_compared"])
            for k in trans_maxd:
                trans_maxd[k] = max(trans_maxd[k], float(st["max_differences"][k]))
        trans_fit_ok = (trans_records == 4320 and not trans_failures
                        and trans_maxd["scaler_mean"] <= tol["scaler_mean_max_abs"]
                        and trans_maxd["scaler_scale"] <= tol["scaler_scale_max_abs"]
                        and trans_maxd["singular_values"] <= tol["singular_values_max_abs"]
                        and trans_maxd["coef"] <= tol["coefficient_max_abs"]
                        and trans_maxd["intercept"] <= tol["intercept_max_abs"]
                        and trans_maxd["pred_abs"] <= tol["prediction_max_abs"]
                        and trans_maxd["pred_rel"] <= tol["prediction_max_rel"])
        # UBM alternative scaler provenance + matrix refit.
        ubm_stats = []; ubm_failures = []
        with ProcessPoolExecutor(max_workers=min(int(args.workers), 4), mp_context=ctx) as ex:
            futs = {ex.submit(rp_ubm_worker, u): u for u in range(4)}
            for fut in as_completed(futs):
                u = futs[fut]; res = fut.result(); ubm_stats.append(res)
                ubm_failures.extend(res["failures"])
                print(f"replay UBM unit complete universe={u} records={res['records_compared']} scaler_checks={res['scaler_provenance_checks']} failures={res['failure_count']}", flush=True)
        ubm_maxd = {"scaler_mean": 0.0, "scaler_scale": 0.0, "singular_values": 0.0, "coef": 0.0, "intercept": 0.0,
                    "pred_abs": 0.0, "pred_rel": 0.0, "ubm_input_scaler_center": 0.0, "ubm_input_scaler_scale": 0.0}
        ubm_records = 0; ubm_scaler_checks = 0
        for st in ubm_stats:
            ubm_records += int(st["records_compared"]); ubm_scaler_checks += int(st["scaler_provenance_checks"])
            for k in ubm_maxd:
                ubm_maxd[k] = max(ubm_maxd[k], float(st["max_differences"][k]))
        ubm_fit_ok = (ubm_records == 192 and ubm_scaler_checks == 192 and not ubm_failures
                      and ubm_maxd["scaler_mean"] <= tol["scaler_mean_max_abs"]
                      and ubm_maxd["scaler_scale"] <= tol["scaler_scale_max_abs"]
                      and ubm_maxd["singular_values"] <= tol["singular_values_max_abs"]
                      and ubm_maxd["coef"] <= tol["coefficient_max_abs"]
                      and ubm_maxd["intercept"] <= tol["intercept_max_abs"]
                      and ubm_maxd["pred_abs"] <= tol["prediction_max_abs"]
                      and ubm_maxd["pred_rel"] <= tol["prediction_max_rel"]
                      and ubm_maxd["ubm_input_scaler_center"] <= tol["scaler_mean_max_abs"]
                      and ubm_maxd["ubm_input_scaler_scale"] <= tol["scaler_scale_max_abs"])
        # ---------------- Independent scoring + analysis replay ----------------
        targets = rp_load_targets(pre, rb)
        if len(targets) != 15:
            raise P6DAError("independent target count != 15")
        ind_metric, ind_diag, group_keys, gidx, ref_var_by_u, ref_summary, budget_fit_var, participant_universe = rp_score_all(root, pre, rb, manifest, targets)
        if group_keys != score_priv.get("group_keys"):
            raise P6DAError("independent scoring group keys differ from production")
        for u in range(4):
            if ref_summary[str(u)]["variance_sha256_private"] != score_priv["common_reference_summary"][str(u)]["variance_sha256_private"]:
                raise P6DAError(f"independent common-reference denominator hash mismatch universe {u}")
        metric_compare_elems = 0; diag_compare_elems = 0
        score_max_metric_abs = 0.0; score_max_metric_rel = 0.0; score_max_diag_abs = 0.0
        score_failures = []
        for m in METRIC_NAMES:
            d = np.abs(ind_metric[m] - prod_metric[m]); r = d / np.maximum(np.abs(prod_metric[m]), 1e-12)
            score_max_metric_abs = max(score_max_metric_abs, float(np.max(d)))
            score_max_metric_rel = max(score_max_metric_rel, float(np.max(r)))
            metric_compare_elems += int(d.size)
            if not np.allclose(ind_metric[m], prod_metric[m], atol=tol["metric_abs_tol"], rtol=tol["metric_rel_tol"]):
                score_failures.append(f"independent scoring metric differs: {m}")
        for dn in DIAG_NAMES:
            d = np.abs(ind_diag[dn] - prod_diag[dn]); score_max_diag_abs = max(score_max_diag_abs, float(np.max(d)))
            diag_compare_elems += int(d.size)
            if not np.allclose(ind_diag[dn], prod_diag[dn], atol=tol["metric_abs_tol"], rtol=tol["metric_rel_tol"]):
                score_failures.append(f"independent scoring diagnostic differs: {dn}")
        # Load verified P6-B1 baseline scoring arrays for independent analysis comparison.
        b1_ar_info = files["scoring_arrays:p6b1"]; b1_re_info = files["scoring_results:p6b1"]
        b1_ar_path = Path(b1_ar_info["path"]); b1_re_path = Path(b1_re_info["path"])
        if sha256_file(b1_ar_path) != b1_ar_info["sha256"] or sha256_file(b1_re_path) != b1_re_info["sha256"]:
            raise P6DAError("independent P6-B1 baseline scoring hash mismatch")
        b1_res_an = load_json(b1_re_path)
        with np.load(b1_ar_path, allow_pickle=False) as z:
            b1_arr_an = {m: np.asarray(z[m], dtype=np.float64) for m in METRIC_NAMES}
        cmp_an = _Compare()
        rp_compare_intervention_analysis(cmp_an, score_priv["analysis_results"], ind_metric, ind_diag, group_keys, gidx,
                                         b1_arr_an, b1_res_an, participant_universe, float(tol["participant_values_abs_tol"]))
        # ---------------- Independent Task-1 diagnostics recomputation ----------------
        random_features = rp_load_p6c_features(pre, rb)
        all_features: dict[str, dict[str, np.ndarray]] = {a: {} for a in rb["all_scan_aliases"]}
        for v in PRIMARY_VARIANTS:
            for a in rb["all_scan_aliases"]:
                all_features[a][v] = primary_features[v][a]
        for eid in RANDOM_IDS:
            for a in rb["all_scan_aliases"]:
                all_features[a][eid] = random_features[eid][a]
        cmp_t1 = _Compare()
        t1_fitgeom_count = rp_verify_task1_fit_geometry(cmp_t1, pre, pub_t1, manifest)
        t1_alpha_count = rp_verify_task1_alpha(cmp_t1, pre, pub_t1)
        t1_std_count = rp_verify_task1_standardization(cmp_t1, pub_t1, manifest, all_features, pre, rb)
        t1_cross_pairs = rp_verify_task1_cross_geometry(cmp_t1, pub_t1, all_features, rb)
        t1_sign_audit = rp_verify_task1_decomposition(cmp_t1, pre, pub_t1, participant_universe)
        t1_cov_contrib = rp_verify_task1_prediction_covariance(cmp_t1, pre, rb, targets, pub_t1)
        t1_ess_contrib = rp_verify_task1_ess(cmp_t1, pre, rb, targets, pub_t1)
        # Assemble failures and counts.
        failures: list[str] = []
        if not trans_fit_ok:
            failures.append("transductive independent refit parity/count failed")
            failures.extend(trans_failures[:5])
        if not ubm_fit_ok:
            failures.append("UBM independent refit/scaler provenance parity/count failed")
            failures.extend(ubm_failures[:5])
        failures.extend(score_failures[:10]); failures.extend(cmp_an.failures[:10]); failures.extend(cmp_t1.failures[:10])
        passed = len(failures) == 0
        decision = "INDEPENDENT_REPLAY_PASS" if passed else "INDEPENDENT_REPLAY_FAIL"
        maxd_all = {"transductive": trans_maxd, "ubm_alternative": ubm_maxd,
                    "scoring_metric_abs": score_max_metric_abs, "scoring_metric_rel": score_max_metric_rel,
                    "scoring_diag_abs": score_max_diag_abs, "analysis_abs": cmp_an.max_abs, "analysis_rel": cmp_an.max_rel,
                    "task1_abs": cmp_t1.max_abs, "task1_rel": cmp_t1.max_rel}
        counts_all = {"transductive_records_refit": trans_records, "transductive_models_refit": trans_records,
                      "ubm_alternative_records_refit": ubm_records, "ubm_alternative_models_refit": ubm_records,
                      "ubm_scaler_provenance_checked": ubm_scaler_checks,
                      "total_outer_models_refit": trans_records + ubm_records,
                      "scoring_condition_groups": 28, "scoring_metric_compare_elements": metric_compare_elems,
                      "scoring_diag_compare_elements": diag_compare_elems,
                      "analysis_numeric_checks": cmp_an.checks,
                      "task1_numeric_checks": cmp_t1.checks,
                      "task1_fit_geometry_fits": t1_fitgeom_count, "task1_alpha_records": t1_alpha_count,
                      "task1_standardization_fits": t1_std_count, "task1_prediction_covariance_scan_contributions": t1_cov_contrib,
                      "task1_cross_geometry_pairs": t1_cross_pairs,
                      "task1_metric_sign_audit": t1_sign_audit,
                      "task1_ess_scan_series": t1_ess_contrib,
                      "condition_groups": 28}
        wall = time.monotonic() - started
        usage = resource.getrusage(resource.RUSAGE_SELF)
        storage = measure_storage(root)
        allocated_cpu = float(wall * int(args.workers) / 3600.0)
        private = {
            "schema": "p6da-independent-replay-private-v1", "stage": "P6-D-A",
            "phase": "independent_complete_matrix_replay_and_task1_diagnostics_recomputation",
            "created_utc": _now(), "verification_passed": bool(passed), "decision": decision,
            "failures": failures, "failures_count": len(failures),
            "config_sha256": cfg_sha, "preaccess_freeze_sha256": freeze_sha,
            "transductive_run_receipt_sha256": sha256_file(trans_path), "ubm_alternative_run_receipt_sha256": sha256_file(ubm_path),
            "production_scoring_results_sha256": sha256_file(score_path), "production_scoring_arrays_sha256": sha256_file(arrays_path),
            "public_intervention_results_sha256": sha256_file(pub_int_path), "public_geometry_results_sha256": sha256_file(pub_t1_path),
            "counts": counts_all, "max_differences": maxd_all,
            "transductive_shard_stats": trans_stats, "ubm_alternative_shard_stats": ubm_stats,
            "analysis_compare_failures": cmp_an.failures[:20], "task1_compare_failures": cmp_t1.failures[:20],
            "common_reference_summary_independent": ref_summary,
            "independent_metric_arrays_private": True,
            "own_loaders_fitter_scorer_analysis_no_production_fitting_oracle": True,
            "task1_sections_independently_recomputed": ["fit_geometry", "alpha_df_boundary_near_tie", "standardization_sensitivity_scan_level",
                                                        "standardization_sensitivity_representative_allocations", "cross_participant_covariance_subspace",
                                                        "mse_decomposition_primary_random_and_universe_draw",
                                                        "prediction_target_covariance", "temporal_autocorrelation_ess"],
            "metric_sign_audit": t1_sign_audit,
            "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                        "max_rss_kb": int(usage.ru_maxrss), "workers": int(args.workers),
                        "allocated_cpu_core_hours_wall_times_workers": allocated_cpu,
                        "allocated_gpu_hours": 0.0, "private_storage_current_p6da_root": storage},
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "development_access": False, "locked_test_access": False,
        }
        priv_path = root / "replay" / "independent_replay_private.json"
        if priv_path.exists() or priv_path.is_symlink():
            raise P6DAError("independent replay private receipt already exists")
        write_json(priv_path, private, private=True)
        if not passed:
            raise P6DAError(f"P6-D-A independent replay failed: {failures[:8]}")
        pub_receipt_path = HERE / "P6DA_INDEPENDENT_REPLAY_RECEIPT.json"
        pub_report_path = HERE / "P6DA_INDEPENDENT_REPLAY_REPORT.md"
        for p in (pub_receipt_path, pub_report_path):
            if p.exists() or p.is_symlink():
                raise P6DAError(f"public independent replay artifact already exists: {p.name}")
        public = {
            "schema": "p6da-independent-replay-receipt-v1", "stage": "P6-D-A",
            "phase": "independent_complete_matrix_replay_and_task1_diagnostics_recomputation",
            "created_utc": _now(), "verification_passed": bool(passed), "decision": decision,
            "failures": [], "failures_count": 0, "config_sha256": cfg_sha, "preaccess_freeze_sha256": freeze_sha,
            "private_evidence_hash_bindings_recorded_in_private_receipt": True,
            "counts": counts_all, "max_differences": maxd_all,
            "metric_sign_audit": t1_sign_audit,
            "independently_verified": {
                "transductive_outer_models_refit": 4320, "ubm_alternative_outer_models_refit": 192,
                "total_outer_models_refit": 4512,
                "ubm_scaler_provenance_checked": 192,
                "condition_groups_scored": 28,
                "own_loaders_fitter_scorer_analysis_no_production_fitting_oracle": True,
                "task1_sections_independently_recomputed": ["fit_geometry", "alpha_df_boundary_near_tie",
                                                            "standardization_sensitivity_scan_level", "standardization_sensitivity_representative_allocations",
                                                            "cross_participant_covariance_subspace",
                                                            "mse_decomposition_primary_random_and_universe_draw", "prediction_target_covariance",
                                                            "temporal_autocorrelation_ess"],
            },
            "runtime": private["runtime"],
            "development_access": False, "locked_test_access": False, "public_safe_receipt": True,
        }
        assert_public_safe = __import__("p6da_common").assert_public_safe_text
        assert_public_safe(json.dumps(public, sort_keys=True))
        write_json(pub_receipt_path, public, private=False); os.chmod(pub_receipt_path, 0o644)
        report = [
            "# P6-D-A — Independent Replay Report\n",
            f"Status: **PASS — decision `{decision}`**. Independent complete replay of all 4,320 scan-specific transductive models + 192 UBM alternative-scaler outer models (4,512 total) and independent recomputation of Task-2 scoring/analysis and Task-1 diagnostics. Created `{_now()}`. Config SHA-256 `{cfg_sha}`; freeze SHA-256 `{freeze_sha}`.\n",
            f"- **Task-2 independent refits:** 4,320/4,320 transductive records re-fit with own loaders/fitter (max scaler mean `{trans_maxd['scaler_mean']:.3e}`, scaler scale `{trans_maxd['scaler_scale']:.3e}`, singular values `{trans_maxd['singular_values']:.3e}`, coefficients `{trans_maxd['coef']:.3e}`, intercept `{trans_maxd['intercept']:.3e}`, prediction abs `{trans_maxd['pred_abs']:.3e}` / rel `{trans_maxd['pred_rel']:.3e}`); 192/192 UBM alternative records re-fit after independent deduplicated-union scaler provenance checks (input scaler center `{ubm_maxd['ubm_input_scaler_center']:.3e}` / scale `{ubm_maxd['ubm_input_scaler_scale']:.3e}`, coef `{ubm_maxd['coef']:.3e}`, pred abs `{ubm_maxd['pred_abs']:.3e}`); all within frozen tolerances.\n",
            f"- **Task-2 independent scoring/analysis:** 28 condition groups / 2 independent scoring paths reproduced production arrays (metric max abs `{score_max_metric_abs:.3e}` / rel `{score_max_metric_rel:.3e}` across {metric_compare_elems:,} metric elements; diagnostic max abs `{score_max_diag_abs:.3e}` across {diag_compare_elems:,}); independent intervention analysis compared {cmp_an.checks:,} numeric fields (max abs `{cmp_an.max_abs:.3e}` / rel `{cmp_an.max_rel:.3e}`); common-reference denominator hashes matched P6-B1 for all four universes.\n",
            f"- **Task-1 independent diagnostics recomputation:** {t1_fitgeom_count} fit-geometry records, {t1_alpha_count} alpha/df records, {t1_std_count} standardization-sensitivity fits, primary/random decomposition + universe/draw checks, prediction-target covariance ({t1_cov_contrib:,} scan-prediction contributions), and temporal autocorrelation/ESS ({t1_ess_contrib:,} scan series) independently recomputed and compared ({cmp_t1.checks:,} numeric checks; max abs `{cmp_t1.max_abs:.3e}` / rel `{cmp_t1.max_rel:.3e}`).\n",
            f"- **Failures:** 0. Runtime wall `{wall:.3f}` s with {args.workers} workers (allocated CPU `{allocated_cpu:.6f}` core-h, GPU 0). Scientific interpretation/reporting may proceed only after this PASS; no methodology changes. STOP after P6-D; P7 NOT AUTHORIZED.\n",
        ]
        text = "\n".join(report); assert_public_safe(text)
        pub_report_path.write_text(text, encoding="utf-8"); os.chmod(pub_report_path, 0o644)
        ledger = append_p6da_resource_event(root, {"phase": "p6da_independent_replay", "job": f"p6da_replay_w{int(args.workers)}",
                                                     "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                     "workers": int(args.workers), "allocated_cpu_core_hours": allocated_cpu,
                                                     "allocated_gpu_hours": 0.0, "success": True, "error": None})
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6DAError("P6-D-A cap exceeded after independent replay")
        success = True
        print(json.dumps({"status": "PASS", "decision": decision, "outer_models_refit": 4512,
                          "wall_seconds": round(float(wall), 3), "workers": int(args.workers),
                          "allocated_cpu_core_hours": round(allocated_cpu, 6),
                          "cumulative_cpu_core_hours": round(ledger["cumulative_allocated_cpu_core_hours"], 6),
                          "cumulative_gpu_hours": round(ledger["cumulative_allocated_gpu_hours"], 6),
                          "private_storage_bytes": ledger["storage_current_p6da_root"]["apparent_bytes"]}, sort_keys=True))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"; raise
    finally:
        if not success:
            try:
                if root.is_dir():
                    wall = time.monotonic() - started
                    append_p6da_resource_event(root, {"phase": "p6da_independent_replay_failed", "job": f"p6da_replay_w{int(args.workers)}",
                                                        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                        "workers": int(args.workers),
                                                        "allocated_cpu_core_hours": float(wall * int(args.workers) / 3600.0),
                                                        "allocated_gpu_hours": 0.0, "success": False, "error": err_msg})
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
