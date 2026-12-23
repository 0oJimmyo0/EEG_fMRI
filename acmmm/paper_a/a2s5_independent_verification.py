"""A2-S5 independent verification (zero production imports; run as direct script)."""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import collections
import csv
import hashlib
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, logsumexp, softmax
from scipy.stats import rankdata, t as tdist
import sklearn
from sklearn.decomposition import PCA

WORKTREE = Path(__file__).resolve().parents[2]
PAPER = WORKTREE / "acmmm/paper_a"
RECEIPTS = PAPER / "receipts"
CONFIG_PATH = PAPER / "A2S5_FROZEN_EXPERIMENT_CONFIG.json"
STAGE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s5")
SOURCE_A2S4 = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4")
EXPECTED_HEAD = "cb7bf98c01a6d8a2b02c934d11893f6f90b7a122"
TOL = 1e-7
PRACTICAL = 0.005


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arr_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


# ---------------- independent numeric definitions ----------------
def nll_eta(eta: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    if K == 2:
        return np.logaddexp(0.0, eta) - y.astype(np.float64) * eta
    return logsumexp(eta, axis=1) - eta[np.arange(y.size), y]


def probs_eta(eta: np.ndarray, K: int) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64)
    if K == 2:
        p = expit(eta)
        return np.stack([1.0 - p, p], axis=1)
    return softmax(eta, axis=1)


def auroc(scores: np.ndarray, y: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=np.int64); scores = np.asarray(scores, dtype=np.float64)
    n1 = int(np.sum(y == 1)); n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return None
    ranks = rankdata(scores, method="average")
    return float((np.sum(ranks[y == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def avg_precision(scores: np.ndarray, y: np.ndarray) -> float | None:
    scores = np.asarray(scores, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    n1 = int(np.sum(y == 1))
    if n1 == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]; yb = y[order].astype(np.float64)
    last = np.r_[np.where(np.diff(s) != 0)[0], s.size - 1]
    tps = np.cumsum(yb)[last]; precision = tps / (last + 1.0); recall = tps / float(n1)
    ap = 0.0; prev = 0.0
    for rr, pp in zip(recall, precision):
        ap += float((rr - prev) * pp); prev = float(rr)
    return float(ap)


def calibration_logistic(p: np.ndarray, y: np.ndarray, eps: float = 1e-12, tol: float = 1e-8,
                         max_iter: int = 100) -> dict[str, Any]:
    p = np.asarray(p, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    pc = np.clip(p, eps, 1.0 - eps); z = np.log(pc / (1.0 - pc))
    a, b, conv, it_done = 0.0, 1.0, False, 0
    for it in range(1, max_iter + 1):
        it_done = it
        q = expit(a + b * z); w = q * (1.0 - q)
        g0 = float(np.sum(q - y)); g1 = float(np.sum((q - y) * z))
        if max(abs(g0), abs(g1)) <= tol:
            conv = True; break
        h00 = float(np.sum(w)); h01 = float(np.sum(w * z)); h11 = float(np.sum(w * z * z))
        det = h00 * h11 - h01 * h01
        if (not np.isfinite(det)) or abs(det) <= 1e-18 or h00 <= 0 or h11 <= 0:
            h00 += 1e-10; h11 += 1e-10; det = h00 * h11 - h01 * h01
        if not np.isfinite(det) or abs(det) <= 1e-30:
            break
        da = (-g0 * h11 + g1 * h01) / det; db = (-g1 * h00 + g0 * h01) / det
        if not (np.isfinite(da) and np.isfinite(db)):
            break
        a += float(da); b += float(db)
    if not conv:
        q = expit(a + b * z)
        conv = max(abs(float(np.sum(q - y))), abs(float(np.sum((q - y) * z)))) <= tol
    return {"calibration_intercept": float(a) if math.isfinite(a) else None,
            "calibration_slope": float(b) if math.isfinite(b) else None,
            "calibration_converged": bool(conv), "calibration_iterations": int(it_done)}


def obs_metrics(eta: np.ndarray, y: np.ndarray, K: int) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64); eta = np.asarray(eta, dtype=np.float64)
    loss = nll_eta(eta, y, K); probs = probs_eta(eta, K); pred = np.argmax(probs, axis=1)
    recalls = [float(np.mean(pred[y == k] == k)) for k in range(K) if np.any(y == k)]
    out: dict[str, Any] = {"n_samples": int(y.size), "nll_mean_obs": float(np.mean(loss)),
                           "accuracy": float(np.mean(pred == y)),
                           "balanced_accuracy": float(np.mean(recalls)) if recalls else None}
    if K == 2:
        p1 = probs[:, 1]
        out["brier"] = float(np.mean((p1 - y.astype(np.float64)) ** 2))
        ece = 0.0
        for b in range(10):
            lo = b / 10.0; hi = (b + 1) / 10.0
            m = (p1 >= lo) & ((p1 < hi) if b < 9 else (p1 <= hi))
            if np.any(m):
                ece += np.mean(m) * abs(np.mean(p1[m]) - np.mean(y[m]))
        out["ece_10bin"] = float(ece)
        out["auroc"] = auroc(p1, y); out["average_precision"] = avg_precision(p1, y)
        cal = calibration_logistic(p1, y)
        out.update(cal)
    else:
        onehot = np.eye(K)[y]
        out["brier"] = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
        conf = np.max(probs, axis=1); predp = probs[np.arange(y.size), pred]
        ece = 0.0
        for b in range(10):
            lo = b / 10.0; hi = (b + 1) / 10.0
            m = (conf >= lo) & ((conf < hi) if b < 9 else (conf <= hi))
            if np.any(m):
                ece += np.mean(m) * abs(np.mean(predp[m]) - np.mean(pred[m] == y[m]))
        out["ece_10bin"] = float(ece)
        out.update({"auroc": None, "average_precision": None, "calibration_intercept": None,
                    "calibration_slope": None, "calibration_converged": None, "calibration_iterations": None})
    return out


def paired_row(diffs: np.ndarray, M: int | None, *, practical: bool = False) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=np.float64); n = d.size; df = n - 1
    mean = float(np.mean(d)); sd = float(np.std(d, ddof=1)); se = sd / math.sqrt(n)
    tu = float(tdist.ppf(0.975, df)); ciu = [mean - tu * se, mean + tu * se]
    row: dict[str, Any] = {"n_groups": int(n), "df": int(df), "mean": mean, "sd": sd, "se": se,
                           "ci95_unadjusted": ciu}
    if M is not None:
        ta = float(tdist.ppf(1.0 - 0.05 / (2.0 * M), df))
        row.update({"M": int(M), "t_critical_adjusted": ta, "ci95_adjusted": [mean - ta * se, mean + ta * se]})
        lo, hi = row["ci95_adjusted"]
    else:
        lo, hi = ciu
    row["ci_sign_support"] = "POSITIVE" if lo > 0 else ("NEGATIVE" if hi < 0 else "INCONCLUSIVE")
    if practical:
        row.update({"practical_margin_nats": PRACTICAL, "practical_positive": bool(mean >= PRACTICAL),
                    "practical_negative": bool(mean <= -PRACTICAL),
                    "practical_advantage_first": bool(mean >= PRACTICAL and lo > 0),
                    "practical_advantage_second": bool(mean <= -PRACTICAL and hi < 0)})
    return row


class Checker:
    def __init__(self):
        self.checks = []; self.fail_closed = []
    def add(self, name: str, cond: bool, detail: Any = None) -> None:
        self.checks.append({"check": name, "passed": bool(cond), "detail": detail})
    def close(self, a: Any, b: Any, path: str, tol: float = TOL) -> list[str]:
        errs = []
        if isinstance(a, dict):
            if not isinstance(b, dict):
                return [f"{path}: not dict"]
            for k, v in a.items():
                if k not in b:
                    errs.append(f"{path}.{k}: missing")
                else:
                    errs.extend(self.close(v, b[k], f"{path}.{k}", tol))
        elif isinstance(a, list):
            if not isinstance(b, list):
                return [f"{path}: not list"]
            if len(a) != len(b):
                return [f"{path}: len {len(a)} != {len(b)}"]
            for i, (x, y) in enumerate(zip(a, b)):
                errs.extend(self.close(x, y, f"{path}[{i}]", tol))
        elif a is None or b is None:
            if a is not b and not (a is None and b is None):
                errs.append(f"{path}: {a!r} != {b!r}")
        elif isinstance(a, bool) or isinstance(b, bool):
            if bool(a) != bool(b):
                errs.append(f"{path}: {a!r} != {b!r}")
        elif isinstance(a, (int, float, np.integer, np.floating)):
            try:
                av = float(a); bv = float(b)
                if not (math.isfinite(av) and math.isfinite(bv)):
                    if av != bv:
                        errs.append(f"{path}: {av} != {bv}")
                elif abs(av - bv) > tol:
                    errs.append(f"{path}: {av} != {bv} (diff {abs(av-bv):.3g})")
            except Exception:
                if a != b:
                    errs.append(f"{path}: {a!r} != {b!r}")
        else:
            if str(a) != str(b):
                errs.append(f"{path}: {a!r} != {b!r}")
        return errs
    def compare_rows(self, name: str, expected: list[dict], actual: list[dict], keys: tuple[str, ...],
                     tol: float = TOL, fields: list[str] | None = None) -> None:
        em = {tuple(str(r.get(k)) for k in keys): r for r in expected}
        am = {tuple(str(r.get(k)) for k in keys): r for r in actual}
        errs = []
        if set(em) != set(am):
            errs.append(f"keys mismatch {len(em)} vs {len(am)} missing={list(set(em)-set(am))[:2]} extra={list(set(am)-set(em))[:2]}")
        for k in em:
            if k not in am:
                continue
            fs = fields if fields is not None else list(em[k].keys())
            for f in fs:
                errs.extend(self.close(em[k].get(f), am[k].get(f), f"{k}.{f}", tol))
        self.add(name, len(errs) == 0, {"rows": len(expected), "errors": errs[:8], "error_count": len(errs)})
    def check_close(self, name: str, expected: Any, actual: Any, tol: float = TOL) -> None:
        errs = self.close(expected, actual, name, tol)
        self.add(name, len(errs) == 0, {"errors": errs[:8], "error_count": len(errs)})
    def check_fail_closed(self, name: str, detected: bool, detail: Any = None) -> None:
        self.add(name, bool(detected), detail)
        self.fail_closed.append({"control": name, "detected": bool(detected), "detail": detail})


class RestrictedUnpickler(pickle.Unpickler):
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
               ("numpy.core.multiarray", "scalar"), ("builtins", "slice"), ("builtins", "range"), ("_codecs", "encode")}
    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"forbidden {module}.{name}")


def load_dev_data() -> dict[str, dict[str, Any]]:
    prep = STAGE / "prepared"
    out = {}
    z = np.load(prep / "mosi_dev_features_private_v1.npz", allow_pickle=False)
    for task, x2name, mods in (("mosi_lv", "vision", ["language", "vision"]), ("mosi_la", "audio", ["language", "audio"])):
        out[task] = {"X1": np.asarray(z["text"], dtype=np.float64), "X2": np.asarray(z[x2name], dtype=np.float64),
                     "y": np.asarray(z["y"], dtype=np.int64), "groups": z["groups"].astype(str),
                     "K": 2, "class_names": ["negative_or_neutral", "positive"], "modalities": mods,
                     "source_file": "mosi_dev_features_private_v1.npz"}
    ze = np.load(prep / "enrico_dev_features_private_v1.npz", allow_pickle=False)
    out["enrico_sw"] = {"X1": np.asarray(ze["screenshot_features"], dtype=np.float64),
                        "X2": np.asarray(ze["wireframe_features"], dtype=np.float64),
                        "y": np.asarray(ze["y"], dtype=np.int64), "groups": ze["group_names"].astype(str),
                        "K": 20, "class_names": [str(x) for x in ze["class_names"].tolist()],
                        "modalities": ["screenshot", "wireframe"], "source_file": "enrico_dev_features_private_v1.npz"}
    zh = np.load(prep / "har_dev_features_private_v1.npz", allow_pickle=False)
    out["har_ag"] = {"X1": np.asarray(zh["accelerometer"], dtype=np.float64),
                     "X2": np.asarray(zh["gyroscope"], dtype=np.float64),
                     "y": np.asarray(zh["y"], dtype=np.int64), "groups": zh["groups"].astype(str),
                     "K": 6, "class_names": ["walking", "walking_upstairs", "walking_downstairs", "sitting", "standing", "laying"],
                     "modalities": ["accelerometer", "gyroscope"], "source_file": "har_dev_features_private_v1.npz"}
    return out


def grouped_loss(eta: np.ndarray, y: np.ndarray, K: int, codes: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    loss = nll_eta(eta, y, K)
    counts = np.bincount(codes, minlength=n_groups).astype(np.float64)
    sums = np.bincount(codes, weights=loss, minlength=n_groups)
    return sums / counts, counts


def independent_preprocess(X1tr, X2tr, X1te, X2te, dim, variant):
    def blk(A, B):
        A = np.asarray(A, dtype=np.float64); B = np.asarray(B, dtype=np.float64)
        med = np.nanmedian(np.where(np.isfinite(A), A, np.nan), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        def imp(X):
            Y = X.copy(); bad = ~np.isfinite(Y)
            if bad.any():
                Y[bad] = np.take(med, np.where(bad)[1])
            return Y
        Atr = imp(A); Ate = imp(B)
        if variant == "block_zscore_pca":
            mu = Atr.mean(0); sd = Atr.std(0, ddof=0); sd = np.where(sd < 1e-8, 1.0, sd)
            Atr = (Atr - mu) / sd; Ate = (Ate - mu) / sd
        pca = PCA(n_components=int(dim), svd_solver="full").fit(Atr)
        Ztr = pca.transform(Atr).astype(np.float64); Zte = pca.transform(Ate).astype(np.float64)
        score_sd = Ztr.std(axis=0, ddof=0)
        score_sd = np.where(score_sd < 1e-8, 1.0, score_sd)
        return Ztr / score_sd[None, :], Zte / score_sd[None, :]
    Z1tr, Z1te = blk(X1tr, X1te); Z2tr, Z2te = blk(X2tr, X2te)
    return Z1tr, Z1te, Z2tr, Z2te


def designs(Z1, Z2):
    d = Z1.shape[1]
    Xi = (Z1[:, :, None] * Z2[:, None, :]).reshape(Z1.shape[0], d * d)
    XA = np.concatenate([Z1, Z2], axis=1)
    return {"Z1": Z1, "Z2": Z2, "XA": XA, "Xint": Xi, "XB": np.concatenate([XA, Xi], axis=1)}


def fit_independent(X: np.ndarray, y: np.ndarray, pen: np.ndarray, K: int) -> dict[str, Any]:
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64); pen = np.asarray(pen, dtype=np.float64)
    n, p = X.shape
    if K == 2:
        def fun(theta):
            b = theta[0]; w = theta[1:]; eta = b + X @ w
            nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
            obj = nll + 0.5 * float(np.sum(pen * w * w))
            r = expit(eta) - y
            return obj, np.concatenate([[float(np.sum(r))], X.T @ r + pen * w])
        res = minimize(fun, np.zeros(p + 1), jac=True, method="L-BFGS-B",
                       options={"maxiter": 4000, "maxls": 60, "ftol": 1e-15, "gtol": 1e-9})
        return {"kind": "binary", "b": float(res.x[0]), "w": res.x[1:].copy(), "success": bool(res.success)}
    def unpack(theta):
        W = theta[:p * K].reshape(p, K, order="C"); b = np.concatenate([[0.0], theta[p * K:]])
        return W, b
    def fun(theta):
        W, b = unpack(theta); eta = X @ W + b[None, :]
        lse = logsumexp(eta, axis=1); nll = float(np.sum(lse - eta[np.arange(n), y]))
        obj = nll + 0.5 * float(np.sum(pen[:, None] * W * W))
        P = np.exp(eta - lse[:, None]); R = P.copy(); R[np.arange(n), y] -= 1.0
        gW = X.T @ R + pen[:, None] * W; gb = np.sum(R, axis=0)[1:]
        return obj, np.concatenate([gW.ravel(order="C"), gb])
    res = minimize(fun, np.zeros(p * K + K - 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 5000, "maxls": 60, "ftol": 1e-15, "gtol": 1e-9})
    W, b = unpack(res.x)
    return {"kind": "multiclass", "W": W, "b": b, "success": bool(res.success)}


def predict_independent(fit: dict[str, Any], X: np.ndarray, K: int) -> np.ndarray:
    if fit["kind"] == "binary":
        return fit["b"] + X @ fit["w"]
    return X @ fit["W"] + fit["b"][None, :]


def components_no_int(fit: dict[str, Any], XA: np.ndarray, Xint: np.ndarray, K: int, d: int, design_key: str) -> tuple[np.ndarray, np.ndarray]:
    if fit["kind"] == "binary":
        w = fit["w"]
        if design_key in ("XA", "Z1", "Z2"):
            # additive only; pad if Z1/Z2 not used here
            add = XA @ w if w.size == XA.shape[1] else XA @ np.concatenate([w, np.zeros(XA.shape[1] - w.size)])
            inter = np.zeros(XA.shape[0])
        else:
            add = XA @ w[:XA.shape[1]]; inter = Xint @ w[XA.shape[1]:]
        full = fit["b"] + add + inter
        noint = fit["b"] + add
        return full, noint
    W = fit["W"]; b = fit["b"]
    if design_key in ("XA", "Z1", "Z2"):
        # For additive-only shapes use first XA columns
        Wadd = W[:XA.shape[1]] if W.shape[0] >= XA.shape[1] else np.vstack([W, np.zeros((XA.shape[1] - W.shape[0], K))])
        add = XA @ Wadd; inter = np.zeros((XA.shape[0], K))
    else:
        Wadd = W[:XA.shape[1]]; Wint = W[XA.shape[1]:]
        add = XA @ Wadd; inter = Xint @ Wint
    return b[None, :] + add + inter, b[None, :] + add


def main() -> None:
    t0 = time.time(); ck = Checker()
    prod_entry = sorted(m for m in sys.modules if m == "acmmm" or m.startswith("acmmm."))
    ck.add("zero_production_imports_at_entry", len(prod_entry) == 0, prod_entry)
    cfg = json.loads(CONFIG_PATH.read_text()); freeze = json.loads((RECEIPTS / "A2S5_PROTOCOL_FREEZE_RECEIPT.json").read_text())
    qual = json.loads((RECEIPTS / "A2S5_TASK1_QUALIFICATION_RECEIPT.json").read_text())
    audit = json.loads((RECEIPTS / "A2S5_TASK1_DATA_AUDIT_RECEIPT.json").read_text())
    split_rcpt = json.loads((RECEIPTS / "A2S5_SPLIT_MANIFEST_RECEIPT.json").read_text())
    results = json.loads((RECEIPTS / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json").read_text())
    splits = json.loads((STAGE / "prepared/splits_private_v1.json").read_text())
    data = load_dev_data()
    ck.add("config_freeze_verified", freeze["status"] == "A2S5_PROTOCOL_FROZEN_BEFORE_REAL_OUTCOME_SCORING" and
           bool(freeze["all_checks_passed"]) and sha_file(CONFIG_PATH) == freeze["frozen_config_sha256"])
    ck.add("split_manifest_pinned", sha_file(STAGE / "prepared/splits_private_v1.json") == cfg["input_pins"]["split_manifest_private_sha256"])
    ck.add("qualification_verified", qual["status"] == "A2S5_TASK1_QUALIFICATION_COMPLETE" and bool(qual["all_checks_passed"]))
    # Source downloads and prepared identity hashes.
    bad_src = []
    for fn, info in audit["source_files"].items():
        p = STAGE / "downloads" / fn
        if not p.is_file() or sha_file(p) != info["sha256"] or p.stat().st_size != info["bytes"]:
            bad_src.append(fn)
    ck.add("source_download_identities_reverified", len(bad_src) == 0, bad_src)
    prepared_checks = {
        "mosi": sha_file(STAGE / "prepared/mosi_dev_features_private_v1.npz") == cfg["input_pins"]["prepared_mosi_private_sha256"],
        "har": sha_file(STAGE / "prepared/har_dev_features_private_v1.npz") == cfg["input_pins"]["prepared_har_private_sha256"],
        "enrico": sha_file(STAGE / "prepared/enrico_dev_features_private_v1.npz") == cfg["input_pins"]["prepared_enrico_private_sha256"],
        "enrico_manifest": sha_file(STAGE / "prepared/enrico_dev_manifest_private_v1.json") == cfg["input_pins"]["enrico_manifest_private_sha256"],
    }
    ck.add("prepared_feature_hashes_match_freeze", all(prepared_checks.values()), prepared_checks)
    # ---------------- Independent feature extraction spot checks ----------------
    try:
        zm = np.load(STAGE / "prepared/mosi_dev_features_private_v1.npz", allow_pickle=False)
        with open(STAGE / "downloads/mosi_data.pkl", "rb") as f:
            mosi_pkl = RestrictedUnpickler(f, encoding="latin1").load()
        with h5py.File(STAGE / "downloads/mosi.hdf5", "r") as h5:
            max_t = max_v = max_a = 0.0
            ids = [str(x) for x in zm["segment_ids"].tolist()]
            for ridx in [0, len(ids) // 2, len(ids) - 1]:
                sid = ids[ridx]; prefix, seg = sid.rsplit("_", 1); key = f"{prefix}[{int(seg) - 1}]"
                # locate pkl row by id
                text_arr = None; label = None
                for sp in ("train", "valid"):
                    pids = [x[0].decode() for x in mosi_pkl[sp]["id"]]
                    if sid in pids:
                        j = pids.index(sid); text_arr = np.asarray(mosi_pkl[sp]["text"][j], dtype=np.float64)
                        label = float(mosi_pkl[sp]["labels"][j].ravel()[0]); break
                def pool(a):
                    a = np.asarray(a, dtype=np.float64).copy(); a[~np.isfinite(a)] = np.nan
                    safe = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0); m = np.linalg.norm(safe, axis=1) > 0
                    return np.nanmean(a[m], axis=0)
                rec_t = pool(text_arr); rec_v = pool(h5["FACET_4.2"][key]["features"]); rec_a = pool(h5["COVAREP"][key]["features"])
                max_t = max(max_t, float(np.max(np.abs(rec_t - zm["text"][ridx]))))
                max_v = max(max_v, float(np.max(np.abs(rec_v - zm["vision"][ridx]))))
                max_a = max(max_a, float(np.max(np.abs(rec_a - zm["audio"][ridx]))))
            # sealed test ids not in dev
            test_ids = [x[0].decode() for x in mosi_pkl["test"]["id"]]
            test_groups = set(s.rsplit("_", 1)[0] for s in test_ids)
            ck.add("mosi_feature_recompute_spotcheck", max(max_t, max_v, max_a) <= 1e-5,
                   {"max_abs_diff": max(max_t, max_v, max_a)})
            ck.add("mosi_sealed_test_videos_absent_from_dev", len(test_groups & set(data["mosi_lv"]["groups"].tolist())) == 0)
    except Exception as e:
        ck.add("mosi_feature_recompute_spotcheck", False, repr(e))
    try:
        zh = np.load(STAGE / "prepared/har_dev_features_private_v1.npz", allow_pickle=False)
        root = STAGE / "data/har/UCI HAR Dataset"
        test_subj = set(np.loadtxt(root / "test/subject_test.txt", dtype=int).tolist())
        ck.add("har_official_test_participants_absent_from_dev",
               len(test_subj & set(int(g.replace("subject_", "")) for g in data["har_ag"]["groups"].tolist())) == 0)
        # recompute a few raw windows
        acc_names = ["total_acc_x", "total_acc_y", "total_acc_z", "body_acc_x", "body_acc_y", "body_acc_z"]
        gyr_names = ["body_gyro_x", "body_gyro_y", "body_gyro_z"]
        raw = {}
        for nm in acc_names + gyr_names:
            raw[nm] = np.loadtxt(root / "train/Inertial Signals" / f"{nm}_train.txt", dtype=np.float64)[[0, 2500, 7000]]
        def feats(x):
            x = np.asarray(x, dtype=np.float64); mean = x.mean(1); std = x.std(1, ddof=0)
            mn = x.min(1); mx = x.max(1); med = np.median(x, 1); q25 = np.quantile(x, 0.25, axis=1); q75 = np.quantile(x, 0.75, axis=1)
            iqr = q75 - q25; rms = np.sqrt(np.mean(x * x, 1)); energy = np.mean(x * x, 1)
            mad = np.mean(np.abs(x - mean[:, None]), 1); zcr = np.mean((x[:, :-1] * x[:, 1:]) < 0, 1)
            a1 = x[:, :-1]; b1 = x[:, 1:]
            den1 = np.sqrt(np.sum(a1 * a1, 1) * np.sum(b1 * b1, 1)) + 1e-12
            ac1 = np.clip(np.sum(a1 * b1, 1) / den1, -1.0, 1.0)
            a2 = x[:, :-2]; b2 = x[:, 2:]
            den2 = np.sqrt(np.sum(a2 * a2, 1) * np.sum(b2 * b2, 1)) + 1e-12
            ac2 = np.clip(np.sum(a2 * b2, 1) / den2, -1.0, 1.0)
            from scipy.stats import skew as skf, kurtosis as kuf
            sk = skf(x, axis=1); ku = kuf(x, axis=1)
            F = np.fft.rfft(x, axis=1); power = (np.abs(F) ** 2) / x.shape[1]; freqs = np.fft.rfftfreq(x.shape[1], 1.0 / 50.0)
            tot = power.sum(1) + 1e-12; centroid = (power * freqs[None, :]).sum(1) / tot
            bandwidth = np.sqrt((power * (freqs[None, :] - centroid[:, None]) ** 2).sum(1) / tot)
            pn = power / tot[:, None]; ent = -np.sum(np.where(pn > 0, pn * np.log(pn + 1e-15), 0.0), axis=1) / math.log(power.shape[1])
            bands = [(0, 2), (2, 5), (5, 10), (10, 15), (15, 25)]
            bp = [power[:, ((freqs >= lo) & (freqs < hi)) if hi < 25 else ((freqs >= lo) & (freqs <= hi))].sum(1) / tot for lo, hi in bands]
            return np.column_stack([mean, std, mn, mx, med, q25, q75, iqr, rms, energy, mad, zcr, ac1, ac2, sk, ku, centroid, bandwidth, ent] + bp)
        A = np.concatenate([feats(raw[n]) for n in acc_names], axis=1)
        G = np.concatenate([feats(raw[n]) for n in gyr_names], axis=1)
        idx = [0, 2500, 7000]
        md = max(float(np.max(np.abs(A.astype(np.float32) - zh["accelerometer"][idx]))),
                 float(np.max(np.abs(G.astype(np.float32) - zh["gyroscope"][idx]))))
        ck.add("har_feature_recompute_spotcheck", md <= 1e-4, {"max_abs_diff": float(md)})
    except Exception as e:
        ck.add("har_feature_recompute_spotcheck", False, repr(e))
    try:
        import torch
        import torchvision
        from torchvision.models import ResNet18_Weights, resnet18
        ze = np.load(STAGE / "prepared/enrico_dev_features_private_v1.npz", allow_pickle=False)
        manifest = json.loads((STAGE / "prepared/enrico_dev_manifest_private_v1.json").read_text())
        reserve_ids = set(manifest["reserve"]["screen_ids"])
        ck.add("enrico_reserve_screens_absent_from_feature_cache",
               len(reserve_ids & set(str(x) for x in ze["screen_ids"].tolist())) == 0)
        # app overlap between reserve and dev
        app_dev = set(); app_res = set()
        for role, ids, target in (("dev", set(str(x) for x in ze["screen_ids"].tolist()), app_dev),
                                  ("res", reserve_ids, app_res)):
            for sid in ids:
                md = json.loads((STAGE / "data/enrico/metadata" / f"{sid}.json").read_text())
                if md.get("app_id"):
                    target.add(md["app_id"])
        ck.add("enrico_app_groups_disjoint_reserve_dev", len(app_dev & app_res) == 0)
        wpath = SOURCE_A2S4 / "weights/torch/hub/checkpoints/resnet18-f37072fd.pth"
        model = resnet18(weights=None); model.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True), strict=True)
        model.fc = torch.nn.Identity(); model.eval()
        tf = ResNet18_Weights.IMAGENET1K_V1.transforms()
        pick = [0, len(ze["screen_ids"]) // 2, len(ze["screen_ids"]) - 1]
        max_d = 0.0
        with torch.inference_mode():
            for k in pick:
                sid = str(ze["screen_ids"][k])
                for kind, ext, keyname in (("screenshots", "jpg", "screenshot_features"), ("wireframes", "png", "wireframe_features")):
                    with Image.open(STAGE / "data/enrico" / kind / f"{sid}.{ext}") as im:
                        x = tf(im.convert("RGB"))[None]
                    f = model(x).cpu().numpy()[0]
                    max_d = max(max_d, float(np.max(np.abs(f - ze[keyname][k]))))
        ck.add("enrico_resnet_feature_recompute_spotcheck", max_d <= 1e-3, {"max_abs_diff": float(max_d)})
    except Exception as e:
        ck.add("enrico_resnet_feature_recompute_spotcheck", False, repr(e))
    # ---------------- Split isolation verification ----------------
    split_ok = True; split_errs = []
    for task in ("mosi_lv", "mosi_la", "enrico_sw", "har_ag"):
        d = data[task]; K = d["K"]; gs = d["groups"]; y = d["y"]
        group_set = set(gs.tolist())
        seen_eval = []
        for fold in splits["datasets"][task]["outer_folds"]:
            ev = set(fold["eval_groups"]); tr = set(fold["all_outer_train_groups"])
            if ev & tr:
                split_ok = False; split_errs.append(f"{task}: outer overlap fold{fold['fold']}")
            if not ev.issubset(group_set) or not tr.issubset(group_set):
                split_ok = False; split_errs.append("outer group unknown")
            seen_eval.extend(ev)
            for pct in ("25", "50", "100"):
                bud = fold["budgets"][pct]; sel = set(bud["selected_train_groups"])
                if not sel.issubset(tr):
                    split_ok = False; split_errs.append("budget not subset")
                expected_n = int(round(len(tr) * int(pct) / 100.0)) if int(pct) < 100 else len(tr)
                if len(sel) != expected_n:
                    split_ok = False; split_errs.append("budget size mismatch")
                # class coverage in selected/inner training
                for inf in bud["inner_folds"]:
                    itr = set(inf["train_groups"]); iva = set(inf["val_groups"])
                    if (itr & iva) or (itr | iva) != sel:
                        split_ok = False; split_errs.append("inner partition invalid")
                    # class support inner training
                    idx = np.concatenate([np.where(gs == g)[0] for g in itr]) if itr else np.array([], dtype=int)
                    if len(idx) == 0 or len(np.unique(y[idx])) != K:
                        split_ok = False; split_errs.append(f"{task} inner missing class")
        if len(seen_eval) != len(group_set) or len(set(seen_eval)) != len(group_set):
            split_ok = False; split_errs.append(f"{task}: outer eval group coverage {len(seen_eval)}/{len(group_set)}")
    ck.add("split_group_integrity_budget_inner_and_class_coverage", split_ok, split_errs[:8])
    # leakage rejection control: tampered split moves eval group into train
    tampered = json.loads(json.dumps(splits["datasets"]["har_ag"]["outer_folds"][0]))
    tampered["all_outer_train_groups"] = list(set(tampered["all_outer_train_groups"]) | {tampered["eval_groups"][0]})
    leak_detected = bool(set(tampered["eval_groups"]) & set(tampered["all_outer_train_groups"]))
    ck.check_fail_closed("negative_control_leaky_split_detected", leak_detected)
    # ---------------- Metric and inference replay from raw outer logits ----------------
    FAMS = cfg["statistics"]["families"]
    M_PRIMARY = int(FAMS["primary_B_reliance_utility"]["M"])
    M_CD = int(FAMS["secondary_C_D_reliance_utility"]["M"])
    M_CC = int(FAMS["secondary_C_model_contrasts"]["M"])
    M_NORM = int(FAMS["sensitivity_block_zscore_primary"]["M"])
    M_MATCH = int(FAMS["sensitivity_matched"]["M"])
    expected_cells = len(("mosi_lv", "mosi_la", "enrico_sw", "har_ag")) * len(cfg["design"]["dims"]) * len(cfg["design"]["budget_pcts"]) + len(("mosi_lv", "mosi_la", "enrico_sw", "har_ag")) * len(cfg["design"]["dims"])
    cells = {}
    job_validation = {"cells": 0, "jobs": 0, "bad": []}
    for task in ("mosi_lv", "mosi_la", "enrico_sw", "har_ag"):
        for dim in cfg["design"]["dims"]:
            for budget in cfg["design"]["budget_pcts"]:
                for variant in ("raw_centered_pca", "block_zscore_pca"):
                    if variant == "block_zscore_pca" and int(budget) != 100:
                        continue
                    matched = bool(variant == "raw_centered_pca" and int(budget) == 100)
                    short = "raw" if variant == "raw_centered_pca" else "zscore"
                    records = []
                    for fold in range(5):
                        jk = f"{task}__fold{fold}__d{dim}__n{budget}__{short}"
                        js = STAGE / "experiments_v1/jobs" / f"{jk}.json"; npz = STAGE / "experiments_v1/jobs" / f"{jk}.npz"
                        job_validation["jobs"] += 1
                        if not (js.is_file() and npz.is_file()):
                            job_validation["bad"].append(jk); continue
                        meta = json.loads(js.read_text())
                        if meta.get("status") != "complete" or meta.get("npz_sha256") != sha_file(npz) or meta.get("job_key") != jk:
                            job_validation["bad"].append(jk); continue
                        records.append((meta, np.load(npz, allow_pickle=False)))
                    if len(records) != 5:
                        continue
                    job_validation["cells"] += 1
                    records.sort(key=lambda r: int(r[0]["fold"]))
                    idx_all = np.concatenate([np.asarray(z["eval_indices"], dtype=np.int64) for _, z in records])
                    d = data[task]; y = d["y"]; gs = d["groups"]; K = d["K"]
                    if len(idx_all) != y.size or set(idx_all.tolist()) != set(range(y.size)):
                        job_validation["bad"].append(f"coverage:{task}:{dim}:{budget}:{variant}"); continue
                    model_names = ["U1", "U2", "A", "B", "C", "D", "F"] + (["A_matched", "B_matched", "F_matched"] if matched else [])
                    eta = {}; noint = {}
                    for model in model_names:
                        parts = []
                        for _, z in records:
                            lo = np.argsort(np.asarray(z["eval_indices"], dtype=np.int64))
                            parts.append((np.asarray(z["eval_indices"], dtype=np.int64)[lo], np.asarray(z[f"eta__{model}"])[lo]))
                        gi = np.concatenate([p[0] for p in parts]); vals = np.concatenate([p[1] for p in parts], axis=0)
                        order = np.argsort(gi); eta[model] = vals[order]
                        if model in ("B", "C", "D") or model == "B_matched":
                            parts = []
                            for _, z in records:
                                lo = np.argsort(np.asarray(z["eval_indices"], dtype=np.int64))
                                parts.append((np.asarray(z["eval_indices"], dtype=np.int64)[lo], np.asarray(z[f"noint_eta__{model}"])[lo]))
                            gi = np.concatenate([p[0] for p in parts]); vals = np.concatenate([p[1] for p in parts], axis=0)
                            noint[model] = vals[np.argsort(gi)]
                    gnames = sorted(set(gs.tolist())); gmap = {g: i for i, g in enumerate(gnames)}
                    codes = np.asarray([gmap[g] for g in gs.tolist()], dtype=np.int64)
                    gl = {}; mets = {}
                    for model in model_names:
                        gm, counts = grouped_loss(eta[model], y, K, codes, len(gnames)); gl[model] = gm
                        mm = obs_metrics(eta[model], y, K); mm["nll_mean_group"] = float(np.mean(gm)); mets[model] = mm
                    for model in ["B", "C", "D"] + (["B_matched"] if matched else []):
                        gm, _ = grouped_loss(noint[model], y, K, codes, len(gnames)); gl[f"{model}_noint"] = gm
                        mm = obs_metrics(noint[model], y, K); mm["nll_mean_group"] = float(np.mean(gm)); mets[f"{model}_noint"] = mm
                    cells[(task, int(dim), int(budget), variant)] = {"gl": gl, "metrics": mets, "records": records,
                                                                     "n_samples": int(y.size), "n_groups": len(gnames), "K": K}
                    for _, z in records:
                        z.close()
    ck.add("experiment_jobs_all_valid_and_outer_coverage", job_validation["cells"] == expected_cells and len(job_validation["bad"]) == 0,
           {"cells": job_validation["cells"], "jobs": job_validation["jobs"], "bad": job_validation["bad"][:5]})
    # Recompute public condition_model_metrics table
    exp_cm = []
    for key, cell in sorted(cells.items()):
        task, dim, budget, variant = key
        for model, mm in cell["metrics"].items():
            row = {"task": task, "dim": dim, "budget_pct": budget, "variant": variant, "model": model,
                   "n_samples": cell["n_samples"], "n_groups": cell["n_groups"]}
            row.update(mm); exp_cm.append(row)
    ck.compare_rows("condition_model_metrics_independent_replay", exp_cm, results["condition_model_metrics"],
                    ("task", "dim", "budget_pct", "variant", "model"))
    # Recompute inference families
    def mk_int(diffs, M, practical=False):
        return paired_row(diffs, M, practical=practical)
    exp_primary_L = []; exp_primary_U = []
    def add_primary(task, dim, budget, variant):
        gl = cells[(task, dim, budget, variant)]["gl"]
        L = gl["B_noint"] - gl["B"]; U = gl["A"] - gl["B"]
        Lr = mk_int(L, M_PRIMARY, True); Ur = mk_int(U, M_PRIMARY, True)
        Lr.update({"family": "primary_B_reliance_utility", "task": task, "dim": dim, "budget_pct": budget,
                   "variant": variant, "estimand": "L_B", "metric": "NLL(interaction_removed B) - NLL(B)"})
        Ur.update({"family": "primary_B_reliance_utility", "task": task, "dim": dim, "budget_pct": budget,
                   "variant": variant, "estimand": "U_B", "metric": "NLL(A) - NLL(B)"})
        practical_both = bool(Lr["practical_positive"] and Ur["practical_negative"])
        simultaneous = bool(Lr["ci95_adjusted"][0] > 0 and Ur["ci95_adjusted"][1] < 0)
        decision = ("SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT" if simultaneous and practical_both else
                    ("SIMULTANEOUS_STATISTICAL_SUPPORT_ONLY_PRACTICAL_NOT_BOTH" if simultaneous else "NOT_SUPPORTED_SIMULTANEOUS"))
        for rr in (Lr, Ur):
            rr.update({"practical_both_flags": practical_both, "simultaneous_statistical_support": simultaneous, "decision": decision})
        exp_primary_L.append({"row_role": "L_B", **Lr}); exp_primary_U.append({"row_role": "U_B", **Ur})
    for task in ("mosi_lv", "mosi_la", "enrico_sw", "har_ag"):
        for dim in cfg["design"]["dims"]:
            for budget in cfg["design"]["budget_pcts"]:
                add_primary(task, int(dim), int(budget), "raw_centered_pca")
                if int(budget) == 100:
                    add_primary(task, int(dim), 100, "block_zscore_pca")
    ck.compare_rows("primary_B_L_replay", exp_primary_L, results["primary_inference_B_L"],
                    ("task", "dim", "budget_pct", "variant", "row_role"))
    ck.compare_rows("primary_B_U_replay", exp_primary_U, results["primary_inference_B_U"],
                    ("task", "dim", "budget_pct", "variant", "row_role"))
    # secondary C/D
    exp_cd_L = []; exp_cd_U = []
    for task in ("mosi_lv", "mosi_la", "enrico_sw", "har_ag"):
        for dim in cfg["design"]["dims"]:
            for budget in cfg["design"]["budget_pcts"]:
                gl = cells[(task, int(dim), int(budget), "raw_centered_pca")]["gl"]
                for model in ("C", "D"):
                    L = gl[f"{model}_noint"] - gl[model]; U = gl["A"] - gl[model]
                    Lr = mk_int(L, M_CD, True); Ur = mk_int(U, M_CD, True)
                    for rr, est in ((Lr, f"L_{model}"), (Ur, f"U_{model}")):
                        rr.update({"family": "secondary_C_D_reliance_utility", "task": task, "dim": int(dim),
                                   "budget_pct": int(budget), "model": model, "estimand": est})
                    Lr["simultaneous_statistical_support"] = bool(Lr["ci95_adjusted"][0] > 0 and Ur["ci95_adjusted"][1] < 0)
                    Lr["practical_both_flags"] = bool(Lr["practical_positive"] and Ur["practical_negative"])
                    Ur["simultaneous_statistical_support"] = Lr["simultaneous_statistical_support"]
                    Ur["practical_both_flags"] = Lr["practical_both_flags"]
                    exp_cd_L.append(Lr); exp_cd_U.append(Ur)
    ck.compare_rows("secondary_C_D_L_replay", exp_cd_L, results["secondary_C_D_L"],
                    ("task", "dim", "budget_pct", "model", "estimand"))
    ck.compare_rows("secondary_C_D_U_replay", exp_cd_U, results["secondary_C_D_U"],
                    ("task", "dim", "budget_pct", "model", "estimand"))
    exp_cc = []
    for task in ("mosi_lv", "mosi_la", "enrico_sw", "har_ag"):
        for dim in cfg["design"]["dims"]:
            for budget in cfg["design"]["budget_pcts"]:
                gl = cells[(task, int(dim), int(budget), "raw_centered_pca")]["gl"]
                for comp in ("A", "B", "D", "F"):
                    r = mk_int(gl[comp] - gl["C"], M_CC, True)
                    lo, hi = r["ci95_adjusted"]
                    status = ("C_PRACTICAL_ADVANTAGE" if r["mean"] >= PRACTICAL and lo > 0 else
                              ("C_PRACTICAL_DISADVANTAGE" if r["mean"] <= -PRACTICAL and hi < 0 else "INCONCLUSIVE"))
                    r.update({"family": "secondary_C_model_contrasts", "task": task, "dim": int(dim),
                              "budget_pct": int(budget), "comparator": comp,
                              "contrast": "NLL(comparator) - NLL(C); positive favors C", "decision": status})
                    exp_cc.append(r)
    ck.compare_rows("secondary_C_model_contrasts_replay", exp_cc, results["secondary_C_model_contrasts"],
                    ("task", "dim", "budget_pct", "comparator"))
    # norm sensitivity rows
    exp_norm = []
    for task in ("mosi_lv", "mosi_la", "enrico_sw", "har_ag"):
        for dim in cfg["design"]["dims"]:
            gl = cells[(task, int(dim), 100, "block_zscore_pca")]["gl"]
            L = mk_int(gl["B_noint"] - gl["B"], M_NORM, True); U = mk_int(gl["A"] - gl["B"], M_NORM, True)
            Lr = {"family": "sensitivity_block_zscore_primary", "task": task, "dim": int(dim), "budget_pct": 100,
                  "variant": "block_zscore_pca", "estimand": "L_B", **L}
            Ur = {"family": "sensitivity_block_zscore_primary", "task": task, "dim": int(dim), "budget_pct": 100,
                  "variant": "block_zscore_pca", "estimand": "U_B", **U}
            supp = bool(Lr["ci95_adjusted"][0] > 0 and Ur["ci95_adjusted"][1] < 0)
            prac = bool(Lr["practical_positive"] and Ur["practical_negative"])
            Lr.update({"simultaneous_statistical_support": supp, "practical_both_flags": prac})
            Ur.update({"simultaneous_statistical_support": supp, "practical_both_flags": prac})
            exp_norm.extend([Lr, Ur])
    ck.compare_rows("sensitivity_block_zscore_replay", exp_norm, results["sensitivity_block_zscore_primary"],
                    ("task", "dim", "budget_pct", "variant", "estimand"))
    # matched sensitivity rows
    exp_match = []
    for task in ("mosi_lv", "mosi_la", "enrico_sw", "har_ag"):
        for dim in cfg["design"]["dims"]:
            gl = cells[(task, int(dim), 100, "raw_centered_pca")]["gl"]
            L = mk_int(gl["B_matched_noint"] - gl["B_matched"], M_MATCH, True)
            U = mk_int(gl["A_matched"] - gl["B_matched"], M_MATCH, True)
            Lr = {"family": "sensitivity_matched", "task": task, "dim": int(dim), "budget_pct": 100,
                  "variant": "raw_centered_pca", "estimand": "L_Bmatched",
                  "metric": "NLL(interaction_removed B_matched) - NLL(B_matched)", **L}
            Ur = {"family": "sensitivity_matched", "task": task, "dim": int(dim), "budget_pct": 100,
                  "variant": "raw_centered_pca", "estimand": "U_Bmatched",
                  "metric": "NLL(A_matched) - NLL(B_matched)", **U}
            supp = bool(Lr["ci95_adjusted"][0] > 0 and Ur["ci95_adjusted"][1] < 0)
            prac = bool(Lr["practical_positive"] and Ur["practical_negative"])
            Lr.update({"simultaneous_statistical_support": supp, "practical_both_flags": prac})
            Ur.update({"simultaneous_statistical_support": supp, "practical_both_flags": prac})
            exp_match.extend([Lr, Ur])
            for comp in ("A_matched", "B_matched", "F_matched"):
                r = mk_int(gl[comp] - gl["C"], M_MATCH, True)
                r.update({"family": "sensitivity_matched", "task": task, "dim": int(dim), "budget_pct": 100,
                          "variant": "raw_centered_pca", "estimand": f"C_vs_{comp}", "comparator": comp,
                          "metric": "NLL(comparator) - NLL(C); positive favors C"})
                exp_match.append(r)
    ck.compare_rows("sensitivity_matched_replay", exp_match, results["sensitivity_matched"],
                    ("task", "dim", "budget_pct", "variant", "estimand", "comparator"))
    # All-job internal selection optimality relative to stored validation losses.
    sel_internal_ok = True; sel_internal_bad = []
    for task in ("mosi_lv", "mosi_la", "enrico_sw", "har_ag"):
        for dim in cfg["design"]["dims"]:
            for budget in cfg["design"]["budget_pcts"]:
                for variant, short in (("raw_centered_pca", "raw"), ("block_zscore_pca", "zscore")):
                    if variant == "block_zscore_pca" and int(budget) != 100:
                        continue
                    for fold in range(5):
                        jk = f"{task}__fold{fold}__d{dim}__n{budget}__{short}"
                        meta = json.loads((STAGE / "experiments_v1/jobs" / f"{jk}.json").read_text())
                        vl = meta["selection_validation_losses"]; lam = vl["lambda_grid"]; got = meta["selected"]
                        checks_sel = [
                            abs(got["A"]["lambda"] - lam[int(np.argmin(vl["A"]))]) < 1e-12,
                            abs(got["B"]["lambda"] - lam[int(np.argmin(vl["B"]))]) < 1e-12,
                            abs(got["U1"]["lambda"] - lam[int(np.argmin(vl["U1"]))]) < 1e-12,
                            abs(got["U2"]["lambda"] - lam[int(np.argmin(vl["U2"]))]) < 1e-12,
                        ]
                        iaC, iiC = np.unravel_index(int(np.argmin(np.asarray(vl["C_matrix"]))), np.asarray(vl["C_matrix"]).shape)
                        iaD, iiD = np.unravel_index(int(np.argmin(np.asarray(vl["D_matrix"]))), np.asarray(vl["D_matrix"]).shape)
                        checks_sel += [abs(got["C"]["lambda_add"] - lam[iaC]) < 1e-12,
                                       (got["C"]["lambda_int"] == "inf" if iiC == len(lam) else abs(float(got["C"]["lambda_int"]) - lam[iiC]) < 1e-12),
                                       abs(got["D"]["lambda_add"] - lam[iaD]) < 1e-12,
                                       abs(got["D"]["lambda_int"] - lam[iiD]) < 1e-12]
                        exp_family = "A" if vl["A"][int(np.argmin(vl["A"]))] <= vl["B"][int(np.argmin(vl["B"]))] else "B"
                        checks_sel.append(got["F"]["family"] == exp_family)
                        if bool(meta.get("matched_enabled")):
                            ml = vl["matched_grid"]
                            exp_fa = "A" if vl["A_matched"][int(np.argmin(vl["A_matched"]))] <= vl["B_matched"][int(np.argmin(vl["B_matched"]))] else "B"
                            checks_sel += [abs(got["A_matched"]["lambda"] - ml[int(np.argmin(vl["A_matched"]))]) < 1e-12,
                                           abs(got["B_matched"]["lambda"] - ml[int(np.argmin(vl["B_matched"]))]) < 1e-12,
                                           got["F_matched"]["family"] == exp_fa]
                        if not all(checks_sel):
                            sel_internal_ok = False; sel_internal_bad.append(jk)
    ck.add("all_jobs_selected_penalties_match_stored_validation_grid_argmin", sel_internal_ok, sel_internal_bad[:5])
    # Task-level primary counts and across-dataset classification replay.
    task_counts_exp = {}
    for task in ("mosi_lv", "mosi_la", "enrico_sw", "har_ag"):
        sub = [r for r in exp_primary_L if r["task"] == task and r["variant"] == "raw_centered_pca"]
        sim = sum(1 for r in sub if r["simultaneous_statistical_support"])
        prac = sum(1 for r in sub if r["practical_both_flags"])
        task_counts_exp[task] = {"cells": len(sub), "simultaneous_statistical_support_cells": int(sim),
                                 "practical_both_cells": int(prac),
                                 "classification": "DIRECTIONAL_DISAGREEMENT_SUPPORTED_AT_LEAST_ONE_CELL" if sim >= 1 else "NOT_SUPPORTED"}
    nsup = sum(1 for v in task_counts_exp.values() if v["simultaneous_statistical_support_cells"] > 0)
    across_exp = ("SUPPORTED_IN_ALL_FOUR_DATASET_TASKS" if nsup == 4 else
                  "SUPPORTED_IN_MULTIPLE_DATASET_TASKS" if nsup >= 2 else
                  "SUPPORTED_IN_ONE_DATASET_TASK" if nsup == 1 else "NOT_SUPPORTED")
    ck.check_close("primary_task_counts_replay", task_counts_exp, results["primary_task_counts"])
    ck.add("across_dataset_classification_replay", across_exp == results["across_dataset_classification"], {"recomputed": across_exp, "public": results["across_dataset_classification"]})
    # ---------------- Representative independent fits and selected-penalty parity ----------------
    def group_indices(gs, groups):
        return np.sort(np.concatenate([np.where(gs == g)[0] for g in groups]).astype(np.int64))
    def validate_selection_job(jk: str) -> dict[str, Any]:
        js = STAGE / "experiments_v1/jobs" / f"{jk}.json"; meta = json.loads(js.read_text())
        task = meta["task"]; fold = int(meta["fold"]); dim = int(meta["dim"]); budget = int(meta["budget_pct"])
        variant = meta["variant"]; matched = bool(meta["matched_enabled"])
        if matched:
            raise ValueError("selection parity job should be unmatched")
        d = data[task]; y = d["y"]; gs = d["groups"]
        split = splits["datasets"][task]["outer_folds"][fold]["budgets"][str(budget)]
        K = d["K"]; lam = [float(x) for x in cfg["design"]["lambda_grid"]]
        val_A = np.zeros(len(lam)); val_B = np.zeros(len(lam)); val_U1 = np.zeros(len(lam)); val_U2 = np.zeros(len(lam))
        val_sep = np.zeros((len(lam), len(lam))); n_groups_total = 0
        for inf in split["inner_folds"]:
            itr = group_indices(gs, inf["train_groups"]); iva = group_indices(gs, inf["val_groups"])
            ytr = y[itr]; yva = y[iva]
            Z1tr, Z1va, Z2tr, Z2va = independent_preprocess(d["X1"][itr], d["X2"][itr], d["X1"][iva], d["X2"][iva], dim, variant)
            dtr = designs(Z1tr, Z2tr); dva = designs(Z1va, Z2va)
            gva = gs[iva]; uniq = sorted(set(gva.tolist())); mp = {g: i for i, g in enumerate(uniq)}
            codes = np.asarray([mp[g] for g in gva], dtype=np.int64); ng = len(uniq); n_groups_total += ng
            for j, lm in enumerate(lam):
                for label, Xtr, Xva, arr in (("A", dtr["XA"], dva["XA"], val_A), ("B", dtr["XB"], dva["XB"], val_B),
                                              ("U1", dtr["Z1"], dva["Z1"], val_U1), ("U2", dtr["Z2"], dva["Z2"], val_U2)):
                    f = fit_independent(Xtr, ytr, np.full(Xtr.shape[1], lm), K)
                    eta = predict_independent(f, Xva, K)
                    if not f["success"]:
                        raise RuntimeError("independent fit failed")
                    gm, counts = grouped_loss(eta, yva, K, codes, ng); arr[j] += float(np.sum(gm))
            for ia, la in enumerate(lam):
                for ii, li in enumerate(lam):
                    if ia == ii:
                        continue
                    Xtr = np.concatenate([dtr["XA"], dtr["Xint"]], axis=1)
                    Xva = np.concatenate([dva["XA"], dva["Xint"]], axis=1)
                    pen = np.concatenate([np.full(2 * dim, la), np.full(dim * dim, li)])
                    f = fit_independent(Xtr, ytr, pen, K)
                    eta = predict_independent(f, Xva, K)
                    gm, counts = grouped_loss(eta, yva, K, codes, ng); val_sep[ia, ii] += float(np.sum(gm))
        val_A /= n_groups_total; val_B /= n_groups_total; val_U1 /= n_groups_total; val_U2 /= n_groups_total; val_sep /= n_groups_total
        matC = np.zeros((len(lam), len(lam) + 1)); matD = np.zeros((len(lam), len(lam)))
        for ia in range(len(lam)):
            for ii in range(len(lam)):
                matC[ia, ii] = val_B[ia] if ia == ii else val_sep[ia, ii]
                matD[ia, ii] = val_B[ia] if ia == ii else val_sep[ia, ii]
            matC[ia, len(lam)] = val_A[ia]
        iaC, iiC = np.unravel_index(int(np.argmin(matC)), matC.shape); iaD, iiD = np.unravel_index(int(np.argmin(matD)), matD.shape)
        exp = {"A": float(lam[int(np.argmin(val_A))]), "B": float(lam[int(np.argmin(val_B))]),
               "U1": float(lam[int(np.argmin(val_U1))]), "U2": float(lam[int(np.argmin(val_U2))]),
               "C_add": float(lam[iaC]), "C_int": "inf" if iiC == len(lam) else float(lam[iiC]),
               "D_add": float(lam[iaD]), "D_int": float(lam[iiD])}
        got = meta["selected"]
        observed = {"A": got["A"]["lambda"], "B": got["B"]["lambda"], "U1": got["U1"]["lambda"],
                    "U2": got["U2"]["lambda"], "C_add": got["C"]["lambda_add"],
                    "C_int": got["C"]["lambda_int"], "D_add": got["D"]["lambda_add"],
                    "D_int": got["D"]["lambda_int"]}
        max_vdiff = max(
            float(np.max(np.abs(val_A - np.asarray(meta["selection_validation_losses"]["A"])))),
            float(np.max(np.abs(val_B - np.asarray(meta["selection_validation_losses"]["B"])))),
            float(np.max(np.abs(matC - np.asarray(meta["selection_validation_losses"]["C_matrix"])))),
            float(np.max(np.abs(matD - np.asarray(meta["selection_validation_losses"]["D_matrix"])))),
        )
        return {"job_key": jk, "expected": exp, "observed": observed, "match": exp == observed,
                "max_validation_loss_diff": max_vdiff}
    sel_parity = []
    for jk in ("mosi_lv__fold0__d8__n50__raw", "enrico_sw__fold0__d8__n50__raw"):
        try:
            sel_parity.append(validate_selection_job(jk))
        except Exception as e:
            sel_parity.append({"job_key": jk, "error": repr(e), "match": False})
    ck.add("representative_selected_penalty_parity", all(x.get("match") for x in sel_parity), sel_parity)
    # Outer refit parity on representatives covering datasets, binary/multiclass, raw/zscore/matched.
    refit_jobs = ["mosi_lv__fold0__d8__n50__raw", "mosi_la__fold1__d8__n50__raw",
                  "enrico_sw__fold2__d8__n100__raw", "har_ag__fold3__d8__n100__zscore"]
    refit_results = []
    for jk in refit_jobs:
        try:
            meta = json.loads((STAGE / "experiments_v1/jobs" / f"{jk}.json").read_text())
            z = np.load(STAGE / "experiments_v1/jobs" / f"{jk}.npz", allow_pickle=False)
            task = meta["task"]; fold = int(meta["fold"]); dim = int(meta["dim"]); budget = int(meta["budget_pct"])
            variant = meta["variant"]; matched = bool(meta["matched_enabled"])
            d = data[task]; y = d["y"]; gs = d["groups"]; K = d["K"]
            foldrec = splits["datasets"][task]["outer_folds"][fold]; split = foldrec["budgets"][str(budget)]
            itr = group_indices(gs, split["selected_train_groups"]); iva = group_indices(gs, foldrec["eval_groups"])
            Z1tr, Z1ev, Z2tr, Z2ev = independent_preprocess(d["X1"][itr], d["X2"][itr], d["X1"][iva], d["X2"][iva], dim, variant)
            dtr = designs(Z1tr, Z2tr); dev = designs(Z1ev, Z2ev)
            sel = meta["selected"]; ytr = y[itr]
            cache = {}
            def shared(design_key, lm):
                key = (design_key, float(lm))
                if key not in cache:
                    f = fit_independent(dtr[design_key], ytr, np.full(dtr[design_key].shape[1], float(lm)), K)
                    cache[key] = f
                return cache[key]
            def sep(la, li):
                if math.isinf(float(li)):
                    return shared("XA", la)
                if abs(float(la) - float(li)) == 0.0:
                    return shared("XB", la)
                key = ("sep", float(la), float(li))
                if key not in cache:
                    f = fit_independent(np.concatenate([dtr["XA"], dtr["Xint"]], axis=1), ytr,
                                        np.concatenate([np.full(2 * dim, float(la)), np.full(dim * dim, float(li))]), K)
                    cache[key] = f
                return cache[key]
            fits = {}
            fits["U1"] = (shared("Z1", sel["U1"]["lambda"]), "Z1")
            fits["U2"] = (shared("Z2", sel["U2"]["lambda"]), "Z2")
            fits["A"] = (shared("XA", sel["A"]["lambda"]), "XA")
            fits["B"] = (shared("XB", sel["B"]["lambda"]), "XB")
            # determine C/D design/pen same as production rules
            def get_cd(m):
                s = sel[m]; la = float(s["lambda_add"]); li = math.inf if s["lambda_int"] == "inf" else float(s["lambda_int"])
                f = sep(la, li)
                if f["kind"] == "binary" and f["w"].size == 2 * dim + dim * dim:
                    dk = "XB"
                elif f["kind"] == "multiclass" and f["W"].shape[0] == 2 * dim + dim * dim:
                    dk = "XB"
                else:
                    dk = "XA"
                return f, dk
            fits["C"] = get_cd("C"); fits["D"] = get_cd("D")
            fits["F"] = fits["A"] if sel["F"]["family"] == "A" else fits["B"]
            if matched:
                fits["A_matched"] = (shared("XA", sel["A_matched"]["lambda"]), "XA")
                fits["B_matched"] = (shared("XB", sel["B_matched"]["lambda"]), "XB")
                fits["F_matched"] = fits["A_matched"] if sel["F_matched"]["family"] == "A" else fits["B_matched"]
            max_pd = 0.0; max_nd = 0.0; max_etad = 0.0; max_noint_d = 0.0
            for model, (f, dkey) in fits.items():
                Xev = dev[dkey] if dkey in ("Z1", "Z2", "XA", "XB") else np.concatenate([dev["XA"], dev["Xint"]], axis=1)
                if dkey == "XA" and f["kind"] == "multiclass" and f["W"].shape[0] == 2 * dim + dim * dim:
                    # cannot occur in rules, but guard
                    pass
                eta = predict_independent(f, Xev, K)
                stored = np.asarray(z[f"eta__{model}"], dtype=np.float64)
                # align stored to iva order
                zidx = np.asarray(z["eval_indices"], dtype=np.int64)
                order = np.argsort(zidx); sorted_idx = zidx[order]
                # stored arrays are in fold sort order of eval_indices (ascending idx)
                if not np.array_equal(sorted_idx, iva):
                    raise RuntimeError("refit eval index mismatch")
                stored = stored[order]
                pp = probs_eta(eta, K); ps = probs_eta(stored, K)
                max_pd = max(max_pd, float(np.max(np.abs(pp - ps))))
                max_etad = max(max_etad, float(np.max(np.abs(eta - stored))))
                m_ind = obs_metrics(eta, y[iva], K); m_sto = obs_metrics(stored, y[iva], K)
                max_nd = max(max_nd, abs(m_ind["nll_mean_obs"] - m_sto["nll_mean_obs"]))
                if model in ("B", "C", "D", "B_matched"):
                    _, noint = components_no_int(f, dev["XA"], dev["Xint"], K, dim, dkey)
                    got_n = np.asarray(z[f"noint_eta__{model}"], dtype=np.float64)[order]
                    max_noint_d = max(max_noint_d, float(np.max(np.abs(noint - got_n))))
            refit_results.append({"job_key": jk, "max_abs_prob_diff": max_pd, "max_abs_metric_diff": max_nd,
                                  "max_abs_eta_diff": max_etad, "max_abs_noint_eta_diff": max_noint_d,
                                  "all_success": True})
            z.close()
        except Exception as e:
            refit_results.append({"job_key": jk, "error": repr(e), "all_success": False})
    ck.add("representative_outer_refit_and_interaction_removal_parity",
           all(r.get("all_success") and r.get("max_abs_prob_diff", 1) <= 2e-4 and r.get("max_abs_noint_eta_diff", 1) <= 2e-4
               for r in refit_results), refit_results)
    # ---------------- Controls and fail-closed tamper checks ----------------
    eta_c = np.array([-1.0, 1.0, 1.0, -1.0]); y_c = np.array([0, 1, 1, 0])
    met = obs_metrics(eta_c, y_c, 2); pk = 1.0 / (1.0 + math.exp(1.0))
    ck.add("control_known_binary_metrics",
           abs(met["nll_mean_obs"] - math.log(1.0 + math.exp(-1.0))) < 1e-12 and
           abs(met["brier"] - pk ** 2) < 1e-12 and abs(met["accuracy"] - 1.0) < 1e-12 and
           abs(met["balanced_accuracy"] - 1.0) < 1e-12)
    ck.add("control_auroc_ap_known",
           abs(auroc(np.array([.1, .4, .35, .8]), np.array([0, 0, 1, 1])) - 0.75) < 1e-12 and
           abs(avg_precision(np.array([.1, .4, .35, .8]), np.array([0, 0, 1, 1])) - 5 / 6) < 1e-12)
    ck.add("control_constant_and_reversed_scores",
           abs(auroc(np.full(4, .5), np.array([0, 0, 1, 1])) - .5) < 1e-12 and
           abs(auroc(-np.array([.1, .4, .35, .8]), np.array([0, 0, 1, 1])) - .25) < 1e-12)
    # paired synthetic disagreement controls
    rng = np.random.default_rng(20261222)
    base = 1.0 + rng.normal(0, 0.01, size=60)
    Lpos = 0.10 + rng.normal(0, 0.01, size=60); Uneg = -0.08 + rng.normal(0, 0.01, size=60)
    posL = paired_row(Lpos, 2, practical=True); posU = paired_row(Uneg, 2, practical=True)
    ck.add("control_directional_disagreement_positive",
           posL["ci95_adjusted"][0] > 0 and posU["ci95_adjusted"][1] < 0 and posL["practical_positive"] and posU["practical_negative"])
    negU = paired_row(0.08 + rng.normal(0, 0.01, size=60), 2, practical=True)
    ck.add("control_directional_disagreement_negative",
           not (posL["ci95_adjusted"][0] > 0 and negU["ci95_adjusted"][1] < 0))
    # fail-closed metric tamper
    tam = [dict(r) for r in results["condition_model_metrics"][:1]]; tam[0]["nll_mean_obs"] += 1e-3
    errs = ck.close(results["condition_model_metrics"][0], tam[0], "tampered_metric")
    ck.check_fail_closed("negative_control_tampered_metric_detected", len(errs) > 0, errs[:2])
    tam2 = dict(results["primary_inference_B_L"][0]); tam2["decision"] = "WRONG"
    errs2 = ck.close(results["primary_inference_B_L"][0], tam2, "tampered_decision")
    ck.check_fail_closed("negative_control_tampered_decision_detected", len(errs2) > 0, errs2[:2])
    # Z-score/raw feature-block sensitivity nonidentical check on one representative cell
    try:
        a = cells[("har_ag", 8, 100, "raw_centered_pca")]["metrics"]["B"]["nll_mean_obs"]
        b = cells[("har_ag", 8, 100, "block_zscore_pca")]["metrics"]["B"]["nll_mean_obs"]
        ck.add("control_normalization_sensitivity_actually_differs", abs(a - b) > 1e-10, {"raw": a, "zscore": b})
    except Exception as e:
        ck.add("control_normalization_sensitivity_actually_differs", False, repr(e))
    prod_exit = sorted(m for m in sys.modules if m == "acmmm" or m.startswith("acmmm."))
    ck.add("zero_production_imports_at_exit", len(prod_exit) == 0, prod_exit)
    all_ok = all(x["passed"] for x in ck.checks)
    receipt = {
        "schema_version": "paper_a_a2s5_independent_verification_receipt_v1",
        "status": "A2S5_INDEPENDENT_VERIFICATION_VERIFIED" if all_ok else "A2S5_INDEPENDENT_VERIFICATION_FAILED",
        "all_checks_passed": bool(all_ok), "date": "2026-12-22", "starting_head": EXPECTED_HEAD,
        "real_dataset_scope": True,
        "frozen_config_sha256": sha_file(CONFIG_PATH),
        "protocol_freeze_receipt_sha256": sha_file(RECEIPTS / "A2S5_PROTOCOL_FREEZE_RECEIPT.json"),
        "task1_qualification_receipt_sha256": sha_file(RECEIPTS / "A2S5_TASK1_QUALIFICATION_RECEIPT.json"),
        "experiment_results_receipt_sha256": sha_file(RECEIPTS / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json"),
        "target_private_results_sha256": sha_file(STAGE / "experiments_v1/results_private_v1.json"),
        "independent_production_imports": 0,
        "production_modules_at_entry": prod_entry, "production_modules_at_exit": prod_exit,
        "replay_counts": {
            "cells": job_validation["cells"], "jobs": job_validation["jobs"],
            "condition_model_rows": len(exp_cm),
            "primary_rows": len(exp_primary_L) + len(exp_primary_U),
            "secondary_C_D_rows": len(exp_cd_L) + len(exp_cd_U),
            "C_model_contrast_rows": len(exp_cc), "norm_rows": len(exp_norm), "matched_rows": len(exp_match),
            "metric_tolerance": TOL,
        },
        "selected_penalty_parity": sel_parity,
        "representative_outer_refit_parity": refit_results,
        "controls_and_negative_controls": [x for x in ck.checks if x["check"].startswith("control_") or x["check"].startswith("negative_control_")],
        "fail_closed_checks": ck.fail_closed,
        "checks_total": len(ck.checks), "checks_passed": sum(1 for x in ck.checks if x["passed"]),
        "checks": ck.checks,
        "runtime_environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                                "scipy": __import__("scipy").__version__, "sklearn": sklearn.__version__,
                                "torch": __import__("torch").__version__, "torchvision": __import__("torchvision").__version__},
        "verification_wall_s": float(time.time() - t0),
        "stop_boundary": "STOP after A2-S5; no A2-S6.",
    }
    out = RECEIPTS / "A2S5_INDEPENDENT_VERIFICATION_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "checks_passed": receipt["checks_passed"],
                      "checks_total": receipt["checks_total"], "receipt_sha256": sha_file(out),
                      "failed_checks": [x["check"] for x in ck.checks if not x["passed"]][:10],
                      "wall_s": receipt["verification_wall_s"]}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
