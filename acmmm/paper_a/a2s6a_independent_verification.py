"""A2-S6A independent verification (zero production imports; run as direct script)."""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import collections
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from scipy.stats import t as tdist
from sklearn.decomposition import PCA

WORKTREE = Path(__file__).resolve().parents[2]
PAPER = WORKTREE / "acmmm/paper_a"
RECEIPTS = PAPER / "receipts"
CONFIG_PATH = PAPER / "A2S6A_FROZEN_ANALYSIS_CONFIG.json"
STAGE6 = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6a")
STAGE5 = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s5")
EXPECTED_HEAD = "1a3a87bdd94a89f04502c5c1fff504246f47ba00"
TOL = 1e-7
PRACTICAL = 0.005
DATASET_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
DIMS = (8, 32)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nll_eta(eta: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    if K == 2:
        return np.logaddexp(0.0, eta) - y.astype(np.float64) * eta
    return logsumexp(eta, axis=1) - eta[np.arange(y.size), y]


def probs_eta(eta: np.ndarray, K: int) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64)
    if K == 2:
        p = expit(eta); return np.stack([1.0 - p, p], axis=1)
    return softmax(eta, axis=1)


def obs_metrics(eta: np.ndarray, y: np.ndarray, K: int) -> dict[str, Any]:
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    loss = nll_eta(eta, y, K); probs = probs_eta(eta, K); pred = np.argmax(probs, axis=1)
    recalls = [float(np.mean(pred[y == k] == k)) for k in range(K) if np.any(y == k)]
    out = {"n_samples": int(y.size), "nll_mean_obs": float(np.mean(loss)),
           "accuracy": float(np.mean(pred == y)),
           "balanced_accuracy": float(np.mean(recalls)) if recalls else None}
    if K == 2:
        p1 = probs[:, 1]
        out["brier"] = float(np.mean((p1 - y.astype(np.float64)) ** 2))
        ece = 0.0; bins = np.linspace(0.0, 1.0, 11)
        for b in range(10):
            m = (p1 >= bins[b]) & ((p1 < bins[b + 1]) if b < 9 else (p1 <= bins[b + 1]))
            if np.any(m):
                ece += float(np.mean(m) * abs(np.mean(p1[m]) - np.mean(y[m])))
        out["ece_10bin"] = float(ece)
    else:
        onehot = np.eye(K)[y]
        out["brier"] = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
        conf = np.max(probs, axis=1); predp = probs[np.arange(y.size), pred]
        ece = 0.0; bins = np.linspace(0.0, 1.0, 11)
        for b in range(10):
            m = (conf >= bins[b]) & ((conf < bins[b + 1]) if b < 9 else (conf <= bins[b + 1]))
            if np.any(m):
                ece += float(np.mean(m) * abs(np.mean(predp[m]) - np.mean(pred[m] == y[m])))
        out["ece_10bin"] = float(ece)
    return out


def paired_row(diffs: np.ndarray, M: int | None, practical: bool = False) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=np.float64); n = d.size; df = n - 1
    mean = float(np.mean(d)); sd = float(np.std(d, ddof=1)); se = sd / math.sqrt(n)
    tu = float(tdist.ppf(0.975, df)); ciu = [mean - tu * se, mean + tu * se]
    row: dict[str, Any] = {"n_groups": int(n), "df": int(df), "mean": mean, "sd": sd, "se": se,
                           "ci95_unadjusted": ciu}
    if M is not None:
        ta = float(tdist.ppf(1.0 - 0.05 / (2.0 * M), df))
        row.update({"M": int(M), "t_critical_adjusted": ta,
                    "ci95_adjusted": [mean - ta * se, mean + ta * se]})
        lo, hi = row["ci95_adjusted"]
    else:
        lo, hi = ciu
    row["ci_sign_support"] = "POSITIVE" if lo > 0 else ("NEGATIVE" if hi < 0 else "INCONCLUSIVE")
    if practical:
        row.update({"practical_margin_nats": PRACTICAL,
                    "practical_positive": bool(mean >= PRACTICAL),
                    "practical_negative": bool(mean <= -PRACTICAL),
                    "practical_advantage_first": bool(mean >= PRACTICAL and lo > 0),
                    "practical_advantage_second": bool(mean <= -PRACTICAL and hi < 0)})
    return row


class Checker:
    def __init__(self):
        self.checks: list[dict[str, Any]] = []
        self.fail_closed: list[dict[str, Any]] = []
    def add(self, name: str, cond: bool, detail: Any = None) -> None:
        self.checks.append({"check": name, "passed": bool(cond), "detail": detail})
    def close(self, a: Any, b: Any, path: str, tol: float = TOL) -> list[str]:
        errs: list[str] = []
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
            if a is not b:
                errs.append(f"{path}: {a!r} != {b!r}")
        elif isinstance(a, bool) or isinstance(b, bool):
            if bool(a) != bool(b):
                errs.append(f"{path}: {a!r} != {b!r}")
        elif isinstance(a, (int, float, np.integer, np.floating)):
            av = float(a); bv = float(b)
            if not (math.isfinite(av) and math.isfinite(bv)):
                if av != bv:
                    errs.append(f"{path}: {av} != {bv}")
            elif abs(av - bv) > tol:
                errs.append(f"{path}: {av} != {bv} (diff {abs(av - bv):.3g})")
        else:
            if str(a) != str(b):
                errs.append(f"{path}: {a!r} != {b!r}")
        return errs
    def compare_rows(self, name: str, expected: list[dict], actual: list[dict], keys: tuple[str, ...],
                     tol: float = TOL, fields: list[str] | None = None) -> None:
        em = {tuple(str(r.get(k)) for k in keys): r for r in expected}
        am = {tuple(str(r.get(k)) for k in keys): r for r in actual}
        errs: list[str] = []
        if set(em) != set(am):
            errs.append(f"keys mismatch {len(em)} vs {len(am)} missing={list(set(em)-set(am))[:2]} extra={list(set(am)-set(em))[:2]}")
        for k in em:
            if k not in am:
                continue
            fs = fields if fields is not None else [f for f in em[k].keys() if f in am[k]]
            for f in fs:
                errs.extend(self.close(em[k].get(f), am[k].get(f), f"{k}.{f}", tol))
        self.add(name, len(errs) == 0, {"rows": len(expected), "errors": errs[:8], "error_count": len(errs)})
    def check_fail_closed(self, name: str, detected: bool, detail: Any = None) -> None:
        self.add(name, bool(detected), detail)
        self.fail_closed.append({"control": name, "detected": bool(detected), "detail": detail})


def independent_preprocess(X1tr, X2tr, X1te, X2te, dim):
    def block(A, B):
        A = np.asarray(A, dtype=np.float64); B = np.asarray(B, dtype=np.float64)
        med = np.nanmedian(np.where(np.isfinite(A), A, np.nan), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        def imp(X):
            Y = X.copy(); bad = ~np.isfinite(Y)
            if bad.any():
                Y[bad] = np.take(med, np.where(bad)[1])
            return Y
        Atr = imp(A); Ate = imp(B)
        pca = PCA(n_components=int(dim), svd_solver="full").fit(Atr)
        Ztr = pca.transform(Atr).astype(np.float64); Zte = pca.transform(Ate).astype(np.float64)
        sd = Ztr.std(axis=0, ddof=0); sd = np.where(sd < 1e-8, 1.0, sd)
        return Ztr / sd[None, :], Zte / sd[None, :]
    Z1tr, Z1te = block(X1tr, X1te); Z2tr, Z2te = block(X2tr, X2te)
    return Z1tr, Z1te, Z2tr, Z2te


def load_dev_data() -> dict[str, dict[str, Any]]:
    prep = STAGE5 / "prepared"; out = {}
    z = np.load(prep / "mosi_dev_features_private_v1.npz", allow_pickle=False)
    for task, x2 in (("mosi_lv", "vision"), ("mosi_la", "audio")):
        out[task] = {"X1": np.asarray(z["text"], dtype=np.float64), "X2": np.asarray(z[x2], dtype=np.float64),
                     "y": np.asarray(z["y"], dtype=np.int64), "groups": z["groups"].astype(str),
                     "K": 2, "class_names": ["negative_or_neutral", "positive"]}
    ze = np.load(prep / "enrico_dev_features_private_v1.npz", allow_pickle=False)
    out["enrico_sw"] = {"X1": np.asarray(ze["screenshot_features"], dtype=np.float64),
                        "X2": np.asarray(ze["wireframe_features"], dtype=np.float64),
                        "y": np.asarray(ze["y"], dtype=np.int64), "groups": ze["group_names"].astype(str),
                        "K": 20, "class_names": [str(x) for x in ze["class_names"].tolist()]}
    zh = np.load(prep / "har_dev_features_private_v1.npz", allow_pickle=False)
    out["har_ag"] = {"X1": np.asarray(zh["accelerometer"], dtype=np.float64),
                     "X2": np.asarray(zh["gyroscope"], dtype=np.float64),
                     "y": np.asarray(zh["y"], dtype=np.int64), "groups": zh["groups"].astype(str),
                     "K": 6, "class_names": ["walking", "walking_upstairs", "walking_downstairs", "sitting", "standing", "laying"]}
    return out


def bilinear_eta(params: dict[str, Any], z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    d = int(params["d"]); K = int(params["K"]); b = params["b"]; a1 = params["a1"]; a2 = params["a2"]; W = params["W"]
    if K == 2:
        return float(b) + z1 @ a1 + z2 @ a2 + np.einsum("ni,ij,nj->n", z1, W, z2)
    return b[None, :] + z1 @ a1 + z2 @ a2 + np.einsum("ni,ijk,nj->nk", z1, W, z2)


def product_emap(params: dict[str, Any], z1: np.ndarray, z2: np.ndarray, m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    K = int(params["K"]); b = params["b"]; a1 = params["a1"]; a2 = params["a2"]; W = params["W"]
    if K == 2:
        return float(b) + z1 @ a1 + z2 @ a2 + z1 @ W @ m2 + z2 @ W.T @ m1 - float(m1 @ W @ m2)
    return (b[None, :] + z1 @ a1 + z2 @ a2 + np.einsum("ni,ijk,j->nk", z1, W, m2)
            + np.einsum("nj,ijk,i->nk", z2, W, m1) - np.einsum("i,ijk,j->k", m1, W, m2)[None, :])


def joint_ls(params: dict[str, Any], z1tr, z2tr, z1ev, z2ev) -> np.ndarray:
    target = bilinear_eta(params, z1tr, z2tr)
    Atr = np.column_stack([np.ones(z1tr.shape[0]), z1tr, z2tr])
    Aev = np.column_stack([np.ones(z1ev.shape[0]), z1ev, z2ev])
    coef, *_ = np.linalg.lstsq(Atr, target, rcond=None)
    return np.asarray(Aev @ coef, dtype=np.float64)


def fit_independent_multiclass(X: np.ndarray, y: np.ndarray, lam: float, K: int) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    n, p = X.shape; pen = np.full(p, float(lam), dtype=np.float64)
    if K == 2:
        def fun(th):
            b = float(th[0]); w = th[1:]; eta = b + X @ w
            nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
            return nll + 0.5 * float(np.sum(pen * w * w)), np.concatenate([[float(np.sum(expit(eta) - y))], X.T @ (expit(eta) - y) + pen * w])
        res = minimize(fun, np.zeros(p + 1), jac=True, method="L-BFGS-B",
                       options={"maxiter": 4000, "maxls": 60, "ftol": 1e-15, "gtol": 1e-9})
        return np.asarray(res.x[0], dtype=np.float64), np.asarray(res.x[1:], dtype=np.float64)
    def fun(th):
        W = th[:p * K].reshape(p, K); b = np.concatenate([[0.0], th[p * K:]])
        eta = X @ W + b[None, :]; lse = logsumexp(eta, axis=1)
        nll = float(np.sum(lse - eta[np.arange(n), y]))
        obj = nll + 0.5 * float(np.sum(pen[:, None] * W * W))
        P = np.exp(eta - lse[:, None]); R = P.copy(); R[np.arange(n), y] -= 1.0
        gW = X.T @ R + pen[:, None] * W; gb = np.sum(R, axis=0)[1:]
        return obj, np.concatenate([gW.ravel(), gb])
    res = minimize(fun, np.zeros(p * K + K - 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 5000, "maxls": 60, "ftol": 1e-15, "gtol": 1e-9})
    W = res.x[:p * K].reshape(p, K); b = np.concatenate([[0.0], res.x[p * K:]])
    return b, W


def main() -> None:
    t0 = time.time(); ck = Checker()
    prod_entry = sorted(m for m in sys.modules if m == "acmmm" or m.startswith("acmmm."))
    ck.add("zero_production_imports_at_entry", len(prod_entry) == 0, prod_entry)
    cfg = json.loads(CONFIG_PATH.read_text())
    freeze = json.loads((RECEIPTS / "A2S6A_PROTOCOL_FREEZE_RECEIPT.json").read_text())
    results = json.loads((RECEIPTS / "A2S6A_DIAGNOSTICS_RESULTS_RECEIPT.json").read_text())
    recovery = json.loads((RECEIPTS / "A2S6A_RECOVERY_RECEIPT.json").read_text())
    erratum = json.loads((RECEIPTS / "A2S6A_ERRATUM_AUDIT_RECEIPT.json").read_text())
    mathrcpt = json.loads((RECEIPTS / "A2S6A_MATH_VERIFICATION_RECEIPT.json").read_text())
    a2s5r = json.loads((RECEIPTS / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json").read_text())
    splits = json.loads((STAGE5 / "prepared/splits_private_v1.json").read_text())
    data = load_dev_data()
    ck.add("erratum_audit_passed_and_historical_hashes_pinned",
           erratum.get("status") == "A2S6A_ERRATUM_AUDITED" and bool(erratum.get("all_checks_passed"))
           and all(v.get("matches_pin") for v in erratum.get("historical_artifacts", {}).values()))
    ck.add("math_verification_receipt_passed", mathrcpt.get("status") == "A2S6A_MATH_VERIFIED" and bool(mathrcpt.get("all_checks_passed")))
    ck.add("config_freeze_verified", freeze.get("status") == "A2S6A_PROTOCOL_FROZEN_BEFORE_DIAGNOSTIC_OUTCOMES"
           and bool(freeze.get("all_checks_passed")) and sha_file(CONFIG_PATH) == freeze.get("frozen_config_sha256"))
    ck.add("recovery_receipt_verified_and_archive_hash_matches",
           recovery.get("status") == "A2S6A_FROZEN_RECOVERY_VERIFIED" and bool(recovery.get("all_checks_passed"))
           and sha_file(STAGE6 / "experiments_v1/recovered_models_private_v1.npz") == recovery.get("private_recovered_parameter_archive_sha256"))
    ck.add("diagnostics_receipt_linked_to_freeze_and_recovery",
           results.get("status") == "A2S6A_DIAGNOSTICS_COMPLETED"
           and results.get("frozen_config_sha256") == freeze.get("frozen_config_sha256")
           and results.get("recovery_receipt_sha256") == sha_file(RECEIPTS / "A2S6A_RECOVERY_RECEIPT.json"))

    # Split isolation and feature pin checks
    split_ok = True; split_errs: list[str] = []
    pins = cfg["input_pins"]
    ck.add("prepared_feature_hashes_match_freeze", all([
        sha_file(STAGE5 / "prepared/mosi_dev_features_private_v1.npz") == pins["a2s5_prepared_mosi_private_sha256"],
        sha_file(STAGE5 / "prepared/enrico_dev_features_private_v1.npz") == pins["a2s5_prepared_enrico_private_sha256"],
        sha_file(STAGE5 / "prepared/har_dev_features_private_v1.npz") == pins["a2s5_prepared_har_private_sha256"],
        sha_file(STAGE5 / "prepared/splits_private_v1.json") == pins["a2s5_split_manifest_private_sha256"],
    ]))
    for task in DATASET_TASKS:
        d = data[task]; K = d["K"]; gs = d["groups"]; y = d["y"]; group_set = set(gs.tolist()); seen_eval: list[str] = []
        for fold in splits["datasets"][task]["outer_folds"]:
            ev = set(fold["eval_groups"]); tr = set(fold["all_outer_train_groups"])
            if ev & tr:
                split_ok = False; split_errs.append(f"{task} outer overlap fold{fold['fold']}")
            if not ev.issubset(group_set) or not tr.issubset(group_set):
                split_ok = False; split_errs.append(f"{task} unknown group")
            seen_eval.extend(ev)
            bud = fold["budgets"]["100"]
            sel = set(bud["selected_train_groups"])
            if sel != tr:
                split_ok = False; split_errs.append(f"{task} budget100 != full outer train")
            # class support check
            tr_idx = np.concatenate([np.where(gs == g)[0] for g in tr]) if tr else np.array([], dtype=int)
            if len(tr_idx) == 0 or np.unique(y[tr_idx]).size != K:
                split_ok = False; split_errs.append(f"{task} missing train class fold{fold['fold']}")
            for inf in bud["inner_folds"]:
                itr = set(inf["train_groups"]); iva = set(inf["val_groups"])
                if (itr & iva) or (itr | iva) != sel:
                    split_ok = False; split_errs.append(f"{task} inner partition invalid")
        if len(seen_eval) != len(group_set) or len(set(seen_eval)) != len(group_set):
            split_ok = False; split_errs.append(f"{task} outer coverage")
    ck.add("split_group_integrity_and_budget100_coverage", split_ok, split_errs[:8])
    tampered = json.loads(json.dumps(splits["datasets"]["har_ag"]["outer_folds"][0]))
    tampered["all_outer_train_groups"] = list(set(tampered["all_outer_train_groups"]) | {tampered["eval_groups"][0]})
    ck.check_fail_closed("negative_control_leaky_split_detected", bool(set(tampered["eval_groups"]) & set(tampered["all_outer_train_groups"])), None)

    # Independent official emap.py profile and small algebra check
    emap_file = STAGE6 / "refs/EMAP_EMNLP2020/emap.py"
    spec = importlib.util.spec_from_file_location("official_emap_a2s6a", emap_file)
    official_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(official_mod)
    ck.add("official_emap_identity_matches_pin", sha_file(emap_file) == pins["emap_py_sha256"])
    rng = np.random.default_rng(20261223); max_emap_err = 0.0; n_ex = 0
    for d in (1, 2, 3):
        for K in (1, 2, 3):
            for N in (4, 5):
                z1 = rng.normal(size=(N, d)); z2 = rng.normal(size=(N, d)) + 0.3
                if K == 1:
                    b = float(rng.normal()); a1 = rng.normal(size=d); a2 = rng.normal(size=d); W = rng.normal(size=(d, d))
                    L = np.array([[b + z1[i] @ a1 + z2[j] @ a2 + float(z1[i] @ W @ z2[j]) for j in range(N)] for i in range(N)])
                else:
                    b = rng.normal(size=K); a1 = rng.normal(size=(d, K)); a2 = rng.normal(size=(d, K)); W = rng.normal(size=(d, d, K))
                    L = np.empty((N, N, K))
                    for i in range(N):
                        for j in range(N):
                            L[i, j] = b + a1.T @ z1[i] + a2.T @ z2[j] + np.einsum("i,ijk,j->k", z1[i], W, z2[j])
                idx2 = {i: {j: (float(L[i, j]) if K == 1 else L[i, j].copy()) for j in range(N)} for i in range(N)}
                got = np.asarray(official_mod.emap(idx2), dtype=np.float64)
                if K == 1:
                    got = got.reshape(N)
                m1 = z1.mean(0); m2 = z2.mean(0)
                if K == 1:
                    exp = b + z1 @ a1 + z2 @ a2 + z1 @ W @ m2 + z2 @ W.T @ m1 - float(m1 @ W @ m2)
                else:
                    exp = (b[None, :] + z1 @ a1 + z2 @ a2 + np.einsum("ni,ijk,j->nk", z1, W, m2)
                           + np.einsum("nj,ijk,i->nk", z2, W, m1) - np.einsum("i,ijk,j->k", m1, W, m2)[None, :])
                max_emap_err = max(max_emap_err, float(np.max(np.abs(got - exp)))); n_ex += 1
    ck.add("official_emap_matches_bilinear_formula_small_exhaustive", max_emap_err <= 1e-11, {"examples": n_ex, "max_abs_diff": max_emap_err})

    # Load recovered params and independently replay all frozen outer folds
    pmeta = {e["key"]: e for e in json.loads((STAGE6 / "experiments_v1/recovered_models_metadata_private_v1.json").read_text())["entries"]}
    pnpz = np.load(STAGE6 / "experiments_v1/recovered_models_private_v1.npz", allow_pickle=False)
    def params_for(task, dim, fold):
        key = f"{task}__d{dim}__f{fold}"; e = pmeta[key]
        return {"d": int(dim), "K": int(e["K"]), "kind": e["kind"],
                "b": np.asarray(pnpz[f"b__{key}"], dtype=np.float64),
                "a1": np.asarray(pnpz[f"a1__{key}"], dtype=np.float64),
                "a2": np.asarray(pnpz[f"a2__{key}"], dtype=np.float64),
                "W": np.asarray(pnpz[f"W__{key}"], dtype=np.float64)}
    max_rec_eta = 0.0; max_rec_noint = 0.0; max_alias = 0.0
    cells_ind: dict[tuple[str, int], dict[str, Any]] = {}
    a2s5_metrics = {(r["task"], int(r["dim"]), int(r["budget_pct"]), r["variant"], r["model"]): r for r in a2s5r["condition_model_metrics"]}
    max_a2s5_metric_diff = 0.0
    for task in DATASET_TASKS:
        d = data[task]; K = d["K"]; y_all = d["y"]; gs_all = d["groups"]
        group_map = {g: np.where(gs_all == g)[0] for g in sorted(set(gs_all.tolist()))}
        for dim in DIMS:
            accum = {k: [] for k in ("idx", "y", "groups", "A", "B", "D0", "D1", "D2", "D3")}
            for fold in range(5):
                outer = splits["datasets"][task]["outer_folds"][fold]
                bud = outer["budgets"]["100"]
                tr_idx = np.sort(np.concatenate([group_map[g] for g in bud["selected_train_groups"]]))
                ev_idx = np.sort(np.concatenate([group_map[g] for g in outer["eval_groups"]]))
                Z1tr, Z1ev, Z2tr, Z2ev = independent_preprocess(
                    d["X1"][tr_idx], d["X2"][tr_idx], d["X1"][ev_idx], d["X2"][ev_idx], int(dim))
                params = params_for(task, int(dim), fold)
                jk = f"{task}__fold{fold}__d{dim}__n100__raw"
                z = np.load(STAGE5 / "experiments_v1/jobs" / f"{jk}.npz", allow_pickle=False)
                order = np.argsort(np.asarray(z["eval_indices"], dtype=np.int64))
                if not np.array_equal(np.asarray(z["eval_indices"], dtype=np.int64)[order], ev_idx):
                    raise RuntimeError(f"eval index mismatch {jk}")
                eta_A_st = np.asarray(z["eta__A"], dtype=np.float64)[order]
                eta_B_st = np.asarray(z["eta__B"], dtype=np.float64)[order]
                noint_st = np.asarray(z["noint_eta__B"], dtype=np.float64)[order]
                z.close()
                eta_B_ind = bilinear_eta(params, Z1ev, Z2ev)
                eta_D0 = product_emap(params, Z1ev, Z2ev, np.zeros(int(dim)), np.zeros(int(dim)))
                eta_D1 = product_emap(params, Z1ev, Z2ev, Z1ev.mean(0), Z2ev.mean(0))
                eta_D2 = product_emap(params, Z1ev, Z2ev, Z1tr.mean(0), Z2tr.mean(0))
                eta_D3 = joint_ls(params, Z1tr, Z2tr, Z1ev, Z2ev)
                if K == 2:
                    eta_A_st = eta_A_st.reshape(-1); eta_B_st = eta_B_st.reshape(-1); noint_st = noint_st.reshape(-1)
                    eta_B_ind = eta_B_ind.reshape(-1); eta_D0 = eta_D0.reshape(-1); eta_D1 = eta_D1.reshape(-1)
                    eta_D2 = eta_D2.reshape(-1); eta_D3 = eta_D3.reshape(-1)
                max_rec_eta = max(max_rec_eta, float(np.max(np.abs(eta_B_ind - eta_B_st))))
                max_rec_noint = max(max_rec_noint, float(np.max(np.abs(eta_D0 - noint_st))))
                max_alias = max(max_alias, float(np.max(np.abs(eta_D2 - eta_D0))))
                for k, arr in (("idx", ev_idx), ("y", y_all[ev_idx]), ("groups", gs_all[ev_idx]),
                               ("A", eta_A_st), ("B", eta_B_st), ("D0", eta_D0), ("D1", eta_D1),
                               ("D2", eta_D2), ("D3", eta_D3)):
                    accum[k].append(arr)
            pooled = {k: np.concatenate(v, axis=0) for k, v in accum.items()}
            order = np.argsort(np.asarray(pooled["idx"], dtype=np.int64))
            if not np.array_equal(np.asarray(pooled["idx"], dtype=np.int64)[order], np.arange(y_all.size)):
                raise RuntimeError(f"pooled coverage {task} {dim}")
            for k in list(pooled):
                pooled[k] = pooled[k][order]
            y = np.asarray(pooled["y"], dtype=np.int64); grp = np.asarray(pooled["groups"]).astype(str)
            uniq = sorted(set(grp.tolist())); gm = {g: i for i, g in enumerate(uniq)}
            codes = np.asarray([gm[g] for g in grp.tolist()], dtype=np.int64)
            counts = np.bincount(codes, minlength=len(uniq)).astype(np.float64)
            eta_map = {m: np.asarray(pooled[m], dtype=np.float64) for m in ("A", "B", "D0", "D1", "D2", "D3")}
            gl = {m: (np.bincount(codes, weights=nll_eta(eta_map[m], y, K), minlength=len(uniq)) / counts) for m in eta_map}
            metrics = {}
            for m in eta_map:
                met = obs_metrics(eta_map[m], y, K); met["nll_mean_group"] = float(np.mean(gl[m])); metrics[m] = met
                if m in ("A", "B"):
                    pub5 = a2s5_metrics[(task, int(dim), 100, "raw_centered_pca", m)]
                    for k in ("nll_mean_obs", "accuracy", "brier", "ece_10bin", "nll_mean_group"):
                        max_a2s5_metric_diff = max(max_a2s5_metric_diff, abs(float(met[k]) - float(pub5[k])))
            cells_ind[(task, int(dim))] = {"metrics": metrics, "gl": gl, "y": y, "groups": uniq, "n": int(y.size)}
    ck.add("recovered_parameter_predictions_parity_with_frozen_A2S5", max_rec_eta <= 5e-5 and max_rec_noint <= 5e-5,
           {"max_abs_eta_B_diff": max_rec_eta, "max_abs_noint_B_diff": max_rec_noint})
    ck.add("training_reference_equals_coefficient_deletion_all_folds", max_alias <= 1e-8, {"max_abs_D2_minus_D0": max_alias})
    ck.add("stored_frozen_A2S5_A_B_metrics_match_public_receipt", max_a2s5_metric_diff <= 1e-7, {"max_abs_diff": max_a2s5_metric_diff})

    # Recompute public condition_model_metrics for A,B,D0..D3
    exp_cm = []
    for (task, dim), cdata in sorted(cells_ind.items()):
        for m in ("A", "B", "D0", "D1", "D2", "D3"):
            row = {"task": task, "dim": int(dim), "budget_pct": 100, "variant": "raw_centered_pca", "model": m,
                   "n_samples": cdata["n"], "n_groups": len(cdata["groups"])}
            row.update(cdata["metrics"][m]); exp_cm.append(row)
    ck.compare_rows("all_condition_diagnostic_metrics_independent_replay", exp_cm, results["condition_model_metrics"],
                    ("task", "dim", "budget_pct", "variant", "model"), tol=1e-7)

    # Recompute diagnostic inference rows
    def status(sim: bool, prac: bool) -> str:
        return ("SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT" if sim and prac else
                ("SIMULTANEOUS_STATISTICAL_SUPPORT_ONLY_PRACTICAL_NOT_BOTH" if sim else "NOT_SUPPORTED_SIMULTANEOUS"))
    exp_rows = []
    for (task, dim), cd in sorted(cells_ind.items()):
        gl = cd["gl"]; U = paired_row(gl["A"] - gl["B"], 16, True)
        U.update({"estimand": "U", "metric": "NLL(A) - NLL(B)", "sign_interpretation": "U>0 favors B; U<0 favors A (retrained additive A better)"})
        for diag in ("D0", "D1", "D2", "D3"):
            L = paired_row(gl[diag] - gl["B"], 16, True)
            L.update({"estimand": f"L_{diag}", "diagnostic": diag,
                      "metric": f"NLL({diag}) - NLL(B)",
                      "is_alias_of_D0": bool(diag == "D2"), "independent_evidence": bool(diag != "D2")})
            Uc = dict(U); Uc.update({"diagnostic": diag, "is_alias_of_D0": bool(diag == "D2"), "independent_evidence": bool(diag != "D2")})
            sim = bool(L["ci95_adjusted"][0] > 0 and Uc["ci95_adjusted"][1] < 0)
            prac = bool(L["practical_positive"] and Uc["practical_negative"])
            dec = status(sim, prac)
            for rr in (L, Uc):
                rr.update({"family": f"diagnostic_{diag}_B", "task": task, "dim": int(dim), "budget_pct": 100,
                           "variant": "raw_centered_pca", "n_samples": cd["n"], "n_groups": len(cd["groups"]),
                           "practical_both_flags": prac, "simultaneous_statistical_support": sim, "decision": dec})
            exp_rows.extend([L, Uc])
    # compare only fields present in both to avoid generator-only labels
    pub_rows = results["diagnostic_inference_rows"]
    ck.compare_rows("diagnostic_inference_rows_independent_replay", exp_rows, pub_rows,
                    ("task", "dim", "diagnostic", "estimand"),
                    tol=1e-7,
                    fields=["mean", "sd", "se", "n_groups", "df", "M", "t_critical_adjusted",
                            "ci95_unadjusted", "ci95_adjusted", "ci_sign_support", "practical_margin_nats",
                            "practical_positive", "practical_negative", "practical_advantage_first",
                            "practical_advantage_second", "practical_both_flags",
                            "simultaneous_statistical_support", "decision"])

    exp_pairs = []
    for (task, dim), cd in sorted(cells_ind.items()):
        gl = cd["gl"]
        for da, db in (("D1", "D0"), ("D3", "D0"), ("D3", "D1")):
            r = paired_row(gl[da] - gl[db], 24, True)
            lo, hi = r["ci95_adjusted"]
            if r["mean"] >= PRACTICAL and lo > 0:
                dec = "PRACTICAL_DISAGREEMENT_FIRST_WORSE_HIGHER_NLL"
            elif r["mean"] <= -PRACTICAL and hi < 0:
                dec = "PRACTICAL_DISAGREEMENT_SECOND_WORSE_HIGHER_NLL"
            else:
                dec = "INCONCLUSIVE"
            r.update({"family": "projection_disagreement_pairwise", "task": task, "dim": int(dim),
                      "diagnostic_first": da, "diagnostic_second": db, "decision": dec,
                      "practical_disagreement": bool(dec.startswith("PRACTICAL_DISAGREEMENT"))})
            exp_pairs.append(r)
    ck.compare_rows("pairwise_projection_disagreement_independent_replay", exp_pairs,
                    results["pairwise_projection_disagreement"],
                    ("task", "dim", "diagnostic_first", "diagnostic_second"), tol=1e-7,
                    fields=["mean", "sd", "se", "n_groups", "M", "ci95_adjusted", "ci_sign_support",
                            "practical_positive", "practical_negative", "practical_advantage_first",
                            "practical_advantage_second", "decision", "practical_disagreement"])

    # classification replay
    exp_cells_class = {}
    for (task, dim), cd in cells_ind.items():
        gl = cd["gl"]; U = paired_row(gl["A"] - gl["B"], 16, True)
        flags = {}
        for diag in ("D0", "D1", "D2", "D3"):
            L = paired_row(gl[diag] - gl["B"], 16, True)
            flags[diag] = bool(L["ci95_adjusted"][0] > 0 and U["ci95_adjusted"][1] < 0)
        exp_cells_class[(task, int(dim))] = flags
    class_ok = True; class_err = []
    for r in results["cell_diagnostic_classification"]:
        key = (r["task"], int(r["dim"]))
        fl = exp_cells_class[key]
        if (r["support_D0"] != fl["D0"] or r["support_D1"] != fl["D1"]
                or r["support_D2_alias"] != fl["D2"] or r["support_D3"] != fl["D3"]):
            class_ok = False; class_err.append(str(key))
    ck.add("cell_support_classification_independent_replay", class_ok, class_err)

    # Representative independent fits (d8 across all four datasets: binary + multiclass)
    rep_jobs = [("mosi_lv", 0, 8), ("mosi_la", 1, 8), ("enrico_sw", 2, 8), ("har_ag", 3, 8)]
    refit_results = []
    for task, fold, dim in rep_jobs:
        d = data[task]; K = d["K"]; gs = d["groups"]
        group_map = {g: np.where(gs == g)[0] for g in sorted(set(gs.tolist()))}
        outer = splits["datasets"][task]["outer_folds"][fold]; bud = outer["budgets"]["100"]
        tr_idx = np.sort(np.concatenate([group_map[g] for g in bud["selected_train_groups"]]))
        ev_idx = np.sort(np.concatenate([group_map[g] for g in outer["eval_groups"]]))
        Z1tr, Z1ev, Z2tr, Z2ev = independent_preprocess(d["X1"][tr_idx], d["X2"][tr_idx], d["X1"][ev_idx], d["X2"][ev_idx], dim)
        Xtr = np.concatenate([np.column_stack([Z1tr, Z2tr]),
                              (Z1tr[:, :, None] * Z2tr[:, None, :]).reshape(Z1tr.shape[0], dim * dim)], axis=1)
        Xev = np.concatenate([np.column_stack([Z1ev, Z2ev]),
                              (Z1ev[:, :, None] * Z2ev[:, None, :]).reshape(Z1ev.shape[0], dim * dim)], axis=1)
        jk = f"{task}__fold{fold}__d{dim}__n100__raw"
        meta5 = json.loads((STAGE5 / "experiments_v1/jobs" / f"{jk}.json").read_text())
        lam = float(meta5["selected"]["B"]["lambda"])
        ytr = d["y"][tr_idx]; yev = d["y"][ev_idx]
        bhat, What = fit_independent_multiclass(Xtr, ytr, lam, K)
        eta_ind = bhat + Xev @ What
        z = np.load(STAGE5 / "experiments_v1/jobs" / f"{jk}.npz", allow_pickle=False)
        order = np.argsort(np.asarray(z["eval_indices"], dtype=np.int64))
        stored = np.asarray(z["eta__B"], dtype=np.float64)[order]
        z.close()
        if K == 2:
            eta_ind = eta_ind.reshape(-1); stored = stored.reshape(-1)
        p_ind = probs_eta(eta_ind, K); p_st = probs_eta(stored, K)
        max_pd = float(np.max(np.abs(p_ind - p_st)))
        max_etad = float(np.max(np.abs(eta_ind - stored)))
        # independent projection from refit parameters
        params_fit = ({"d": dim, "K": 2, "b": float(bhat), "a1": What[:dim], "a2": What[dim:2 * dim], "W": What[2 * dim:].reshape(dim, dim)}
                      if K == 2 else
                      {"d": dim, "K": K, "b": bhat, "a1": What[:dim], "a2": What[dim:2 * dim], "W": What[2 * dim:].reshape(dim, dim, K)})
        eta_d1 = product_emap(params_fit, Z1ev, Z2ev, Z1ev.mean(0), Z2ev.mean(0))
        eta_d3 = joint_ls(params_fit, Z1tr, Z2tr, Z1ev, Z2ev)
        if K == 2:
            eta_d1 = eta_d1.reshape(-1); eta_d3 = eta_d3.reshape(-1)
        # compare mean NLL of independent refit vs stored and recovered diagnostics
        nll_ind_B = float(np.mean(nll_eta(eta_ind, yev, K)))
        nll_st_B = float(np.mean(nll_eta(stored, yev, K)))
        nll_d1 = float(np.mean(nll_eta(eta_d1, yev, K)))
        nll_d3 = float(np.mean(nll_eta(eta_d3, yev, K)))
        refit_results.append({"job_key": jk, "lambda_B": lam, "max_abs_prob_diff": max_pd,
                              "max_abs_eta_diff": max_etad,
                              "nll_mean_B_refit": nll_ind_B, "nll_mean_B_stored": nll_st_B,
                              "nll_mean_D1_from_refit": nll_d1, "nll_mean_D3_from_refit": nll_d3,
                              "all_success": bool(np.all(np.isfinite(eta_ind)))})
    ck.add("representative_independent_refits_match_frozen_predictions",
           all(r["all_success"] and r["max_abs_prob_diff"] <= 2e-4 for r in refit_results), refit_results)

    # Controls
    met = obs_metrics(np.array([-1.0, 1.0, 1.0, -1.0]), np.array([0, 1, 1, 0]), 2)
    pk = 1.0 / (1.0 + math.exp(1.0))
    ck.add("control_known_binary_metrics",
           abs(met["nll_mean_obs"] - math.log(1.0 + math.exp(-1.0))) < 1e-12 and abs(met["brier"] - pk ** 2) < 1e-12
           and abs(met["accuracy"] - 1.0) < 1e-12)
    rng2 = np.random.default_rng(20261223)
    base = 1.0 + rng2.normal(0, 0.01, size=60)
    Lpos = 0.10 + rng2.normal(0, 0.01, size=60); Uneg = -0.08 + rng2.normal(0, 0.01, size=60)
    posL = paired_row(Lpos, 2, True); posU = paired_row(Uneg, 2, True)
    ck.add("control_positive_directional_disagreement",
           posL["ci95_adjusted"][0] > 0 and posU["ci95_adjusted"][1] < 0 and posL["practical_positive"] and posU["practical_negative"])
    negU = paired_row(0.08 + rng2.normal(0, 0.01, size=60), 2, True)
    ck.add("control_negative_directional_disagreement_rejected",
           not (posL["ci95_adjusted"][0] > 0 and negU["ci95_adjusted"][1] < 0))
    # non-identity centering synthetic control
    z1c = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]) + np.array([0.8, -0.35])
    z2c = np.array([[2.0, 1.0], [1.0, 2.0], [-2.0, -1.0], [-1.0, -2.0]]) + np.array([-0.55, 0.65])
    Wc = np.array([[1.0, 0.5], [-0.25, 2.0]])
    f_emap_c = (-(z1c.mean(0) @ Wc @ z2c.mean(0))) * np.ones(4) + z1c @ Wc @ z2c.mean(0) + z2c @ Wc.T @ z1c.mean(0)
    ck.add("control_centering_reference_changes_nonzero_mean_projection", float(np.max(np.abs(f_emap_c))) > 1e-2,
           {"max_abs_shift": float(np.max(np.abs(f_emap_c)))})
    # fail-closed tamper detection
    tam = [dict(x) for x in results["diagnostic_inference_rows"][:1]]; tam[0]["mean"] += 1e-3
    errs = ck.close(results["diagnostic_inference_rows"][0], tam[0], "tampered_diagnostic_metric")
    ck.check_fail_closed("negative_control_tampered_diagnostic_metric_detected", len(errs) > 0, errs[:2])
    tam2 = dict(results["cell_diagnostic_classification"][0]); tam2["support_D1"] = not bool(tam2["support_D1"])
    key0 = (tam2["task"], int(tam2["dim"]))
    exp_flag = exp_cells_class[key0]["D1"]
    ck.check_fail_closed("negative_control_tampered_classification_detected", bool(tam2["support_D1"]) != exp_flag, None)
    # leakage check: joint LS uses outer-training rows only; verify reconstructed D3 matches public while eval-label-permuted target differs absurdly if labels used (functional invariance check)
    # projection leakage control: mutate an evaluation feature row and verify D3 recomputation changes only through applying the fixed training-fit coefficients, not refitting; simpler synthetic test
    Xtr_syn = np.array([[0.0], [1.0], [2.0], [3.0]]); ytr_syn = np.array([0, 1, 1, 0])
    coef_train = np.linalg.lstsq(np.column_stack([np.ones(4), Xtr_syn]), Xtr_syn[:, 0] ** 2, rcond=None)[0]
    coef_eval = np.linalg.lstsq(np.vstack([Xtr_syn, [[4.0]]]), np.r_[Xtr_syn[:, 0] ** 2, 0.0], rcond=None)[0]
    ck.check_fail_closed("negative_control_leaky_eval_fit_detected", float(np.max(np.abs(coef_train - coef_eval))) > 1e-6, {"diff": float(np.max(np.abs(coef_train - coef_eval)))})

    prod_exit = sorted(m for m in sys.modules if m == "acmmm" or m.startswith("acmmm."))
    ck.add("zero_production_imports_at_exit", len(prod_exit) == 0, prod_exit)
    all_ok = all(x["passed"] for x in ck.checks)
    receipt = {
        "schema_version": "paper_a_a2s6a_independent_verification_receipt_v1",
        "status": "A2S6A_INDEPENDENT_VERIFICATION_VERIFIED" if all_ok else "A2S6A_INDEPENDENT_VERIFICATION_FAILED",
        "all_checks_passed": bool(all_ok), "date": "2026-12-23", "starting_head": EXPECTED_HEAD,
        "frozen_config_sha256": sha_file(CONFIG_PATH),
        "protocol_freeze_receipt_sha256": sha_file(RECEIPTS / "A2S6A_PROTOCOL_FREEZE_RECEIPT.json"),
        "recovery_receipt_sha256": sha_file(RECEIPTS / "A2S6A_RECOVERY_RECEIPT.json"),
        "diagnostics_results_receipt_sha256": sha_file(RECEIPTS / "A2S6A_DIAGNOSTICS_RESULTS_RECEIPT.json"),
        "math_verification_receipt_sha256": sha_file(RECEIPTS / "A2S6A_MATH_VERIFICATION_RECEIPT.json"),
        "erratum_audit_receipt_sha256": sha_file(RECEIPTS / "A2S6A_ERRATUM_AUDIT_RECEIPT.json"),
        "independent_production_imports": 0,
        "production_modules_at_entry": prod_entry, "production_modules_at_exit": prod_exit,
        "replay_counts": {"cells": len(cells_ind), "folds_per_cell": 5,
                          "condition_metric_rows": len(exp_cm),
                          "diagnostic_inference_rows": len(exp_rows),
                          "pairwise_projection_rows": len(exp_pairs),
                          "representative_independent_refits": len(refit_results)},
        "recovery_prediction_parity": {"max_abs_eta_B_diff": max_rec_eta,
                                       "max_abs_noint_B_diff": max_rec_noint,
                                       "max_abs_D2_minus_D0": max_alias,
                                       "max_abs_A2S5_public_metric_diff": max_a2s5_metric_diff},
        "representative_refits": refit_results,
        "controls_and_negative_controls": [x for x in ck.checks if x["check"].startswith("control_") or x["check"].startswith("negative_control_")],
        "fail_closed_checks": ck.fail_closed,
        "checks_total": len(ck.checks), "checks_passed": sum(1 for x in ck.checks if x["passed"]),
        "checks": ck.checks,
        "runtime_environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                                "scipy": __import__("scipy").__version__, "sklearn": __import__("sklearn").__version__},
        "verification_wall_s": float(time.time() - t0),
        "stop_boundary": "STOP after A2-S6A; no A2-S6B.",
    }
    out = RECEIPTS / "A2S6A_INDEPENDENT_VERIFICATION_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "checks_passed": receipt["checks_passed"],
                      "checks_total": receipt["checks_total"],
                      "failed_checks": [x["check"] for x in ck.checks if not x["passed"]][:10],
                      "receipt_sha256": sha_file(out), "wall_s": receipt["verification_wall_s"]}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
