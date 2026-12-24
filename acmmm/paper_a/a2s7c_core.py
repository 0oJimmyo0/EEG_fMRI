"""A2-S7C data, metric, projection and statistical core helpers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy.special import expit, log_softmax, logsumexp, softmax
from scipy.stats import t as tdist
from sklearn.metrics import average_precision_score, roc_auc_score

from acmmm.paper_a import a2s7c_common as c


# ---------------------------------------------------------------------------
# A2-S5 data / splits (existing qualified development data)
# ---------------------------------------------------------------------------

def load_a2s5_task(task: str) -> dict[str, Any]:
    from acmmm.paper_a import a2s5_data as data_mod

    d = data_mod.load_task(task, c.SOURCE_A2S5_STAGE / "prepared")
    d["K"] = len(d["class_names"])
    return d


def load_a2s5_splits() -> dict[str, Any]:
    return c.read_json(c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")


def _group_indices(task_data: dict[str, Any], group_names: list[str]) -> np.ndarray:
    gs = task_data["groups"].astype(str)
    return np.sort(np.concatenate([np.where(gs == g)[0] for g in group_names]).astype(np.int64))


def a2s5_fold_indices(task_data: dict[str, Any], split_fold: dict[str, Any],
                      budget: str = "100") -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    from acmmm.paper_a import a2s6b_core as core6

    return core6.fold_indices(task_data, split_fold, budget)


def preprocess_a2s5_outer(X1: np.ndarray, X2: np.ndarray, tr_idx: np.ndarray,
                          ev_idx: np.ndarray, dim: int):
    from acmmm.paper_a import a2s6b_core as core6

    return core6.preprocess_outer(X1, X2, tr_idx, ev_idx, int(dim))


# ---------------------------------------------------------------------------
# CoMM cached features, historical pair/fold design (A2-S4)
# ---------------------------------------------------------------------------

def load_comm_seed_data(seed: int, dim: int = 32, budget: int = 1024) -> dict[str, Any]:
    """Load cached CoMM features and historical A2-S4 pools for one seed.

    PCA per modality is fit on unique source images in the relevant training
    pair prefix only, exactly as in A2-S4. No new features are extracted.
    """
    from acmmm.paper_a import a2s4_pipeline as p4

    sd = p4.SeedData(int(seed), c.SOURCE_A2S4_STAGE, int(budget))
    p_out = sd.outer_pairs[: int(budget)]
    po = p4.fit_pca_pair_features(sd.train_features, sd.test_features, p_out,
                                  int(dim), need_test=True)
    out: dict[str, Any] = {
        "seed": int(seed), "dim": int(dim),
        "Z1_train": po["Z1_train_all"][p_out[:, 0]],
        "Z2_train": po["Z2_train_all"][p_out[:, 1]],
        "Z1_eval": po["Z1_test_all"][sd.eval_pairs[:, 0]],
        "Z2_eval": po["Z2_test_all"][sd.eval_pairs[:, 1]],
        "tasks": {},
    }
    eval_pairs = sd.eval_pairs
    inner_raw = []
    for f in range(3):
        p_tr = sd.fold_train_pairs[f][: int(budget)]
        p_va = sd.fold_val_pairs[f]
        pf = p4.fit_pca_pair_features(sd.train_features, sd.test_features, p_tr,
                                      int(dim), need_test=False)
        inner_raw.append({
            "fold": f,
            "Z1_train": pf["Z1_train_all"][p_tr[:, 0]],
            "Z2_train": pf["Z2_train_all"][p_tr[:, 1]],
            "Z1_val": pf["Z1_train_all"][p_va[:, 0]],
            "Z2_val": pf["Z1_train_all"][p_va[:, 1]],
        })
    for task in c.COMM_TASKS:
        inner_task = c.COMM_TASK_TO_INNER[task]
        y_eval = sd.labels_for(inner_task, "eval")
        y_outer = sd.labels_for(inner_task, "outer", int(budget))
        inner = []
        for f, raw in enumerate(inner_raw):
            y_tr = sd.labels_for(inner_task, f"fold{f}_train", int(budget))
            y_va = sd.labels_for(inner_task, f"fold{f}_val")
            inner.append({**raw, "y_train": y_tr, "y_val": y_va})
        K = 10 if inner_task == "share" else 2
        out["tasks"][task] = {"K": int(K), "inner_task": inner_task,
                              "y_train": y_outer, "y_eval": y_eval,
                              "inner": inner}
    out["n_eval"] = int(eval_pairs.shape[0])
    out["n_train"] = int(p_out.shape[0])
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def group_codes_from_names(groups: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
    groups = np.asarray(groups).astype(str)
    uniq = sorted(set(groups.tolist()))
    mp = {g: i for i, g in enumerate(uniq)}
    codes = np.asarray([mp[g] for g in groups.tolist()], dtype=np.int64)
    counts = np.bincount(codes, minlength=len(uniq)).astype(np.float64)
    return uniq, codes, counts


def nll_from_logits(eta: np.ndarray, y: np.ndarray) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    lse = logsumexp(eta, axis=1)
    return lse - eta[np.arange(y.size), y]


def probs_from_logits(eta: np.ndarray) -> np.ndarray:
    return softmax(np.asarray(eta, dtype=np.float64), axis=1)


def group_mean_nll_np(eta: np.ndarray, y: np.ndarray, K: int, codes: np.ndarray,
                      counts: np.ndarray) -> np.ndarray:
    loss = nll_from_logits(eta, y)
    sums = np.bincount(codes, weights=loss, minlength=counts.size)
    return sums / counts


def calibration_logistic(p: np.ndarray, y: np.ndarray, eps: float = 1e-12, tol: float = 1e-8,
                         max_iter: int = 100) -> dict[str, Any]:
    p = np.asarray(p, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    pc = np.clip(p, eps, 1.0 - eps); z = np.log(pc / (1.0 - pc))
    a, b = 0.0, 1.0; conv = False; it_done = 0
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
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    loss = nll_from_logits(eta, y); probs = probs_from_logits(eta); pred = np.argmax(probs, axis=1)
    recalls = [float(np.mean(pred[y == k] == k)) for k in range(K) if np.any(y == k)]
    out: dict[str, Any] = {
        "n_samples": int(y.size), "nll_mean_obs": float(np.mean(loss)),
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
    }
    onehot = np.eye(K)[y]
    out["brier"] = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    conf = np.max(probs, axis=1); predp = probs[np.arange(y.size), pred]
    ece = 0.0; bins = np.linspace(0.0, 1.0, 11)
    for b in range(10):
        mask = (conf >= bins[b]) & ((conf < bins[b + 1]) if b < 9 else (conf <= bins[b + 1]))
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(predp[mask]) - np.mean(pred[mask] == y[mask])))
    out["ece_10bin"] = float(ece)
    if K == 2:
        p1 = probs[:, 1]
        out["auroc"] = float(roc_auc_score(y, p1)) if len(np.unique(y)) == 2 else None
        out["average_precision"] = float(average_precision_score(y, p1)) if len(np.unique(y)) == 2 else None
        out.update(calibration_logistic(p1, y))
    else:
        try:
            out["auroc_ovr_macro"] = float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
            out["average_precision_ovr_macro"] = float(average_precision_score(onehot, probs, average="macro"))
        except Exception:
            out["auroc_ovr_macro"] = None; out["average_precision_ovr_macro"] = None
        out.update({"auroc": None, "average_precision": None,
                    "calibration_intercept": None, "calibration_slope": None,
                    "calibration_converged": None, "calibration_iterations": None})
    return out


def kl_decomposition(eta_f: np.ndarray, eta_g: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per-observation NLL(g)-NLL(f) = KL(p_f||p_g) + (p_f-q)^T(g-f)."""
    f = np.asarray(eta_f, dtype=np.float64); g = np.asarray(eta_g, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    logpf = log_softmax(f, axis=1); logpg = log_softmax(g, axis=1)
    pf = np.exp(logpf)
    kl = np.sum(pf * (logpf - logpg), axis=1)
    onehot = np.eye(f.shape[1])[y]
    align = np.sum((pf - onehot) * (g - f), axis=1)
    nll_diff = nll_from_logits(g, y) - nll_from_logits(f, y)
    return {"nll_diff": nll_diff, "kl": kl, "alignment": align,
            "identity_residual": nll_diff - (kl + align)}


def paired_row(diffs: np.ndarray, M: int | None, practical: bool = False,
               margin: float = 0.005) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=np.float64); n = d.size; df = n - 1
    mean = float(np.mean(d)); sd = float(np.std(d, ddof=1)); se = sd / math.sqrt(n)
    tu = float(tdist.ppf(0.975, df)); ciu = [mean - tu * se, mean + tu * se]
    row: dict[str, Any] = {"n_units": int(n), "df": int(df), "mean": mean, "sd": sd, "se": se,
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
        row["practical_margin_nats"] = margin
        row["practical_positive"] = bool(mean >= margin)
        row["practical_negative"] = bool(mean <= -margin)
        row["practical_positive_supported"] = bool(mean >= margin and lo > 0)
        row["practical_negative_supported"] = bool(mean <= -margin and hi < 0)
    return row


# ---------------------------------------------------------------------------
# EMAP (exact weighted unique-value implementation)
# ---------------------------------------------------------------------------

def torch_forward_centered(model: torch.nn.Module, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    eta = model(z1, z2)
    return eta - eta.mean(dim=-1, keepdim=True)


def _unique_weights(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    U, inv, counts = np.unique(np.asarray(arr), axis=0, return_inverse=True, return_counts=True)
    w = counts.astype(np.float64)
    w = w / w.sum()
    return U, inv.astype(np.int64), w


def weighted_row_mean_over_second(model: torch.nn.Module, za: np.ndarray, wb: np.ndarray,
                                  zb: np.ndarray, K: int, device: torch.device,
                                  max_pairs: int = 131072) -> np.ndarray:
    model.eval()
    za_t = torch.as_tensor(za, dtype=torch.float32, device=device)
    zb_t = torch.as_tensor(zb, dtype=torch.float32, device=device)
    wb_t = torch.as_tensor(wb, dtype=torch.float64, device=device)
    A = za_t.shape[0]; B = zb_t.shape[0]
    out = np.empty((A, K), dtype=np.float64)
    rows = max(1, int(max_pairs) // max(1, B))
    with torch.no_grad():
        for start in range(0, A, rows):
            r = min(rows, A - start)
            z1 = za_t[start:start + r].repeat_interleave(B, dim=0)
            z2 = zb_t.repeat(r, 1)
            eta = torch_forward_centered(model, z1, z2).reshape(r, B, K).to(torch.float64)
            out[start:start + r] = torch.einsum("rbk,b->rk", eta, wb_t).cpu().numpy()
    return out


def weighted_col_mean_over_first(model: torch.nn.Module, wa: np.ndarray, za: np.ndarray,
                                 zb: np.ndarray, K: int, device: torch.device,
                                 max_pairs: int = 131072) -> np.ndarray:
    model.eval()
    za_t = torch.as_tensor(za, dtype=torch.float32, device=device)
    zb_t = torch.as_tensor(zb, dtype=torch.float32, device=device)
    wa_t = torch.as_tensor(wa, dtype=torch.float64, device=device)
    A = za_t.shape[0]; B = zb_t.shape[0]
    out = np.empty((B, K), dtype=np.float64)
    cols = max(1, int(max_pairs) // max(1, A))
    with torch.no_grad():
        for start in range(0, B, cols):
            r = min(cols, B - start)
            z1 = za_t.repeat(r, 1)
            z2 = zb_t[start:start + r].repeat_interleave(A, dim=0)
            eta = torch_forward_centered(model, z1, z2).reshape(r, A, K).to(torch.float64)
            out[start:start + r] = torch.einsum("rak,a->rk", eta, wa_t).cpu().numpy()
    return out


def emap_weighted_terms(model: torch.nn.Module, z1_eval: np.ndarray, z2_eval: np.ndarray,
                        z1_ref: np.ndarray, z2_ref: np.ndarray, K: int,
                        device: torch.device, max_pairs: int = 131072) -> dict[str, np.ndarray]:
    """Exact product-marginal EMAP terms with empirical marginal weights."""
    U1e, inv1e, p1e = _unique_weights(z1_eval)
    U2e, inv2e, p2e = _unique_weights(z2_eval)
    U1r, inv1r, p1r = _unique_weights(z1_ref)
    U2r, inv2r, p2r = _unique_weights(z2_ref)
    t1_eval_u = weighted_row_mean_over_second(model, U1e, p2r, U2r, K, device, max_pairs)
    t2_eval_u = weighted_col_mean_over_first(model, p1r, U1r, U2e, K, device, max_pairs)
    t1_ref_u = weighted_row_mean_over_second(model, U1r, p2r, U2r, K, device, max_pairs)
    const = p1r @ t1_ref_u
    t1 = t1_eval_u[inv1e]; t2 = t2_eval_u[inv2e]
    emap = t1 + t2 - const[None, :]
    emap = emap - emap.mean(axis=1, keepdims=True)
    return {"t1": t1, "t2": t2, "const": const, "emap_obs": emap}


def emap_full_row_terms(model: torch.nn.Module, z1_eval: np.ndarray, z2_eval: np.ndarray,
                        z1_ref: np.ndarray, z2_ref: np.ndarray, K: int,
                        device: torch.device, max_pairs: int = 131072) -> dict[str, np.ndarray]:
    """Reference full-row EMAP used for exactness verification controls."""
    model.eval()
    def row_mean(za: np.ndarray, zb: np.ndarray) -> np.ndarray:
        out = np.empty((za.shape[0], K), dtype=np.float64)
        za_t = torch.as_tensor(za, dtype=torch.float32, device=device)
        zb_t = torch.as_tensor(zb, dtype=torch.float32, device=device)
        B = zb_t.shape[0]; rows = max(1, int(max_pairs) // max(1, B))
        with torch.no_grad():
            for s in range(0, za_t.shape[0], rows):
                r = min(rows, za_t.shape[0] - s)
                z1 = za_t[s:s + r].repeat_interleave(B, dim=0)
                z2 = zb_t.repeat(r, 1)
                eta = torch_forward_centered(model, z1, z2).reshape(r, B, K)
                out[s:s + r] = eta.mean(dim=1).cpu().numpy().astype(np.float64)
        return out
    def col_mean(za: np.ndarray, zb: np.ndarray) -> np.ndarray:
        out = np.empty((zb.shape[0], K), dtype=np.float64)
        za_t = torch.as_tensor(za, dtype=torch.float32, device=device)
        zb_t = torch.as_tensor(zb, dtype=torch.float32, device=device)
        A = za_t.shape[0]; cols = max(1, int(max_pairs) // max(1, A))
        with torch.no_grad():
            for s in range(0, zb_t.shape[0], cols):
                r = min(cols, zb_t.shape[0] - s)
                z1 = za_t.repeat(r, 1)
                z2 = zb_t[s:s + r].repeat_interleave(A, dim=0)
                eta = torch_forward_centered(model, z1, z2).reshape(r, A, K)
                out[s:s + r] = eta.mean(dim=1).cpu().numpy().astype(np.float64)
        return out
    t1 = row_mean(z1_eval, z2_ref)
    t2 = col_mean(z1_ref, z2_eval)
    t1r = row_mean(z1_ref, z2_ref)
    const = np.mean(t1r, axis=0)
    emap = t1 + t2 - const[None, :]
    emap = emap - emap.mean(axis=1, keepdims=True)
    return {"t1": t1, "t2": t2, "const": const, "emap_obs": emap}


# ---------------------------------------------------------------------------
# D3 linear additive projection
# ---------------------------------------------------------------------------

def fit_linear_additive_projection(z1_tr: np.ndarray, z2_tr: np.ndarray,
                                   target_tr: np.ndarray, z1_ev: np.ndarray,
                                   z2_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z1_tr = np.asarray(z1_tr, dtype=np.float64); z2_tr = np.asarray(z2_tr, dtype=np.float64)
    target_tr = np.asarray(target_tr, dtype=np.float64)
    Atr = np.column_stack([np.ones(z1_tr.shape[0]), z1_tr, z2_tr])
    Aev = np.column_stack([np.ones(z1_ev.shape[0]), z1_ev, z2_ev])
    coef, *_ = np.linalg.lstsq(Atr, target_tr, rcond=None)
    eta = np.asarray(Aev @ coef, dtype=np.float64)
    eta = eta - np.mean(eta, axis=1, keepdims=True)
    return eta, np.asarray(coef, dtype=np.float64)


def linear_additive_predict(z1: np.ndarray, z2: np.ndarray, coef: np.ndarray) -> np.ndarray:
    z1 = np.asarray(z1, dtype=np.float64); z2 = np.asarray(z2, dtype=np.float64)
    A = np.column_stack([np.ones(z1.shape[0]), z1, z2])
    eta = np.asarray(A @ np.asarray(coef, dtype=np.float64), dtype=np.float64)
    return eta - np.mean(eta, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Prospective teacher-quality strata from training-only inner-CV validation
# ---------------------------------------------------------------------------

def iter_instances():
    """Yield all A2-S5 outer-fold instances and CoMM generation-seed instances."""
    splits = load_a2s5_splits()
    for task in c.A2S5_TASKS:
        d = load_a2s5_task(task)
        X1 = d["X1"]; X2 = d["X2"]; y_all = d["y"]; gs_all = d["groups"].astype(str)
        K = int(d["K"])
        for fold in range(c.OUTER_FOLDS):
            sf = splits["datasets"][task]["outer_folds"][fold]
            tr_idx, ev_idx, inner = a2s5_fold_indices(d, sf, c.A2S5_BUDGET)
            Z1tr, Z1ev, Z2tr, Z2ev, _ = preprocess_a2s5_outer(
                X1, X2, tr_idx, ev_idx, c.PRIMARY_DIM)
            inner_list = []
            for inf in inner:
                iZ1tr, iZ1va, iZ2tr, iZ2va, _ = preprocess_a2s5_outer(
                    X1, X2, inf["train_idx"], inf["val_idx"], c.PRIMARY_DIM)
                _, vcodes, vcounts = group_codes_from_names(gs_all[inf["val_idx"]])
                inner_list.append({
                    "fold": int(inf["fold"]),
                    "Z1tr": iZ1tr, "Z2tr": iZ2tr, "ytr": y_all[inf["train_idx"]],
                    "Z1va": iZ1va, "Z2va": iZ2va, "yva": y_all[inf["val_idx"]],
                    "val_codes": vcodes, "val_counts": vcounts,
                })
            yield {
                "domain": "a2s5", "task": task, "fold": int(fold), "seed": None,
                "instance_id": f"s5__{task}__f{fold}", "K": K,
                "Z1tr": Z1tr, "Z2tr": Z2tr, "ytr": y_all[tr_idx],
                "Z1ev": Z1ev, "Z2ev": Z2ev, "yev": y_all[ev_idx],
                "eval_groups": gs_all[ev_idx], "n_train": int(tr_idx.size),
                "n_eval": int(ev_idx.size), "inner": inner_list,
                "val_metric": "group_balanced_nll",
            }
    for seed in c.COMM_GENERATION_SEEDS:
        cs = load_comm_seed_data(int(seed), c.PRIMARY_DIM, c.COMM_BUDGET)
        for task in c.COMM_TASKS:
            td = cs["tasks"][task]
            inner_list = []
            for idt in td["inner"]:
                nv = int(idt["y_val"].size)
                inner_list.append({
                    "fold": int(idt["fold"]),
                    "Z1tr": idt["Z1_train"], "Z2tr": idt["Z2_train"], "ytr": idt["y_train"],
                    "Z1va": idt["Z1_val"], "Z2va": idt["Z2_val"], "yva": idt["y_val"],
                    "val_codes": np.arange(nv, dtype=np.int64),
                    "val_counts": np.ones(nv, dtype=np.float64),
                })
            yield {
                "domain": "comm", "task": task, "fold": None, "seed": int(seed),
                "instance_id": f"cm__{task}__seed{seed}", "K": int(td["K"]),
                "Z1tr": cs["Z1_train"], "Z2tr": cs["Z2_train"], "ytr": td["y_train"],
                "Z1ev": cs["Z1_eval"], "Z2ev": cs["Z2_eval"], "yev": td["y_eval"],
                "eval_groups": np.full(int(td["y_eval"].size), f"seed{seed}", dtype=object),
                "n_train": int(cs["n_train"]), "n_eval": int(td["y_eval"].size),
                "inner": inner_list, "val_metric": "mean_nll_over_pairs",
            }


def teacher_quality_flags(sel_record: dict[str, Any], add_sel_record: dict[str, Any],
                          max_epochs: int = 240) -> dict[str, Any]:
    vals = [float(x) for x in sel_record["inner_fold_best_val_nll"]]
    epochs = [int(x) for x in sel_record["inner_fold_best_epochs"]]
    add_vals = [float(x) for x in add_sel_record["inner_fold_best_val_nll"]]
    val_mean = float(np.mean(vals)); val_range = float(max(vals) - min(vals))
    add_val_mean = float(np.mean(add_vals))
    competitive = bool(val_mean <= add_val_mean + c.COMPETITIVE_MARGIN + 1e-12)
    unstable = bool(val_range > c.UNSTABLE_RANGE_NATS or
                    max(epochs) >= int(max_epochs) - c.UNSTABLE_EPOCH_CAP_MARGIN)
    return {"teacher_val_nll_mean": val_mean, "teacher_val_nll_range": val_range,
            "add_val_nll_mean": add_val_mean,
            "selected_hp": [float(sel_record["selected_lr"]), float(sel_record["selected_weight_decay"])],
            "selected_epochs": int(sel_record["selected_epochs"]),
            "competitive": competitive, "unstable": unstable}
