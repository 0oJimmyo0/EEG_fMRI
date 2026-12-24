"""Task 3: CoMM synergy qualification diagnostics with cached features/attribute probes."""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit, logsumexp, softmax
from scipy.stats import t as tdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from acmmm.paper_a import a2s7cr2_common as c
from acmmm.paper_a import a2s4_pipeline as p4
from acmmm.paper_a import a2s7cr_core as coreCR

ATTRS = ("texture", "color", "shape")
SPACES = ("raw", "d32")
C_GRID = (0.001, 0.01, 0.1, 1.0)


def paired_ci(vals: list[float], alpha: float = 0.05) -> dict[str, Any]:
    d = np.asarray(vals, dtype=np.float64)
    d = d[np.isfinite(d)]
    out = {"n": int(d.size), "mean": None, "sd": None, "se": None, "ci95": None}
    if d.size == 0:
        return out
    out["mean"] = float(d.mean())
    if d.size == 1:
        out["sd"] = 0.0; out["se"] = 0.0; out["ci95"] = [float(d[0]), float(d[0])]
        return out
    sd = float(d.std(ddof=1)); se = sd / math.sqrt(d.size); df = d.size - 1
    tc = float(tdist.ppf(1.0 - alpha / 2.0, df))
    out.update({"sd": sd, "se": se, "ci95": [float(d.mean() - tc * se), float(d.mean() + tc * se)]})
    return out


def calibration_logistic(p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    p = np.asarray(p, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    pc = np.clip(p, 1e-12, 1.0 - 1e-12); z = np.log(pc / (1.0 - pc))
    a, b = 0.0, 1.0; conv = False; it_done = 0
    for it in range(1, 101):
        it_done = it
        q = expit(a + b * z); w = q * (1.0 - q)
        g0 = float(np.sum(q - y)); g1 = float(np.sum((q - y) * z))
        if max(abs(g0), abs(g1)) <= 1e-8:
            conv = True; break
        h00 = float(np.sum(w)); h01 = float(np.sum(w * z)); h11 = float(np.sum(w * z * z))
        det = h00 * h11 - h01 * h01
        if not math.isfinite(det) or abs(det) <= 1e-18 or h00 <= 0 or h11 <= 0:
            h00 += 1e-10; h11 += 1e-10; det = h00 * h11 - h01 * h01
        if not math.isfinite(det) or abs(det) <= 1e-30:
            break
        da = (-g0 * h11 + g1 * h01) / det; db = (-g1 * h00 + g0 * h01) / det
        if not (math.isfinite(da) and math.isfinite(db)):
            break
        a += float(da); b += float(db)
    if not conv:
        q = expit(a + b * z)
        conv = max(abs(float(np.sum(q - y))), abs(float(np.sum((q - y) * z)))) <= 1e-8
    return {"calibration_intercept": float(a) if math.isfinite(a) else None,
            "calibration_slope": float(b) if math.isfinite(b) else None,
            "calibration_converged": bool(conv), "calibration_iterations": int(it_done)}


def binary_metrics(p: np.ndarray, y: np.ndarray, hard_pred: np.ndarray | None = None) -> dict[str, Any]:
    p = np.asarray(p, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    pred = (p >= 0.5).astype(np.int64) if hard_pred is None else np.asarray(hard_pred, dtype=np.int64)
    pc = np.clip(p, 1e-12, 1.0 - 1e-12)
    nll = -(y * np.log(pc) + (1 - y) * np.log(1 - pc))
    pos = y == 1; neg = y == 0
    rec_pos = float(np.mean(pred[pos] == 1)) if pos.any() else None
    rec_neg = float(np.mean(pred[neg] == 0)) if neg.any() else None
    out = {
        "n": int(y.size), "n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
        "positive_prevalence": float(y.mean()),
        "nll": float(nll.mean()),
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": float(np.mean([x for x in (rec_pos, rec_neg) if x is not None])),
        "positive_recall": rec_pos, "negative_recall": rec_neg,
        "predicted_positive_rate": float(np.mean(pred == 1)),
        "mean_prob": float(p.mean()), "prob_quantiles": {
            str(q): float(np.quantile(p, q)) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
        },
        "brier": float(np.mean((p - y) ** 2)),
    }
    try:
        out["auroc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
        out["auprc"] = float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None
    except Exception:
        out["auroc"] = None; out["auprc"] = None
    out.update(calibration_logistic(p, y))
    return out


def scale_fit(X: np.ndarray):
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0); sd = X.std(axis=0, ddof=0); sd = np.where(sd < 1e-8, 1.0, sd)
    def tr(Y):
        return (np.asarray(Y, dtype=np.float64) - mu) / sd
    return tr


def multiclass_metrics(y_true: np.ndarray, proba: np.ndarray, n_classes: int = 10) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64); P = np.asarray(proba, dtype=np.float64)
    pred = np.argmax(P, axis=1); pc = np.clip(P[np.arange(y.size), y], 1e-12, 1.0)
    per_class = []
    recalls = []
    for k in range(n_classes):
        m = y == k
        if m.any():
            r = float(np.mean(pred[m] == k)); per_class.append(r); recalls.append(r)
        else:
            per_class.append(None)
    return {
        "n": int(y.size), "n_classes_present": int(len(recalls)),
        "class_counts": [int(np.sum(y == k)) for k in range(n_classes)],
        "predicted_counts": [int(np.sum(pred == k)) for k in range(n_classes)],
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
        "per_class_recall": per_class,
        "nll": float(-np.mean(np.log(pc))),
    }


def fit_probe_cv(Xtr: np.ndarray, ytr: np.ndarray, folds: np.ndarray, Xte: np.ndarray,
                 n_classes: int = 10) -> dict[str, Any]:
    cv_details = []
    for C in C_GRID:
        losses = []; accs = []
        for f in (0, 1, 2):
            tr = folds != f; va = folds == f
            sc = scale_fit(Xtr[tr])
            clf = LogisticRegression(C=float(C), solver="lbfgs", max_iter=200, tol=1e-4)
            clf.fit(sc(Xtr[tr]), ytr[tr])
            P = clf.predict_proba(sc(Xtr[va]))
            if list(clf.classes_) != list(range(n_classes)):
                raise RuntimeError(f"probe classes unexpected {clf.classes_}")
            yv = ytr[va]
            ll = float(-np.mean(np.log(np.clip(P[np.arange(yv.size), yv], 1e-12, 1.0))))
            losses.append(ll); accs.append(float(np.mean(np.argmax(P, axis=1) == yv)))
        cv_details.append({"C": float(C), "mean_cv_log_loss": float(np.mean(losses)),
                           "fold_log_losses": losses, "mean_cv_accuracy": float(np.mean(accs))})
    best = min(cv_details, key=lambda x: (x["mean_cv_log_loss"], x["C"]))
    sc = scale_fit(Xtr)
    clf = LogisticRegression(C=float(best["C"]), solver="lbfgs", max_iter=300, tol=1e-4)
    clf.fit(sc(Xtr), ytr)
    Pte = clf.predict_proba(sc(Xte))
    if list(clf.classes_) != list(range(n_classes)):
        raise RuntimeError(f"final probe classes unexpected {clf.classes_}")
    return {"selected_C": best["C"], "cv": cv_details, "proba": Pte,
            "metrics": multiclass_metrics(yte if False else ytr[:0], Pte) if False else None}


def official_relation(seed: int) -> np.ndarray:
    return np.random.default_rng(int(seed)).permutation(10).astype(np.int64)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    t0 = time.time()
    stage = c.stage()
    out_dir = stage / "task3_analysis_v1"; out_dir.mkdir(parents=True, exist_ok=True)
    probe_dir = out_dir / "probes_v1"; probe_dir.mkdir(parents=True, exist_ok=True)
    seed_results = []
    # Optional corrected S7C model metric receipt from Task 2
    model_receipt_path = c.PUBLIC_RECEIPT_DIR / "A2S7CR2_CORRECTED_A2S7C_STATISTICAL_RESULTS_RECEIPT.json"
    comm_case_dir = stage / "comm_v2/projection_cases_v2"
    shard = None
    if args.shard.strip():
        a_, b_ = args.shard.strip().split("/")
        shard = (int(a_), int(b_))
    for si, seed in enumerate(c.COMM_SEEDS):
        if shard is not None and (si % shard[1]) != shard[0]:
            continue
        cache_path = probe_dir / f"seed{seed}.json"
        if cache_path.is_file():
            cached = c.read_json(cache_path)
            if cached.get("status") == "complete" and cached.get("seed") == seed:
                seed_results.append(cached)
                print(json.dumps({"seed": seed, "cached": True}), flush=True)
                continue
        t_seed = time.time()
        sd = coreCR.load_comm_seed_objects(int(seed), 1024)
        z = np.load(c.SOURCE_A2S4_STAGE / "features" / f"seed{seed}" / "resnet18_imagenet1k_v1_pooled_features.npz",
                    allow_pickle=False)
        tf = np.asarray(z["train_features"], dtype=np.float64); ef = np.asarray(z["test_features"], dtype=np.float64)
        tr_attr = {a: z[f"train_{a}"].astype(np.int64) for a in ATTRS}
        te_attr = {a: z[f"test_{a}"].astype(np.int64) for a in ATTRS}
        folds = np.asarray(sd.fold_of_image, dtype=np.int64)
        if folds.size != 2400 or tf.shape[0] != 2400 or ef.shape[0] != 200:
            raise RuntimeError(f"unexpected source counts seed {seed}")
        po = p4.fit_pca_pair_features(tf, ef, sd.outer_pairs[:1024], 32, need_test=True)
        feature_spaces = {
            "raw": ({"texture": tf, "color": tf, "shape": tf},
                    {"texture": ef, "color": ef, "shape": ef}),
            "d32": ({"texture": po["Z1_train_all"], "color": po["Z2_train_all"], "shape": po["Z1_train_all"]},
                    {"texture": po["Z1_test_all"], "color": po["Z2_test_all"], "shape": po["Z1_test_all"]}),
        }
        probes = {}
        probe_metrics = {}
        test_probs = {}
        for space in SPACES:
            Xtr_d, Xte_d = feature_spaces[space]
            for attr in ATTRS:
                Xtr = Xtr_d[attr]; Xte = Xte_d[attr]
                ytr = tr_attr[attr]; yte = te_attr[attr]
                cv_details = []
                for C in C_GRID:
                    losses = []; accs = []
                    for f in (0, 1, 2):
                        trm = folds != f; vam = folds == f
                        sc = scale_fit(Xtr[trm])
                        clf = LogisticRegression(C=float(C), solver="lbfgs", max_iter=200, tol=1e-4)
                        clf.fit(sc(Xtr[trm]), ytr[trm])
                        P = clf.predict_proba(sc(Xtr[vam]))
                        if list(clf.classes_) != list(range(10)):
                            raise RuntimeError(f"probe classes unexpected seed{seed} {space} {attr}: {clf.classes_}")
                        yv = ytr[vam]
                        losses.append(float(-np.mean(np.log(np.clip(P[np.arange(yv.size), yv], 1e-12, 1.0)))))
                        accs.append(float(np.mean(np.argmax(P, axis=1) == yv)))
                    cv_details.append({"C": float(C), "mean_cv_log_loss": float(np.mean(losses)),
                                       "fold_log_losses": losses, "mean_cv_accuracy": float(np.mean(accs))})
                best = min(cv_details, key=lambda x: (x["mean_cv_log_loss"], x["C"]))
                sc = scale_fit(Xtr)
                clf = LogisticRegression(C=float(best["C"]), solver="lbfgs", max_iter=300, tol=1e-4)
                clf.fit(sc(Xtr), ytr)
                Pte = clf.predict_proba(sc(Xte))
                if list(clf.classes_) != list(range(10)):
                    raise RuntimeError(f"final probe classes unexpected seed{seed} {space} {attr}")
                mm = multiclass_metrics(yte, Pte, 10)
                mm.update({"selected_C": best["C"], "cv": cv_details})
                probe_metrics[f"{space}__{attr}"] = mm
                test_probs[f"{space}__{attr}"] = Pte
                probes[f"{space}__{attr}"] = {"selected_C": best["C"]}
        # Save test probabilities for audit
        prob_npz = probe_dir / f"seed{seed}_test_probs.npz"
        np.savez(prob_npz, **{k: v.astype(np.float64) for k, v in test_probs.items()})
        # Labels / eval pairs from source attributes
        eval_pairs = sd.eval_pairs
        perm = official_relation(seed)
        pset = {(int(t), int(perm[t])) for t in range(10)}
        y_true_attr = np.array([1 if (int(te_attr["texture"][i]), int(te_attr["color"][j])) in pset else 0
                                for i, j in eval_pairs], dtype=np.int64)
        y_cached = np.asarray(sd.labels_for("synergy", "eval"), dtype=np.int64)
        oracle_exact = bool(np.array_equal(y_true_attr, y_cached))
        y_train = np.asarray(sd.labels_for("synergy", "outer", 1024), dtype=np.int64)
        p_prev = float(y_train.mean())
        p_base = np.full(y_true_attr.size, p_prev, dtype=np.float64)
        base_row = binary_metrics(p_base, y_true_attr, hard_pred=np.zeros_like(y_true_attr))
        # Oracle deterministic metrics (score y_true; clipped NLL with eps=1e-12)
        oracle_row = binary_metrics(y_true_attr.astype(np.float64), y_true_attr, hard_pred=y_true_attr)
        oracle_row["note"] = "deterministic official source-attribute oracle; clipped NLL with eps=1e-12 is not a probabilistic model score"
        relational = {}
        for space in SPACES:
            Pt = test_probs[f"{space}__texture"]; Pc = test_probs[f"{space}__color"]
            # soft probability per eval pair
            p_soft = np.empty(eval_pairs.shape[0], dtype=np.float64)
            # vectorize by 10 related columns: sum_t Pt[i,t] * Pc[j, perm[t]]
            pt_i = Pt[eval_pairs[:, 0]]; pc_j = Pc[eval_pairs[:, 1]]
            p_soft = np.einsum("nt,nt->n", pt_i, pc_j[:, perm])
            t_hat = np.argmax(pt_i, axis=1); c_hat = np.argmax(pc_j, axis=1)
            hard = np.array([1 if (int(a), int(b)) in pset else 0 for a, b in zip(t_hat, c_hat)], dtype=np.int64)
            relational[space] = {
                "soft": binary_metrics(p_soft, y_true_attr),
                "hard_rule": binary_metrics(p_soft, y_true_attr, hard_pred=hard),
            }
        # Corrected S7C model performance and prediction distributions for synergy (if available)
        model_metrics = {}
        for arch in c.ARCHS:
            for cond in ("FULL", "D1", "D2", "D3", "D4"):
                per_seed_init = []
                for init in c.INIT_SEEDS:
                    key = f"cm__comm_synergy__seed{seed}__{arch}__s{init}"
                    cp = comm_case_dir / f"{key}.npz"
                    if not cp.is_file():
                        continue
                    zc = np.load(cp, allow_pickle=False)
                    eta = np.asarray(zc[cond], dtype=np.float64)
                    p1 = softmax(eta, axis=1)[:, 1]
                    per_seed_init.append(binary_metrics(p1, y_true_attr))
                if len(per_seed_init) == len(c.INIT_SEEDS):
                    keys = ["nll", "accuracy", "balanced_accuracy", "positive_recall", "negative_recall",
                            "predicted_positive_rate", "mean_prob", "auroc", "auprc", "brier",
                            "calibration_intercept", "calibration_slope"]
                    avg = {}
                    for k in keys:
                        vv = [m[k] for m in per_seed_init if m.get(k) is not None]
                        avg[k] = float(np.mean(vv)) if vv else None
                    avg["prob_quantiles"] = {str(q): float(np.mean([m["prob_quantiles"][str(q)] for m in per_seed_init]))
                                             for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)}
                    model_metrics[f"{arch}__{cond}"] = avg
        rec = {
            "schema_version": "paper_a_a2s7cr2_task3_probe_seed_v1",
            "status": "complete", "seed": int(seed),
            "oracle_label_exact": oracle_exact,
            "n_eval": int(eval_pairs.size // 2), "n_eval_positive": int(y_true_attr.sum()),
            "eval_positive_prevalence": float(y_true_attr.mean()),
            "train_positive_prevalence": p_prev,
            "probe_metrics": probe_metrics,
            "relational": relational,
            "prevalence_baseline": base_row,
            "oracle": oracle_row,
            "model_metrics": model_metrics,
            "timing": {"seed_wall_s": float(time.time() - t_seed)},
        }
        c.safe_write_json(cache_path, rec, stage)
        seed_results.append(rec)
        print(json.dumps({"seed": seed, "cached": False, "oracle_exact": oracle_exact,
                          "n_eval": rec["n_eval"], "prev": rec["eval_positive_prevalence"],
                          "raw_tex_bacc": probe_metrics["raw__texture"]["balanced_accuracy"],
                          "d32_tex_bacc": probe_metrics["d32__texture"]["balanced_accuracy"],
                          "rel_raw_bacc": relational["raw"]["soft"]["balanced_accuracy"],
                          "rel_d32_bacc": relational["d32"]["soft"]["balanced_accuracy"],
                          "sec": round(time.time() - t_seed, 1)}), flush=True)
    if shard is not None:
        out_sh = {"schema_version": "paper_a_a2s7cr2_task3_probe_shard_v1",
                  "status": "A2S7CR2_TASK3_PROBE_SHARD_COMPLETE",
                  "shard": args.shard, "n_cached_or_computed": len(seed_results),
                  "seeds": [r["seed"] for r in seed_results],
                  "wall_s": float(time.time() - t0)}
        sp = out_dir / f"probe_shard_{shard[0]}of{shard[1]}.json"; c.safe_write_json(sp, out_sh, stage)
        pub_sh = c.PUBLIC_RECEIPT_DIR / f"A2S7CR2_TASK3_PROBE_SHARD_{shard[0]}OF{shard[1]}_RECEIPT.json"
        c.write_json(pub_sh, out_sh)
        print(json.dumps({"status": out_sh["status"], "seeds": out_sh["seeds"],
                          "wall_s": out_sh["wall_s"], "receipt_sha256": c.sha_file(pub_sh)}))
        return
    # ---- Aggregate across 10 independent generation seeds ----
    def agg_probe(space: str, attr: str, key: str) -> dict[str, Any]:
        vals = [r["probe_metrics"][f"{space}__{attr}"][key] for r in seed_results]
        return paired_ci(vals)
    attr_summary = {}
    for space in SPACES:
        for attr in ATTRS:
            attr_summary[f"{space}__{attr}"] = {
                "accuracy": agg_probe(space, attr, "accuracy"),
                "balanced_accuracy": agg_probe(space, attr, "balanced_accuracy"),
                "nll": agg_probe(space, attr, "nll"),
                "selected_C_counts": dict(Counter(r["probe_metrics"][f"{space}__{attr}"]["selected_C"]
                                                   for r in seed_results)),
            }
    paired_probe_diff = {}
    for attr in ATTRS:
        for metric in ("balanced_accuracy", "accuracy", "nll"):
            diffs = [r["probe_metrics"][f"raw__{attr}"][metric] - r["probe_metrics"][f"d32__{attr}"][metric]
                     for r in seed_results]
            paired_probe_diff[f"{attr}__raw_minus_d32__{metric}"] = paired_ci(diffs)
    rel_summary = {}
    for space in SPACES:
        rel_summary[space] = {}
        for variant in ("soft", "hard_rule"):
            rv = {}
            for metric in ("nll", "balanced_accuracy", "accuracy", "positive_recall", "negative_recall",
                           "predicted_positive_rate", "auroc", "auprc", "brier"):
                vals = [r["relational"][space][variant][metric] for r in seed_results
                        if r["relational"][space][variant][metric] is not None]
                rv[metric] = paired_ci(vals)
            # paired differences vs prevalence baseline for NLL/balanced accuracy/AUPRC
            for metric in ("nll", "balanced_accuracy", "auroc", "auprc", "brier"):
                if all(r["relational"][space][variant][metric] is not None and
                       r["prevalence_baseline"][metric] is not None for r in seed_results):
                    diffs = [r["relational"][space][variant][metric] - r["prevalence_baseline"][metric]
                             for r in seed_results]
                    rv[f"paired_vs_prevalence__{metric}"] = paired_ci(diffs)
            rel_summary[space][variant] = rv
    base_summary = {metric: paired_ci([r["prevalence_baseline"][metric] for r in seed_results
                                       if r["prevalence_baseline"][metric] is not None])
                    for metric in ("nll", "balanced_accuracy", "auroc", "auprc", "positive_recall",
                                   "predicted_positive_rate", "brier")}
    oracle_summary = {
        "all_seeds_label_exact": bool(all(r["oracle_label_exact"] for r in seed_results)),
        "n_seeds": len(seed_results),
        "n_eval_total": int(sum(r["n_eval"] for r in seed_results)),
        "eval_prevalence": paired_ci([r["eval_positive_prevalence"] for r in seed_results]),
        "train_prevalence": paired_ci([r["train_positive_prevalence"] for r in seed_results]),
        "oracle_accuracy": paired_ci([r["oracle"]["accuracy"] for r in seed_results]),
        "oracle_balanced_accuracy": paired_ci([r["oracle"]["balanced_accuracy"] for r in seed_results]),
        "oracle_positive_recall": paired_ci([r["oracle"]["positive_recall"] for r in seed_results]),
    }
    model_summary = {}
    if seed_results and seed_results[0].get("model_metrics"):
        keys = sorted(seed_results[0]["model_metrics"].keys())
        for mk in keys:
            row = {}
            for metric in ("nll", "accuracy", "balanced_accuracy", "positive_recall", "negative_recall",
                           "predicted_positive_rate", "mean_prob", "auroc", "auprc", "brier",
                           "calibration_intercept", "calibration_slope"):
                vals = [r["model_metrics"][mk][metric] for r in seed_results
                        if r.get("model_metrics") and mk in r["model_metrics"] and
                        r["model_metrics"][mk].get(metric) is not None]
                if vals:
                    row[metric] = paired_ci(vals)
            # paired differences vs prevalence baseline
            for metric in ("nll", "balanced_accuracy", "auroc", "auprc", "brier"):
                vals = []
                for r in seed_results:
                    if r.get("model_metrics") and mk in r["model_metrics"]:
                        a = r["model_metrics"][mk].get(metric); b = r["prevalence_baseline"].get(metric)
                        if a is not None and b is not None:
                            vals.append(a - b)
                if vals:
                    row[f"paired_vs_prevalence__{metric}"] = paired_ci(vals)
            if "FULL" in mk or True:
                qs = {}
                for q in ("0.01", "0.05", "0.25", "0.5", "0.75", "0.95", "0.99"):
                    vals = [r["model_metrics"][mk]["prob_quantiles"][q] for r in seed_results
                            if r.get("model_metrics") and mk in r["model_metrics"]]
                    if vals:
                        qs[q] = paired_ci(vals)
                row["prob_quantiles"] = qs
            model_summary[mk] = row
    # Predeclared qualitative criteria evaluation
    raw_tex_lower = attr_summary["raw__texture"]["balanced_accuracy"]["ci95"][0]
    raw_col_lower = attr_summary["raw__color"]["balanced_accuracy"]["ci95"][0]
    representation_evidence = bool(raw_tex_lower > 0.10 and raw_col_lower > 0.10)
    pca_loss_ev = bool(
        (paired_probe_diff["texture__raw_minus_d32__balanced_accuracy"]["ci95"][0] > 0) or
        (paired_probe_diff["color__raw_minus_d32__balanced_accuracy"]["ci95"][0] > 0))
    rel_ev = bool(any(
        (rel_summary[sp]["soft"]["balanced_accuracy"]["ci95"][0] > 0.50) or
        (rel_summary[sp]["soft"]["auroc"]["ci95"][0] > 0.50) or
        (rel_summary[sp]["soft"]["auprc"]["mean"] is not None and
         rel_summary[sp]["soft"]["auprc"]["mean"] > oracle_summary["eval_prevalence"]["mean"])
        for sp in SPACES))
    supported_model_cells = []
    for mk, row in model_summary.items():
        if not (mk.split("__")[0] in ("CONCAT", "RES", "LRTF", "MIF") and "__" in mk):
            continue
        nll_ci = row.get("paired_vs_prevalence__nll", {}).get("ci95")
        auc_ci = row.get("auroc", {}).get("ci95")
        bacc_ci = row.get("balanced_accuracy", {}).get("ci95")
        if (nll_ci and nll_ci[1] < 0 and auc_ci and auc_ci[0] > 0.5 and bacc_ci and bacc_ci[0] > 0.5):
            supported_model_cells.append(mk)
    verdict = "SUPPORTED_CORRECTED_S7C_POSITIVE_SYNERGY_UTILITY" if supported_model_cells else "NOT_ESTABLISHED_OR_INCONCLUSIVE"
    receipt = {
        "schema_version": "paper_a_a2s7cr2_task3_synergy_qualification_v1",
        "status": "A2S7CR2_TASK3_SYNERGY_DIAGNOSTICS_COMPUTED",
        "starting_head": c.AUDIT_START_HEAD,
        "criteria": c.read_json(c.config_path())["task3_diagnostics"],
        "seed_results": seed_results,
        "summary": {
            "n_generation_seeds": len(seed_results),
            "oracle": oracle_summary,
            "attribute_probe": attr_summary,
            "paired_raw_minus_d32_attribute": paired_probe_diff,
            "relational_probe": rel_summary,
            "prevalence_baseline": base_summary,
            "corrected_s7c_model": model_summary,
            "qualitative_criteria": {
                "representation_evidence_raw_attr_ci_lower_gt_0.10": representation_evidence,
                "pca_loss_evidence_paired_raw_minus_d32_ci_lower_gt_0": pca_loss_ev,
                "relational_probe_evidence": rel_ev,
                "corrected_s7c_supported_primary_cells": supported_model_cells,
                "corrected_s7c_synergy_utility_verdict": verdict,
            },
        },
        "timing": {"wall_s": float(time.time() - t0), "cpu_s": c.process_cpu_seconds()},
    }
    priv = out_dir / "synergy_qualification.json"; c.safe_write_json(priv, receipt, stage)
    pub = c.PUBLIC_RECEIPT_DIR / "A2S7CR2_TASK3_SYNERGY_QUALIFICATION_RECEIPT.json"
    pub_out = dict(receipt); pub_out["private_summary_sha256"] = c.sha_file(priv)
    c.write_json(pub, pub_out)
    print(json.dumps({"status": receipt["status"],
                      "oracle_exact": oracle_summary["all_seeds_label_exact"],
                      "criteria": receipt["summary"]["qualitative_criteria"],
                      "raw_tex_bacc": attr_summary["raw__texture"]["balanced_accuracy"],
                      "d32_tex_bacc": attr_summary["d32__texture"]["balanced_accuracy"],
                      "rel_raw_soft_bacc": rel_summary["raw"]["soft"]["balanced_accuracy"],
                      "rel_d32_soft_bacc": rel_summary["d32"]["soft"]["balanced_accuracy"],
                      "receipt_sha256": c.sha_file(pub),
                      "timing": receipt["timing"]}, indent=2))


if __name__ == "__main__":
    main()
