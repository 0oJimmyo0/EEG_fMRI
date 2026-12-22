"""A2-S4 data preparation, nested source-only selection and outer evaluation.

Official source-image roles:
  - Outer evaluation source images: official test split (disjoint combos/files).
  - Outer training source images: official train split.
  - Inner CV folds: deterministic source-combo-disjoint partition of official train
    combos (all views of a combo stay together); inner validation pairs use only
    held-out-fold source images; inner training pairs use only other folds.
  - Outer train and all inner pools use fixed common pair samples independent of
    model/dim/task (task labels only differ), with nested prefixes for budgets.
  - PCA per modality is fit on unique source images appearing in the training
    pairs of the current outer training role or inner fold only; validation and
    evaluation features are transformed with that training-only PCA.
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from acmmm.paper_a import a2s4_common as c
from acmmm.paper_a import a2s4_models as m
from acmmm.paper_a import a2s4_trifeatures as tf


def _seed_code(*parts: int) -> int:
    seq = [0xA2, 0x54] + [int(p) for p in parts]
    return int(np.random.SeedSequence(seq).generate_state(1)[0])


class SeedData:
    """Loaded generator-seed images/features, folds, pair pools and task labels."""

    def __init__(self, seed: int, stage: Any, max_budget: int):
        import torch  # noqa: F401 (ensure consistent env only; feature files cached)
        self.seed = int(seed)
        self.stage = stage
        self.max_budget = int(max_budget)
        root = c.STAGE_ROOT_DEFAULT / "data" / f"trifeatures_seed{self.seed}"
        self.root = root
        self.validation = tf.validate_official_root(root, self.seed)
        self.train_entries = tf.list_split_images(root, "train")
        self.test_entries = tf.list_split_images(root, "test")
        fpath = c.STAGE_ROOT_DEFAULT / "features" / f"seed{self.seed}" / "resnet18_imagenet1k_v1_pooled_features.npz"
        self.feature_path = fpath
        z = np.load(fpath, allow_pickle=False)
        self.train_features = z["train_features"].astype(np.float64)
        self.test_features = z["test_features"].astype(np.float64)
        self.fold_info = tf.make_source_combo_folds(root, self.seed)
        self.fold_of_image = self.fold_info["fold_of_image"]
        self.fold_image_rows = {int(f): np.where(self.fold_of_image == f)[0] for f in range(c.CV_FOLDS)}
        self.fold_not_rows = {int(f): np.where(self.fold_of_image != f)[0] for f in range(c.CV_FOLDS)}
        self._allowed_cache: dict[tuple[str, int], np.ndarray] = {}
        # Evaluation: all unbiased allowed share pairs on official test source images.
        self.eval_pairs = tf.allowed_share_pairs(self.test_entries["shape"])
        self.eval_raw1 = self.test_features[self.eval_pairs[:, 0]]
        self.eval_raw2 = self.test_features[self.eval_pairs[:, 1]]
        self._labels_eval = {}
        # Outer training pairs (nested prefixes for budgets).
        self.outer_pairs = self._sample_pool("all_train", max_budget, seed_parts=(1,))
        self.outer_raw1 = self.train_features[self.outer_pairs[:, 0]]
        self.outer_raw2 = self.train_features[self.outer_pairs[:, 1]]
        # Inner fold train/validation pools.
        self.fold_train_pairs = {}
        self.fold_val_pairs = {}
        self.fold_train_raw = {}
        self.fold_val_raw = {}
        for f in range(c.CV_FOLDS):
            p_tr = self._sample_pool(f"fold{f}_train", max_budget, seed_parts=(2, f))
            p_va = self._sample_pool(f"fold{f}_val", c.N_VAL_PAIRS, seed_parts=(3, f))
            self.fold_train_pairs[f] = p_tr
            self.fold_val_pairs[f] = p_va
            self.fold_train_raw[f] = (self.train_features[p_tr[:, 0]], self.train_features[p_tr[:, 1]])
            self.fold_val_raw[f] = (self.train_features[p_va[:, 0]], self.train_features[p_va[:, 1]])
        self._label_cache: dict[tuple[str, str], np.ndarray] = {}
        self.verify_source_disjointness()

    def _sample_pool(self, pool_key: str, n_pairs: int, seed_parts: tuple[int, ...]) -> np.ndarray:
        if pool_key == "all_train":
            rows = None; shape = self.train_entries["shape"]
        elif pool_key.endswith("_train"):
            f = int(pool_key.split("_")[0].replace("fold", "")); rows = self.fold_not_rows[f]; shape = self.train_entries["shape"]
        elif pool_key.endswith("_val"):
            f = int(pool_key.split("_")[0].replace("fold", "")); rows = self.fold_image_rows[f]; shape = self.train_entries["shape"]
        else:
            raise ValueError(pool_key)
        cache_key = (pool_key, int(n_pairs), len(seed_parts))
        # materialize allowed pairs restricted to rows
        if rows is None:
            allowed = tf.allowed_share_pairs(shape)
        else:
            allowed = tf.allowed_share_pairs(shape, rows)
        if allowed.shape[0] < n_pairs:
            raise RuntimeError(f"Pool {pool_key} allowed pairs {allowed.shape[0]} < {n_pairs}")
        rng = np.random.default_rng(_seed_code(self.seed, 7100, *seed_parts))
        idx = rng.choice(allowed.shape[0], size=int(n_pairs), replace=False)
        return allowed[idx].astype(np.int64)

    def labels_for(self, task: str, pool: str, n: int | None = None) -> np.ndarray:
        key = (task, pool)
        if key not in self._label_cache:
            if pool == "eval":
                ent = self.test_entries; pairs = self.eval_pairs
            elif pool == "outer":
                ent = self.train_entries; pairs = self.outer_pairs
            elif pool.startswith("fold") and pool.endswith("_train"):
                f = int(pool.split("_")[0].replace("fold", "")); ent = self.train_entries; pairs = self.fold_train_pairs[f]
            elif pool.startswith("fold") and pool.endswith("_val"):
                f = int(pool.split("_")[0].replace("fold", "")); ent = self.train_entries; pairs = self.fold_val_pairs[f]
            else:
                raise ValueError(pool)
            # labels computed on full pool; prefixes slice naturally for nested budgets.
            self._label_cache[key] = tf.task_labels(task, ent, pairs, self.seed)
        arr = self._label_cache[key]
        return arr if n is None else arr[:int(n)]

    def verify_source_disjointness(self) -> dict[str, Any]:
        tr = tf.list_split_images(self.root, "train"); te = tf.list_split_images(self.root, "test")
        # Source combo/filename disjoint outer roles and inner folds.
        tr_combos = set(tr["combos"]); te_combos = set(te["combos"])
        assert not (tr_combos & te_combos)
        # inner fold source-image rows disjoint by construction; check pair source indices.
        for f in range(c.CV_FOLDS):
            train_rows = set(self.fold_not_rows[f].tolist()); val_rows = set(self.fold_image_rows[f].tolist())
            assert not (train_rows & val_rows)
            # Pair source indices only from expected rows.
            tp = self.fold_train_pairs[f]; vp = self.fold_val_pairs[f]
            assert set(tp.ravel().tolist()).issubset(train_rows)
            assert set(vp.ravel().tolist()).issubset(val_rows)
        # outer train pair source rows from official train only; eval source rows index test only.
        assert set(self.outer_pairs.ravel().tolist()).issubset(set(range(len(tr["filenames"]))))
        assert set(self.eval_pairs.ravel().tolist()).issubset(set(range(len(te["filenames"]))))
        return {"verified": True}


def fit_pca_pair_features(train_features: np.ndarray, test_features: np.ndarray,
                          train_pairs: np.ndarray, dim: int, *,
                          need_test: bool = True) -> dict[str, Any]:
    """Fit modality-wise PCA on unique source images in training pairs only."""
    rows1 = np.unique(train_pairs[:, 0]); rows2 = np.unique(train_pairs[:, 1])
    pca1 = PCA(n_components=int(dim), svd_solver="full")
    pca2 = PCA(n_components=int(dim), svd_solver="full")
    pca1.fit(np.asarray(train_features[rows1], dtype=np.float64))
    pca2.fit(np.asarray(train_features[rows2], dtype=np.float64))
    Z1_tr_all = pca1.transform(np.asarray(train_features, dtype=np.float64))
    Z2_tr_all = pca2.transform(np.asarray(train_features, dtype=np.float64))
    out = {
        "Z1_train_all": Z1_tr_all, "Z2_train_all": Z2_tr_all,
        "pca1_components": pca1.components_.copy(), "pca2_components": pca2.components_.copy(),
        "pca1_mean": pca1.mean_.copy(), "pca2_mean": pca2.mean_.copy(),
        "n_unique_m1": int(rows1.size), "n_unique_m2": int(rows2.size),
    }
    if need_test:
        out["Z1_test_all"] = pca1.transform(np.asarray(test_features, dtype=np.float64))
        out["Z2_test_all"] = pca2.transform(np.asarray(test_features, dtype=np.float64))
    return out


def build_design(d: int, Z1: np.ndarray, Z2: np.ndarray) -> dict[str, np.ndarray]:
    Z1 = np.asarray(Z1, dtype=np.float64); Z2 = np.asarray(Z2, dtype=np.float64)
    outer = (Z1[:, :, None] * Z2[:, None, :]).reshape(Z1.shape[0], d * d)
    XA = np.concatenate([Z1, Z2], axis=1)
    XB = np.concatenate([XA, outer], axis=1)
    return {"Z1": Z1, "Z2": Z2, "XA": XA, "Xint": outer, "XB": XB}


def prepare_fold_and_outer_designs(sd: SeedData, d: int, budget: int) -> dict[str, Any]:
    n = int(budget)
    # Inner folds: PCA fit on unique source images in fold training prefix only.
    def _pca_hash(pf: dict[str, Any]) -> str:
        h = hashlib.sha256()
        for key in ("pca1_components", "pca1_mean", "pca2_components", "pca2_mean"):
            a = np.ascontiguousarray(np.asarray(pf[key], dtype=np.float64))
            h.update(a.tobytes())
        return h.hexdigest()
    fold_designs = []
    fold_pca_hashes = []
    for f in range(c.CV_FOLDS):
        p_tr = sd.fold_train_pairs[f][:n]
        pf = fit_pca_pair_features(sd.train_features, sd.test_features, p_tr, d, need_test=False)
        Z1tr = pf["Z1_train_all"][p_tr[:, 0]]; Z2tr = pf["Z2_train_all"][p_tr[:, 1]]
        p_va = sd.fold_val_pairs[f]
        Z1va = pf["Z1_train_all"][p_va[:, 0]]; Z2va = pf["Z2_train_all"][p_va[:, 1]]
        fold_designs.append({"train": build_design(d, Z1tr, Z2tr), "val": build_design(d, Z1va, Z2va),
                             "n_train": int(n), "n_val": int(p_va.shape[0]),
                             "pca_unique_m1": pf["n_unique_m1"], "pca_unique_m2": pf["n_unique_m2"]})
        fold_pca_hashes.append({"pca_sha256": _pca_hash(pf), "n_unique_m1": int(pf["n_unique_m1"]),
                                "n_unique_m2": int(pf["n_unique_m2"])})
    # Outer training PCA fit on unique source images in outer training prefix.
    p_out = sd.outer_pairs[:n]
    po = fit_pca_pair_features(sd.train_features, sd.test_features, p_out, d, need_test=True)
    Z1tr = po["Z1_train_all"][p_out[:, 0]]; Z2tr = po["Z2_train_all"][p_out[:, 1]]
    Z1ev = po["Z1_test_all"][sd.eval_pairs[:, 0]]; Z2ev = po["Z2_test_all"][sd.eval_pairs[:, 1]]
    outer = {"train": build_design(d, Z1tr, Z2tr), "eval": build_design(d, Z1ev, Z2ev),
             "n_train": int(n), "n_eval": int(sd.eval_pairs.shape[0]),
             "pca_unique_m1": po["n_unique_m1"], "pca_unique_m2": po["n_unique_m2"]}
    return {"folds": fold_designs, "outer": outer, "dim": int(d), "budget": int(budget),
            "pca_hashes": {"folds": fold_pca_hashes, "outer": {"pca_sha256": _pca_hash(po), "n_unique_m1": int(po["n_unique_m1"]), "n_unique_m2": int(po["n_unique_m2"])}}}


def _shared_val_loss(fit: dict[str, Any], design_val: dict[str, np.ndarray], design_key: str, y_val: np.ndarray, K: int) -> float:
    eta = m.predict_eta(fit, X=design_val[design_key])
    return float(np.sum(m.nll_obs_from_eta(eta, y_val, K)))


def _separate_val_loss(fit: dict[str, Any], design_val: dict[str, np.ndarray], y_val: np.ndarray, K: int) -> float:
    eta = m.predict_eta(fit, XB=design_val["XB"])
    return float(np.sum(m.nll_obs_from_eta(eta, y_val, K)))


def _rank_val_loss(fit: dict[str, Any], design_val: dict[str, np.ndarray], y_val: np.ndarray, K: int) -> float:
    eta = m.predict_eta(fit, Z1=design_val["Z1"], Z2=design_val["Z2"])
    return float(np.sum(m.nll_obs_from_eta(eta, y_val, K)))


def _snake_offdiag_pairs(lambdas: list[float]) -> list[tuple[float, float, int, int]]:
    n = len(lambdas)
    out = []
    for row_idx, ii in enumerate(range(n - 1, -1, -1)):
        ia_order = list(range(n - 1, -1, -1)) if row_idx % 2 == 0 else list(range(n))
        for ia in ia_order:
            if ia == ii:
                continue
            out.append((float(lambdas[ia]), float(lambdas[ii]), int(ia), int(ii)))
    return out


def evaluate_condition(
    data_prep: dict[str, Any], task: str, y_outer: np.ndarray, y_eval: np.ndarray,
    y_fold_train: list[np.ndarray], y_fold_val: list[np.ndarray],
    *,
    base_context: dict[str, Any],
    stats: dict[str, Any],
    fallback_records: list[dict[str, Any]],
    include_matched_search: bool = False,
) -> dict[str, Any]:
    """Nested source-only selection across all fusion/unimodal families + outer eval."""
    t_phase = time.process_time_ns()
    d = int(data_prep["dim"]); budget = int(data_prep["budget"])
    fold_designs = data_prep["folds"]; outer = data_prep["outer"]
    K = 10 if task in ("share", "unique1", "unique2") else 2
    lambdas = list(c.LAM_GRID_EXPANDED)
    n_lam = len(lambdas)
    off_pairs_ordered = _snake_offdiag_pairs(lambdas)
    total_A = np.zeros(n_lam); total_B = np.zeros(n_lam); total_U1 = np.zeros(n_lam); total_U2 = np.zeros(n_lam)
    total_E1 = np.zeros(n_lam); total_E4 = np.zeros(n_lam)
    total_C_finite = np.zeros((n_lam, n_lam))
    total_C_matrix = np.zeros((n_lam, n_lam + 1))
    # Matched-search sensitivity accumulators (A/B 72-point log grid; F_matched 36+36=72).
    matched_lams = list(c.MATCHED_SEARCH_LAM_GRID)
    if include_matched_search:
        total_M_A = np.zeros(len(matched_lams)); total_M_B = np.zeros(len(matched_lams))
    per_fold_counts = []
    for f in range(c.CV_FOLDS):
        tr = fold_designs[f]["train"]; va = fold_designs[f]["val"]
        ytr = np.asarray(y_fold_train[f], dtype=np.int64); yva = np.asarray(y_fold_val[f], dtype=np.int64)
        ctx = dict(base_context); ctx["fold"] = int(f)
        # A shared additive grid (1-D expanded grid), with descending-lambda warm starts.
        valA = np.zeros(n_lam); fitA_prev = None; fitA_by_lam: dict[float, dict[str, Any]] = {}
        for idx in sorted(range(n_lam), key=lambda j: lambdas[j], reverse=True):
            lam = lambdas[idx]
            fit = m.fit_shared_model(tr["XA"], ytr, lam, K, stats=stats, fallback_records=fallback_records,
                                     context={**ctx, "stage": "cv", "family": "A", "lambda": lam},
                                     x0=fitA_prev, warm=(fitA_prev is not None))
            valA[idx] = _shared_val_loss(fit, va, "XA", yva, K)
            fitA_by_lam[lam] = fit; fitA_prev = fit
        total_A += valA
        # B shared full bilinear grid; retain B fits per lambda for E initialization.
        valB = np.zeros(n_lam); fitB_by_lam: dict[float, dict[str, Any]] = {}; fitB_prev = None
        for idx in sorted(range(n_lam), key=lambda j: lambdas[j], reverse=True):
            lam = lambdas[idx]
            fit = m.fit_shared_model(tr["XB"], ytr, lam, K, stats=stats, fallback_records=fallback_records,
                                     context={**ctx, "stage": "cv", "family": "B", "lambda": lam},
                                     x0=fitB_prev, warm=(fitB_prev is not None))
            valB[idx] = _shared_val_loss(fit, va, "XB", yva, K)
            fitB_by_lam[lam] = fit; fitB_prev = fit
        total_B += valB
        # C/D off-diagonal separate penalty fits with warm chain.
        cvC_finite = np.full((n_lam, n_lam), np.nan)
        prev_sep = None
        for la, li, ia, ii in off_pairs_ordered:
            fit = m.fit_separate_model(tr["XA"], tr["Xint"], ytr, la, li, K, stats=stats,
                                       fallback_records=fallback_records,
                                       context={**ctx, "stage": "cv", "family": "C", "lambda_add": la, "lambda_int": li},
                                       x0=prev_sep, warm=(prev_sep is not None))
            cvC_finite[ia, ii] = _separate_val_loss(fit, va, yva, K)
            prev_sep = fit
        # Diagonal = B values; inf column later = A values.
        for ia in range(n_lam):
            cvC_finite[ia, ia] = valB[ia]
        total_C_finite += cvC_finite
        # U1/U2 unimodal shared probes.
        for model_name, key_Z, total_arr in (("U1", "Z1", total_U1), ("U2", "Z2", total_U2)):
            vals = np.zeros(n_lam); prev = None
            for idx in sorted(range(n_lam), key=lambda j: lambdas[j], reverse=True):
                lam = lambdas[idx]
                fit = m.fit_shared_model(tr[key_Z], ytr, lam, K, stats=stats, fallback_records=fallback_records,
                                         context={**ctx, "stage": "cv", "family": model_name, "lambda": lam},
                                         x0=prev, warm=(prev is not None))
                vals[idx] = _shared_val_loss(fit, va, key_Z, yva, K)
                prev = fit
            total_arr += vals
        # E rank-1 and rank-4 approximate rank-constrained comparators.
        for r, total_e in ((1, total_E1), (4, total_E4)):
            vals = np.zeros(n_lam)
            for idx in sorted(range(n_lam), key=lambda j: lambdas[j], reverse=True):
                lam = lambdas[idx]
                rseed = _seed_code(sd_seed := int(base_context["generation_seed"]), 9100, f, r, idx)
                fit = m.fit_rank_model(tr["Z1"], tr["Z2"], ytr, lam, K, int(r), fitB_by_lam[lam],
                                       seed=rseed, stats=stats, fallback_records=fallback_records,
                                       context={**ctx, "stage": "cv", "family": f"E{r}", "lambda": lam, "rank": r})
                vals[idx] = _rank_val_loss(fit, va, yva, K)
            total_e += vals
        # Matched-search sensitivity: 36 lambdas per shared baseline family (main 8 reused);
        # F_matched union A36+B36 has 72 candidates, matching C's 72-candidate search.
        if include_matched_search:
            for family, key_design, total_arr, existing_fits, existing_vals in (
                ("A_matched", "XA", total_M_A, fitA_by_lam, valA),
                ("B_matched", "XB", total_M_B, fitB_by_lam, valB),
            ):
                vals = np.zeros(len(matched_lams)); prev = None
                for idx in sorted(range(len(matched_lams)), key=lambda j: matched_lams[j], reverse=True):
                    lam = matched_lams[idx]
                    if lam in existing_fits:
                        fit = existing_fits[lam]
                        val_loss = float(existing_vals[int(lambdas.index(lam))])
                    else:
                        fit = m.fit_shared_model(tr[key_design], ytr, lam, K, stats=stats, fallback_records=fallback_records,
                                                 context={**ctx, "stage": "cv_matched", "family": family, "lambda": lam},
                                                 x0=prev, warm=(prev is not None))
                        val_loss = _shared_val_loss(fit, va, key_design, yva, K)
                    vals[idx] = val_loss
                    prev = fit
                total_arr += vals
    # Selection: total validation NLL minimization with frozen candidate order/tie rules.
    sel: dict[str, Any] = {}
    idxA = int(np.argmin(total_A)); sel["A"] = {"lambda": float(lambdas[idxA]), "index": idxA, "val_nll": float(total_A[idxA])}
    idxB = int(np.argmin(total_B)); sel["B"] = {"lambda": float(lambdas[idxB]), "index": idxB, "val_nll": float(total_B[idxB])}
    idxU1 = int(np.argmin(total_U1)); sel["U1"] = {"lambda": float(lambdas[idxU1]), "index": idxU1, "val_nll": float(total_U1[idxU1])}
    idxU2 = int(np.argmin(total_U2)); sel["U2"] = {"lambda": float(lambdas[idxU2]), "index": idxU2, "val_nll": float(total_U2[idxU2])}
    idxE1 = int(np.argmin(total_E1)); sel["E1"] = {"lambda": float(lambdas[idxE1]), "index": idxE1, "rank": 1, "val_nll": float(total_E1[idxE1])}
    idxE4 = int(np.argmin(total_E4)); sel["E4"] = {"lambda": float(lambdas[idxE4]), "index": idxE4, "rank": 4, "val_nll": float(total_E4[idxE4])}
    # C matrix total: finite rows/cols plus inf column = A total
    total_C_matrix = np.zeros((n_lam, n_lam + 1))
    total_C_matrix[:, :n_lam] = total_C_finite
    total_C_matrix[:, n_lam] = total_A
    c_best_flat = int(np.argmin(total_C_matrix))
    c_ia, c_ii = np.unravel_index(c_best_flat, total_C_matrix.shape)
    sel["C"] = {"lambda_add": float(lambdas[c_ia]), "lambda_int": (math.inf if c_ii == n_lam else float(lambdas[c_ii])),
                "index_add": int(c_ia), "index_int": int(c_ii), "val_nll": float(total_C_matrix[c_ia, c_ii]),
                "is_infinity_fallback": bool(c_ii == n_lam), "is_diagonal_equal_penalty": bool((c_ii < n_lam) and (c_ia == c_ii))}
    total_D_matrix = total_C_matrix[:, :n_lam]
    d_best_flat = int(np.argmin(total_D_matrix))
    d_ia, d_ii = np.unravel_index(d_best_flat, total_D_matrix.shape)
    sel["D"] = {"lambda_add": float(lambdas[d_ia]), "lambda_int": float(lambdas[d_ii]), "index_add": int(d_ia),
                "index_int": int(d_ii), "val_nll": float(total_D_matrix[d_ia, d_ii]),
                "is_diagonal_equal_penalty": bool(d_ia == d_ii)}
    # F selection between A and B (union pool; tie chooses A per frozen order A then B).
    if float(total_A[idxA]) <= float(total_B[idxB]):
        sel["F"] = {"family": "A", "lambda": float(lambdas[idxA]), "val_nll": float(total_A[idxA]), "lambda_B_unused": None}
    else:
        sel["F"] = {"family": "B", "lambda": float(lambdas[idxB]), "val_nll": float(total_B[idxB])}
    if include_matched_search:
        idxMA = int(np.argmin(total_M_A)); idxMB = int(np.argmin(total_M_B))
        # F_matched searches union A36 union B36 = 72 candidates (same total as C72); tie prefers A.
        if float(total_M_A[idxMA]) <= float(total_M_B[idxMB]):
            sel["F_matched"] = {"family": "A", "lambda": float(matched_lams[idxMA]), "val_nll": float(total_M_A[idxMA]),
                                "candidate_count": len(matched_lams) * 2}
        else:
            sel["F_matched"] = {"family": "B", "lambda": float(matched_lams[idxMB]), "val_nll": float(total_M_B[idxMB]),
                                "candidate_count": len(matched_lams) * 2}
        sel["A_matched"] = {"lambda": float(matched_lams[idxMA]), "index": idxMA, "val_nll": float(total_M_A[idxMA]),
                            "candidate_count": len(matched_lams)}
        sel["B_matched"] = {"lambda": float(matched_lams[idxMB]), "index": idxMB, "val_nll": float(total_M_B[idxMB]),
                            "candidate_count": len(matched_lams)}
        sel["matched_grid_size_per_family"] = len(matched_lams)
    # Outer refits + held-out evaluation on outer training pairs / official test evaluation pairs.
    XAtr = outer["train"]["XA"]; XBtr = outer["train"]["XB"]; Xinttr = outer["train"]["Xint"]
    Z1tr = outer["train"]["Z1"]; Z2tr = outer["train"]["Z2"]
    XAev = outer["eval"]["XA"]; XBev = outer["eval"]["XB"]
    Z1ev = outer["eval"]["Z1"]; Z2ev = outer["eval"]["Z2"]
    y_outer = np.asarray(y_outer, dtype=np.int64); y_eval = np.asarray(y_eval, dtype=np.int64)
    ctx_out = {**base_context, "stage": "outer_refit"}
    shared_cache: dict[tuple[str, float], dict[str, Any]] = {}
    sep_cache: dict[tuple[float, float], dict[str, Any]] = {}
    rank_cache: dict[tuple[int, float], dict[str, Any]] = {}
    def get_shared(design_key: str, lam: float, fam: str) -> dict[str, Any]:
        k = (design_key, float(lam))
        if k not in shared_cache:
            Xtr = XAtr if design_key == "XA" else XBtr
            fit = m.fit_shared_model(Xtr, y_outer, lam, K, stats=stats, fallback_records=fallback_records,
                                     context={**ctx_out, "family": fam, "lambda": float(lam)})
            shared_cache[k] = fit
        return shared_cache[k]
    def get_sep(la: float, li: float, fam: str) -> dict[str, Any]:
        k = (float(la), float(li))
        if k not in sep_cache:
            if math.isinf(float(li)):
                fit = get_shared("XA", la, fam + "_inf_wrap")
            elif abs(float(la) - float(li)) == 0.0:
                fit = get_shared("XB", la, fam + "_diag_wrap")
            else:
                fit = m.fit_separate_model(XAtr, Xinttr, y_outer, la, li, K, stats=stats,
                                           fallback_records=fallback_records,
                                           context={**ctx_out, "family": fam, "lambda_add": float(la), "lambda_int": float(li)})
            sep_cache[k] = fit
        return sep_cache[k]
    def eval_fit_input(fit: dict[str, Any], design_type: str) -> dict[str, Any]:
        if fit["kind"] == "shared":
            key = {"XA": "XA", "XB": "XB", "Z1": "Z1", "Z2": "Z2"}[design_type]
            if design_type in ("XA", "XB"):
                eta = m.predict_eta(fit, X=outer["eval"][key])
            else:
                eta = m.predict_eta(fit, X=Z1ev if key == "Z1" else Z2ev)
            return {"eta": eta}
        if fit["kind"] == "separate":
            return {"eta": m.predict_eta(fit, XB=XBev)}
        if fit["kind"] == "rank":
            return {"eta": m.predict_eta(fit, Z1=Z1ev, Z2=Z2ev)}
        raise ValueError(fit["kind"])
    def record(model_name: str, fit: dict[str, Any], design_type: str, selected_info: dict[str, Any],
               *, u_model: bool = False, effective_df_val: float | None = None) -> dict[str, Any]:
        pred = eval_fit_input(fit, design_type)
        eta = pred["eta"]
        nll_obs = m.nll_obs_from_eta(eta, y_eval, K)
        probs = m.probs_from_eta(eta, K)
        met = c.summary_metrics(nll_obs, y_eval, probs)
        if u_model and fit["kind"] == "shared":
            coef = np.asarray(fit["coef_add"], dtype=np.float64)
            norms = {"additive_l2_norm": float(np.linalg.norm(coef)), "interaction_l2_norm": 0.0,
                     "shared_l2_norm": float(np.linalg.norm(coef))}
        else:
            norms = m.coefficient_norms(fit, d)
        rec = {
            "model": model_name, "task": task, "dim": int(d), "budget": int(budget),
            **{k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in met.items()},
            "additive_l2_norm": norms["additive_l2_norm"], "interaction_l2_norm": norms["interaction_l2_norm"],
            "parameter_count": int(m.parameter_count(fit, d)),
            "selected": selected_info,
            "solver_used": fit.get("solver_used", "unknown"),
            "fallback_single_class": bool(fit.get("fallback_single_class", False)),
            "effective_df": (float(effective_df_val) if effective_df_val is not None else None),
        }
        return rec
    # Outer fits/eval for each family.
    results: dict[str, Any] = {}
    # U1/U2
    for name, key_Z, ztr, zev in (("U1", "Z1", Z1tr, Z1ev), ("U2", "Z2", Z2tr, Z2ev)):
        lam = sel[name]["lambda"]
        fit = m.fit_shared_model(ztr, y_outer, lam, K, stats=stats, fallback_records=fallback_records,
                                 context={**ctx_out, "family": name, "lambda": lam})
        edf = m.binary_effective_df(fit, X=ztr, lam_add=lam, d=d) if K == 2 else None
        results[name] = record(name, fit, key_Z, sel[name], u_model=True, effective_df_val=edf)
    # A
    lamA = sel["A"]["lambda"]; fitA = get_shared("XA", lamA, "A")
    edfA = m.binary_effective_df(fitA, X=XAtr, lam_add=lamA, d=d) if K == 2 else None
    results["A"] = record("A", fitA, "XA", sel["A"], effective_df_val=edfA)
    # B
    lamB = sel["B"]["lambda"]; fitB = get_shared("XB", lamB, "B")
    edfB = m.binary_effective_df(fitB, X=XBtr, lam_add=lamB, d=d) if K == 2 else None
    results["B"] = record("B", fitB, "XB", sel["B"], effective_df_val=edfB)
    # C
    laC, liC = sel["C"]["lambda_add"], sel["C"]["lambda_int"]
    fitC = get_sep(laC, liC, "C")
    if fitC["kind"] == "shared":
        design_C = "XA" if math.isinf(liC) else "XB"
        edfC = m.binary_effective_df(fitC, X=(XAtr if math.isinf(liC) else XBtr), lam_add=laC, d=d) if K == 2 else None
    else:
        design_C = "XB"; edfC = m.binary_effective_df(fitC, XB=XBtr, d=d, lam_add=laC, lam_int=liC) if K == 2 else None
    results["C"] = record("C", fitC, design_C, sel["C"], effective_df_val=edfC)
    # D
    laD, liD = sel["D"]["lambda_add"], sel["D"]["lambda_int"]
    fitD = get_sep(laD, liD, "D")
    if fitD["kind"] == "shared":
        design_D = "XB"; edfD = m.binary_effective_df(fitD, X=XBtr, lam_add=laD, d=d) if K == 2 else None
    else:
        design_D = "XB"; edfD = m.binary_effective_df(fitD, XB=XBtr, d=d, lam_add=laD, lam_int=liD) if K == 2 else None
    results["D"] = record("D", fitD, design_D, sel["D"], effective_df_val=edfD)
    # E1/E4
    for name, r in (("E1", 1), ("E4", 4)):
        lam = sel[name]["lambda"]
        init_B = get_shared("XB", lam, f"{name}_initB")
        rseed = _seed_code(int(base_context["generation_seed"]), 9200, d, budget, r, int(sel[name]["index"]))
        fitE = m.fit_rank_model(Z1tr, Z2tr, y_outer, lam, K, int(r), init_B, seed=rseed, stats=stats,
                                fallback_records=fallback_records,
                                context={**ctx_out, "family": name, "lambda": lam, "rank": r, "record_rank_init": True})
        results[name] = record(name, fitE, "rank", sel[name], effective_df_val=None)
    # F reuses A or B selected model
    if sel["F"]["family"] == "A":
        results["F"] = record("F", fitA, "XA", sel["F"], effective_df_val=edfA)
    else:
        results["F"] = record("F", fitB, "XB", sel["F"], effective_df_val=edfB)
    # Matched-search sensitivity outer refits/eval
    if include_matched_search:
        for name in ("A_matched", "B_matched"):
            design_type = "XA" if name == "A_matched" else "XB"
            lam = sel[name]["lambda"]
            fitm = get_shared(design_type, lam, name)
            sel_info = dict(sel[name]); sel_info["matched"] = True
            edfm = m.binary_effective_df(fitm, X=(XAtr if design_type == "XA" else XBtr), lam_add=lam, d=d) if K == 2 else None
            results[name] = record(name, fitm, design_type, sel_info, u_model=False, effective_df_val=edfm)
        selFm = sel["F_matched"]; design_type = "XA" if selFm["family"] == "A" else "XB"
        fitFm = get_shared(design_type, selFm["lambda"], "F_matched")
        selFm2 = dict(selFm); selFm2["matched"] = True
        edfFm = m.binary_effective_df(fitFm, X=(XAtr if design_type == "XA" else XBtr), lam_add=selFm["lambda"], d=d) if K == 2 else None
        results["F_matched"] = record("F_matched", fitFm, design_type, selFm2, effective_df_val=edfFm)
    timing = (time.process_time_ns() - t_phase) / 1e9
    return {"models": results, "selection": sel, "condition_cpu_s": float(timing),
            "selected_cv_totals": {"A": total_A, "B": total_B, "U1": total_U1, "U2": total_U2,
                                   "E1": total_E1, "E4": total_E4, "C_matrix": total_C_matrix,
                                   "A_matched": total_M_A if include_matched_search else None,
                                   "B_matched": total_M_B if include_matched_search else None}}
