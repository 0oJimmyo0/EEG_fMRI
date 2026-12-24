"""A2-S7E Gate 1: Strict total-label supervision protocol (union <= B).

Guarantees:
  - One nested, uniformly sampled, without-replacement training pair pool per seed
    up to max(B) = 8192, preserving official equal-shape eligibility and natural
    prevalence.
  - Identical pool P_B used across EVERY model family for a given (seed, B).
  - The union of EVERY pair label accessed during PCA fitting, tuning, validation,
    early stopping, and final refitting is STRICTLY <= B (zero supplementary
    validation labels!).
  - Source-combo-disjoint inner K=3 partition restricted to the unique source combos
    appearing in P_B. Crossing edges (one endpoint in fold f, one outside) are
    EXCLUDED from both inner train and inner val of fold f, and remain available for
    final outer refit on ALL B pairs.
  - Sparse-class rule (prospectively frozen): skip any inner fold with < 2 positives
    in inner train or < 2 positives in inner val. If 0 folds qualify, deterministic
    fallback to fixed middle HP.
  - Pair-only isolation: ZERO attribute labels, oracle permutation, or rule proxies
    returned to learners.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from acmmm.paper_a import a2s7e_common as c


def synergy_permutation(seed: int) -> np.ndarray:
    return np.random.default_rng(int(seed)).permutation(10).astype(np.int64)


def allowed_equal_shape_pairs(shape: np.ndarray) -> np.ndarray:
    return np.argwhere(shape[:, None] == shape[None, :]).astype(np.int64)


def make_pool_combo_folds(
    combos_of_image: list[tuple[int, int, int]], used_images: np.ndarray, seed: int, n_folds: int = 3
) -> dict[tuple[int, int, int], int]:
    """Deterministic shape-balanced partition of unique source combos in the labeled pool."""
    uniq_combos = sorted({combos_of_image[int(i)] for i in used_images})
    rng = np.random.default_rng(c.seed_code(seed, 5101))
    mp: dict[tuple[int, int, int], int] = {}
    for sh in range(10):
        sc = [u for u in uniq_combos if u[0] == sh]
        if not sc:
            continue
        perm = rng.permutation(len(sc))
        for pos, pi in enumerate(perm):
            mp[sc[int(pi)]] = int(pos % n_folds)
    return mp


def fit_modality_pca(
    train_features: np.ndarray, pair_indices: np.ndarray, dim: int = c.DIM
) -> tuple[PCA, PCA]:
    rows1 = np.unique(pair_indices[:, 0])
    rows2 = np.unique(pair_indices[:, 1])
    pca1 = PCA(n_components=int(dim), svd_solver="full").fit(train_features[rows1])
    pca2 = PCA(n_components=int(dim), svd_solver="full").fit(train_features[rows2])
    return pca1, pca2


class StrictSeedPool:
    """One strictly nested, uniformly sampled, without-replacement pool up to max(B)=8192."""

    def __init__(self, seed: int, max_budget: int = max(c.BUDGETS)):
        self.seed = int(seed)
        self.max_budget = int(max_budget)
        fpath = c.SOURCE_A2S4_STAGE / f"features/seed{self.seed}/resnet18_imagenet1k_v1_pooled_features.npz"
        z = np.load(fpath, allow_pickle=False)
        self.train_features = z["train_features"].astype(np.float64)
        self.test_features = z["test_features"].astype(np.float64)
        self.train_shape = z["train_shape"].astype(np.int64)
        self.train_texture = z["train_texture"].astype(np.int64)
        self.train_color = z["train_color"].astype(np.int64)
        self.test_shape = z["test_shape"].astype(np.int64)
        self.test_texture = z["test_texture"].astype(np.int64)
        self.test_color = z["test_color"].astype(np.int64)

        self.train_combos = list(zip(
            self.train_shape.tolist(), self.train_texture.tolist(), self.train_color.tolist()
        ))
        self.test_combos = list(zip(
            self.test_shape.tolist(), self.test_texture.tolist(), self.test_color.tolist()
        ))
        assert len(set(self.train_combos) & set(self.test_combos)) == 0, "train/test combo overlap!"

        # Private ground-truth permutation ONLY for label generation (never exposed to learners!)
        perm = synergy_permutation(self.seed)
        all_tr = allowed_equal_shape_pairs(self.train_shape)
        self.n_train_allowed = int(all_tr.shape[0])
        rng = np.random.default_rng(c.seed_code(self.seed, 1001))
        chosen = rng.choice(self.n_train_allowed, size=self.max_budget, replace=False)
        self.pool_pairs = all_tr[chosen].astype(np.int64)
        self.pool_y = (
            self.train_color[self.pool_pairs[:, 1]] == perm[self.train_texture[self.pool_pairs[:, 0]]]
        ).astype(np.int64)

        self.eval_pairs = allowed_equal_shape_pairs(self.test_shape)
        self.eval_y = (
            self.test_color[self.eval_pairs[:, 1]] == perm[self.test_texture[self.eval_pairs[:, 0]]]
        ).astype(np.int64)

        # Verify zero duplicate pairs in pool
        assert np.unique(self.pool_pairs, axis=0).shape[0] == self.max_budget

    def prepare_strict_budget(self, budget: int, dim: int = c.DIM) -> dict[str, Any]:
        """Build strictly isolated outer + inner-fold d32 features using ONLY pool[:budget].

        Union of EVERY labeled pair index accessed in inner folds + outer refit == budget.
        """
        B = int(budget)
        assert B <= self.max_budget
        p_out = self.pool_pairs[:B]
        y_out = self.pool_y[:B]
        used_imgs = np.unique(p_out.ravel())
        combo_fold = make_pool_combo_folds(self.train_combos, used_imgs, self.seed, c.INNER_FOLDS)

        # Source degrees in outer pool
        deg = Counter(p_out.ravel().tolist())
        deg_vals = np.array(list(deg.values()), dtype=np.float64)

        # Inner folds strictly inside p_out (excluding crossing edges per fold)
        f_i = np.array([combo_fold[self.train_combos[int(i)]] for i in p_out[:, 0]], dtype=np.int64)
        f_j = np.array([combo_fold[self.train_combos[int(j)]] for j in p_out[:, 1]], dtype=np.int64)

        inner_folds = []
        accessed_indices: set[int] = set()
        crossing_counts = []
        for f in range(c.INNER_FOLDS):
            in_tr = np.flatnonzero((f_i != f) & (f_j != f))
            in_va = np.flatnonzero((f_i == f) & (f_j == f))
            n_cross = int(B - in_tr.size - in_va.size)
            crossing_counts.append(n_cross)
            # Enforce exact zero overlap of source combos and images
            assert np.intersect1d(in_tr, in_va).size == 0
            tr_c = {self.train_combos[int(idx)] for idx in p_out[in_tr].ravel()}
            va_c = {self.train_combos[int(idx)] for idx in p_out[in_va].ravel()}
            assert len(tr_c & va_c) == 0, f"fold {f} combo leak!"
            n_tr_pos = int(y_out[in_tr].sum()) if in_tr.size else 0
            n_va_pos = int(y_out[in_va].sum()) if in_va.size else 0
            eligible = bool(n_tr_pos >= c.MIN_FOLD_POS and n_va_pos >= c.MIN_FOLD_POS and in_tr.size > dim and in_va.size > 0)
            accessed_indices.update(in_tr.tolist())
            accessed_indices.update(in_va.tolist())
            if eligible:
                pca1, pca2 = fit_modality_pca(self.train_features, p_out[in_tr], dim)
                inner_folds.append({
                    "fold": f,
                    "eligible": True,
                    "n_train": int(in_tr.size),
                    "n_val": int(in_va.size),
                    "n_train_pos": n_tr_pos,
                    "n_val_pos": n_va_pos,
                    "n_crossing_excluded": n_cross,
                    "Z1_train": pca1.transform(self.train_features[p_out[in_tr, 0]]).astype(np.float64),
                    "Z2_train": pca2.transform(self.train_features[p_out[in_tr, 1]]).astype(np.float64),
                    "Z1_val": pca1.transform(self.train_features[p_out[in_va, 0]]).astype(np.float64),
                    "Z2_val": pca2.transform(self.train_features[p_va_idx := p_out[in_va, 1]]).astype(np.float64),
                    "y_train": y_out[in_tr].copy(),
                    "y_val": y_out[in_va].copy(),
                    "pca_sha1": c.arr_sha(pca1.components_),
                    "pca_sha2": c.arr_sha(pca2.components_),
                })
            else:
                inner_folds.append({
                    "fold": f,
                    "eligible": False,
                    "n_train": int(in_tr.size),
                    "n_val": int(in_va.size),
                    "n_train_pos": n_tr_pos,
                    "n_val_pos": n_va_pos,
                    "n_crossing_excluded": n_cross,
                })

        # Outer refit PCA strictly on unique images appearing in p_out (all B pairs)
        assert len(accessed_indices) <= B, "strict budget violated!"
        pca1_o, pca2_o = fit_modality_pca(self.train_features, p_out, dim)
        Z1_tr = pca1_o.transform(self.train_features[p_out[:, 0]]).astype(np.float64)
        Z2_tr = pca2_o.transform(self.train_features[p_out[:, 1]]).astype(np.float64)
        Z1_ev = pca1_o.transform(self.test_features[self.eval_pairs[:, 0]]).astype(np.float64)
        Z2_ev = pca2_o.transform(self.test_features[self.eval_pairs[:, 1]]).astype(np.float64)

        # Pair-only ledger (NO attribute labels or permutation included!)
        ledger = {
            "seed": self.seed,
            "budget_B": B,
            "unique_pairs_union_all_roles": int(len(set(range(B)) | accessed_indices)),
            "unique_pairs_inner_union": int(len(accessed_indices)),
            "unique_images_total": int(used_imgs.size),
            "unique_images_m1": int(np.unique(p_out[:, 0]).size),
            "unique_images_m2": int(np.unique(p_out[:, 1]).size),
            "n_pos_outer": int(y_out.sum()),
            "prevalence_outer": float(y_out.mean()),
            "source_degree_mean": float(deg_vals.mean()),
            "source_degree_max": int(deg_vals.max()),
            "n_eligible_inner_folds": int(sum(1 for r in inner_folds if r["eligible"])),
            "crossing_edges_by_fold": crossing_counts,
            "inner_train_counts": [int(r["n_train"]) for r in inner_folds],
            "inner_val_counts": [int(r["n_val"]) for r in inner_folds],
            "inner_val_pos_counts": [int(r["n_val_pos"]) for r in inner_folds],
            "strict_budget_satisfied": bool(len(set(range(B)) | accessed_indices) <= B),
        }

        return {
            "seed": self.seed,
            "budget": B,
            "dim": int(dim),
            "Z1_train": Z1_tr,
            "Z2_train": Z2_tr,
            "Z1_eval": Z1_ev,
            "Z2_eval": Z2_ev,
            "y_train": y_out.copy(),
            "y_eval": self.eval_y.copy(),
            "inner": inner_folds,
            "ledger": ledger,
            "outer_pairs_sha": c.arr_sha(p_out),
            "eval_pairs_sha": c.arr_sha(self.eval_pairs),
            "pca_sha1": c.arr_sha(pca1_o.components_),
            "pca_sha2": c.arr_sha(pca2_o.components_),
        }
