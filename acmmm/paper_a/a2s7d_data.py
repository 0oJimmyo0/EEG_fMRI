"""A2-S7D source-disjoint CoMM cached-feature loader with nested pair budgets.

Preserves:
  - Ten historical generation seeds (42..9042).
  - Exact official train/test combo split (800/200, overlap 0).
  - Exact historical source-combo-disjoint 3-fold inner CV partition.
  - Exact historical A2-S4/A2-S7C-R2 pair pools as prefixes [:256] and [:1024].
  - Strictly nested extension from 1024 to 4096 sampled uniformly without
    replacement from remaining official unbiased equal-shape allowed pairs.
  - Modality-matched training-only PCA for d32 (Z2_val uses Z2 PCA basis, NOT Z1).
  - Zero-PCA raw 512-d cached ResNet-18 pooled features as representation sensitivity.
  - Attributes returned separately from model input arrays to prevent oracle leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from acmmm.paper_a import a2s7d_common as c


def a2s4_seed_code(*parts: int) -> int:
    seq = [0xA2, 0x54] + [int(p) for p in parts]
    return int(np.random.SeedSequence(seq).generate_state(1)[0])


def synergy_permutation(seed: int) -> np.ndarray:
    """Official cached-compatible CoMM synergy permutation (texture -> color)."""
    return np.random.default_rng(int(seed)).permutation(c.N_ATTR_CLASSES).astype(np.int64)


def synergy_labels(texture: np.ndarray, color: np.ndarray,
                   pairs: np.ndarray, perm: np.ndarray) -> np.ndarray:
    t = texture[pairs[:, 0]]
    col = color[pairs[:, 1]]
    return (col == perm[t]).astype(np.int64)


def allowed_share_pairs(shape: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """Ordered pairs (i, j) with equal shared shape, sorted row-major."""
    shape = np.asarray(shape, dtype=np.int64)
    if rows is not None:
        idx = np.asarray(rows, dtype=np.int64)
        a = shape[idx]
        local = np.argwhere(a[:, None] == a[None, :])
        return idx[local].astype(np.int64)
    return np.argwhere(shape[:, None] == shape[None, :]).astype(np.int64)


def make_source_combo_folds_from_arrays(
    shape: np.ndarray, texture: np.ndarray, color: np.ndarray, seed: int, n_folds: int = 3
) -> np.ndarray:
    """Exact replica of a2s4_trifeatures.make_source_combo_folds using cached arrays."""
    combos_list = list(zip(shape.tolist(), texture.tolist(), color.tolist()))
    combos = sorted(set(combos_list))
    rng = np.random.default_rng(int(seed) * 1009 + 17)
    fold_of_combo: dict[tuple[int, int, int], int] = {}
    for shape_idx in range(c.N_ATTR_CLASSES):
        sc = [cb for cb in combos if cb[0] == shape_idx]
        perm = rng.permutation(len(sc))
        for pos, pi in enumerate(perm):
            fold_of_combo[sc[int(pi)]] = int(pos % n_folds)
    return np.asarray([fold_of_combo[cb] for cb in combos_list], dtype=np.int64)


def _sample_nested_pool(
    allowed: np.ndarray, hist_n: int, max_n: int, hist_seed_parts: tuple[int, ...],
    ext_seed_parts: tuple[int, ...], gen_seed: int,
) -> np.ndarray:
    """Sample exact historical prefix [:hist_n], then extend without replacement to max_n."""
    n_allowed = int(allowed.shape[0])
    if n_allowed < max_n:
        raise RuntimeError(f"allowed pairs {n_allowed} < requested max_n {max_n}")
    rng_hist = np.random.default_rng(a2s4_seed_code(gen_seed, 7100, *hist_seed_parts))
    idx_hist = rng_hist.choice(n_allowed, size=int(hist_n), replace=False).astype(np.int64)
    if max_n <= hist_n:
        return allowed[idx_hist[:max_n]].astype(np.int64)
    used = np.zeros(n_allowed, dtype=bool)
    used[idx_hist] = True
    rem = np.flatnonzero(~used)
    rng_ext = np.random.default_rng(c.seed_code(gen_seed, 9200, *ext_seed_parts))
    idx_ext = rng_ext.choice(rem, size=int(max_n - hist_n), replace=False).astype(np.int64)
    idx_all = np.concatenate([idx_hist, idx_ext], axis=0)
    return allowed[idx_all].astype(np.int64)


def fit_pca_pair_features(
    train_features: np.ndarray, test_features: np.ndarray,
    train_pairs: np.ndarray, dim: int, *, need_test: bool = True,
) -> dict[str, Any]:
    """Modality-matched PCA fit strictly on unique source images in train_pairs."""
    rows1 = np.unique(train_pairs[:, 0])
    rows2 = np.unique(train_pairs[:, 1])
    pca1 = PCA(n_components=int(dim), svd_solver="full")
    pca2 = PCA(n_components=int(dim), svd_solver="full")
    pca1.fit(np.asarray(train_features[rows1], dtype=np.float64))
    pca2.fit(np.asarray(train_features[rows2], dtype=np.float64))
    out: dict[str, Any] = {
        "Z1_train_all": pca1.transform(np.asarray(train_features, dtype=np.float64)),
        "Z2_train_all": pca2.transform(np.asarray(train_features, dtype=np.float64)),
        "pca1_components": pca1.components_.copy(),
        "pca2_components": pca2.components_.copy(),
        "pca1_mean": pca1.mean_.copy(),
        "pca2_mean": pca2.mean_.copy(),
        "n_unique_m1": int(rows1.size),
        "n_unique_m2": int(rows2.size),
    }
    if need_test:
        out["Z1_test_all"] = pca1.transform(np.asarray(test_features, dtype=np.float64))
        out["Z2_test_all"] = pca2.transform(np.asarray(test_features, dtype=np.float64))
    return out


class SeedBundle:
    """Cached CoMM features, source-disjoint folds, and nested pair pools for one seed."""

    def __init__(self, seed: int, max_budget: int = 4096, source_stage: Path | None = None):
        self.seed = int(seed)
        self.max_budget = int(max_budget)
        stage = Path(source_stage) if source_stage is not None else c.SOURCE_A2S4_STAGE
        self.feature_path = stage / "features" / f"seed{self.seed}" / "resnet18_imagenet1k_v1_pooled_features.npz"
        z = np.load(self.feature_path, allow_pickle=False)
        self.train_features = z["train_features"].astype(np.float64)
        self.test_features = z["test_features"].astype(np.float64)
        self.train_shape = z["train_shape"].astype(np.int64)
        self.train_texture = z["train_texture"].astype(np.int64)
        self.train_color = z["train_color"].astype(np.int64)
        self.test_shape = z["test_shape"].astype(np.int64)
        self.test_texture = z["test_texture"].astype(np.int64)
        self.test_color = z["test_color"].astype(np.int64)
        self.train_filenames = z["train_filenames"]
        self.test_filenames = z["test_filenames"]
        self.train_manifest_sha = str(z["train_manifest_sha"])
        self.test_manifest_sha = str(z["test_manifest_sha"])
        self.perm = synergy_permutation(self.seed)

        self.fold_of_image = make_source_combo_folds_from_arrays(
            self.train_shape, self.train_texture, self.train_color, self.seed, c.CV_FOLDS
        )
        self.fold_image_rows = {
            f: np.where(self.fold_of_image == f)[0].astype(np.int64) for f in range(c.CV_FOLDS)
        }
        self.fold_not_rows = {
            f: np.where(self.fold_of_image != f)[0].astype(np.int64) for f in range(c.CV_FOLDS)
        }

        # Outer eval: all unbiased allowed equal-shape pairs on official test images
        self.eval_pairs = allowed_share_pairs(self.test_shape)
        self.y_eval = synergy_labels(self.test_texture, self.test_color, self.eval_pairs, self.perm)

        # Outer train: historical 1024 prefix + nested extension to max_budget
        all_tr_allowed = allowed_share_pairs(self.train_shape)
        self.n_train_allowed = int(all_tr_allowed.shape[0])
        self.outer_pairs = _sample_nested_pool(
            all_tr_allowed, 1024, self.max_budget, (1,), (1,), self.seed
        )
        self.y_outer = synergy_labels(self.train_texture, self.train_color, self.outer_pairs, self.perm)

        # Inner folds: historical 1024 prefix + nested extension to max_budget
        self.fold_train_pairs: dict[int, np.ndarray] = {}
        self.fold_val_pairs: dict[int, np.ndarray] = {}
        self.y_fold_train: dict[int, np.ndarray] = {}
        self.y_fold_val: dict[int, np.ndarray] = {}
        self.n_fold_train_allowed: dict[int, int] = {}
        self.n_fold_val_allowed: dict[int, int] = {}
        for f in range(c.CV_FOLDS):
            tr_allowed = allowed_share_pairs(self.train_shape, self.fold_not_rows[f])
            va_allowed = allowed_share_pairs(self.train_shape, self.fold_image_rows[f])
            self.n_fold_train_allowed[f] = int(tr_allowed.shape[0])
            self.n_fold_val_allowed[f] = int(va_allowed.shape[0])
            p_tr = _sample_nested_pool(tr_allowed, 1024, self.max_budget, (2, f), (2, f), self.seed)
            rng_va = np.random.default_rng(a2s4_seed_code(self.seed, 7100, 3, f))
            idx_va = rng_va.choice(va_allowed.shape[0], size=c.VAL_PAIRS_PER_FOLD, replace=False)
            p_va = va_allowed[idx_va].astype(np.int64)
            self.fold_train_pairs[f] = p_tr
            self.fold_val_pairs[f] = p_va
            self.y_fold_train[f] = synergy_labels(self.train_texture, self.train_color, p_tr, self.perm)
            self.y_fold_val[f] = synergy_labels(self.train_texture, self.train_color, p_va, self.perm)

        self.assert_source_disjoint()

    def assert_source_disjoint(self) -> None:
        tr_c = set(zip(self.train_shape.tolist(), self.train_texture.tolist(), self.train_color.tolist()))
        te_c = set(zip(self.test_shape.tolist(), self.test_texture.tolist(), self.test_color.tolist()))
        if tr_c & te_c:
            raise RuntimeError(f"seed {self.seed}: train/test combo overlap {len(tr_c & te_c)}")
        if len(tr_c) != 800 or len(te_c) != 200:
            raise RuntimeError(f"seed {self.seed}: unexpected combo counts {len(tr_c)}/{len(te_c)}")
        for f in range(c.CV_FOLDS):
            tr_r = set(self.fold_not_rows[f].tolist())
            va_r = set(self.fold_image_rows[f].tolist())
            if tr_r & va_r:
                raise RuntimeError(f"seed {self.seed} fold {f}: source image overlap")
            if not set(self.fold_train_pairs[f].ravel().tolist()).issubset(tr_r):
                raise RuntimeError(f"seed {self.seed} fold {f}: train pair leaks val image")
            if not set(self.fold_val_pairs[f].ravel().tolist()).issubset(va_r):
                raise RuntimeError(f"seed {self.seed} fold {f}: val pair leaks train image")

    def prepare_space(self, space: str, budget: int) -> dict[str, Any]:
        """Return modality-matched feature matrices for one (space, budget).

        Does NOT expose synergy permutation or attributes.
        """
        n = int(budget)
        if n > self.max_budget:
            raise ValueError(f"budget {n} > max_budget {self.max_budget}")
        p_out = self.outer_pairs[:n]
        p_ev = self.eval_pairs
        if space == "d32":
            po = fit_pca_pair_features(
                self.train_features, self.test_features, p_out, c.PRIMARY_DIM, need_test=True
            )
            Z1_tr = po["Z1_train_all"][p_out[:, 0]]
            Z2_tr = po["Z2_train_all"][p_out[:, 1]]
            Z1_ev = po["Z1_test_all"][p_ev[:, 0]]
            Z2_ev = po["Z2_test_all"][p_ev[:, 1]]
            inner = []
            for f in range(c.CV_FOLDS):
                p_tr = self.fold_train_pairs[f][:n]
                p_va = self.fold_val_pairs[f]
                pf = fit_pca_pair_features(
                    self.train_features, self.test_features, p_tr, c.PRIMARY_DIM, need_test=False
                )
                inner.append({
                    "fold": f,
                    "Z1_train": pf["Z1_train_all"][p_tr[:, 0]],
                    "Z2_train": pf["Z2_train_all"][p_tr[:, 1]],
                    "Z1_val": pf["Z1_train_all"][p_va[:, 0]],
                    "Z2_val": pf["Z2_train_all"][p_va[:, 1]],  # corrected Z2 basis!
                    "y_train": self.y_fold_train[f][:n],
                    "y_val": self.y_fold_val[f],
                    "pca_sha1": c.arr_sha(pf["pca1_components"]),
                    "pca_sha2": c.arr_sha(pf["pca2_components"]),
                    "n_unique_m1": pf["n_unique_m1"],
                    "n_unique_m2": pf["n_unique_m2"],
                })
            outer_meta = {
                "pca_sha1": c.arr_sha(po["pca1_components"]),
                "pca_sha2": c.arr_sha(po["pca2_components"]),
                "n_unique_m1": po["n_unique_m1"],
                "n_unique_m2": po["n_unique_m2"],
            }
            dim = c.PRIMARY_DIM
        elif space == "raw":
            # Raw 512-d features: standardize per modality on training pair unique images
            # (keeps raw representation lossless / invertible with zero PCA truncation).
            rows1 = np.unique(p_out[:, 0])
            rows2 = np.unique(p_out[:, 1])
            mu1 = self.train_features[rows1].mean(axis=0)
            sd1 = np.where(self.train_features[rows1].std(axis=0) < 1e-8, 1.0, self.train_features[rows1].std(axis=0))
            mu2 = self.train_features[rows2].mean(axis=0)
            sd2 = np.where(self.train_features[rows2].std(axis=0) < 1e-8, 1.0, self.train_features[rows2].std(axis=0))
            Z1_tr = (self.train_features[p_out[:, 0]] - mu1) / sd1
            Z2_tr = (self.train_features[p_out[:, 1]] - mu2) / sd2
            Z1_ev = (self.test_features[p_ev[:, 0]] - mu1) / sd1
            Z2_ev = (self.test_features[p_ev[:, 1]] - mu2) / sd2
            inner = []
            for f in range(c.CV_FOLDS):
                p_tr = self.fold_train_pairs[f][:n]
                p_va = self.fold_val_pairs[f]
                r1 = np.unique(p_tr[:, 0]); r2 = np.unique(p_tr[:, 1])
                m1 = self.train_features[r1].mean(axis=0)
                s1 = np.where(self.train_features[r1].std(axis=0) < 1e-8, 1.0, self.train_features[r1].std(axis=0))
                m2 = self.train_features[r2].mean(axis=0)
                s2 = np.where(self.train_features[r2].std(axis=0) < 1e-8, 1.0, self.train_features[r2].std(axis=0))
                inner.append({
                    "fold": f,
                    "Z1_train": (self.train_features[p_tr[:, 0]] - m1) / s1,
                    "Z2_train": (self.train_features[p_tr[:, 1]] - m2) / s2,
                    "Z1_val": (self.train_features[p_va[:, 0]] - m1) / s1,
                    "Z2_val": (self.train_features[p_va[:, 1]] - m2) / s2,
                    "y_train": self.y_fold_train[f][:n],
                    "y_val": self.y_fold_val[f],
                    "n_unique_m1": int(r1.size),
                    "n_unique_m2": int(r2.size),
                })
            outer_meta = {
                "standardized": True,
                "n_unique_m1": int(rows1.size),
                "n_unique_m2": int(rows2.size),
            }
            dim = int(self.train_features.shape[1])
        else:
            raise ValueError(f"unknown space {space}")

        return {
            "seed": self.seed,
            "space": space,
            "dim": dim,
            "budget": n,
            "K": 2,
            "Z1_train": Z1_tr.astype(np.float64),
            "Z2_train": Z2_tr.astype(np.float64),
            "Z1_eval": Z1_ev.astype(np.float64),
            "Z2_eval": Z2_ev.astype(np.float64),
            "y_train": self.y_outer[:n].astype(np.int64),
            "y_eval": self.y_eval.astype(np.int64),
            "inner": inner,
            "outer_meta": outer_meta,
            "n_train": n,
            "n_eval": int(p_ev.shape[0]),
            "outer_pairs_sha": c.arr_sha(p_out),
            "eval_pairs_sha": c.arr_sha(p_ev),
        }
