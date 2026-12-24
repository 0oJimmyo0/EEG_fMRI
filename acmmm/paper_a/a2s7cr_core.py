"""A2-S7C-R D4 audit/correction shared utilities (production-adjacent helpers).

Exact re-implementations of the frozen A2-S5 and CoMM preprocessing maps are
verified against the historical production functions before use; they are used
only to construct corrected teacher targets and corrected student inputs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from acmmm.paper_a import a2s7cr_common as c


def s5_impute_pca_transform(Xfit: np.ndarray, dim: int):
    """Exact raw_centered_pca block transform from frozen a2s5_experiment._preprocess.

    Fit-set median imputation, full-SVD PCA to dim, then training-only population
    standard deviation standardization of PCA scores (floor 1e-8).
    """
    Xfit = np.asarray(Xfit, dtype=np.float64)
    med = np.nanmedian(np.where(np.isfinite(Xfit), Xfit, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)

    def imp(X: np.ndarray) -> np.ndarray:
        X2 = np.asarray(X, dtype=np.float64).copy()
        bad = ~np.isfinite(X2)
        if bad.any():
            cols = np.where(bad)[1]
            X2[bad] = med[cols]
        return X2

    Atr = imp(Xfit)
    pca = PCA(n_components=int(dim), svd_solver="full").fit(Atr)
    Ztr = pca.transform(Atr)
    sd = Ztr.std(axis=0, ddof=0)
    sd = np.where(sd < 1e-8, 1.0, sd)

    def transform(X: np.ndarray) -> np.ndarray:
        return pca.transform(imp(X)) / sd[None, :]

    meta = {"pca_mean": pca.mean_, "pca_components": pca.components_,
            "score_sd": sd, "median": med,
            "explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_))}
    return transform, meta


def comm_pca_transform(train_features: np.ndarray, pairs: np.ndarray, dim: int):
    """Exact fit_pca_pair_features modality-wise PCA fit on unique source images."""
    rows1 = np.unique(np.asarray(pairs)[:, 0])
    rows2 = np.unique(np.asarray(pairs)[:, 1])
    tf = np.asarray(train_features, dtype=np.float64)
    pca1 = PCA(n_components=int(dim), svd_solver="full").fit(tf[rows1])
    pca2 = PCA(n_components=int(dim), svd_solver="full").fit(tf[rows2])
    return pca1, pca2, rows1, rows2


def comm_features_from_pca(pca1: PCA, pca2: PCA, train_features: np.ndarray,
                           test_features: np.ndarray | None = None) -> dict[str, np.ndarray]:
    tf = np.asarray(train_features, dtype=np.float64)
    out = {"Z1_train_all": pca1.transform(tf), "Z2_train_all": pca2.transform(tf)}
    if test_features is not None:
        ef = np.asarray(test_features, dtype=np.float64)
        out["Z1_test_all"] = pca1.transform(ef)
        out["Z2_test_all"] = pca2.transform(ef)
    return out


def load_comm_seed_objects(seed: int, budget: int = 1024):
    """Load historical SeedData and return source pools + labels for all tasks."""
    from acmmm.paper_a import a2s4_common as c4
    from acmmm.paper_a import a2s4_pipeline as p4

    sd = p4.SeedData(int(seed), c4.STAGE_ROOT_DEFAULT, int(budget))
    return sd


def comm_seed_corrected_bundle(seed: int, dim: int = 32, budget: int = 1024,
                               sd: Any | None = None) -> dict[str, Any]:
    """Build historical and corrected coordinate views for one CoMM seed.

    Returns outer-frame teacher coordinates (correct), inner-frame historical
    coordinates (defect replication), and corrected inner student coordinates
    (inner PCA; modality-2 validation uses the modality-2 inner PCA basis).
    """
    if sd is None:
        sd = load_comm_seed_objects(int(seed), int(budget))
    p_out = sd.outer_pairs[: int(budget)]
    pca1_o, pca2_o, rows1_o, rows2_o = comm_pca_transform(sd.train_features, p_out, int(dim))
    fo = comm_features_from_pca(pca1_o, pca2_o, sd.train_features, sd.test_features)
    out = {
        "seed": int(seed), "dim": int(dim),
        "outer_teacher": {
            "Z1_train": fo["Z1_train_all"][p_out[:, 0]],
            "Z2_train": fo["Z2_train_all"][p_out[:, 1]],
            "Z1_eval": fo["Z1_test_all"][sd.eval_pairs[:, 0]],
            "Z2_eval": fo["Z2_test_all"][sd.eval_pairs[:, 1]],
        },
        "inner": [],
        "pca_unique": {"outer_m1": int(rows1_o.size), "outer_m2": int(rows2_o.size)},
    }
    for f in range(3):
        p_tr = sd.fold_train_pairs[f][: int(budget)]
        p_va = sd.fold_val_pairs[f]
        pca1_i, pca2_i, r1_i, r2_i = comm_pca_transform(sd.train_features, p_tr, int(dim))
        fi = comm_features_from_pca(pca1_i, pca2_i, sd.train_features, None)
        out["inner"].append({
            "fold": int(f),
            # historical inner-frame features (defect replication)
            "hist": {
                "Z1tr": fi["Z1_train_all"][p_tr[:, 0]], "Z2tr": fi["Z2_train_all"][p_tr[:, 1]],
                "Z1va": fi["Z1_train_all"][p_va[:, 0]],
                # historical Z2_val used modality-1 PCA basis on modality-2 indices
                "Z2va": fi["Z1_train_all"][p_va[:, 1]],
            },
            # corrected inner student features (inner PCA; fixed Z2 validation basis)
            "student": {
                "Z1tr": fi["Z1_train_all"][p_tr[:, 0]], "Z2tr": fi["Z2_train_all"][p_tr[:, 1]],
                "Z1va": fi["Z1_train_all"][p_va[:, 0]], "Z2va": fi["Z2_train_all"][p_va[:, 1]],
            },
            # outer-frame teacher coordinates for the same source observations/pairs
            "teacher_outer": {
                "Z1tr": fo["Z1_train_all"][p_tr[:, 0]], "Z2tr": fo["Z2_train_all"][p_tr[:, 1]],
                "Z1va": fo["Z1_train_all"][p_va[:, 0]], "Z2va": fo["Z2_train_all"][p_va[:, 1]],
            },
            "Z2_val_wrong_vs_right_max_abs": float(np.max(np.abs(
                fi["Z1_train_all"][p_va[:, 1]] - fi["Z2_train_all"][p_va[:, 1]]
            ))),
            "pca_unique": {"fold_m1": int(r1_i.size), "fold_m2": int(r2_i.size)},
        })
    return out


_CFG6: dict[str, Any] | None = None
_CFG7: dict[str, Any] | None = None


def load_a2s6b_teacher(task: str, dim: int, fold: int, arch: str, seed: int,
                       device, spec: dict[str, Any] | None = None, K: int | None = None):
    import torch
    from acmmm.paper_a import a2s6b_common as c6
    from acmmm.paper_a import a2s6b_models as M6

    global _CFG6
    if _CFG6 is None:
        _CFG6 = c6.read_json(c6.config_path())
    cfg = _CFG6
    d = None
    if spec is None:
        if K is None:
            d = __import__("acmmm.paper_a.a2s6b_core", fromlist=["load_task_data"]).load_task_data(task)
            K = int(d["K"])
        spec = cfg["architectures"]["architecture_specs"][f"d{int(dim)}_K{int(K)}"]
    model = M6.build_model(arch, spec, int(seed), device)
    path = c6.stage() / "models_v1/supervised" / f"{task}__d{int(dim)}__f{int(fold)}__{arch}__s{int(seed)}.pt"
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model, spec, d


def load_a2s7c_teacher(instance_id: str, arch: str, seed: int, device, K: int,
                       spec: dict[str, Any] | None = None):
    import torch
    from acmmm.paper_a import a2s7c_common as c7
    from acmmm.paper_a import a2s7c_models as M7

    global _CFG7
    if _CFG7 is None:
        _CFG7 = c7.read_json(c7.config_path())
    cfg = _CFG7
    if spec is None:
        spec = cfg["architectures"]["architecture_specs"][f"d32_K{int(K)}"]
    model = M7.build_model(arch, spec, int(seed), device)
    path = c7.stage() / "models_v1/supervised" / f"{instance_id}__{arch}__s{int(seed)}.pt"
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model, spec


def forward_centered_a2s6b(model, Z1: np.ndarray, Z2: np.ndarray, device) -> np.ndarray:
    import torch
    model.eval()
    with torch.no_grad():
        z1 = torch.as_tensor(Z1, dtype=torch.float32, device=device)
        z2 = torch.as_tensor(Z2, dtype=torch.float32, device=device)
        eta = model(z1, z2)
        eta = eta - eta.mean(dim=-1, keepdim=True)
    return eta.detach().cpu().numpy().astype(np.float64)


def forward_centered_a2s7c(model, Z1: np.ndarray, Z2: np.ndarray, device) -> np.ndarray:
    return forward_centered_a2s6b(model, Z1, Z2, device)
