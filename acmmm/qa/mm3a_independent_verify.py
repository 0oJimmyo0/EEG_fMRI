"""Independent NumPy replay of MM-3A frozen geometry and retrieval metrics."""

from __future__ import annotations

import numpy as np

from .run_mm3a_diagnostics import EEG_D1, EEG_D3, FMRI_D1, FMRI_D3, METHODS, ROLES, SCENARIOS


def _cka_reference(x: np.ndarray, y: np.ndarray) -> float:
    x = np.array(x, dtype=np.float64, copy=True)
    y = np.array(y, dtype=np.float64, copy=True)
    x -= np.mean(x, axis=0, keepdims=True)
    y -= np.mean(y, axis=0, keepdims=True)
    xy = x.T @ y
    xx = x.T @ x
    yy = y.T @ y
    return float(np.einsum("ij,ij->", xy, xy) / (np.linalg.norm(xx) * np.linalg.norm(yy)))


def _rank_rr(scores: np.ndarray) -> tuple[float, ...]:
    ranks = []
    for index, row in enumerate(np.asarray(scores, dtype=np.float64)):
        positive = row[index]
        larger = np.count_nonzero(row > positive)
        equal = np.count_nonzero(row == positive)
        ranks.append(1.0 / (1.0 + larger + (equal - 1) / 2.0))
    return tuple(float(x) for x in ranks)


def _summary(scores_xy: np.ndarray, scores_yx: np.ndarray) -> dict[str, object]:
    xy, yx = _rank_rr(scores_xy), _rank_rr(scores_yx)
    mxy, myx = float(np.mean(xy)), float(np.mean(yx))
    return {
        "query_to_gallery_mrr": mxy,
        "gallery_to_query_mrr": myx,
        "bidirectional_mrr": (mxy + myx) / 2,
        "query_to_gallery_reciprocal_ranks": xy,
        "gallery_to_query_reciprocal_ranks": yx,
    }


def _standardize(train: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(train, axis=0)
    scale = np.std(train, axis=0, ddof=0)
    mask = np.isfinite(scale) & (scale > 0)
    if not np.any(mask):
        raise ValueError("reference standardizer found no variable training columns")
    return (train[:, mask] - mean[mask]) / scale[mask], (values[:, mask] - mean[mask]) / scale[mask]


def _unit_scores(q: np.ndarray, g: np.ndarray) -> np.ndarray:
    qn, gn = np.linalg.norm(q, axis=1), np.linalg.norm(g, axis=1)
    if np.any(qn == 0) or np.any(gn == 0):
        raise ValueError("reference cosine score encountered a zero vector")
    return (q @ g.T) / qn[:, None] / gn[None, :]


def _ridge_reference(x: np.ndarray, y: np.ndarray, *, rank4: bool = False) -> np.ndarray:
    weights = x.T @ np.linalg.solve(x @ x.T + np.eye(x.shape[0]), y)
    if rank4:
        u, singular, vh = np.linalg.svd(weights, full_matrices=False)
        n = min(4, singular.size)
        weights = (u[:, :n] * singular[:n]) @ vh[:n]
    return weights


def _cca_reference(x: np.ndarray, y: np.ndarray, x_eval: np.ndarray, y_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = x.shape[0]
    cx, cy, cxy = x.T @ x / (n - 1), y.T @ y / (n - 1), x.T @ y / (n - 1)

    def inverse_root(cov: np.ndarray) -> np.ndarray:
        reg = 0.1 * np.trace(cov) / cov.shape[0]
        val, vec = np.linalg.eigh(cov + reg * np.eye(cov.shape[0]))
        return (vec * (1.0 / np.sqrt(val))) @ vec.T

    wx, wy = inverse_root(cx), inverse_root(cy)
    u, _, vh = np.linalg.svd(wx @ cxy @ wy, full_matrices=False)
    rank = min(4, n - 1, x.shape[1], y.shape[1])
    px, py = wx @ u[:, :rank], wy @ vh[:rank].T
    return _unit_scores(x_eval @ px, y_eval @ py), _unit_scores(y_eval @ py, x_eval @ px)


def _alignment_reference(method: str, x_train: np.ndarray, y_train: np.ndarray,
                         x_eval: np.ndarray, y_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xtr, xev = _standardize(x_train, x_eval)
    ytr, yev = _standardize(y_train, y_eval)
    if method == "regularized_cca_4d":
        return _cca_reference(xtr, ytr, xev, yev)
    rank4 = method == "reduced_rank_ridge_rank4"
    if method not in METHODS:
        raise ValueError("unknown frozen alignment method")
    bxy, byx = _ridge_reference(xtr, ytr, rank4=rank4), _ridge_reference(ytr, xtr, rank4=rank4)
    return _unit_scores(xev @ bxy, yev), _unit_scores(yev @ byx, xev)


def _assert_float(actual: float, expected: float, atol: float) -> float:
    difference = abs(float(actual) - float(expected))
    if not np.isfinite(difference) or difference > atol:
        raise AssertionError(f"metric differs from independent NumPy reference by {difference}")
    return difference


def verify_diagnostics(cache: dict[str, np.ndarray], result: dict[str, object], *, atol: float = 1e-9) -> dict[str, object]:
    """Recompute every reported CKA, cyclic null and D2/D3 MRR independently."""
    checks = 0
    max_difference = 0.0
    geom = result["d1_geometry"]
    for role in ROLES:
        prefix = role.lower().replace("-", "")
        for scenario in SCENARIOS:
            for eeg in EEG_D1:
                x = cache[f"{prefix}_{scenario}_{eeg}"]
                for fmri in FMRI_D1:
                    y = cache[f"{prefix}_{fmri}"]
                    record = geom[f"{role}/{scenario}/{eeg}/{fmri}"]
                    observed = _cka_reference(x, y)
                    max_difference = max(max_difference, _assert_float(record["linear_cka"], observed, atol))
                    null = np.array([_cka_reference(x, np.roll(y, shift, axis=0)) for shift in range(1, len(y))])
                    for name, expected in (("cyclic_shift_null_mean", null.mean()),
                                           ("cyclic_shift_null_median", np.median(null)),
                                           ("cyclic_shift_null_min", null.min()),
                                           ("cyclic_shift_null_max", null.max()),
                                           ("observed_minus_shift_null_mean", observed - null.mean())):
                        max_difference = max(max_difference, _assert_float(record[name], expected, atol))
                        checks += 1
                    if record["cyclic_shift_null_count"] != len(null) or bool(record["observed_exceeds_all_cyclic_shifts"]) != bool(observed > null.max()):
                        raise AssertionError("cyclic-shift count or ordering flag differs from independent replay")
                    checks += 2

    for row in result["d3_conventional_alignment"]:
        fp = row["fit_role"].lower().replace("-", "")
        ep = row["evaluation_role"].lower().replace("-", "")
        scenario, eeg, fmri = row["scenario"], row["eeg_feature"], row["fmri_feature"]
        scorer = METHODS[row["method"]]
        scores = _alignment_reference(
            row["method"], cache[f"{fp}_{scenario}_{eeg}"], cache[f"{fp}_{fmri}"],
            cache[f"{ep}_{scenario}_{eeg}"], cache[f"{ep}_{fmri}"],
        )
        expected = _summary(*scores)
        for name in ("query_to_gallery_mrr", "gallery_to_query_mrr", "bidirectional_mrr"):
            max_difference = max(max_difference, _assert_float(row[name], expected[name], atol))
            checks += 1
        for name in ("query_to_gallery_reciprocal_ranks", "gallery_to_query_reciprocal_ranks"):
            if not np.allclose(row[name], expected[name], rtol=0.0, atol=atol):
                raise AssertionError("per-query reciprocal ranks differ from independent NumPy replay")
            checks += len(expected[name])

    for row in result["d2_ridge_view_comparison"]:
        fp = row["fit_role"].lower().replace("-", "")
        ep = row["evaluation_role"].lower().replace("-", "")
        scenario, view, fmri = row["scenario"], row["eeg_view"], row["fmri_feature"]
        eeg = f"CBraMod_pretrained_{view}"
        scores = _alignment_reference(
            "ridge_alpha1", cache[f"{fp}_{scenario}_{eeg}"], cache[f"{fp}_{fmri}"],
            cache[f"{ep}_{scenario}_{eeg}"], cache[f"{ep}_{fmri}"],
        )
        expected = _summary(*scores)
        for name in ("query_to_gallery_mrr", "gallery_to_query_mrr", "bidirectional_mrr"):
            max_difference = max(max_difference, _assert_float(row[name], expected[name], atol))
            checks += 1
        for name in ("query_to_gallery_reciprocal_ranks", "gallery_to_query_reciprocal_ranks"):
            if not np.allclose(row[name], expected[name], rtol=0.0, atol=atol):
                raise AssertionError("D2 per-query reciprocal ranks differ from independent replay")
            checks += len(expected[name])
    return {"status": "PASS_INDEPENDENT_NUMERICAL_REPLAY", "numeric_check_count": checks,
            "maximum_absolute_difference": max_difference, "population_inference": False}
