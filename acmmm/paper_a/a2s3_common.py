"""A2-S3 shared utilities: information-preserving Gaussian nuisance extension,
additive/bilinear logistic learners, nested-data generators, CV and evaluation.

Synthetic-only; preserves A2-S1/S2 artifacts and A2-S2 negative decision.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s1_common as s1c  # noqa: E402
from acmmm.paper_a import a2s2_common as s2c  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s3")

EXPECTED_START_HEAD = "d7d2dbd40bb00c1dc84e61b7b3c9977738c952a9"
EXPECTED_SCOPE_SHA = "84b07e94e28dd6f6e15eb9441a5de5c583a8c817a42587ef197da4dde1087256"
EXPECTED_HISTORICAL_RECEIPTS = {
    "A2S1_FINAL_VERIFICATION_RECEIPT.json": "3ae400c3ad525dbfeee71b828cf1d3b35adad8972ec5e77987550cc1ef9b7637",
    "A2S2_FINAL_VERIFICATION_RECEIPT.json": "d8246f8cd7735c8118400d6afa87d42378a0bd2c3887a3da9bf2ca84e7ee5ebb",
    "A2L_FINAL_VERIFICATION_RECEIPT.json": "fbcffa5d9208a475df24245081e7df12668591575a5ff1f12eb8d9ab46b59677",
    "A2M_FINAL_VERIFICATION_RECEIPT.json": "2c44f5aeac2e99c074251762c93ad2f298e62e59010ef20aee1aeac862de5558",
    "A2H_FINAL_VERIFICATION_RECEIPT.json": "a4787be396921a5be1f84f9b535763f85fdca735fe979e096d795864831ca6c8",
}
EXPECTED_A2S1_CONFIG_SHA = "f2b1ced3fe2b4598c216ee2fb13591df17901f39c1c85461a3fdf2e93555bb48"  # pragma: no cover
EXPECTED_A2S1_MATH_SHA = "7a8a63af2ce9495aa685af368ce607f55d5a6d3c07606b8f7a306422ab1f3230"
EXPECTED_A2S2_CONFIG_SHA = "bb9048152b9d12b3a322a5e1595f1f21a058ab27b5dbee88d25561c1bbeec3c9"
EXPECTED_A2S2_PROSPECTIVE_SHA = "0bdd8176d61bbe66a840f9dbba0cbbbfc5daca72b30bfa7fb6e769aebfd0c60b"
EXPECTED_A2S2_REPLAY_SHA = "0c5e014936189fd1bdaeae16f196ec9a454aee2ec3213bfaeaa1c67caee1e1ad"

CPU_CAP_HOURS = 12.0
GPU_CAP_HOURS = 0.0
STORAGE_CAP_BYTES = 2 * 1024 ** 3
REFERENCE_TRANSFER_CAP_BYTES = 50_000_000

DIMS = (1, 4, 8, 16, 32)
N_SIZES = (64, 256, 1024)
REPS = 50
LAM_GRID = (0.1, 1.0, 10.0, 100.0)
PRIMARY_LAMBDA = 1.0
MAX_NUIS = 31
N_EVAL = 8192
CV_FOLDS = 3
DIST_NAMES = (
    "A2S1_P_primary",
    "A2S1_Q_primary",
    "IND_rho0_beta1_gamma0",
    "IND_rho0_beta1_gamma0.5",
    "IND_rho0_beta1_gamma1",
)
INTERACTION_GENERATING = ("A2S1_Q_primary", "IND_rho0_beta1_gamma0.5", "IND_rho0_beta1_gamma1")
ADDITIVE_CONTROLS = ("A2S1_P_primary", "IND_rho0_beta1_gamma0")

# Fresh seed bases disjoint from A2-S1/A2-S2 (A2-S2 max ranges end <=2,028,265,100).
DATA_SEED_BASE = 2_031_122_400
EVAL_SEED_BASE = 2_032_122_400
FOLD_SEED_BASE = 2_033_122_400
ROTATION_SEED_BASE = 2_034_122_400
PILOT_SEED_BASE = 2_035_122_400
VERIFY_SEED_BASE = 2_036_122_400

SOLVER_TOL = 1e-10
SOLVER_MAX_ITER = 5000
GRAD_VALID_TOL = 1e-4  # summed-objective gradient tolerance after sklearn mean-objective tol=1e-10
FD_GRAD_TOL = 1e-4
PARITY_OBJ_TOL = 1e-7
PARITY_PARAM_TOL = 1e-4
RISK_TOL = 1e-8


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(json_safe(obj), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    raise TypeError(f"Unsupported JSON-safe type: {type(obj)}")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(obj), indent=2), encoding="utf-8")


def write_versioned_log(log_dir: Path, base_name: str, text: str) -> Path:
    root = Path(log_dir)
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = root / f"{base_name}__v{n:04d}.log"
        if not p.exists():
            with open(p, "x", encoding="utf-8") as f:
                f.write(text)
            return p
        n += 1


def require_scope(stage: Path) -> dict[str, Any]:
    p = Path(stage) / "receipts/a2s3_scope_preflight_v1.json"
    if not p.is_file():
        raise FileNotFoundError("A2-S3 scope preflight receipt missing")
    got = sha256_file(p)
    if got != EXPECTED_SCOPE_SHA:
        raise ValueError(f"A2-S3 scope hash mismatch: {got}")
    scope = json.loads(p.read_text(encoding="utf-8"))
    b = scope["budgets"]
    if float(b["cpu_core_hours"]) != CPU_CAP_HOURS or float(b["gpu_hours"]) != GPU_CAP_HOURS:
        raise ValueError("A2-S3 CPU/GPU cap mismatch")
    if int(b["additional_storage_bytes"]) != STORAGE_CAP_BYTES or int(b["reference_source_transfer_bytes"]) != REFERENCE_TRANSFER_CAP_BYTES:
        raise ValueError("A2-S3 storage/transfer cap mismatch")
    if scope.get("starting_head") != EXPECTED_START_HEAD:
        raise ValueError("A2-S3 scope starting head mismatch")
    return scope


def verify_preserved() -> dict[str, str]:
    out = {}
    for name, exp in EXPECTED_HISTORICAL_RECEIPTS.items():
        p = PUBLIC_RECEIPT_DIR / name
        if not p.is_file():
            raise FileNotFoundError(f"Preserved receipt missing: {name}")
        got = sha256_file(p)
        if got != exp:
            raise ValueError(f"Preserved receipt hash mismatch {name}: {got}")
        out[name] = got
    for p, exp in (
        (PUBLIC_RECEIPT_DIR / "A2S1_MATH_VERIFICATION_RECEIPT.json", EXPECTED_A2S1_MATH_SHA),
        (PUBLIC_RECEIPT_DIR / "A2S2_PROSPECTIVE_SELECTION_RECEIPT.json", EXPECTED_A2S2_PROSPECTIVE_SHA),
        (PUBLIC_RECEIPT_DIR / "A2S2_INDEPENDENT_REPLAY_RECEIPT.json", EXPECTED_A2S2_REPLAY_SHA),
    ):
        if not p.is_file() or sha256_file(p) != exp:
            raise ValueError(f"Preserved upstream artifact hash mismatch: {p.name}")
    if sha256_file(WORKTREE / "acmmm/paper_a/A2S2_FROZEN_EXPERIMENT_CONFIG.json") != EXPECTED_A2S2_CONFIG_SHA:
        raise ValueError("A2-S2 frozen config hash changed")
    a2s2 = json.loads((PUBLIC_RECEIPT_DIR / "A2S2_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if a2s2["verification_summary"]["final_progression_recommendation"] != "SCREENING_DOES_NOT_PROGRESS":
        raise ValueError("A2-S2 negative decision not preserved")
    a2l = json.loads((PUBLIC_RECEIPT_DIR / "A2L_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if a2l["verification_summary"]["final_classification"] != "NOT_QUALIFIED" or a2l["verification_summary"]["gate_i_outcome_preserved"] != "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET" or a2l["verification_summary"]["gate_d_scientifically_established"] is not False:
        raise ValueError("Historical A2-L/Gate status not preserved")
    a2s1 = json.loads((PUBLIC_RECEIPT_DIR / "A2S1_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if a2s1["status"] != "A2_S1_COMPLETE_VERIFIED_STOP_AFTER_A2S1":
        raise ValueError("A2-S1 final status not preserved")
    return out


def build_base_distributions() -> list[dict[str, Any]]:
    """Five base distributions on z1,z2 in {-1,+1}, y in {0,1} (indices 0=-1,1=+1)."""
    math = json.loads((PUBLIC_RECEIPT_DIR / "A2S1_MATH_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    s_root = float(math["primary_pair"]["s_root"])
    P_P = s1c.joint_distribution(s_root, s_root)
    P_Q = s1c.joint_distribution(0.53, 0.69)
    gen = {g: s2c.independent_generator_distribution(0.0, 1.0, g) for g in (0.0, 0.5, 1.0)}
    specs = [
        ("A2S1_P_primary", "a2s1_matched", "entropy-matched symmetric P (t=u=s_root)", P_P),
        ("A2S1_Q_primary", "a2s1_matched", "Q (t=0.53,u=0.69)", P_Q),
        ("IND_rho0_beta1_gamma0", "independent_generator", "rho=0,beta=1,gamma=0", gen[0.0]),
        ("IND_rho0_beta1_gamma0.5", "independent_generator", "rho=0,beta=1,gamma=0.5", gen[0.5]),
        ("IND_rho0_beta1_gamma1", "independent_generator", "rho=0,beta=1,gamma=1", gen[1.0]),
    ]
    out = []
    for idx, (name, group, desc, P) in enumerate(specs):
        P = np.asarray(P, dtype=np.float64)
        if P.shape != (2, 2, 2) or abs(float(P.sum()) - 1.0) > 1e-14 or np.any(P <= 0.0):
            raise ValueError(f"Invalid base distribution {name}")
        out.append({
            "dist_index": idx, "name": name, "group": group, "description": desc,
            "P": P, "flat_probs": P.reshape(-1).copy(),
            "is_interaction_generating": name in INTERACTION_GENERATING,
            "is_additive_control": name in ADDITIVE_CONTROLS,
            "Y_balanced": bool(abs(float(P[:, :, 0].sum()) - 0.5) <= 1e-14 and abs(float(P[:, :, 1].sum()) - 0.5) <= 1e-14),
        })
    return out


def group_seed_base(group_idx: int, draw_idx: int, base: int) -> int:
    if not (0 <= group_idx < 15) or not (0 <= draw_idx < REPS):
        raise ValueError("group/draw index out of range")
    return int(base + 1000 * group_idx + draw_idx)


def sample_base_distribution(P: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat = np.asarray(P, dtype=np.float64).reshape(-1)
    idx = rng.choice(8, size=int(n), p=flat)
    x1_bit = idx // 4
    x2_bit = (idx // 2) % 2
    y = (idx % 2).astype(np.int64)
    z1 = (2 * x1_bit - 1).astype(np.float64)
    z2 = (2 * x2_bit - 1).astype(np.float64)
    return z1, z2, y


def build_modalities(z1: np.ndarray, z2: np.ndarray, eps1: np.ndarray, eps2: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
    z1 = np.asarray(z1, dtype=np.float64); z2 = np.asarray(z2, dtype=np.float64)
    if d == 1:
        return z1[:, None], z2[:, None]
    if eps1.shape[1] < d - 1 or eps2.shape[1] < d - 1:
        raise ValueError("Insufficient nested nuisance coordinates")
    return np.concatenate([z1[:, None], np.asarray(eps1[:, : d - 1], dtype=np.float64)], axis=1), np.concatenate([z2[:, None], np.asarray(eps2[:, : d - 1], dtype=np.float64)], axis=1)


def build_slope_design(z1d: np.ndarray, z2d: np.ndarray, model: str) -> np.ndarray:
    """Return slopes-only design (no intercept column): A=[Z1,Z2], B=A+all cross-modal products."""
    n, d = z1d.shape
    if model == "A":
        return np.concatenate([z1d, z2d], axis=1)
    if model == "B":
        outer = (z1d[:, :, None] * z2d[:, None, :]).reshape(n, d * d)
        return np.concatenate([z1d, z2d, outer], axis=1)
    raise ValueError(f"Unknown model {model}")


def parameter_counts(d: int) -> dict[str, int]:
    return {
        "A_total_including_intercept": int(1 + 2 * d),
        "A_slopes": int(2 * d),
        "B_total_including_intercept": int(1 + 2 * d + d * d),
        "B_slopes": int(2 * d + d * d),
        "B_total_equals_d_plus_1_squared": int(1 + 2 * d + d * d) == int((d + 1) ** 2),
    }


def objective_gradient(X: np.ndarray, y: np.ndarray, intercept: float, coef: np.ndarray, lam: float) -> tuple[float, float, np.ndarray]:
    y = np.asarray(y, dtype=np.float64)
    eta = float(intercept) + np.asarray(X, dtype=np.float64) @ np.asarray(coef, dtype=np.float64)
    nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
    obj = float(nll + 0.5 * lam * float(np.dot(coef, coef)))
    q = expit(eta)
    resid = q - y
    g_int = float(np.sum(resid))
    g_coef = np.asarray(X, dtype=np.float64).T @ resid + lam * np.asarray(coef, dtype=np.float64)
    return obj, g_int, g_coef


def _update_stats(stats: dict[str, Any] | None, *, n_iter: int, grad_inf: float, fallback: bool) -> None:
    if stats is None:
        return
    stats["n_fits"] = int(stats.get("n_fits", 0)) + 1
    stats["sum_iterations"] = int(stats.get("sum_iterations", 0)) + int(n_iter)
    stats["max_iterations"] = max(int(stats.get("max_iterations", 0)), int(n_iter))
    stats["max_grad_inf"] = max(float(stats.get("max_grad_inf", 0.0)), float(grad_inf))
    if fallback:
        stats["single_class_fallbacks"] = int(stats.get("single_class_fallbacks", 0)) + 1


def fit_logistic(X: np.ndarray, y: np.ndarray, lam: float, stats: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fit A2-S3 objective sum NLL + (lam/2)||slopes||^2 with unpenalized intercept via sklearn L-BFGS."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n = y.shape[0]
    if X.ndim != 2 or X.shape[0] != n or n <= 0:
        raise ValueError("Invalid design/target shape")
    if not np.all(np.isfinite(X)):
        raise ValueError("Nonfinite design")
    if float(lam) <= 0.0 or not np.isfinite(lam):
        raise ValueError("Invalid lambda")
    n1 = int(y.sum()); n0 = int(n - n1)
    if n1 == 0 or n0 == 0:
        intercept = float(math.log((n1 + 1.0) / (n0 + 1.0)))
        coef = np.zeros(X.shape[1], dtype=np.float64)
        obj, gi, gc = objective_gradient(X, y, intercept, coef, lam)
        grad_inf = max(abs(gi), float(np.max(np.abs(gc))) if gc.size else 0.0)
        _update_stats(stats, n_iter=0, grad_inf=grad_inf, fallback=True)
        return {
            "intercept": intercept, "coef": coef, "objective": obj, "grad_inf": grad_inf,
            "n_iter": 0, "fallback_single_class": True, "converged": True,
        }
    # sklearn objective: mean NLL + 0.5*(1/(C*n))||w||^2; C=1/lam matches sum NLL + (lam/2)||w||^2 scaled by 1/n.
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(
        penalty="l2", C=1.0 / float(lam), solver="lbfgs", fit_intercept=True,
        tol=SOLVER_TOL, max_iter=SOLVER_MAX_ITER, random_state=0,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X, y)
    conv_warn = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    if conv_warn:
        raise RuntimeError(f"Logistic solver ConvergenceWarning: {conv_warn}")
    if not np.all(np.isfinite(clf.coef_)) or not np.all(np.isfinite(clf.intercept_)):
        raise RuntimeError("Nonfinite logistic solution")
    coef = np.asarray(clf.coef_, dtype=np.float64).ravel()
    intercept = float(np.asarray(clf.intercept_, dtype=np.float64).ravel()[0])
    obj, gi, gc = objective_gradient(X, y, intercept, coef, lam)
    grad_inf = max(abs(gi), float(np.max(np.abs(gc))) if gc.size else 0.0)
    if not np.isfinite(obj) or not np.isfinite(grad_inf) or grad_inf > GRAD_VALID_TOL:
        raise RuntimeError(f"Logistic convergence/gradient failure: obj={obj}, grad_inf={grad_inf}")
    n_iter = int(np.asarray(clf.n_iter_).ravel()[0])
    _update_stats(stats, n_iter=n_iter, grad_inf=grad_inf, fallback=False)
    return {
        "intercept": intercept, "coef": coef, "objective": obj, "grad_inf": grad_inf,
        "n_iter": n_iter, "fallback_single_class": False, "converged": True,
    }


def scipy_reference_fit(X: np.ndarray, y: np.ndarray, lam: float) -> dict[str, Any]:
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    p = X.shape[1]
    n = y.shape[0]

    def fun(z: np.ndarray) -> tuple[float, np.ndarray]:
        intercept = float(z[-1]); coef = z[:-1]
        eta = intercept + X @ coef
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        obj = nll + 0.5 * lam * float(np.dot(coef, coef))
        q = expit(eta)
        resid = q - y
        g = np.empty(p + 1, dtype=np.float64)
        g[:p] = X.T @ resid + lam * coef
        g[p] = np.sum(resid)
        return obj, g

    res = minimize(lambda z: fun(z)[0], np.zeros(p + 1), method="L-BFGS-B", jac=lambda z: fun(z)[1], options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 5000, "maxls": 100})
    obj, g = fun(res.x)
    return {
        "success": bool(res.success), "message": str(res.message), "nit": int(getattr(res, "nit", -1)),
        "intercept": float(res.x[-1]), "coef": np.asarray(res.x[:p], dtype=np.float64),
        "objective": float(obj), "grad_inf": float(np.max(np.abs(g))),
    }


def stratified_fold_ids(y: np.ndarray, rng: np.random.Generator, n_folds: int = CV_FOLDS) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    n = y.shape[0]
    fold = np.full(n, -1, dtype=np.int64)
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        if idx.size:
            order = idx[rng.permutation(idx.size)]
            fold[order] = np.arange(idx.size, dtype=np.int64) % n_folds
    if np.any(fold < 0):
        raise RuntimeError("Fold assignment incomplete")
    # verify stratification balance
    for cls in (0, 1):
        counts = [int(np.sum((y == cls) & (fold == f))) for f in range(n_folds)]
        if max(counts) - min(counts) > 1:
            raise RuntimeError("Stratified fold imbalance")
    return fold


def select_lambda_cv(X: np.ndarray, y: np.ndarray, fold: np.ndarray, lam_grid: tuple[float, ...], stats: dict[str, Any]) -> dict[str, Any]:
    cv_nll = []
    for lam in sorted(lam_grid):
        total = 0.0
        for f in range(int(fold.max()) + 1):
            tr = fold != f
            va = fold == f
            fit = fit_logistic(X[tr], y[tr], float(lam), stats)
            eta = fit["intercept"] + X[va] @ fit["coef"]
            val_loss = np.logaddexp(0.0, eta) - y[va].astype(np.float64) * eta
            total += float(np.sum(val_loss))
        cv_nll.append(float(total))
    arr = np.asarray(cv_nll, dtype=np.float64)
    best_idx = int(np.argmin(arr))  # first/smallest lambda on exact tie
    return {
        "selected_lambda": float(sorted(lam_grid)[best_idx]),
        "best_index": best_idx,
        "cv_nll_by_lambda_sorted": cv_nll,
        "lambda_grid_sorted": list(sorted(lam_grid)),
    }


def population_loss_stats(X_eval: np.ndarray, y_eval: np.ndarray, fit: dict[str, Any]) -> dict[str, float]:
    eta = fit["intercept"] + np.asarray(X_eval, dtype=np.float64) @ fit["coef"]
    loss = np.logaddexp(0.0, eta) - np.asarray(y_eval, dtype=np.float64) * eta
    mean = float(np.mean(loss))
    sd = float(np.std(loss, ddof=1))
    return {"mean": mean, "eval_se": float(sd / math.sqrt(loss.size)), "eval_sd": sd, "n_eval": int(loss.size)}


def orthogonal_matrix(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    # Deterministic sign normalization; still orthogonal.
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs[None, :]
    if np.max(np.abs(Q.T @ Q - np.eye(d))) > 1e-12:
        raise RuntimeError("QR did not produce orthogonal matrix")
    return Q


def condition_index(dist_idx: int, n_idx: int, d_idx: int) -> int:
    return int(dist_idx * (len(N_SIZES) * len(DIMS)) + n_idx * len(DIMS) + d_idx)


def base_cell_seed_offset(dist_idx: int, n_idx: int, rep_idx: int) -> int:
    if not (0 <= int(dist_idx) < len(DIST_NAMES)) or not (0 <= int(n_idx) < len(N_SIZES)) or not (0 <= int(rep_idx) < REPS):
        raise ValueError("base cell index out of range")
    return int(100_000 * int(dist_idx) + 1_000 * int(n_idx) + int(rep_idx))


def generate_base_rows(P: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample n observations from base P plus MAX_NUIS standard-normal nuisance coordinates per modality.

    Row order is the direct rng.choice outcome; nuisance draws are sequential and
    shared across dimensions by prefix slicing (nested nuisance coordinates).
    """
    flat = np.asarray(P, dtype=np.float64).reshape(-1)
    idx = rng.choice(8, size=int(n), p=flat)
    x1_bit = idx // 4
    x2_bit = (idx // 2) % 2
    y = (idx % 2).astype(np.int64)
    eps1 = rng.standard_normal((int(n), MAX_NUIS))
    eps2 = rng.standard_normal((int(n), MAX_NUIS))
    x1 = (2 * x1_bit - 1).astype(np.float64)
    x2 = (2 * x2_bit - 1).astype(np.float64)
    return x1, x2, y, eps1, eps2


def build_rotated_modalities(z1: np.ndarray, z2: np.ndarray, Q1: np.ndarray, Q2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(z1, dtype=np.float64) @ np.asarray(Q1, dtype=np.float64), np.asarray(z2, dtype=np.float64) @ np.asarray(Q2, dtype=np.float64)


def base_draw_hash(x1: np.ndarray, x2: np.ndarray, y: np.ndarray, eps1: np.ndarray, eps2: np.ndarray, d: int) -> str:
    h = hashlib.sha256()
    h.update(str(int(d)).encode())
    h.update(np.ascontiguousarray(x1, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(x2, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    if d > 1:
        h.update(np.ascontiguousarray(eps1[:, : d - 1], dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(eps2[:, : d - 1], dtype=np.float64).tobytes())
    return h.hexdigest()


def eval_contrast_from_losses(lossA: np.ndarray, lossB: np.ndarray) -> dict[str, float]:
    """Paired evaluation-sample means and within-sample variances (ddof=1)."""
    diff = np.asarray(lossA, dtype=np.float64) - np.asarray(lossB, dtype=np.float64)
    return {
        "mean_A": float(np.mean(lossA)),
        "mean_B": float(np.mean(lossB)),
        "mean_diff_A_minus_B": float(np.mean(diff)),
        "var_A": float(np.var(lossA, ddof=1)),
        "var_B": float(np.var(lossB, ddof=1)),
        "var_diff": float(np.var(diff, ddof=1)),
        "n_eval": int(diff.size),
    }
