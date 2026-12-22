"""A2-S3R shared utilities: stronger-regularization and interaction-capacity
controls for the A2-S3 information-preserving representation-complexity
reversal.

Reuses verified A2-S3 generators/distributions/nested nuisance construction
and evaluation conventions. Implements:
  A additive logistic regression, shared isotropic L2 on additive slopes
  B full bilinear logistic regression, shared isotropic L2 on all slopes
  C full bilinear logistic regression, separate L2 penalties on additive and
    interaction slopes, with lambda_interaction=infinity exact additive
    fallback.
All objectives use summed NLL, unpenalized intercept, frozen feature coding
and no coordinate-wise normalization. Synthetic-only.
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
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s3_common as c3  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s3r")

EXPECTED_START_HEAD = "8b1946d20ba150c1dd066b6f615ceda9ba13e728"
EXPECTED_SCOPE_SHA = "ba894c6edf110a756c9013a7faed01c551e877bb97de076bf55e3863903bab34"

EXPECTED_A2S3_ARTIFACTS = {
    "A2S3_FROZEN_EXPERIMENT_CONFIG.json": "8a6ebccf57ba865ea5a2f96074d900ccd07867fc363ffe68e44f1e21e3353248",
    "A2S3_MATH_VERIFICATION_RECEIPT.json": "780d4218d43863e1f100522ba01399be80a138564e60736b66a7dc3bcd9cf165",
    "A2S3_LEARNER_VERIFICATION_RECEIPT.json": "079f950201669ee6645843199ceaecfa67efb6d5d03b5133319bb2f11330e0d5",
    "A2S3_RUNTIME_PILOT_RECEIPT.json": "66e1d6daa779ff1455423e2cd91313745e5ab501f699c0c977798abad40c3680",
    "A2S3_EXPERIMENT_RESULTS_RECEIPT.json": "8db1131a41685a3613fe81d870850ba09fbdf9068d33f38c0cb5484e71b29274",
    "A2S3_INDEPENDENT_REPLAY_RECEIPT.json": "7a9fbdf3f5edf9c243c2c1d5afb4601355e25cfe8bb234ade0fb21c5f2578102",
    "A2S3_RESOURCE_ACCOUNTING_RECEIPT.json": "75d39adfd54a15f1c8f2889774a0a28c2c515a952c5e272ca7b4915471ae01e7",
    "A2S3_FINAL_VERIFICATION_RECEIPT.json": "4f33c49847c70a28b306785f0d72e977e8b2adb0728cbf88feac3071c973d589",
    "A2S3_SCIENTIFIC_REPORT.md": "b226f3e6267b7bb8142b28f316ac113fa10115bed81f38d16e689125989fc0cc",
    "A2S3_PROTOCOL_FREEZE_RECEIPT.json": "d9a311ba9a859e133869c491bf0eac21b5964a670332fe6d2161e5a70337d71b",
}

CPU_CAP_HOURS = 16.0
GPU_CAP_HOURS = 0.0
STORAGE_CAP_BYTES = 3 * 1024 ** 3
REFERENCE_TRANSFER_CAP_BYTES = 50_000_000

DIMS = c3.DIMS
N_SIZES = c3.N_SIZES
REPS = c3.REPS
N_EVAL = c3.N_EVAL
MAX_NUIS = c3.MAX_NUIS
CV_FOLDS = c3.CV_FOLDS
DIST_NAMES = c3.DIST_NAMES
INTERACTION_GENERATING = c3.INTERACTION_GENERATING
ADDITIVE_CONTROLS = c3.ADDITIVE_CONTROLS

LAM_GRID_EXPANDED = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
LAM_GRID_REFERENCE = (0.1, 1.0, 10.0, 100.0)
INTERACTION_GRID = LAM_GRID_EXPANDED + (math.inf,)
C_CANDIDATE_PAIRS = tuple(
    (float(la), float(li))
    for la in sorted(LAM_GRID_EXPANDED)
    for li in list(sorted(LAM_GRID_EXPANDED)) + [math.inf]
)
OFFDIAG_C_PAIRS = tuple((la, li) for la, li in C_CANDIDATE_PAIRS if math.isfinite(li) and li != la)
DIAGONAL_C_PAIRS = tuple((la, li) for la, li in C_CANDIDATE_PAIRS if math.isfinite(li) and li == la)
INF_C_PAIRS = tuple((la, li) for la, li in C_CANDIDATE_PAIRS if math.isinf(li))

# Fresh seed bases disjoint from A2-S1/S2/S3 and from each other.
DATA_SEED_BASE = 2_041_122_400
EVAL_SEED_BASE = 2_042_122_400
FOLD_SEED_BASE = 2_043_122_400
ROTATION_SEED_BASE = 2_044_122_400
PILOT_SEED_BASE = 2_045_122_400
VERIFY_SEED_BASE = 2_046_122_400

SOLVER_TOL = 1e-10
SOLVER_MAX_ITER = 5000
SCIPY_GTOL = 1e-11
SCIPY_FTOL = 0.0
SCIPY_MAXLS = 100
GRAD_VALID_TOL = 1e-4
FD_GRAD_TOL = 1e-4
PARITY_OBJ_TOL = 1e-7
PARITY_PARAM_TOL = 1e-4
RISK_TOL = 1e-8
MULTIPLICITY_M = 111
PRACTICAL_THRESHOLD_NATS = 0.005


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
        return json_safe(obj.tolist())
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
    if isinstance(obj, float):
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        if math.isnan(obj):
            return "nan"
        return obj
    if isinstance(obj, (int, str, bool)) or obj is None:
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
    p = Path(stage) / "receipts/a2s3r_scope_preflight_v1.json"
    if not p.is_file():
        raise FileNotFoundError("A2-S3R scope preflight receipt missing")
    got = sha256_file(p)
    if got != EXPECTED_SCOPE_SHA:
        raise ValueError(f"A2-S3R scope hash mismatch: {got}")
    scope = json.loads(p.read_text(encoding="utf-8"))
    b = scope["budgets"]
    if float(b["cpu_core_hours"]) != CPU_CAP_HOURS or float(b["gpu_hours"]) != GPU_CAP_HOURS:
        raise ValueError("A2-S3R CPU/GPU cap mismatch")
    if int(b["additional_storage_bytes"]) != STORAGE_CAP_BYTES or int(b["reference_source_transfer_bytes"]) != REFERENCE_TRANSFER_CAP_BYTES:
        raise ValueError("A2-S3R storage/transfer cap mismatch")
    if scope.get("starting_head") != EXPECTED_START_HEAD or scope.get("branch") != "codex/acmmm-audit":
        raise ValueError("A2-S3R scope starting head/branch mismatch")
    if scope.get("worktree_clean_at_preflight") is not True or scope.get("remote_head_verified") != EXPECTED_START_HEAD:
        raise ValueError("A2-S3R scope preflight identity failed")
    return scope


def verify_preserved() -> dict[str, str]:
    # Upstream A2-S1/A2-S2/A2-L/A2-M/A2-H preservation via verified A2-S3 helper.
    out = c3.verify_preserved()
    # A2-S3 artifacts must remain unchanged.
    for name, exp in EXPECTED_A2S3_ARTIFACTS.items():
        if name.startswith("A2S3_") and name.endswith(".json") and "FROZEN" not in name and "REPORT" not in name:
            p = PUBLIC_RECEIPT_DIR / name
        else:
            p = WORKTREE / "acmmm/paper_a" / name
        if not p.is_file():
            raise FileNotFoundError(f"Preserved A2-S3 artifact missing: {name}")
        got = sha256_file(p)
        if got != exp:
            raise ValueError(f"Preserved A2-S3 artifact hash mismatch {name}: {got}")
        out[name] = got
    a2s3_final = json.loads((PUBLIC_RECEIPT_DIR / "A2S3_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if a2s3_final["verification_summary"]["final_progression_recommendation"] != "INFORMATION_PRESERVING_REPRESENTATION_REVERSAL_ESTABLISHED":
        raise ValueError("A2-S3 scientific result not preserved")
    return out


def build_base_distributions() -> list[dict[str, Any]]:
    return c3.build_base_distributions()


def parameter_counts(d: int) -> dict[str, int]:
    return c3.parameter_counts(d)


def build_designs(z1: np.ndarray, z2: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (XA additive slopes, XB full slopes, Xint interaction slopes) with frozen coding."""
    XB = c3.build_slope_design(z1, z2, "B")
    XA = np.ascontiguousarray(XB[:, : 2 * d])
    Xint = np.ascontiguousarray(XB[:, 2 * d:])
    return XA, XB, Xint


def new_stats(*, include_warm: bool = False) -> dict[str, Any]:
    st: dict[str, Any] = {
        "n_fits": 0, "sum_iterations": 0, "max_iterations": 0, "max_grad_inf": 0.0,
        "single_class_fallbacks": 0,
    }
    if include_warm:
        st["warm_start_fits"] = 0
        st["cold_start_fits"] = 0
        st["sum_iterations_warm"] = 0
        st["sum_iterations_cold"] = 0
    return st


def merge_stats(dest: dict[str, Any], src: dict[str, Any]) -> None:
    dest["n_fits"] = int(dest.get("n_fits", 0)) + int(src.get("n_fits", 0))
    dest["sum_iterations"] = int(dest.get("sum_iterations", 0)) + int(src.get("sum_iterations", 0))
    dest["max_iterations"] = max(int(dest.get("max_iterations", 0)), int(src.get("max_iterations", 0)))
    dest["max_grad_inf"] = max(float(dest.get("max_grad_inf", 0.0)), float(src.get("max_grad_inf", 0.0)))
    dest["single_class_fallbacks"] = int(dest.get("single_class_fallbacks", 0)) + int(src.get("single_class_fallbacks", 0))
    for key in ("warm_start_fits", "cold_start_fits", "sum_iterations_warm", "sum_iterations_cold"):
        if key in dest or key in src:
            dest[key] = int(dest.get(key, 0)) + int(src.get(key, 0))


def _update_stats(stats: dict[str, Any] | None, *, n_iter: int, grad_inf: float, fallback: bool, warm: bool = False) -> None:
    if stats is None:
        return
    stats["n_fits"] = int(stats.get("n_fits", 0)) + 1
    stats["sum_iterations"] = int(stats.get("sum_iterations", 0)) + int(n_iter)
    stats["max_iterations"] = max(int(stats.get("max_iterations", 0)), int(n_iter))
    stats["max_grad_inf"] = max(float(stats.get("max_grad_inf", 0.0)), float(grad_inf))
    if fallback:
        stats["single_class_fallbacks"] = int(stats.get("single_class_fallbacks", 0)) + 1
    if "warm_start_fits" in stats:
        if warm:
            stats["warm_start_fits"] = int(stats.get("warm_start_fits", 0)) + 1
            stats["sum_iterations_warm"] = int(stats.get("sum_iterations_warm", 0)) + int(n_iter)
        else:
            stats["cold_start_fits"] = int(stats.get("cold_start_fits", 0)) + 1
            stats["sum_iterations_cold"] = int(stats.get("sum_iterations_cold", 0)) + int(n_iter)


def objective_gradient_c(
    XA: np.ndarray, Xint: np.ndarray, y: np.ndarray,
    intercept: float, coef_add: np.ndarray, coef_int: np.ndarray,
    lam_add: float, lam_int: float,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Exact objective/gradient for C: sum NLL + lam_add/2||w_add||^2 + lam_int/2||W_int||^2."""
    if not math.isfinite(float(lam_add)) or float(lam_add) <= 0.0:
        raise ValueError("lambda_add must be positive finite")
    if not math.isfinite(float(lam_int)) or float(lam_int) <= 0.0:
        raise ValueError("lambda_int must be positive finite for finite-objective gradient")
    y = np.asarray(y, dtype=np.float64)
    eta = float(intercept) + np.asarray(XA, dtype=np.float64) @ np.asarray(coef_add, dtype=np.float64) + np.asarray(Xint, dtype=np.float64) @ np.asarray(coef_int, dtype=np.float64)
    nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
    obj = float(nll + 0.5 * float(lam_add) * float(np.dot(coef_add, coef_add)) + 0.5 * float(lam_int) * float(np.dot(coef_int, coef_int)))
    q = expit(eta)
    resid = q - y
    g_int = float(np.sum(resid))
    g_add = np.asarray(XA, dtype=np.float64).T @ resid + float(lam_add) * np.asarray(coef_add, dtype=np.float64)
    g_cross = np.asarray(Xint, dtype=np.float64).T @ resid + float(lam_int) * np.asarray(coef_int, dtype=np.float64)
    return obj, g_int, g_add, g_cross


def scipy_reference_ab_fit(X: np.ndarray, y: np.ndarray, lam: float) -> dict[str, Any]:
    """A2-S3R frozen SciPy L-BFGS-B fallback for A/B summed objective.

    Uses ftol=0.0 (gtol-only termination) so extreme-lambda high-magnitude
    summed NLL fits cannot stop prematurely on relative objective change.
    """
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    p = X.shape[1]

    def fun(z: np.ndarray) -> tuple[float, np.ndarray]:
        intercept = float(z[-1]); coef = z[:-1]
        eta = intercept + X @ coef
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        obj = nll + 0.5 * float(lam) * float(np.dot(coef, coef))
        q = expit(eta)
        resid = q - y
        g = np.empty(p + 1, dtype=np.float64)
        g[:p] = X.T @ resid + float(lam) * coef
        g[p] = np.sum(resid)
        return obj, g

    res = minimize(
        lambda z: fun(z)[0], np.zeros(p + 1), method="L-BFGS-B",
        jac=lambda z: fun(z)[1],
        options={"gtol": SCIPY_GTOL, "ftol": SCIPY_FTOL, "maxiter": SOLVER_MAX_ITER, "maxls": SCIPY_MAXLS},
    )
    obj, g = fun(res.x)
    return {
        "success": bool(res.success), "message": str(res.message), "nit": int(getattr(res, "nit", -1)),
        "intercept": float(res.x[-1]), "coef": np.asarray(res.x[:p], dtype=np.float64),
        "objective": float(obj), "grad_inf": float(np.max(np.abs(g))),
    }


def newton_polish_ab(
    X: np.ndarray, y: np.ndarray, lam: float,
    intercept0: float, coef0: np.ndarray,
    target_grad: float = 1e-8, max_iter: int = 50,
) -> dict[str, Any]:
    """Deterministic Newton/IRLS polish for exact shared-penalty A/B objective.

    Used only when L-BFGS stopping criteria plateau at floating-point objective
    resolution with gradient still above the frozen 1e-4 validity threshold.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, p = X.shape
    Xd = np.concatenate([np.ones((n, 1), dtype=np.float64), X], axis=1)
    pen = np.concatenate([[0.0], np.full(p, float(lam), dtype=np.float64)])
    theta = np.concatenate([[float(intercept0)], np.asarray(coef0, dtype=np.float64)])

    def fg(th: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        b = float(th[0]); w = th[1:]
        eta = b + X @ w
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        obj = nll + 0.5 * float(lam) * float(np.dot(w, w))
        q = expit(eta); wcur = q * (1.0 - q); r = q - y
        g = np.empty(p + 1, dtype=np.float64)
        g[0] = float(np.sum(r)); g[1:] = X.T @ r + float(lam) * w
        return obj, g, wcur

    it_used = 0
    for it in range(int(max_iter)):
        obj, g, wcur = fg(theta)
        grad_inf = float(np.max(np.abs(g)))
        if grad_inf <= target_grad:
            break
        H = Xd.T @ (wcur[:, None] * Xd)
        H[np.diag_indices_from(H)] += pen
        try:
            cf = cho_factor(H, lower=True, check_finite=False)
            step = cho_solve(cf, g, check_finite=False)
        except Exception:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        slope = float(np.dot(g, step))
        if slope <= 0.0:
            step = g.copy(); slope = float(np.dot(g, step))
        alpha = 1.0
        for _ls in range(60):
            cand = theta - alpha * step
            obj_c, _, _ = fg(cand)
            if obj_c <= obj - 1e-4 * alpha * slope:
                theta = cand
                break
            alpha *= 0.5
        else:
            theta = theta - alpha * step
        it_used = it + 1
    obj, g, _ = fg(theta)
    intercept = float(theta[0]); coef = np.asarray(theta[1:], dtype=np.float64)
    grad_inf = float(np.max(np.abs(g)))
    if not np.isfinite(obj) or not np.isfinite(grad_inf) or grad_inf > GRAD_VALID_TOL:
        raise RuntimeError(f"Newton polish failed obj={obj} grad_inf={grad_inf}")
    return {"intercept": intercept, "coef": coef, "objective": float(obj),
            "grad_inf": grad_inf, "n_iter": int(it_used)}


def fit_ab_stable(
    X: np.ndarray, y: np.ndarray, lam: float,
    stats: dict[str, Any] | None = None,
    fallback_records: list[dict[str, Any]] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Primary sklearn L-BFGS fit for A/B with SciPy fallback and Newton polish."""
    try:
        return c3.fit_logistic(X, y, float(lam), stats)
    except RuntimeError as exc:
        msg = str(exc)
        if ("ConvergenceWarning" not in msg) and ("Logistic convergence/gradient failure" not in msg):
            raise
        ref = scipy_reference_ab_fit(X, y, float(lam))
        ok_direct = bool(
            ref.get("success") is True
            and np.isfinite(float(ref["objective"]))
            and np.isfinite(float(ref["grad_inf"]))
            and float(ref["grad_inf"]) <= GRAD_VALID_TOL
            and np.all(np.isfinite(ref["coef"]))
            and np.isfinite(float(ref["intercept"]))
        )
        solver_used = "scipy_lbfgsb_fallback"
        pol_iter = 0
        if ok_direct:
            out_intercept = float(ref["intercept"])
            out_coef = np.asarray(ref["coef"], dtype=np.float64)
            out_objective = float(ref["objective"])
            out_grad = float(ref["grad_inf"])
            out_iter = int(ref["nit"])
        else:
            if not (np.all(np.isfinite(ref["coef"])) and np.isfinite(float(ref["intercept"]))):
                raise RuntimeError(f"Both sklearn and frozen SciPy fallback failed with nonfinite result: sklearn={msg}; scipy={ref}") from exc
            pol = newton_polish_ab(X, y, float(lam), float(ref["intercept"]), np.asarray(ref["coef"], dtype=np.float64))
            out_intercept = float(pol["intercept"]); out_coef = np.asarray(pol["coef"], dtype=np.float64)
            out_objective = float(pol["objective"]); out_grad = float(pol["grad_inf"])
            out_iter = int(pol["n_iter"]); pol_iter = int(pol["n_iter"])
            solver_used = "scipy_lbfgsb_fallback_plus_newton_polish"
        _update_stats(stats, n_iter=int(out_iter), grad_inf=float(out_grad), fallback=False)
        if fallback_records is not None:
            rec = {
                "type": "solver_fallback_sklearn_to_scipy" if solver_used == "scipy_lbfgsb_fallback" else "solver_fallback_sklearn_to_scipy_plus_newton_polish",
                "context": context or {}, "lambda": float(lam),
                "scipy_success": bool(ref.get("success")), "scipy_nit": int(ref.get("nit", -1)),
                "scipy_grad_inf": float(ref.get("grad_inf", float("nan"))),
                "scipy_objective": float(ref.get("objective", float("nan"))),
                "newton_polish_iterations": int(pol_iter),
                "final_grad_inf": float(out_grad), "final_objective": float(out_objective),
                "sklearn_error": msg.splitlines()[0] if msg else "",
            }
            fallback_records.append(rec)
        return {
            "intercept": out_intercept, "coef": out_coef,
            "objective": out_objective, "grad_inf": out_grad,
            "n_iter": out_iter, "fallback_single_class": False, "converged": True,
            "solver_used": solver_used,
        }


def fit_c_scipy(
    XA: np.ndarray, Xint: np.ndarray, y: np.ndarray,
    lam_add: float, lam_int: float,
    x0: np.ndarray | None = None,
    method_label: str = "scipy_lbfgsb_c",
) -> dict[str, Any]:
    """Direct SciPy L-BFGS-B fit for finite-λ_int C objective (no feature rescaling)."""
    XA = np.asarray(XA, dtype=np.float64)
    Xint = np.asarray(Xint, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = y.shape[0]
    p_add = XA.shape[1]
    p_int = Xint.shape[1]
    if not (math.isfinite(float(lam_add)) and float(lam_add) > 0.0 and math.isfinite(float(lam_int)) and float(lam_int) > 0.0):
        raise ValueError("fit_c_scipy requires positive finite penalties")
    n1 = float(np.sum(y)); n0 = float(n - n1)
    if n1 == 0.0 or n0 == 0.0:
        intercept = float(math.log((n1 + 1.0) / (n0 + 1.0)))
        coef_add = np.zeros(p_add, dtype=np.float64)
        coef_int = np.zeros(p_int, dtype=np.float64)
        obj, gi, ga, gc = objective_gradient_c(XA, Xint, y, intercept, coef_add, coef_int, lam_add, lam_int)
        grad_inf = max(abs(gi), float(np.max(np.abs(ga))) if ga.size else 0.0, float(np.max(np.abs(gc))) if gc.size else 0.0)
        return {
            "intercept": intercept, "coef_add": coef_add, "coef_int": coef_int,
            "coef": np.concatenate([coef_add, coef_int]),
            "objective": obj, "grad_inf": grad_inf, "n_iter": 0,
            "fallback_single_class": True, "converged": True, "solver_used": "single_class_fallback",
            "scipy_success_flag": True,
        }

    # Exact penalty-equivalent scalar reparameterization used only as an
    # L-BFGS-B condition-number preconditioner:
    #   u_add = w_add ; w_int = scale * u_int ; scale = sqrt(lam_add/lam_int)
    # Objective in u: sum NLL + (lam_add/2)(||u_add||^2 + ||u_int||^2).
    # Feature matrices are never copied or coordinate-wise normalized.
    scale = math.sqrt(float(lam_add) / float(lam_int))

    def fun(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b = float(theta[0])
        ua = theta[1:1 + p_add]
        ui = theta[1 + p_add:]
        eta = b + XA @ ua + scale * (Xint @ ui)
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        obj = float(nll + 0.5 * float(lam_add) * (float(np.dot(ua, ua)) + float(np.dot(ui, ui))))
        q = expit(eta)
        r = q - y
        g = np.empty(theta.size, dtype=np.float64)
        g[0] = float(np.sum(r))
        g[1:1 + p_add] = XA.T @ r + float(lam_add) * ua
        g[1 + p_add:] = scale * (Xint.T @ r) + float(lam_add) * ui
        return obj, g

    if x0 is None:
        x0u = np.zeros(1 + p_add + p_int, dtype=np.float64)
    else:
        x0 = np.asarray(x0, dtype=np.float64)
        if x0.shape != (1 + p_add + p_int,):
            raise ValueError("Warm-start vector shape mismatch")
        # x0 is supplied in original coefficient coordinates (w_add, w_int).
        x0u = np.concatenate([x0[:1 + p_add], x0[1 + p_add:] / scale])
    res = minimize(
        fun, x0u, method="L-BFGS-B", jac=True,
        options={"gtol": SCIPY_GTOL, "ftol": SCIPY_FTOL, "maxiter": SOLVER_MAX_ITER, "maxls": SCIPY_MAXLS},
    )
    u_opt = np.asarray(res.x, dtype=np.float64)
    wa = u_opt[1:1 + p_add].copy()
    wi = u_opt[1 + p_add:].copy() * scale
    obj_orig, gi_orig, ga_orig, gc_orig = objective_gradient_c(
        XA, Xint, y, float(u_opt[0]), wa, wi, float(lam_add), float(lam_int),
    )
    grad_inf = max(
        abs(gi_orig),
        float(np.max(np.abs(ga_orig))) if ga_orig.size else 0.0,
        float(np.max(np.abs(gc_orig))) if gc_orig.size else 0.0,
    )
    _, g_trans = fun(u_opt)
    grad_inf_transformed = float(np.max(np.abs(g_trans)))
    ok = bool(
        np.all(np.isfinite(u_opt)) and np.isfinite(obj_orig) and np.isfinite(grad_inf)
        and np.isfinite(grad_inf_transformed)
        and grad_inf <= GRAD_VALID_TOL
        and bool(res.success)
    )
    if not ok:
        raise RuntimeError(f"C SciPy L-BFGS-B failed: success={res.success} msg={res.message} orig_grad_inf={grad_inf} transformed_grad_inf={grad_inf_transformed} obj={obj_orig}")
    return {
        "intercept": float(u_opt[0]), "coef_add": wa, "coef_int": wi,
        "coef": np.concatenate([wa, wi]),
        "objective": float(obj_orig), "grad_inf": float(grad_inf),
        "grad_inf_transformed": float(grad_inf_transformed),
        "n_iter": int(getattr(res, "nit", -1)),
        "fallback_single_class": False, "converged": True, "solver_used": method_label,
        "scipy_success_flag": bool(res.success), "scipy_message": str(res.message),
    }


def fit_c_sklearn_transformed(
    XA: np.ndarray, Xint: np.ndarray, y: np.ndarray,
    lam_add: float, lam_int: float,
    solver: str = "lbfgs",
) -> dict[str, Any]:
    """Fallback solver for C: exact penalty-equivalent feature scaling + sklearn L2."""
    XA = np.asarray(XA, dtype=np.float64); Xint = np.asarray(Xint, dtype=np.float64)
    p_add = XA.shape[1]
    scale = math.sqrt(float(lam_add) / float(lam_int))
    Xt = np.concatenate([XA, Xint * scale], axis=1)
    if solver == "lbfgs":
        fit = c3.fit_logistic(Xt, y, float(lam_add), None)
        intercept = float(fit["intercept"]); coef_scaled = np.asarray(fit["coef"], dtype=np.float64)
        n_iter = int(fit["n_iter"])
    else:
        from sklearn.linear_model import LogisticRegression
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(
                C=1.0 / float(lam_add), solver=solver, fit_intercept=True,
                tol=1e-12, max_iter=500, random_state=0,
            )
            clf.fit(Xt, y)
        intercept = float(np.asarray(clf.intercept_, dtype=np.float64).ravel()[0])
        coef_scaled = np.asarray(clf.coef_, dtype=np.float64).ravel()
        n_iter = int(np.asarray(clf.n_iter_).ravel()[0])
    wa = np.asarray(coef_scaled[:p_add], dtype=np.float64)
    wi = np.asarray(coef_scaled[p_add:], dtype=np.float64) * scale
    obj, gi, ga, gc = objective_gradient_c(XA, Xint, y, intercept, wa, wi, lam_add, lam_int)
    grad_inf = max(abs(gi), float(np.max(np.abs(ga))) if ga.size else 0.0, float(np.max(np.abs(gc))) if gc.size else 0.0)
    if not np.isfinite(obj) or not np.isfinite(grad_inf) or grad_inf > GRAD_VALID_TOL:
        raise RuntimeError(f"C transformed-sklearn fallback validation failed: grad_inf={grad_inf}")
    return {
        "intercept": float(intercept), "coef_add": wa, "coef_int": wi,
        "coef": np.concatenate([wa, wi]),
        "objective": float(obj), "grad_inf": float(grad_inf), "n_iter": int(n_iter),
        "fallback_single_class": False, "converged": True,
        "solver_used": f"sklearn_transformed_design_fallback_{solver}",
    }


def fit_c_stable(
    XA: np.ndarray, XB: np.ndarray, y: np.ndarray,
    lam_add: float, lam_int: float,
    stats: dict[str, Any] | None = None,
    fallback_records: list[dict[str, Any]] | None = None,
    context: dict[str, Any] | None = None,
    x0: np.ndarray | None = None,
    warm: bool = False,
) -> dict[str, Any]:
    """Stable C fit with exact additive fallback for λ_int=∞, warm retry and solver fallback."""
    d2 = XA.shape[1]
    Xint = np.asarray(XB[:, d2:], dtype=np.float64)
    p_int = Xint.shape[1]
    if math.isinf(float(lam_int)):
        if not np.isfinite(float(lam_add)) or float(lam_add) <= 0.0:
            raise ValueError("Invalid lambda_add for additive fallback")
        fitA = fit_ab_stable(XA, y, float(lam_add), stats, fallback_records, context)
        coef_add = np.asarray(fitA["coef"], dtype=np.float64)
        coef_int = np.zeros(p_int, dtype=np.float64)
        return {
            "intercept": float(fitA["intercept"]), "coef_add": coef_add, "coef_int": coef_int,
            "coef": np.concatenate([coef_add, coef_int]),
            "objective": float(fitA["objective"]), "grad_inf": float(fitA["grad_inf"]),
            "n_iter": int(fitA["n_iter"]), "fallback_single_class": bool(fitA["fallback_single_class"]),
            "converged": True, "solver_used": "exact_additive_fallback_AB", "interaction_penalty_infinite": True,
            "constrained_interaction_zero": True, "warm_start_used": False,
        }
    used_warm = bool(x0 is not None and warm)
    try:
        fit = fit_c_scipy(XA, Xint, y, float(lam_add), float(lam_int), x0=x0 if used_warm else None,
                          method_label="scipy_lbfgsb_c")
        _update_stats(stats, n_iter=int(fit["n_iter"]), grad_inf=float(fit["grad_inf"]),
                      fallback=bool(fit["fallback_single_class"]), warm=used_warm)
        fit["warm_start_used"] = used_warm
        fit["interaction_penalty_infinite"] = False
        fit["constrained_interaction_zero"] = False
        return fit
    except RuntimeError as exc_warm:
        if used_warm:
            if fallback_records is not None:
                rec = {
                    "type": "warm_start_retry_cold", "context": context or {},
                    "lambda_add": float(lam_add), "lambda_int": float(lam_int),
                    "warm_error": str(exc_warm).splitlines()[0] if str(exc_warm) else "",
                }
                fallback_records.append(rec)
            try:
                fit = fit_c_scipy(XA, Xint, y, float(lam_add), float(lam_int), x0=None,
                                  method_label="scipy_lbfgsb_c_cold")
                _update_stats(stats, n_iter=int(fit["n_iter"]), grad_inf=float(fit["grad_inf"]),
                              fallback=bool(fit["fallback_single_class"]), warm=False)
                fit["warm_start_used"] = False
                fit["interaction_penalty_infinite"] = False
                fit["constrained_interaction_zero"] = False
                return fit
            except RuntimeError as exc_cold:
                last_err = exc_cold
        else:
            last_err = exc_warm
        # Final fallback: penalty-equivalent transformed sklearn design, exact Newton
        # first (robust to extreme separate-penalty conditioning) then L-BFGS.
        final_errors = []
        for solver in ("newton-cholesky", "lbfgs"):
            try:
                fit = fit_c_sklearn_transformed(XA, Xint, y, float(lam_add), float(lam_int), solver=solver)
                _update_stats(stats, n_iter=int(fit["n_iter"]), grad_inf=float(fit["grad_inf"]),
                              fallback=bool(fit["fallback_single_class"]), warm=False)
                if fallback_records is not None:
                    rec = {
                        "type": f"solver_fallback_c_to_sklearn_transformed_{solver}", "context": context or {},
                        "lambda_add": float(lam_add), "lambda_int": float(lam_int),
                        "scipy_error": str(last_err).splitlines()[0] if str(last_err) else "",
                        "grad_inf": float(fit["grad_inf"]), "objective": float(fit["objective"]),
                    }
                    fallback_records.append(rec)
                fit["warm_start_used"] = False
                fit["interaction_penalty_infinite"] = False
                fit["constrained_interaction_zero"] = False
                return fit
            except RuntimeError as exc_solver:
                final_errors.append(f"{solver}:{exc_solver}")
        raise RuntimeError(f"All C solvers failed: scipy={last_err}; {'; '.join(final_errors)}")


def select_lambda_cv_ab(
    X: np.ndarray, y: np.ndarray, fold: np.ndarray, lam_grid: tuple[float, ...], family: str,
    stats: dict[str, Any] | None = None,
    fallback_records: list[dict[str, Any]] | None = None,
    base_context: dict[str, Any] | None = None,
    return_fold_fits: bool = False,
) -> dict[str, Any]:
    lambdas = sorted(float(x) for x in lam_grid)
    cv_nll: list[float] = []
    fold_fits: dict[float, list[dict[str, Any]]] = {}
    if stats is None:
        stats = new_stats()
    for lam in lambdas:
        total = 0.0
        fits_lam: list[dict[str, Any]] = []
        for f in range(int(fold.max()) + 1):
            tr = fold != f
            va = fold == f
            ctx = dict(base_context or {})
            ctx.update({"stage": "cv_fold", "family": family, "fold": int(f), "lambda_candidate": float(lam)})
            fit = fit_ab_stable(X[tr], y[tr], float(lam), stats, fallback_records, ctx)
            eta = fit["intercept"] + X[va] @ fit["coef"]
            val_loss = np.logaddexp(0.0, eta) - y[va].astype(np.float64) * eta
            total += float(np.sum(val_loss))
            fits_lam.append(fit)
        cv_nll.append(float(total))
        fold_fits[lam] = fits_lam
    arr = np.asarray(cv_nll, dtype=np.float64)
    best_idx = int(np.argmin(arr))  # exact tie -> first/smallest lambda
    out = {
        "selected_lambda": float(lambdas[best_idx]),
        "best_index": best_idx,
        "cv_nll_by_lambda_sorted": cv_nll,
        "lambda_grid_sorted": lambdas,
        "fold_fits": fold_fits if return_fold_fits else None,
    }
    return out


def select_c_cv(
    XA: np.ndarray, XB: np.ndarray, y: np.ndarray, fold: np.ndarray,
    lam_grid: tuple[float, ...],
    stats: dict[str, Any] | None = None,
    fallback_records: list[dict[str, Any]] | None = None,
    base_context: dict[str, Any] | None = None,
    a_fold_fits: dict[float, list[dict[str, Any]]] | None = None,
    b_fold_fits: dict[float, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Training-only 3-fold CV over C grid; caches exact A (λ_int=∞) and B (λ_int=λ_add) fits.

    Candidate order: λ_add ascending outer, λ_int ascending inner with +∞ last.
    Exact ties select first candidate in this frozen order.
    """
    lambdas = sorted(float(x) for x in lam_grid)
    if stats is None:
        stats = new_stats(include_warm=True)
    n_la = len(lambdas); n_li_grid = len(lambdas)
    n_li = n_li_grid + 1  # final column = infinity
    p_add = XA.shape[1]
    p_int = XB.shape[1] - p_add
    Xint = np.asarray(XB[:, p_add:], dtype=np.float64)
    folds = sorted(range(int(fold.max()) + 1))
    # Fold views.
    fold_views = []
    for f in folds:
        tr = fold != f; va = fold == f
        fold_views.append((tr, va))

    # Cached A/B fold fits if provided; otherwise compute them (counted as A/B fits in this call).
    if a_fold_fits is None:
        a_fold_fits = {}
        for lam in lambdas:
            fits_lam = []
            for fi, (tr, va) in enumerate(fold_views):
                ctx = dict(base_context or {}); ctx.update({"stage": "c_cached_A_cv_fold", "family": "A", "fold": fi, "lambda_candidate": float(lam)})
                fits_lam.append(fit_ab_stable(XA[tr], y[tr], float(lam), stats, fallback_records, ctx))
            a_fold_fits[lam] = fits_lam
    if b_fold_fits is None:
        b_fold_fits = {}
        for lam in lambdas:
            fits_lam = []
            for fi, (tr, va) in enumerate(fold_views):
                ctx = dict(base_context or {}); ctx.update({"stage": "c_cached_B_cv_fold", "family": "B", "fold": fi, "lambda_candidate": float(lam)})
                fits_lam.append(fit_ab_stable(XB[tr], y[tr], float(lam), stats, fallback_records, ctx))
            b_fold_fits[lam] = fits_lam

    cv_matrix = np.zeros((n_la, n_li), dtype=np.float64)
    # λ_int=∞: exact additive fallback = A held-out NLL (cached A fits).
    for ia, lam in enumerate(lambdas):
        total = 0.0
        for fi, (tr, va) in enumerate(fold_views):
            fitA = a_fold_fits[lam][fi]
            eta = fitA["intercept"] + XA[va] @ fitA["coef"]
            total += float(np.sum(np.logaddexp(0.0, eta) - y[va].astype(np.float64) * eta))
        cv_matrix[ia, n_li_grid] = total
    # λ_int=λ_add: C reduces exactly to B; reuse B held-out NLL (cached B fits).
    for ia, lam in enumerate(lambdas):
        total = 0.0
        for fi, (tr, va) in enumerate(fold_views):
            fitB = b_fold_fits[lam][fi]
            eta = fitB["intercept"] + XB[va] @ fitB["coef"]
            total += float(np.sum(np.logaddexp(0.0, eta) - y[va].astype(np.float64) * eta))
        cv_matrix[ia, ia] = total
    # Off-diagonal finite penalty pairs: direct C fits with a snake warm-start
    # chain per fold (strong to weak penalties, adjacent moves factor <=10).
    off_pairs_ordered: list[tuple[float, float]] = []
    for row_idx, ii in enumerate(range(n_li_grid - 1, -1, -1)):
        ia_order = list(range(n_la - 1, -1, -1)) if row_idx % 2 == 0 else list(range(n_la))
        for ia in ia_order:
            if ia == ii:
                continue
            off_pairs_ordered.append((float(lambdas[ia]), float(lambdas[ii])))
    for fi, (tr, va) in enumerate(fold_views):
        x0 = None
        for la, li in off_pairs_ordered:
            ia = lambdas.index(la); ii = lambdas.index(li)
            ctx = dict(base_context or {})
            ctx.update({"stage": "c_cv_fold", "family": "C", "fold": fi, "lambda_add": la, "lambda_int": li})
            fit = fit_c_stable(
                XA[tr], XB[tr], y[tr], la, li, stats, fallback_records, ctx,
                x0=x0, warm=(x0 is not None),
            )
            # Warm starts only apply to finite off-diagonal C fits; chain next x0.
            x0 = np.concatenate([[float(fit["intercept"])], np.asarray(fit["coef_add"]), np.asarray(fit["coef_int"])])
            eta = fit["intercept"] + XA[va] @ fit["coef_add"] + Xint[va] @ fit["coef_int"]
            cv_matrix[ia, ii] += float(np.sum(np.logaddexp(0.0, eta) - y[va].astype(np.float64) * eta))
    # Guard full matrix finite/non-NaN.
    if not np.all(np.isfinite(cv_matrix)):
        raise RuntimeError("Nonfinite C CV NLL matrix")
    best_flat = int(np.argmin(cv_matrix))
    best_ia, best_ii = np.unravel_index(best_flat, cv_matrix.shape)
    sel_la = float(lambdas[best_ia])
    sel_li = math.inf if best_ii == n_li_grid else float(lambdas[best_ii])
    return {
        "selected_lambda_add": sel_la,
        "selected_lambda_int": sel_li,
        "selected_is_infinity_fallback": bool(math.isinf(sel_li)),
        "selected_is_diagonal_equal_penalty": bool((not math.isinf(sel_li)) and abs(sel_li - sel_la) == 0.0),
        "best_flat_index": best_flat,
        "cv_nll_matrix_by_add_rows_int_cols_inf_last": cv_matrix,
        "lambda_add_grid_sorted": lambdas,
        "lambda_int_grid_sorted_finite_then_inf": lambdas + [math.inf],
        "candidate_order": [list(p) for p in C_CANDIDATE_PAIRS],
    }


def coefficient_norms(coef: np.ndarray, d: int, model: str) -> dict[str, float]:
    coef = np.asarray(coef, dtype=np.float64)
    if model == "A":
        add_norm = float(np.linalg.norm(coef[: 2 * d]))
        return {"additive_l2_norm": add_norm, "interaction_l2_norm": 0.0,
                "w1_l2_norm": float(np.linalg.norm(coef[:d])),
                "w2_l2_norm": float(np.linalg.norm(coef[d:2 * d]))}
    if model in ("B", "C"):
        return {
            "additive_l2_norm": float(np.linalg.norm(coef[: 2 * d])),
            "interaction_l2_norm": float(np.linalg.norm(coef[2 * d:])),
            "w1_l2_norm": float(np.linalg.norm(coef[:d])),
            "w2_l2_norm": float(np.linalg.norm(coef[d:2 * d])),
        }
    raise ValueError(f"Unknown model {model}")


def effective_df(
    X: np.ndarray, intercept: float, coef: np.ndarray,
    slope_penalties: np.ndarray,
) -> float:
    """IRLS effective degrees of freedom trace(G (G + Lambda)^-1) with unpenalized intercept.

    X is slopes-only design; slope_penalties has length X.shape[1].
    """
    X = np.asarray(X, dtype=np.float64)
    coef = np.asarray(coef, dtype=np.float64)
    pen = np.asarray(slope_penalties, dtype=np.float64)
    if X.shape[1] != coef.size or pen.size != coef.size:
        raise ValueError("Effective-df shape mismatch")
    eta = float(intercept) + X @ coef
    q = expit(eta)
    w = q * (1.0 - q)
    Xd = np.concatenate([np.ones((X.shape[0], 1), dtype=np.float64), X], axis=1)
    G = Xd.T @ (w[:, None] * Xd)
    A = G.copy()
    diag_pen = np.concatenate([[0.0], pen])
    A[np.diag_indices_from(A)] += diag_pen
    # G is PSD and A is PD when finite penalty on slopes; Cholesky solve trace(A^-1 G).
    try:
        cf = cho_factor(A, lower=True, check_finite=False)
        M = cho_solve(cf, G, check_finite=False)
        df = float(np.trace(M))
    except Exception:
        # Robust symmetric fallback (should not trigger for valid frozen fits).
        df = float(np.trace(np.linalg.lstsq(A, G, rcond=None)[0]))
    if not np.isfinite(df):
        raise RuntimeError("Nonfinite effective df")
    return df


def slope_penalty_vector(d: int, model: str, lam_add: float, lam_int: float | None = None) -> np.ndarray:
    if model == "A":
        return np.full(2 * d, float(lam_add), dtype=np.float64)
    if model == "B":
        return np.full(2 * d + d * d, float(lam_add), dtype=np.float64)
    if model == "C":
        if lam_int is None or math.isinf(float(lam_int)):
            return np.full(2 * d, float(lam_add), dtype=np.float64)
        return np.concatenate([np.full(2 * d, float(lam_add)), np.full(d * d, float(lam_int))])
    raise ValueError(f"Unknown model {model}")


def loss_from_fit(X: np.ndarray, y: np.ndarray, fit: dict[str, Any]) -> np.ndarray:
    eta = fit["intercept"] + np.asarray(X, dtype=np.float64) @ fit["coef"]
    return np.logaddexp(0.0, eta) - np.asarray(y, dtype=np.float64) * eta


# Re-export commonly used verified A2-S3 constants/helpers.
condition_index = c3.condition_index
base_cell_seed_offset = c3.base_cell_seed_offset
generate_base_rows = c3.generate_base_rows
build_modalities = c3.build_modalities
build_rotated_modalities = c3.build_rotated_modalities
base_draw_hash = c3.base_draw_hash
stratified_fold_ids = c3.stratified_fold_ids
orthogonal_matrix = c3.orthogonal_matrix
population_loss_stats = c3.population_loss_stats
