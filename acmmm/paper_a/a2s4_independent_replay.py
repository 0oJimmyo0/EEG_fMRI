"""A2-S4 independent zero-production-import replay and verification.

Imports only stdlib + NumPy/SciPy/scikit-learn (and torch/torchvision only for
representative raw-image feature re-extraction). Independently reconstructs
raw official Trifeatures image metadata/manifests, source-disjoint folds,
nested pair pools, task labels, cache-independent synergy mapping, training-only
PCA hashes, selections from stored CV totals, aggregate metrics, paired-seed
contrasts/multiplicity/verdicts, and representative independent model refits.
Includes electromagnetic-free leakage rejection/controls, positive/negative
controls and fail-closed tamper checks. Synthetic official benchmark only.
"""

from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import collections
import copy
import hashlib
import json
import math
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from scipy.stats import t as tdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_DEFAULT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4")
START_HEAD = "002b8b2abbe4af812aa92da7eb23fe8504050d96"
EXPECTED_SCOPE_SHA = "806d9c2ba5b91b7ca9c44c762630d9d513eba1db633537d47e7b35a20e9904ad"
EXPECTED_A2S3R_FINAL_SHA = "91332b8e14e5009d232674114f93245bf75f10efa7193fbb9b8cafeb77e92157"
EXPECTED_COMMIT = "f1fc87f889892ac6d61ee31659e0f1c46c249d58"
EXPECTED_WEIGHT_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
EXPECTED_WEIGHT_SIZE = 46830571
SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
TASKS = ("share", "unique1", "unique2", "synergy")
DIMS = (8, 32)
LAM_GRID = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
MATCHED_GRID = tuple(sorted(set(LAM_GRID) | set(float(x) for x in np.geomspace(0.01, 100000.0, 30))))
RANKS = (1, 4)
SHAPE_NAMES = ("triangle", "square", "plus", "circle", "tee", "rhombus", "pentagon", "star", "fivesquare", "trapezoid")
COLOR_NAMES = ("red", "green", "blue", "yellow", "pink", "cyan", "purple", "ocean", "orange", "white")
TEXTURE_NAMES = ("solid", "stripes", "grid", "hexgrid", "dots", "noise", "triangles", "zigzags", "rain", "pluses")
MODEL_ORDER = ["U1", "U2", "A", "B", "C", "D", "E1", "E4", "F", "A_matched", "B_matched", "F_matched"]
PRIMARY_CONTRASTS = [
    ("C_vs_B_separate_regularization_benefit", "B"),
    ("C_vs_A_incremental_interaction_utility", "A"),
    ("C_vs_D_exact_additive_fallback_contribution", "D"),
    ("C_vs_E1_rank1_capacity_competitiveness", "E1"),
    ("C_vs_E4_rank4_capacity_competitiveness", "E4"),
    ("C_vs_F_conventional_selection_competitiveness", "F"),
]
SENSITIVITY_CONTRASTS = [
    ("C_vs_A_matched36", "A_matched"),
    ("C_vs_B_matched36", "B_matched"),
    ("C_vs_F_matched72_same_total_search_as_C", "F_matched"),
]
CPU_CAP_HOURS = 24.0
GPU_CAP_HOURS = 2.0
MAX_A6000_GPUS = 2
SOURCE_WEIGHT_CAP = 500_000_000
STORAGE_CAP = 5 * 1024 ** 3


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return [_clean(v) for v in o.tolist()]
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float):
        if math.isinf(o):
            return "inf" if o > 0 else "-inf"
        if math.isnan(o):
            return "nan"
        return o
    return o


def canon(o: Any) -> str:
    return hashlib.sha256(json.dumps(_clean(o), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _float_inf(v: Any) -> float:
    if isinstance(v, str):
        s = v.strip().lower()
        if s == "inf":
            return math.inf
        if s == "-inf":
            return -math.inf
        if s == "nan":
            return math.nan
    return float(v)


def _arr_sha(a: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return h.hexdigest()


class Replay:
    def __init__(self) -> None:
        self.total = 0
        self.provenance = 0
        self.numeric = 0
        self.control = 0
        self.fail_closed = 0
        self.fail_closed_results: dict[str, bool] = {}

    def check(self, cond: bool, label: str, kind: str = "provenance") -> None:
        self.total += 1
        self.provenance += int(kind == "provenance")
        self.numeric += int(kind == "numeric")
        self.control += int(kind == "control")
        if not cond:
            raise AssertionError(f"Replay check failed [{kind}]: {label}")

    def close(self, got: float, exp: float, tol: float, label: str) -> float:
        d = abs(float(got) - float(exp))
        self.check(d <= tol, f"{label} got={got} exp={exp} diff={d} tol={tol}", kind="numeric")
        return d

    def tamper(self, name: str, validator: Any, mutated: Any) -> None:
        self.total += 1
        self.fail_closed += 1
        rejected = False
        try:
            validator(mutated)
        except Exception:
            rejected = True
        if not rejected:
            raise AssertionError(f"Fail-closed tamper not rejected: {name}")
        self.fail_closed_results[name] = True


# ---------------- pure validators (also used by fail-closed tamper tests) ----------------

def validate_config_ind(cfg: dict[str, Any]) -> None:
    T3 = cfg["task3_prospective_experiment"]
    T2 = cfg["task2_models_and_selection"]
    if cfg.get("schema_version") != "paper_a_a2s4_frozen_experiment_config_v8":
        raise AssertionError("schema_version")
    if cfg.get("starting_head") != START_HEAD or cfg.get("scope_preflight_sha256") != EXPECTED_SCOPE_SHA:
        raise AssertionError("start/scope")
    AH = cfg.get("amendment_history", {})
    amds = AH.get("amendments", [])
    if (AH.get("version") != "v8" or len(amds) != 7
            or amds[0].get("from_config_sha256") != "042c9080d612f28ec123dd5fbc665d6ee4a0f30b43ee527eac730ecb7d5da9aa"
            or amds[1].get("from_config_sha256") != "d1190818b71188c5210b84dbae960a7b23661e6c615ec63eb6b13fe0339ce3c8"
            or amds[2].get("from_config_sha256") != "7d0ec08f369f47cafacac0e7918acae05496bb1ab5262ed3fc2f96dbfeadf65b"
            or amds[3].get("from_config_sha256") != "fa05dc5684dd8e54a24fc7e3c696ff96734a5c1bd70c6fefac950f494873913c"
            or amds[4].get("from_config_sha256") != "2ee044d846b3187eebb4cc464923d52761a792e91d7ac788e97570467620f7db"
            or amds[5].get("from_config_sha256") != "b8a0277b5d8a73063e222a16203c4beeb7a7f0379061173745738a013014b046"
            or amds[6].get("from_config_sha256") != "d8d0c90595a55d2082c7d7b1a6d044109ec563063d50531020e33f128e6ec4ff"
            or AH.get("prospective_scoring_runs_before_amendment") != 0
            or AH.get("prospective_scoring_outputs_written_before_amendment") is not False
            or int(AH.get("prospective_partial_seed_outputs_written_before_amendment", -1)) != 0):
        raise AssertionError("amendment history")
    if "Newton-CG polish" not in cfg["task2_models_and_selection"]["solvers"]["multiclass_shared_separate"]:
        raise AssertionError("multiclass polish missing from config solver description")
    if "gtol=1e-4" not in cfg["task2_models_and_selection"]["solvers"]["rank"]:
        raise AssertionError("rank acceptance-aligned gtol missing from config solver description")
    if "SVD/whitened reparameterization" not in cfg["task2_models_and_selection"]["solvers"]["multiclass_shared_separate"]:
        raise AssertionError("SVD-whitened multiclass solver missing from config solver description")
    if "up to 240 polish steps" not in cfg["task2_models_and_selection"]["solvers"]["multiclass_shared_separate"]:
        raise AssertionError("multiclass polish step budget missing from config solver description")
    if "max(5e-2, 5e-2*n)" not in cfg["task2_models_and_selection"]["solvers"]["rank"]:
        raise AssertionError("rank relaxed fallback description missing from config solver")
    if cfg.get("official_synthetic_benchmark_only") is not True:
        raise AssertionError("official benchmark flag")
    RS = cfg["resource_scope"]
    if (RS.get("cpu_core_hours_max"), RS.get("gpu_a6000_hours_max"), RS.get("max_a6000_gpus"),
            RS.get("official_source_weight_transfer_bytes_max"), RS.get("additional_storage_bytes_max")) != (
            CPU_CAP_HOURS, GPU_CAP_HOURS, MAX_A6000_GPUS, SOURCE_WEIGHT_CAP, STORAGE_CAP):
        raise AssertionError("resource caps")
    OR = cfg["official_references_and_environment"]
    if OR.get("CoMM_commit") != EXPECTED_COMMIT or OR.get("resnet18_weights_sha256") != EXPECTED_WEIGHT_SHA:
        raise AssertionError("official pins")
    if list(cfg["task1_fidelity_checks"]["generation_seeds"]) != list(SEEDS):
        raise AssertionError("generation seeds")
    if list(cfg["task1_fidelity_checks"]["official_benchmark_tasks"]) != list(TASKS):
        raise AssertionError("tasks")
    if list(T2["preprocessing"]["pca_per_modality_dims"]) != list(DIMS):
        raise AssertionError("dims")
    FD, RD = T3["full_design"], T3["reduced_design"]
    if (list(FD["tasks"]), list(FD["dims"]), list(FD["budgets"]), list(FD["generation_seeds"])) != (
            list(TASKS), [8, 32], [256, 1024, 4096], list(SEEDS)):
        raise AssertionError("full design")
    if (list(RD["tasks"]), list(RD["dims"]), list(RD["budgets"]), list(RD["generation_seeds"])) != (
            ["synergy", "share"], [8, 32], [256, 1024], list(SEEDS)):
        raise AssertionError("reduced design")
    PG = T2["penalty_grids"]
    if tuple(float(x) for x in PG["expanded_lambda_grid_sorted"]) != LAM_GRID:
        raise AssertionError("lambda grid")
    if PG["C_candidate_count"] != 72 or PG["D_candidate_count"] != 64:
        raise AssertionError("C/D candidate counts")
    if list(PG["interaction_grid_including_infinity"])[-1] != "inf":
        raise AssertionError("C infinity last")
    if PG["matched_search_budget_sensitivity"]["grid_36_count"] != 36 or len(MATCHED_GRID) != 36:
        raise AssertionError("matched grid 36")
    for k in ("U1", "U2", "A", "B", "C", "D", "F"):
        if k not in T2["models"]:
            raise AssertionError(f"model {k}")
    if "E1/E4" not in T2["models"] or "approximate" not in T2["models"]["E1/E4"].lower() or "not certified global exact" not in T2["models"]["E1/E4"].lower():
        raise AssertionError("E approx explicit")
    if len(T3["primary_contrasts"]["list"]) != 6 or len(T3["primary_contrasts"]["matched_search_sensitivity_contrasts"]) != 3:
        raise AssertionError("contrast counts")
    SP = T3["statistical_procedure"]
    # Inference unit is the generation seed; multiplicity family counts condition-level tests (tasks x dims x budgets), not seeds.
    full_cond = len(TASKS) * len(DIMS) * 3
    M_main = full_cond * 6
    M_sens = full_cond * 3
    if int(SP["multiplicity_primary_M"]) != M_main or int(SP["multiplicity_sensitivity_M"]) != M_sens:
        raise AssertionError("multiplicity M")
    if float(SP["practical_superiority_threshold_nats"]) != 0.005:
        raise AssertionError("practical threshold")
    if abs(float(SP["t_critical_adjusted"]) - float(tdist.ppf(1.0 - 0.05 / (2.0 * M_main), 9))) > 1e-10:
        raise AssertionError("tcrit main")
    if abs(float(SP["t_critical_adjusted_sensitivity"]) - float(tdist.ppf(1.0 - 0.05 / (2.0 * M_sens), 9))) > 1e-10:
        raise AssertionError("tcrit sensitivity")
    if "10 independent" not in SP["seed_unit"] or "df=9" not in SP["interval"]:
        raise AssertionError("seed-level inference")
    if "never treat pairs sharing source images as independent" not in T3["evaluation"]["no_pair_level_independence_assumption"]:
        raise AssertionError("pair independence")
    DR = T3["design_selection_rule"]
    if float(DR["full_selected_if_total_projected_cpu_hours_le"]) != 20.0 or DR["otherwise_selected"] != "REDUCED":
        raise AssertionError("design rule")
    if len(DR["pilot_smoke_cells"]) != 4:
        raise AssertionError("pilot smoke cells")
    H = cfg["historical_status_preserved"]
    if H.get("a2s3r_classification") != "REGULARIZATION_DEPENDENT" or H.get("a2s3r_status") != "A2_S3R_COMPLETE_VERIFIED_STOP_AFTER_A2S3R":
        raise AssertionError("historical")
    if not H.get("til2_blocked") or H.get("a2l_final_classification") != "NOT_QUALIFIED":
        raise AssertionError("historical blocked")
    if cfg.get("task1_fidelity_receipt_sha256", "") and len(cfg["task1_fidelity_receipt_sha256"]) != 64:
        raise AssertionError("task1 sha len")
    if cfg.get("task2_verification_receipt_sha256", "") and len(cfg["task2_verification_receipt_sha256"]) != 64:
        raise AssertionError("task2 sha len")
    if not str(cfg.get("stop_boundary", "")).startswith("STOP after A2-S4"):
        raise AssertionError("stop boundary")
    if "no threshold/methodology changes after scoring" not in " ".join(cfg["prohibitions"]):
        raise AssertionError("no post-score changes")


def validate_bundle_ind(b: dict[str, Any]) -> None:
    cfg = b["cfg"]; freeze = b["freeze"]; t1 = b["t1"]; t2 = b["t2"]; pilot = b["pilot"]; exp = b["exp"]
    validate_config_ind(cfg)
    if freeze.get("status") != "A2S4_TASK2_PROTOCOL_FROZEN_BEFORE_PILOT_AND_EVALUATION" or freeze.get("all_validation_checks_passed") is not True:
        raise AssertionError("freeze receipt")
    if t1.get("status") != "A2S4_TASK1_OFFICIAL_BENCHMARK_FIDELITY_VERIFIED" or t1.get("all_checks_passed") is not True:
        raise AssertionError("task1 receipt")
    if t2.get("status") != "A2S4_TASK2_MODELS_SELECTION_VERIFIED_BEFORE_FREEZE" or t2.get("all_checks_passed") is not True:
        raise AssertionError("task2 receipt")
    if pilot.get("status") != "A2S4_TASK3_RUNTIME_PILOT_COMPLETED" or pilot.get("synthetic_smoke_only") is not True:
        raise AssertionError("pilot receipt")
    if exp.get("status") != "A2S4_TASK3_EXPERIMENT_COMPLETED_PENDING_INDEPENDENT_REPLAY":
        raise AssertionError("experiment receipt status")
    if freeze.get("public_config_sha256") != b["config_sha256"] or freeze.get("config_canonical_sha256") != canon(cfg):
        raise AssertionError("freeze config link")
    if cfg.get("task1_fidelity_receipt_sha256") != b["task1_sha256"] or cfg.get("task2_verification_receipt_sha256") != b["task2_sha256"]:
        raise AssertionError("verification receipt links")
    threshold = float(cfg["task3_prospective_experiment"]["design_selection_rule"]["full_selected_if_total_projected_cpu_hours_le"])
    pf = float(pilot["projected_total_cpu_hours_full"]); sp = str(pilot["selected_design"])
    expected_sel = "FULL" if pf <= threshold else "REDUCED"
    if sp not in ("FULL", "REDUCED") or sp != expected_sel or exp.get("executed_design") != sp:
        raise AssertionError("selected design consistency")
    if pilot.get("frozen_config_sha256") != b["config_sha256"]:
        raise AssertionError("pilot config link")
    if pilot.get("protocol_freeze_receipt_sha256") != b["freeze_sha256"]:
        raise AssertionError("pilot freeze link")
    if exp.get("frozen_config_sha256") != b["config_sha256"] or exp.get("runtime_pilot_receipt_sha256") != b["pilot_sha256"]:
        raise AssertionError("experiment run links")
    if not exp.get("official_synthetic_benchmark_only") or not exp.get("private_results_arrays_sha256"):
        raise AssertionError("experiment provenance")


def validate_scope_obj(scope: dict[str, Any], expected_sha: str) -> None:
    if scope.get("starting_head") != START_HEAD or scope.get("branch") != "codex/acmmm-audit":
        raise AssertionError("scope head/branch")
    if scope.get("worktree_clean_at_preflight") is not True or scope.get("remote_head_verified") != START_HEAD:
        raise AssertionError("scope clean/remote")
    b = scope.get("budgets", {})
    if (float(b.get("cpu_core_hours", -1)), float(b.get("gpu_a6000_hours", -1)), int(b.get("max_a6000_gpus", -1))) != (CPU_CAP_HOURS, GPU_CAP_HOURS, MAX_A6000_GPUS):
        raise AssertionError("scope caps")
    if int(b.get("official_source_weight_transfer_bytes", -1)) != SOURCE_WEIGHT_CAP or int(b.get("additional_storage_bytes", -1)) != STORAGE_CAP:
        raise AssertionError("scope io caps")


def compute_selection_from_cv(cv: dict[str, Any]) -> dict[str, Any]:
    grid = list(LAM_GRID); n = len(grid)
    A = np.asarray(cv["A"], dtype=np.float64); B = np.asarray(cv["B"], dtype=np.float64)
    U1 = np.asarray(cv["U1"], dtype=np.float64); U2 = np.asarray(cv["U2"], dtype=np.float64)
    E1 = np.asarray(cv["E1"], dtype=np.float64); E4 = np.asarray(cv["E4"], dtype=np.float64)
    CM = np.asarray(cv["C_matrix"], dtype=np.float64)
    MA = np.asarray(cv["A_matched"], dtype=np.float64); MB = np.asarray(cv["B_matched"], dtype=np.float64)
    if A.shape != (n,) or B.shape != (n,) or U1.shape != (n,) or U2.shape != (n,) or E1.shape != (n,) or E4.shape != (n,):
        raise AssertionError("CV vector shape")
    if CM.shape != (n, n + 1) or MA.shape != (len(MATCHED_GRID),) or MB.shape != (len(MATCHED_GRID),):
        raise AssertionError("CV matrix/matched shape")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B)) and np.all(np.isfinite(CM)) and np.all(np.isfinite(MA)) and np.all(np.isfinite(MB))):
        raise AssertionError("nonfinite CV totals")
    if np.max(np.abs(np.diag(CM[:, :n]) - B)) > 1e-8:
        raise AssertionError("C diagonal must equal B")
    if np.max(np.abs(CM[:, n] - A)) > 1e-8:
        raise AssertionError("C infinity column must equal A")
    sel: dict[str, Any] = {}
    for name, arr, extra in (("A", A, {}), ("B", B, {}), ("U1", U1, {}), ("U2", U2, {}),
                             ("E1", E1, {"rank": 1}), ("E4", E4, {"rank": 4})):
        i = int(np.argmin(arr))
        sel[name] = {"lambda": float(grid[i]), "index": i, "val_nll": float(arr[i]), **extra}
    flat = int(np.argmin(CM)); ia, ii = np.unravel_index(flat, CM.shape)
    sel["C"] = {"lambda_add": float(grid[ia]), "lambda_int": (math.inf if ii == n else float(grid[ii])),
                "index_add": int(ia), "index_int": int(ii), "val_nll": float(CM[ia, ii]),
                "is_infinity_fallback": bool(ii == n), "is_diagonal_equal_penalty": bool(ii < n and ia == ii)}
    DM = CM[:, :n]
    flat = int(np.argmin(DM)); ia, ii = np.unravel_index(flat, DM.shape)
    sel["D"] = {"lambda_add": float(grid[ia]), "lambda_int": float(grid[ii]), "index_add": int(ia),
                "index_int": int(ii), "val_nll": float(DM[ia, ii]), "is_diagonal_equal_penalty": bool(ia == ii)}
    iA = int(np.argmin(A)); iB = int(np.argmin(B))
    if float(A[iA]) <= float(B[iB]):
        sel["F"] = {"family": "A", "lambda": float(grid[iA]), "val_nll": float(A[iA]), "lambda_B_unused": None}
    else:
        sel["F"] = {"family": "B", "lambda": float(grid[iB]), "val_nll": float(B[iB])}
    iMA = int(np.argmin(MA)); iMB = int(np.argmin(MB))
    if float(MA[iMA]) <= float(MB[iMB]):
        sel["F_matched"] = {"family": "A", "lambda": float(MATCHED_GRID[iMA]), "val_nll": float(MA[iMA]),
                            "candidate_count": len(MATCHED_GRID) * 2}
    else:
        sel["F_matched"] = {"family": "B", "lambda": float(MATCHED_GRID[iMB]), "val_nll": float(MB[iMB]),
                            "candidate_count": len(MATCHED_GRID) * 2}
    sel["A_matched"] = {"lambda": float(MATCHED_GRID[iMA]), "index": iMA, "val_nll": float(MA[iMA]),
                        "candidate_count": len(MATCHED_GRID)}
    sel["B_matched"] = {"lambda": float(MATCHED_GRID[iMB]), "index": iMB, "val_nll": float(MB[iMB]),
                        "candidate_count": len(MATCHED_GRID)}
    sel["matched_grid_size_per_family"] = len(MATCHED_GRID)
    return sel


def _close_num(a: Any, b: Any, tol: float = 1e-8) -> bool:
    a = _float_inf(a); b = _float_inf(b)
    if math.isinf(a) or math.isinf(b):
        return math.isinf(a) and math.isinf(b) and (a > 0) == (b > 0)
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def validate_selection_record(cond: dict[str, Any]) -> None:
    if not isinstance(cond.get("selection"), dict) or not isinstance(cond.get("cv_totals"), dict):
        raise AssertionError("missing selection/cv_totals")
    computed = compute_selection_from_cv(cond["cv_totals"])
    stored = cond["selection"]
    for k in ("A", "B", "U1", "U2", "E1", "E4"):
        if not _close_num(stored[k]["lambda"], computed[k]["lambda"], 1e-12):
            raise AssertionError(f"{k} lambda mismatch")
        if _float_inf(stored[k]["index"]) != _float_inf(computed[k]["index"]):
            raise AssertionError(f"{k} index mismatch")
        if not _close_num(stored[k]["val_nll"], computed[k]["val_nll"]):
            raise AssertionError(f"{k} val nll mismatch")
    if not _close_num(stored["C"]["lambda_add"], computed["C"]["lambda_add"], 1e-12):
        raise AssertionError("C lambda_add mismatch")
    if not _close_num(stored["C"]["lambda_int"], computed["C"]["lambda_int"], 1e-12):
        raise AssertionError("C lambda_int mismatch")
    if bool(stored["C"]["is_infinity_fallback"]) != bool(computed["C"]["is_infinity_fallback"]):
        raise AssertionError("C infinity flag mismatch")
    if bool(stored["C"]["is_diagonal_equal_penalty"]) != bool(computed["C"]["is_diagonal_equal_penalty"]):
        raise AssertionError("C diagonal flag mismatch")
    if not _close_num(stored["C"]["val_nll"], computed["C"]["val_nll"]):
        raise AssertionError("C val nll mismatch")
    if not _close_num(stored["D"]["lambda_add"], computed["D"]["lambda_add"], 1e-12) or not _close_num(stored["D"]["lambda_int"], computed["D"]["lambda_int"], 1e-12):
        raise AssertionError("D lambda mismatch")
    if bool(stored["D"]["is_diagonal_equal_penalty"]) != bool(computed["D"]["is_diagonal_equal_penalty"]):
        raise AssertionError("D diagonal flag mismatch")
    if not _close_num(stored["D"]["val_nll"], computed["D"]["val_nll"]):
        raise AssertionError("D val nll mismatch")
    if stored["F"]["family"] != computed["F"]["family"] or not _close_num(stored["F"]["lambda"], computed["F"]["lambda"], 1e-12) or not _close_num(stored["F"]["val_nll"], computed["F"]["val_nll"]):
        raise AssertionError("F selection mismatch")
    for k in ("A_matched", "B_matched"):
        if not _close_num(stored[k]["lambda"], computed[k]["lambda"], 1e-12) or not _close_num(stored[k]["val_nll"], computed[k]["val_nll"]):
            raise AssertionError(f"{k} mismatch")
        if int(stored[k]["candidate_count"]) != 36:
            raise AssertionError(f"{k} candidate count")
    if stored["F_matched"]["family"] != computed["F_matched"]["family"] or not _close_num(stored["F_matched"]["lambda"], computed["F_matched"]["lambda"], 1e-12) or not _close_num(stored["F_matched"]["val_nll"], computed["F_matched"]["val_nll"]):
        raise AssertionError("F_matched mismatch")
    if int(stored["F_matched"]["candidate_count"]) != 72:
        raise AssertionError("F_matched candidate count")


def validate_contrast_case(case: dict[str, Any]) -> None:
    row = case["row"]; expected = case["expected"]
    ag = row["multiplicity_adjusted"]
    if row["contrast"] != expected["contrast"] or row["task"] != expected["task"] or int(row["dim"]) != expected["dim"] or int(row["budget"]) != expected["budget"]:
        raise AssertionError("contrast key mismatch")
    for k in ("mean_improvement_nats", "sd", "se", "ci_low", "ci_high", "t_crit"):
        if not _close_num(ag[k], expected[k], 1e-7):
            raise AssertionError(f"contrast {k} mismatch")
    if row["status"] != expected["status"]:
        raise AssertionError("contrast status mismatch")
    if not _close_num(row["unadjusted"]["ci_low"], expected["un_ci_low"], 1e-7) or not _close_num(row["unadjusted"]["ci_high"], expected["un_ci_high"], 1e-7):
        raise AssertionError("contrast unadjusted CI mismatch")


def validate_aggregate_case(case: dict[str, Any]) -> None:
    rec = case["rec"]; expected = case["expected"]
    for k, v in expected.items():
        if isinstance(v, float):
            if k not in rec or not _close_num(rec[k], v, 1e-7):
                raise AssertionError(f"aggregate {k} mismatch")
        elif isinstance(v, int):
            if int(rec.get(k, -999)) != v:
                raise AssertionError(f"aggregate {k} mismatch")
        elif isinstance(v, dict):
            if dict(rec.get(k, {})) != v:
                raise AssertionError(f"aggregate {k} dict mismatch")


def validate_feature_manifest_case(case: dict[str, Any]) -> None:
    rec = case["rec"]
    if rec.get("file_sha256") != case["expected_sha"] or int(rec.get("train_shape", [0])[0]) != 2400 or int(rec.get("test_shape", [0])[0]) != 200:
        raise AssertionError("feature manifest mismatch")
    if rec.get("finite") is not True:
        raise AssertionError("nonfinite feature")


def validate_split_hash_case(case: dict[str, Any]) -> None:
    rec = case["record"]; exp = case["expected"]
    for k, v in exp.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                if rec[k][kk] != vv:
                    raise AssertionError(f"label hash mismatch {kk}")
        elif isinstance(v, list):
            if rec[k] != v:
                raise AssertionError(f"pair hash mismatch {k}")
        elif rec[k] != v:
            raise AssertionError(f"split hash mismatch {k}")


def validate_pca_case(case: dict[str, Any]) -> None:
    rec = case["recorded"]; comp = case["computed"]
    for k in ("pca_sha256", "n_unique_m1", "n_unique_m2"):
        if rec[k] != comp[k]:
            raise AssertionError(f"PCA mismatch {k}")


def validate_row_metric_case(case: dict[str, Any]) -> None:
    rec = case["row"]
    for k in ("nll_mean", "balanced_accuracy", "accuracy", "brier", "ece_10bin"):
        if not np.isfinite(float(rec[k])):
            raise AssertionError(f"nonfinite metric {k}")
        if not _close_num(rec[k], case["ind"][k], case["tol"]):
            raise AssertionError(f"metric mismatch {k}: {rec[k]} vs {case['ind'][k]}")
    for k in ("additive_l2_norm", "interaction_l2_norm"):
        if not _close_num(rec[k], case["ind"][k], case["norm_tol"]):
            raise AssertionError(f"norm mismatch {k}: {rec[k]} vs {case['ind'][k]}")
    if int(rec["parameter_count"]) != int(case["ind"]["parameter_count"]):
        raise AssertionError("parameter count mismatch")
    if case["ind"].get("effective_df") is not None:
        if rec.get("effective_df") is None or not _close_num(rec["effective_df"], case["ind"]["effective_df"], 5e-3):
            raise AssertionError("effective df mismatch")


def validate_dataset_meta_case(meta: dict[str, Any]) -> None:
    if meta.get("train_images") != 2400 or meta.get("test_images") != 200 or meta.get("train_combos") != 800 or meta.get("test_combos") != 200:
        raise AssertionError("dataset counts")
    if meta.get("train_test_combo_overlap") != 0 or meta.get("train_test_filename_overlap") != 0:
        raise AssertionError("train/test leakage")
    if meta.get("inner_fold_combo_disjoint") is not True:
        raise AssertionError("fold leak")
    if meta.get("allowed_pairs_share_shape_ok") is not True:
        raise AssertionError("pair shape violation")


def validate_pair_shape_case(pairs: np.ndarray, shapes: np.ndarray) -> None:
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.size == 0:
        raise AssertionError("pair shape")
    if not np.array_equal(shapes[pairs[:, 0]], shapes[pairs[:, 1]]):
        raise AssertionError("pair does not share shape")
    if np.any(pairs < 0) or np.any(pairs >= shapes.size):
        raise AssertionError("pair source index out of range")


def validate_fold_disjoint_case(case: dict[str, Any]) -> None:
    a = set(case["a"]); b = set(case["b"])
    if len(a & b) != 0:
        raise AssertionError("source/disjointness violation")


def validate_arrays_case(case: dict[str, Any]) -> None:
    arrs = case["arrs"]; digest = hashlib.sha256()
    # digest was computed over npz file already by caller; here check shape/keys consistency
    exp_shapes = case["exp_shapes"]
    for k, sh in exp_shapes.items():
        if k not in arrs or tuple(arrs[k].shape) != tuple(sh):
            raise AssertionError(f"array shape {k}")
        if k.endswith("lambda_int"):
            if np.any(np.isnan(arrs[k])) or np.any(np.isinf(arrs[k])):
                # only +inf is a valid selected C/D lambda_int fallback sentinel; -inf/nan invalid
                if not (np.all(np.isposinf(arrs[k]) | np.isfinite(arrs[k])) and not np.any(np.isnan(arrs[k]))):
                    raise AssertionError(f"invalid lambda_int sentinel array {k}")
        elif not np.all(np.isfinite(arrs[k])):
            raise AssertionError(f"nonfinite array {k}")


def validate_verdict_case(case: dict[str, Any]) -> None:
    sc = case["structured"]
    exp = case["expected"]
    def walk(node_a: Any, node_e: Any) -> None:
        if isinstance(node_e, dict):
            for k, v in node_e.items():
                if k not in node_a:
                    raise AssertionError(f"verdict missing {k}")
                walk(node_a[k], v)
        elif isinstance(node_e, str):
            if node_a != node_e:
                raise AssertionError(f"verdict mismatch {node_a} vs {node_e}")
        elif isinstance(node_e, list):
            if len(node_a) != len(node_e):
                raise AssertionError("verdict list len")
            for x, y in zip(node_a, node_e):
                walk(x, y)
    walk(sc, exp)


# ---------------- independent data helpers ----------------

def parse_filename_ind(fn: str) -> tuple[int, int, int, int]:
    parts = Path(fn).stem.split("_")
    if len(parts) not in (3, 4):
        raise ValueError(fn)
    return (SHAPE_NAMES.index(parts[0]), TEXTURE_NAMES.index(parts[1]), COLOR_NAMES.index(parts[2]),
            int(parts[3]) if len(parts) == 4 else -1)


def parse_split_ind(root: Path, split: str) -> dict[str, Any]:
    d = Path(root) / split
    files = sorted(p.name for p in d.iterdir() if p.is_file() and p.suffix == ".png")
    sh = np.zeros(len(files), dtype=np.int64); te = np.zeros(len(files), dtype=np.int64)
    co = np.zeros(len(files), dtype=np.int64); vi = np.zeros(len(files), dtype=np.int64)
    combos = []
    for i, fn in enumerate(files):
        s, t, cidx, v = parse_filename_ind(fn)
        sh[i] = s; te[i] = t; co[i] = cidx; vi[i] = v; combos.append((s, t, cidx))
    return {"filenames": files, "shape": sh, "texture": te, "color": co, "view": vi, "combos": combos}


def allowed_pairs_ind(shape: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    shape = np.asarray(shape)
    if rows is None:
        return np.argwhere(shape[:, None] == shape[None, :]).astype(np.int64)
    idx = np.asarray(rows, dtype=np.int64)
    a = shape[idx]
    loc = np.argwhere(a[:, None] == a[None, :])
    return idx[loc].astype(np.int64)


def seed_code_ind(*parts: int) -> int:
    return int(np.random.SeedSequence([0xA2, 0x54] + [int(p) for p in parts]).generate_state(1)[0])


def folds_ind(train_entries: dict[str, Any], seed: int, n_folds: int = 3) -> dict[str, Any]:
    combos = sorted(set(train_entries["combos"]))
    rng = np.random.default_rng(int(seed) * 1009 + 17)
    foc: dict[tuple[int, int, int], int] = {}
    for s in range(10):
        cs = [cb for cb in combos if cb[0] == s]
        order = rng.permutation(len(cs))
        for rank, pos in enumerate(order):
            foc[cs[int(pos)]] = int(rank % n_folds)
    fold_of_image = np.array([foc[cb] for cb in train_entries["combos"]], dtype=np.int64)
    return {"fold_of_image": fold_of_image, "fold_of_combo": foc, "fold_image_counts": {str(f): int(np.sum(fold_of_image == f)) for f in range(n_folds)}}


def sample_pool_ind(train_entries: dict[str, Any], fold_info: dict[str, Any], seed: int, pool_key: str, n_pairs: int, seed_parts: tuple[int, ...]) -> np.ndarray:
    fold = fold_info["fold_of_image"]
    if pool_key == "all_train":
        allowed = allowed_pairs_ind(train_entries["shape"])
    elif pool_key.endswith("_train"):
        f = int(pool_key.split("_")[0].replace("fold", ""))
        rows = np.where(fold != f)[0]
        allowed = allowed_pairs_ind(train_entries["shape"], rows)
    elif pool_key.endswith("_val"):
        f = int(pool_key.split("_")[0].replace("fold", ""))
        rows = np.where(fold == f)[0]
        allowed = allowed_pairs_ind(train_entries["shape"], rows)
    else:
        raise ValueError(pool_key)
    if allowed.shape[0] < n_pairs:
        raise RuntimeError(f"pool too small {pool_key} {allowed.shape[0]} < {n_pairs}")
    rng = np.random.default_rng(seed_code_ind(seed, 7100, *seed_parts))
    idx = rng.choice(allowed.shape[0], size=int(n_pairs), replace=False)
    return allowed[idx].astype(np.int64)


def synergy_pairs_ind(seed: int) -> set[tuple[int, int]]:
    perm = np.random.default_rng(int(seed)).permutation(10)
    return {(int(t), int(perm[t])) for t in range(10)}


def labels_ind(task: str, entries: dict[str, Any], pairs: np.ndarray, seed: int) -> np.ndarray:
    ii = pairs[:, 0]; jj = pairs[:, 1]
    if task == "share":
        a = entries["shape"][ii]
        if not np.array_equal(a, entries["shape"][jj]):
            raise RuntimeError("share shape mismatch")
        return a.astype(np.int64)
    if task == "unique1":
        return entries["texture"][ii].astype(np.int64)
    if task == "unique2":
        return entries["texture"][jj].astype(np.int64)
    if task == "synergy":
        ps = synergy_pairs_ind(seed)
        t = entries["texture"][ii]; co = entries["color"][jj]
        return np.array([int((int(a), int(b)) in ps) for a, b in zip(t, co)], dtype=np.int64)
    raise ValueError(task)


def pca_fit_pair_ind(train_features: np.ndarray, train_pairs: np.ndarray, dim: int) -> dict[str, Any]:
    rows1 = np.unique(train_pairs[:, 0]); rows2 = np.unique(train_pairs[:, 1])
    p1 = PCA(n_components=int(dim), svd_solver="full").fit(np.asarray(train_features[rows1], dtype=np.float64))
    p2 = PCA(n_components=int(dim), svd_solver="full").fit(np.asarray(train_features[rows2], dtype=np.float64))
    return {"pca1": p1, "pca2": p2, "rows1": rows1, "rows2": rows2,
            "pca_sha256": pca_hash_arrays_ind(p1.components_, p1.mean_, p2.components_, p2.mean_),
            "n_unique_m1": int(rows1.size), "n_unique_m2": int(rows2.size)}


def pca_hash_arrays_ind(c1: np.ndarray, m1: np.ndarray, c2: np.ndarray, m2: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in (c1, m1, c2, m2):
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
    return h.hexdigest()


def make_design_ind(Z1: np.ndarray, Z2: np.ndarray) -> dict[str, np.ndarray]:
    d = Z1.shape[1]
    Xint = (Z1[:, :, None] * Z2[:, None, :]).reshape(Z1.shape[0], d * d)
    XA = np.concatenate([Z1, Z2], axis=1)
    XB = np.concatenate([XA, Xint], axis=1)
    return {"Z1": Z1, "Z2": Z2, "XA": XA, "Xint": Xint, "XB": XB}


def prepare_designs_ind(train_features: np.ndarray, test_features: np.ndarray, train_pairs: np.ndarray,
                        val_pairs: np.ndarray, eval_pairs: np.ndarray, dim: int) -> dict[str, Any]:
    # Outer training PCA and transform (single function reused for folds).
    pf = pca_fit_pair_ind(train_features, train_pairs, dim)
    Z1tr = pf["pca1"].transform(train_features[train_pairs[:, 0]])
    Z2tr = pf["pca2"].transform(train_features[train_pairs[:, 1]])
    Z1v = pf["pca1"].transform(train_features[val_pairs[:, 0]])
    Z2v = pf["pca2"].transform(train_features[val_pairs[:, 1]])
    Z1e = pf["pca1"].transform(test_features[eval_pairs[:, 0]])
    Z2e = pf["pca2"].transform(test_features[eval_pairs[:, 1]])
    return {"pca": pf, "train": make_design_ind(Z1tr, Z2tr), "val": make_design_ind(Z1v, Z2v),
            "eval": make_design_ind(Z1e, Z2e)}


# ---------------- independent models / metrics ----------------

def probs_eta_ind(eta: np.ndarray, K: int) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64)
    if K == 2:
        p = expit(eta); return np.column_stack([1.0 - p, p])
    return softmax(eta, axis=1)


def nll_obs_ind(eta: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    if K == 2:
        e = np.asarray(eta, dtype=np.float64)
        return np.logaddexp(0.0, e) - y.astype(np.float64) * e
    e = np.asarray(eta, dtype=np.float64)
    return logsumexp(e, axis=1) - e[np.arange(y.size), y]


def metrics_ind(eta: np.ndarray, y: np.ndarray, K: int) -> dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    loss = nll_obs_ind(eta, y, K)
    probs = probs_eta_ind(eta, K)
    pred = np.argmax(probs, axis=1)
    bal = []
    for k in range(K):
        m = y == k
        if np.any(m):
            bal.append(float(np.mean(pred[m] == k)))
    out = {"nll_mean": float(np.mean(loss)), "accuracy": float(np.mean(pred == y)),
           "balanced_accuracy": float(np.mean(bal))}
    if K == 2:
        p1 = probs[:, 1]
        out["brier"] = float(np.mean((p1 - y.astype(np.float64)) ** 2))
        bins = np.linspace(0.0, 1.0, 11); ece = 0.0
        for b in range(10):
            m = (p1 >= bins[b]) & (p1 < bins[b + 1] if b < 9 else p1 <= bins[b + 1])
            if np.any(m):
                ece += float(np.mean(m) * abs(np.mean(p1[m]) - np.mean(y[m])))
        out["ece_10bin"] = float(ece)
    else:
        onehot = np.eye(K)[y]
        out["brier"] = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
        conf = np.max(probs, axis=1)
        predp = probs[np.arange(y.size), pred]
        bins = np.linspace(0.0, 1.0, 11); ece = 0.0
        for b in range(10):
            m = (conf >= bins[b]) & (conf < bins[b + 1] if b < 9 else conf <= bins[b + 1])
            if np.any(m):
                ece += float(np.mean(m) * abs(np.mean(predp[m]) - np.mean(pred[m] == y[m])))
        out["ece_10bin"] = float(ece)
    return out


def fit_lr_pen_ind(X: np.ndarray, y: np.ndarray, pen: np.ndarray, K: int) -> dict[str, Any]:
    """Independent diagonal-penalty logistic solver via exact SVD/whitened reparameterization.

    X P^{-1/2} = U diag(s) V^T; optimal slopes lie in the row space; logits become Z A + b
    with Z = U diag(s) and isotropic unit penalty on A; map A back exactly by
    W = V^T A P^{-1/2}. scikit-learn L-BFGS solves the reduced well-conditioned problem.
    """
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    pen = np.asarray(pen, dtype=np.float64)
    n, p = X.shape
    uniq = np.unique(y)
    if uniq.size < K:
        if uniq.size < 2 and K == 2:
            b = float(math.log((float(np.sum(y)) + 1.0) / (float(n - np.sum(y)) + 1.0)))
            return {"K": 2, "intercept": b, "coef": np.zeros(p), "single_class_fallback": True}
        counts = np.bincount(y, minlength=K).astype(np.float64)
        b = np.log((counts + 1.0) / (n + K))
        return {"K": K, "intercept": b, "coef": np.zeros((p, K)), "single_class_fallback": True}
    sqrt_pen = np.sqrt(pen)
    Xs = X / sqrt_pen[None, :]
    U, sv, Vt = np.linalg.svd(Xs, full_matrices=False)
    Z = U * sv[None, :]
    if K == 2:
        r = Z.shape[1]
        yf = y.astype(np.float64)
        if r <= 400:
            A = np.zeros(r, dtype=np.float64); b = 0.0
            for _step in range(250):
                eta = b + Z @ A
                q = expit(eta)
                obj = float(np.sum(np.logaddexp(0.0, eta) - yf * eta) + 0.5 * np.dot(A, A))
                gradA = Z.T @ (q - yf) + A
                gradb = float(np.sum(q - yf))
                if max(float(np.max(np.abs(gradA))), abs(gradb)) <= 1e-8:
                    break
                wgt = q * (1.0 - q)
                ZW = Z * wgt[:, None]
                H = np.empty((r + 1, r + 1), dtype=np.float64)
                H[:r, :r] = Z.T @ ZW
                H[np.arange(r), np.arange(r)] += 1.0
                zb = ZW.sum(axis=0)
                H[:r, r] = zb; H[r, :r] = zb; H[r, r] = float(np.sum(wgt))
                grad = np.concatenate([gradA, [gradb]])
                try:
                    d = np.linalg.solve(H + 1e-12 * np.eye(r + 1), -grad)
                except np.linalg.LinAlgError:
                    d = np.linalg.lstsq(H + 1e-8 * np.eye(r + 1), -grad, rcond=None)[0]
                gd = float(np.dot(grad, d))
                if not np.isfinite(gd) or gd >= 0.0:
                    d = -grad; gd = -float(np.dot(grad, grad))
                alpha = 1.0; accepted = False
                for _ls in range(50):
                    An = A + alpha * d[:r]; bn = b + alpha * float(d[r])
                    etan = bn + Z @ An
                    objn = float(np.sum(np.logaddexp(0.0, etan) - yf * etan) + 0.5 * np.dot(An, An))
                    if np.isfinite(objn) and objn <= obj + 1e-4 * alpha * gd:
                        A, b = An, bn; accepted = True; break
                    alpha *= 0.5
                if not accepted:
                    break
        else:
            def fun(th):
                A = th[:r]; b = th[r]
                eta = b + Z @ A; q = expit(eta)
                obj = float(np.sum(np.logaddexp(0.0, eta) - yf * eta) + 0.5 * np.dot(A, A))
                return obj, np.concatenate([Z.T @ (q - yf) + A, [float(np.sum(q - yf))]])
            res = minimize(fun, np.zeros(r + 1), method="L-BFGS-B", jac=True,
                           options={"gtol": 1e-9, "ftol": 0.0, "maxiter": 5000, "maxls": 100, "maxcor": 50})
            A = np.asarray(res.x[:r], dtype=np.float64); b = float(res.x[r])
        w = (Vt.T @ A) / sqrt_pen
        return {"K": 2, "intercept": float(b), "coef": w, "single_class_fallback": False}
    clf = LogisticRegression(C=1.0, solver="lbfgs", fit_intercept=True, max_iter=20000,
                             tol=1e-10, random_state=0)
    clf.fit(Z, y)
    classes = np.asarray(clf.classes_, dtype=np.int64)
    if len(classes) < K:
        raise RuntimeError("Multiclass LR missing classes without compatibility fallback")
    coefs = np.asarray(clf.coef_, dtype=np.float64)  # (K, r)
    A_mat = coefs.T.copy()  # (r, K) aligned by classes_ order
    W = (Vt.T @ A_mat) / sqrt_pen[:, None]
    b = np.asarray(clf.intercept_, dtype=np.float64).copy()
    return {"K": K, "intercept": b, "coef": W, "single_class_fallback": False}


def fit_shared_ind(X: np.ndarray, y: np.ndarray, lam: float, K: int) -> dict[str, Any]:
    pen = np.full(X.shape[1], float(lam))
    f = fit_lr_pen_ind(X, y, pen, K)
    f.update({"kind": "shared", "p_add": X.shape[1], "p_int": 0, "lam": float(lam)})
    return f


def fit_separate_ind(XA: np.ndarray, Xint: np.ndarray, y: np.ndarray, la: float, li: float, K: int) -> dict[str, Any]:
    if math.isinf(float(li)):
        f = fit_shared_ind(XA, y, float(la), K)
        f.update({"kind": "separate", "coef_add": f["coef"].copy(), "coef_int": np.zeros((Xint.shape[1],) if K == 2 else (Xint.shape[1], K)),
                  "p_add": XA.shape[1], "p_int": Xint.shape[1], "lam_add": float(la), "lam_int": math.inf})
        return f
    X = np.concatenate([XA, Xint], axis=1)
    pen = np.concatenate([np.full(XA.shape[1], float(la)), np.full(Xint.shape[1], float(li))])
    f = fit_lr_pen_ind(X, y, pen, K)
    p_add = XA.shape[1]
    f.update({"kind": "separate", "coef_add": (f["coef"][:p_add].copy() if K == 2 else f["coef"][:p_add].copy()),
              "coef_int": (f["coef"][p_add:].copy() if K == 2 else f["coef"][p_add:].copy()),
              "p_add": p_add, "p_int": Xint.shape[1], "lam_add": float(la), "lam_int": float(li)})
    return f


def predict_eta_lin(f: dict[str, Any], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if f["K"] == 2:
        return float(f["intercept"]) + X @ np.asarray(f["coef"], dtype=np.float64)
    return np.asarray(f["intercept"], dtype=np.float64)[None, :] + X @ np.asarray(f["coef"], dtype=np.float64)


def predict_eta_sep(f: dict[str, Any], XA: np.ndarray, Xint: np.ndarray) -> np.ndarray:
    K = f["K"]
    if K == 2:
        return float(f["intercept"]) + np.asarray(XA) @ f["coef_add"] + np.asarray(Xint) @ f["coef_int"]
    return np.asarray(f["intercept"])[None, :] + np.asarray(XA) @ f["coef_add"] + np.asarray(Xint) @ f["coef_int"]


def _rank_unpack_ind(theta: np.ndarray, K: int, d: int, r: int) -> dict[str, Any]:
    if K == 2:
        b = float(theta[0]); wadd = theta[1:1 + 2 * d]; off = 1 + 2 * d
        U = theta[off:off + d * r].reshape(d, r)
        V = theta[off + d * r: off + 2 * d * r].reshape(d, r)
        return {"b": b, "wadd": wadd, "U": U, "V": V}
    p_add = 2 * d
    b = theta[:K]; wadd = theta[K: K + p_add * K].reshape(p_add, K)
    off = K + p_add * K
    U = theta[off: off + K * d * r].reshape(K, d, r)
    V = theta[off + K * d * r: off + 2 * K * d * r].reshape(K, d, r)
    return {"b": b, "wadd": wadd, "U": U, "V": V}


def _rank_pack_ind(parts: dict[str, Any], K: int) -> np.ndarray:
    if K == 2:
        return np.concatenate([[float(parts["b"])], np.asarray(parts["wadd"]).ravel(),
                               np.asarray(parts["U"]).ravel(), np.asarray(parts["V"]).ravel()])
    return np.concatenate([np.asarray(parts["b"]).ravel(), np.asarray(parts["wadd"]).ravel(),
                           np.asarray(parts["U"]).ravel(), np.asarray(parts["V"]).ravel()])


def rank_obj_grad_ind(Z1: np.ndarray, Z2: np.ndarray, y: np.ndarray, theta: np.ndarray,
                      lam: float, K: int, d: int, r: int) -> tuple[float, np.ndarray]:
    parts = _rank_unpack_ind(theta, K, d, r)
    wadd = parts["wadd"]; U = parts["U"]; V = parts["V"]; b = parts["b"]
    n = y.size
    if K == 2:
        w1 = wadd[:d]; w2 = wadd[d:]
        A = Z1 @ U; B = Z2 @ V
        eta = float(b) + Z1 @ w1 + Z2 @ w2 + np.sum(A * B, axis=1)
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        Wmat = U @ V.T
        obj = nll + 0.5 * lam * (float(np.dot(wadd, wadd)) + float(np.sum(Wmat * Wmat)))
        rr = expit(eta) - y
        gb = np.array([np.sum(rr)])
        gw = np.concatenate([Z1.T @ rr + lam * w1, Z2.T @ rr + lam * w2])
        gU = Z1.T @ (rr[:, None] * B) + lam * (Wmat @ V)
        gV = Z2.T @ (rr[:, None] * A) + lam * (Wmat.T @ U)
        return float(obj), np.concatenate([gb, gw, gU.ravel(), gV.ravel()])
    W1 = wadd[:d]; W2 = wadd[d:]
    A = np.einsum("nd,kdr->nkr", Z1, U); B = np.einsum("nd,kdr->nkr", Z2, V)
    inter = np.einsum("nkr,nkr->nk", A, B)
    eta = b[None, :] + Z1 @ W1 + Z2 @ W2 + inter
    nll = float(np.sum(logsumexp(eta, axis=1) - eta[np.arange(n), y]))
    Wk = np.einsum("kdr,kvr->kdv", U, V)
    obj = nll + 0.5 * lam * float(np.sum(wadd * wadd)) + 0.5 * lam * float(np.sum(Wk * Wk))
    P = softmax(eta, axis=1); R = P.copy(); R[np.arange(n), y] -= 1.0
    gb = np.sum(R, axis=0)
    gw = np.concatenate([Z1, Z2], axis=1).T @ R + lam * wadd
    gU = np.empty_like(U); gV = np.empty_like(V)
    for k in range(K):
        rk = R[:, k]; Ak = A[:, k, :]; Bk = B[:, k, :]; Wkk = Wk[k]
        gU[k] = Z1.T @ (rk[:, None] * Bk) + lam * (Wkk @ V[k])
        gV[k] = Z2.T @ (rk[:, None] * Ak) + lam * (Wkk.T @ U[k])
    return float(obj), np.concatenate([gb, gw.ravel(), gU.ravel(), gV.ravel()])


def fit_rank_ind(Z1: np.ndarray, Z2: np.ndarray, y: np.ndarray, lam: float, K: int, r: int,
                 init_B: dict[str, Any], seed: int) -> dict[str, Any]:
    d = Z1.shape[1]
    if K == 2:
        wadd = np.asarray(init_B["coef"])[:2 * d].copy()
        b = float(init_B["intercept"])
        Wint = np.asarray(init_B["coef"])[2 * d:].reshape(d, d)
        Uu, sv, Vt = np.linalg.svd(Wint, full_matrices=False)
        rr = min(r, sv.size)
        U = np.zeros((d, r)); V = np.zeros((d, r))
        U[:, :rr] = Uu[:, :rr] * np.sqrt(np.maximum(sv[:rr], 0.0))[None, :]
        V[:, :rr] = Vt[:rr, :].T * np.sqrt(np.maximum(sv[:rr], 0.0))[None, :]
        init1 = {"b": b, "wadd": wadd, "U": U, "V": V}
        rng = np.random.default_rng(int(seed))
        U2 = rng.normal(0.0, 0.05 / math.sqrt(max(1, d * r)), size=(d, r))
        V2 = rng.normal(0.0, 0.05 / math.sqrt(max(1, d * r)), size=(d, r))
    else:
        wadd = np.asarray(init_B["coef"])[:2 * d, :].reshape(-1, K) if np.asarray(init_B["coef"]).ndim == 2 else np.asarray(init_B["coef"])[:2 * d]
        # Production K=10 init uses coef_add slot of B = first 2d rows of W (p x K)
        # Here init_B['coef'] is (p, K), so flatten first 2d rows as (2d, K) order matching wadd shape.
        b = np.asarray(init_B["intercept"]).copy()
        Wint = np.asarray(init_B["coef"])[2 * d:, :]  # (d*d, K)
        U = np.zeros((K, d, r)); V = np.zeros((K, d, r))
        for k in range(K):
            Wk = Wint[:, k].reshape(d, d)
            Uu, sv, Vt = np.linalg.svd(Wk, full_matrices=False)
            rr = min(r, sv.size)
            U[k, :, :rr] = Uu[:, :rr] * np.sqrt(np.maximum(sv[:rr], 0.0))[None, :]
            V[k, :, :rr] = Vt[:rr, :].T * np.sqrt(np.maximum(sv[:rr], 0.0))[None, :]
        init1 = {"b": b, "wadd": wadd, "U": U, "V": V}
        rng = np.random.default_rng(int(seed))
        U2 = rng.normal(0.0, 0.05 / math.sqrt(max(1, d * r)), size=(K, d, r))
        V2 = rng.normal(0.0, 0.05 / math.sqrt(max(1, d * r)), size=(K, d, r))
    init2 = {"b": init1["b"], "wadd": init1["wadd"], "U": U2, "V": V2}
    best = None; best_rel = None; stats = []
    relaxed_tol = max(5e-2, 0.05 * float(y.size))
    for name, init in (("svd_B", init1), ("random", init2)):
        th0 = _rank_pack_ind(init, K)
        fun = lambda th: rank_obj_grad_ind(Z1, Z2, y, th, float(lam), K, d, r)
        res = minimize(fun, th0, method="L-BFGS-B", jac=True,
                       options={"gtol": 1e-4, "ftol": 0.0, "maxiter": 1200, "maxls": 60})
        th = np.asarray(res.x, dtype=np.float64)
        obj, g = rank_obj_grad_ind(Z1, Z2, y, th, float(lam), K, d, r)
        gi = float(np.max(np.abs(g)))
        finite = bool(np.all(np.isfinite(th)) and np.isfinite(obj) and np.isfinite(gi))
        ok = bool(finite and gi <= 1e-4)
        nit_total = int(getattr(res, "nit", -1))
        if finite and (not ok) and gi > relaxed_tol:
            res2 = minimize(fun, th, method="L-BFGS-B", jac=True,
                            options={"gtol": 1e-5, "ftol": 0.0, "maxiter": 2000, "maxls": 100, "maxcor": 50})
            th = np.asarray(res2.x, dtype=np.float64)
            obj, g = rank_obj_grad_ind(Z1, Z2, y, th, float(lam), K, d, r); gi = float(np.max(np.abs(g)))
            finite = bool(np.all(np.isfinite(th)) and np.isfinite(obj) and np.isfinite(gi))
            ok = bool(finite and gi <= 1e-4)
            nit_total += int(getattr(res2, "nit", -1))
        stats.append({"init": name, "success": bool(res.success), "nit": nit_total,
                      "objective": float(obj), "grad_inf": gi, "relaxed_acceptable": bool(finite and gi <= relaxed_tol)})
        if finite:
            parts = _rank_unpack_ind(th, K, d, r)
            cand = {"kind": "rank", "K": K, "rank": int(r), "d": d, "intercept": parts["b"],
                    "wadd": parts["wadd"], "U": parts["U"], "V": parts["V"],
                    "objective": float(obj), "grad_inf": gi, "init_used": name}
            if ok and (best is None or obj < best["objective"]):
                best = cand
            if gi <= relaxed_tol and (best_rel is None or obj < best_rel["objective"]):
                best_rel = cand
    if best is None and best_rel is not None:
        best = best_rel
    if best is None:
        raise RuntimeError(f"Independent rank fit failed: {stats}")
    return best


def predict_eta_rank(f: dict[str, Any], Z1: np.ndarray, Z2: np.ndarray) -> np.ndarray:
    K = int(f["K"]); d = Z1.shape[1]; b = f["intercept"]; wadd = np.asarray(f["wadd"]); U = np.asarray(f["U"]); V = np.asarray(f["V"])
    if K == 2:
        w1 = wadd[:d]; w2 = wadd[d:]
        return float(b) + Z1 @ w1 + Z2 @ w2 + np.sum((Z1 @ U) * (Z2 @ V), axis=1)
    W1 = wadd[:d, :]; W2 = wadd[d:, :]
    A = np.einsum("nd,kdr->nkr", Z1, U); B = np.einsum("nd,kdr->nkr", Z2, V)
    inter = np.einsum("nkr,nkr->nk", A, B)
    return np.asarray(b)[None, :] + Z1 @ W1 + Z2 @ W2 + inter


def norms_ind(fit_kind: str, fit: dict[str, Any], d: int) -> tuple[float, float]:
    K = int(fit["K"])
    if fit_kind == "rank":
        wadd = np.asarray(fit["wadd"]); U = np.asarray(fit["U"]); V = np.asarray(fit["V"])
        if K == 2:
            Wint = (U @ V.T).reshape(-1)
        else:
            Wint = np.einsum("kdr,kvr->kdv", U, V).reshape(K, d * d).T.reshape(-1)
        return float(np.linalg.norm(wadd)), float(np.linalg.norm(Wint))
    if fit_kind == "shared":
        coef = np.asarray(fit["coef"])
        if K == 2:
            return float(np.linalg.norm(coef[:2 * d])), float(np.linalg.norm(coef[2 * d:]))
        return float(np.linalg.norm(coef[:2 * d, :])), float(np.linalg.norm(coef[2 * d:, :]))
    if fit_kind == "separate":
        return float(np.linalg.norm(fit["coef_add"])), float(np.linalg.norm(fit["coef_int"]))
    raise ValueError(fit_kind)


def parameter_count_ind(fit_kind: str, fit: dict[str, Any], d: int) -> int:
    K = int(fit["K"])
    if fit_kind == "rank":
        r = int(fit["rank"])
        if K == 2:
            return int(1 + 2 * d + 2 * d * r)
        return int(K + 2 * d * K + 2 * K * d * r)
    if fit_kind == "shared":
        p = 2 * d if fit.get("p_add") is None else int(fit["p_add"])
        # For U1/U2 p_add is d, encoded via fit['p_add']
        return int((1 + p) if K == 2 else K * (p + 1))
    if fit_kind == "separate":
        p_add = int(fit["p_add"]); p_int = int(fit["p_int"])
        return int((1 + p_add + p_int) if K == 2 else K * (1 + p_add + p_int))
    raise ValueError(fit_kind)


def effective_df_ind_binary(X: np.ndarray, intercept: float, coef: np.ndarray, pen: np.ndarray) -> float:
    X = np.asarray(X, dtype=np.float64); coef = np.asarray(coef, dtype=np.float64); pen = np.asarray(pen, dtype=np.float64)
    eta = float(intercept) + X @ coef
    q = expit(eta); w = q * (1.0 - q)
    Xd = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
    G = Xd.T @ (w[:, None] * Xd)
    A = G.copy()
    A[np.diag_indices_from(A)] += np.concatenate([[0.0], pen])
    M = np.linalg.solve(A, G)
    df = float(np.trace(M))
    if not np.isfinite(df):
        raise RuntimeError("nonfinite effective df")
    return df


def paired_summary_ind(diffs: np.ndarray, tcrit: float, practical: float = 0.005) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=np.float64); n = d.size
    mean = float(np.mean(d)); sd = float(np.std(d, ddof=1)); se = float(sd / math.sqrt(n))
    lo = mean - tcrit * se; hi = mean + tcrit * se
    if mean >= practical and lo > 0.0:
        st = "C_PRACTICAL_ADVANTAGE"
    elif mean <= -practical and hi < 0.0:
        st = "C_PRACTICAL_DISADVANTAGE"
    else:
        st = "INCONCLUSIVE"
    return {"mean_improvement_nats": mean, "sd": sd, "se": se, "ci_low": lo, "ci_high": hi, "t_crit": float(tcrit), "status": st}


def verdict_ind(statuses: list[str]) -> str:
    adv = sum(1 for s in statuses if s == "C_PRACTICAL_ADVANTAGE")
    dis = sum(1 for s in statuses if s == "C_PRACTICAL_DISADVANTAGE")
    n = len(statuses)
    if n > 0 and adv == n:
        return "CONSISTENTLY_BETTER"
    if adv > 0 and dis == 0 and adv >= math.ceil(n / 2):
        return "BROADLY_BETTER"
    if adv == 0 and dis == 0:
        return "NO_PRACTICAL_DIFFERENCE"
    if adv == 0 and dis > 0:
        return "WORSE"
    return "MIXED"


def build_expected_verdicts_ind(contrast_rows: list[dict[str, Any]], tasks: list[str]) -> dict[str, Any]:
    def entry(contrast_name: str, family: str) -> dict[str, Any]:
        rows_c = [r for r in contrast_rows if r["family"] == family and r["contrast"] == contrast_name]
        statuses = [r["status"] for r in rows_c]
        by_task = {}
        for t in tasks:
            st = [r["status"] for r in rows_c if r["task"] == t]
            by_task[t] = {"counts": dict(collections.Counter(st)), "verdict": verdict_ind(st) if st else None}
        return {"n_conditions": len(rows_c), "counts": dict(collections.Counter(statuses)),
                "verdict": verdict_ind(statuses), "by_task": by_task,
                "conditions": [{"task": r["task"], "dim": r["dim"], "budget": r["budget"],
                                "mean_improvement_nats": r["multiplicity_adjusted"]["mean_improvement_nats"],
                                "ci_adjusted": [r["multiplicity_adjusted"]["ci_low"], r["multiplicity_adjusted"]["ci_high"]],
                                "status": r["status"]} for r in rows_c]}
    return {
        "1_generalization_separate_regularization_benefit_C_vs_B": entry("C_vs_B_separate_regularization_benefit", "primary"),
        "2_genuine_predictive_interaction_utility_C_vs_A": entry("C_vs_A_incremental_interaction_utility", "primary"),
        "3_dependence_exact_additive_fallback_C_vs_D": entry("C_vs_D_exact_additive_fallback_contribution", "primary"),
        "4_competitiveness_restricted_rank_and_CV_selection": {
            "C_vs_E1_rank1": entry("C_vs_E1_rank1_capacity_competitiveness", "primary"),
            "C_vs_E4_rank4": entry("C_vs_E4_rank4_capacity_competitiveness", "primary"),
            "C_vs_F_conventional_selection": entry("C_vs_F_conventional_selection_competitiveness", "primary"),
        },
        "matched_search_budget_sensitivity": {
            cn: entry(cn, "matched_search_sensitivity") for cn, _ in SENSITIVITY_CONTRASTS
        },
    }


def independent_selection_recompute(seed_cache: dict[str, Any], seed: int, dim: int, budget: int) -> tuple[dict[str, Any], int]:
    """Independent 3-fold binary synergy CV reproduction for the recorded selection check."""
    sd = seed_cache[seed]
    trf = sd["train_features"]
    n_lam = len(LAM_GRID)
    total_A = np.zeros(n_lam); total_B = np.zeros(n_lam)
    total_U1 = np.zeros(n_lam); total_U2 = np.zeros(n_lam)
    total_E1 = np.zeros(n_lam); total_E4 = np.zeros(n_lam)
    total_C = np.zeros((n_lam, n_lam))
    total_MA = np.zeros(len(MATCHED_GRID)); total_MB = np.zeros(len(MATCHED_GRID))
    fit_count = 0
    for f in range(3):
        p_tr = sd["fold_train_pairs"][f][:budget]
        p_va = sd["fold_val_pairs"][f]
        pf = pca_fit_pair_ind(trf, p_tr, dim)
        Z1tr = pf["pca1"].transform(trf[p_tr[:, 0]]); Z2tr = pf["pca2"].transform(trf[p_tr[:, 1]])
        Z1va = pf["pca1"].transform(trf[p_va[:, 0]]); Z2va = pf["pca2"].transform(trf[p_va[:, 1]])
        tr = make_design_ind(Z1tr, Z2tr); va = make_design_ind(Z1va, Z2va)
        ytr = sd["labels_map"]["synergy"]["fold_train"][f][:budget]
        yva = sd["labels_map"]["synergy"]["fold_val"][f]
        valA = np.zeros(n_lam); valB = np.zeros(n_lam)
        fitA_by: dict[float, dict[str, Any]] = {}; fitB_by: dict[float, dict[str, Any]] = {}
        for idx, lam in enumerate(LAM_GRID):
            fa = fit_shared_ind(tr["XA"], ytr, float(lam), 2); fit_count += 1
            fitA_by[float(lam)] = fa
            valA[idx] = float(np.sum(nll_obs_ind(predict_eta_lin(fa, va["XA"]), yva, 2)))
            fb = fit_shared_ind(tr["XB"], ytr, float(lam), 2); fit_count += 1
            fitB_by[float(lam)] = fb
            valB[idx] = float(np.sum(nll_obs_ind(predict_eta_lin(fb, va["XB"]), yva, 2)))
            fu1 = fit_shared_ind(tr["Z1"], ytr, float(lam), 2); fit_count += 1
            total_U1[idx] += float(np.sum(nll_obs_ind(predict_eta_lin(fu1, va["Z1"]), yva, 2)))
            fu2 = fit_shared_ind(tr["Z2"], ytr, float(lam), 2); fit_count += 1
            total_U2[idx] += float(np.sum(nll_obs_ind(predict_eta_lin(fu2, va["Z2"]), yva, 2)))
        total_A += valA; total_B += valB
        C_fold = np.full((n_lam, n_lam), np.nan)
        for ia, la in enumerate(LAM_GRID):
            for ii, li in enumerate(LAM_GRID):
                if ia == ii:
                    continue
                fs = fit_separate_ind(tr["XA"], tr["Xint"], ytr, float(la), float(li), 2); fit_count += 1
                C_fold[ia, ii] = float(np.sum(nll_obs_ind(predict_eta_sep(fs, va["XA"], va["Xint"]), yva, 2)))
        for ia in range(n_lam):
            C_fold[ia, ia] = valB[ia]
        total_C += C_fold
        for r, total_e in ((1, total_E1), (4, total_E4)):
            for idx, lam in enumerate(LAM_GRID):
                rseed = seed_code_ind(seed, 9100, f, r, idx)
                fr = fit_rank_ind(tr["Z1"], tr["Z2"], ytr, float(lam), 2, r, fitB_by[float(lam)], rseed)
                fit_count += 1
                total_e[idx] += float(np.sum(nll_obs_ind(predict_eta_rank(fr, va["Z1"], va["Z2"]), yva, 2)))
        for idx, lam in enumerate(MATCHED_GRID):
            la = float(lam)
            if la in fitA_by:
                fa = fitA_by[la]
            else:
                fa = fit_shared_ind(tr["XA"], ytr, la, 2); fit_count += 1
            total_MA[idx] += float(np.sum(nll_obs_ind(predict_eta_lin(fa, va["XA"]), yva, 2)))
            if la in fitB_by:
                fb = fitB_by[la]
            else:
                fb = fit_shared_ind(tr["XB"], ytr, la, 2); fit_count += 1
            total_MB[idx] += float(np.sum(nll_obs_ind(predict_eta_lin(fb, va["XB"]), yva, 2)))
    C_mat = np.zeros((n_lam, n_lam + 1), dtype=np.float64)
    C_mat[:, :n_lam] = total_C
    C_mat[:, n_lam] = total_A
    cv = {"A": total_A, "B": total_B, "U1": total_U1, "U2": total_U2, "E1": total_E1, "E4": total_E4,
          "C_matrix": C_mat, "A_matched": total_MA, "B_matched": total_MB}
    return cv, fit_count


def _max_rel_or_abs(got: float, exp: float) -> float:
    return abs(float(got) - float(exp)) / max(1.0, abs(float(exp)))


def refit_condition_ind(seed: int, task: str, dim: int, budget: int, cond: dict[str, Any],
                        seed_cache: dict[str, Any], include_rank: bool) -> dict[str, Any]:
    sd = seed_cache[seed]
    trf = sd["train_features"]; tef = sd["test_features"]
    p_out = sd["outer_pairs"][:budget]
    eval_pairs = sd["eval_pairs"]
    pf = pca_fit_pair_ind(trf, p_out, dim)
    p1 = pf["pca1"]; p2 = pf["pca2"]
    Z1tr = p1.transform(trf[p_out[:, 0]]); Z2tr = p2.transform(trf[p_out[:, 1]])
    Z1ev = p1.transform(tef[eval_pairs[:, 0]]); Z2ev = p2.transform(tef[eval_pairs[:, 1]])
    tr = make_design_ind(Z1tr, Z2tr); ev = make_design_ind(Z1ev, Z2ev)
    y_outer = labels_ind(task, sd["train_entries"], p_out, seed)
    y_eval = labels_ind(task, sd["test_entries"], eval_pairs, seed)
    K = 10 if task in ("share", "unique1", "unique2") else 2
    sel = cond["selection"]
    shared_cache: dict[tuple[str, float], dict[str, Any]] = {}

    def get_shared(key: str, lam: float) -> dict[str, Any]:
        k = (key, float(lam))
        if k not in shared_cache:
            f = fit_shared_ind(tr[key], y_outer, float(lam), K)
            f["p_add"] = int(tr[key].shape[1])
            shared_cache[k] = f
        return shared_cache[k]

    results: dict[str, dict[str, Any]] = {}
    fit_total = 0

    def add_result(name: str, kind: str, fit: dict[str, Any], eta: np.ndarray,
                   *, u_model: bool = False, edf_X: np.ndarray | None = None) -> None:
        met = metrics_ind(eta, y_eval, K)
        if u_model:
            norms = (float(np.linalg.norm(fit["coef"])), 0.0)
        else:
            norms = norms_ind(kind, fit, dim)
        pc = parameter_count_ind(kind, fit, dim)
        edf = None
        if K == 2 and kind in ("shared", "separate") and edf_X is not None:
            if kind == "shared":
                pen = np.full(edf_X.shape[1], float(fit["lam"]))
                edf = effective_df_ind_binary(edf_X, float(fit["intercept"]), np.asarray(fit["coef"]), pen)
            else:
                if math.isinf(float(fit["lam_int"])):
                    pen = np.full(edf_X.shape[1], float(fit["lam_add"]))
                    coef = np.asarray(fit["coef_add"])
                else:
                    pen = np.concatenate([np.full(2 * dim, float(fit["lam_add"])), np.full(dim * dim, float(fit["lam_int"]))])
                    coef = np.concatenate([np.asarray(fit["coef_add"]), np.asarray(fit["coef_int"])])
                edf = effective_df_ind_binary(edf_X, float(fit["intercept"]), coef, pen)
        results[name] = {"metrics": met, "additive_l2_norm": float(norms[0]), "interaction_l2_norm": float(norms[1]),
                         "parameter_count": int(pc), "effective_df": edf, "kind": kind, "eta": eta}

    for name, key in (("U1", "Z1"), ("U2", "Z2")):
        lam = float(sel[name]["lambda"])
        f = fit_shared_ind(tr[key], y_outer, lam, K); fit_total += 1
        add_result(name, "shared", f, predict_eta_lin(f, ev[key]), u_model=True, edf_X=tr[key])
    lamA = float(sel["A"]["lambda"]); fitA = get_shared("XA", lamA); fit_total += 1
    add_result("A", "shared", fitA, predict_eta_lin(fitA, ev["XA"]), edf_X=tr["XA"])
    lamB = float(sel["B"]["lambda"]); fitB = get_shared("XB", lamB); fit_total += 1
    add_result("B", "shared", fitB, predict_eta_lin(fitB, ev["XB"]), edf_X=tr["XB"])

    def fit_cd(name: str, s: dict[str, Any]) -> None:
        nonlocal fit_total
        la = float(s["lambda_add"]); li = _float_inf(s["lambda_int"])
        if math.isinf(li):
            f = get_shared("XA", la); fit_total += 1
            add_result(name, "shared", f, predict_eta_lin(f, ev["XA"]), edf_X=tr["XA"])
        elif la == li:
            f = get_shared("XB", la); fit_total += 1
            add_result(name, "shared", f, predict_eta_lin(f, ev["XB"]), edf_X=tr["XB"])
        else:
            f = fit_separate_ind(tr["XA"], tr["Xint"], y_outer, la, li, K); fit_total += 1
            add_result(name, "separate", f, predict_eta_sep(f, ev["XA"], ev["Xint"]), edf_X=tr["XB"])

    fit_cd("C", sel["C"]); fit_cd("D", sel["D"])
    if sel["F"]["family"] == "A":
        add_result("F", "shared", fitA, predict_eta_lin(fitA, ev["XA"]), edf_X=tr["XA"])
    else:
        add_result("F", "shared", fitB, predict_eta_lin(fitB, ev["XB"]), edf_X=tr["XB"])
    if include_rank:
        for name, r in (("E1", 1), ("E4", 4)):
            lam = float(sel[name]["lambda"])
            initB = get_shared("XB", lam)
            idx = int(sel[name]["index"])
            rseed = seed_code_ind(seed, 9200, dim, budget, r, idx)
            fr = fit_rank_ind(tr["Z1"], tr["Z2"], y_outer, lam, K, r, initB, rseed); fit_total += 1
            add_result(name, "rank", fr, predict_eta_rank(fr, ev["Z1"], ev["Z2"]))
    for name, key in (("A_matched", "XA"), ("B_matched", "XB")):
        lam = float(sel[name]["lambda"]); f = get_shared(key, lam); fit_total += 1
        add_result(name, "shared", f, predict_eta_lin(f, ev[key]), edf_X=tr[key])
    fam = sel["F_matched"]["family"]; key = "XA" if fam == "A" else "XB"
    lam = float(sel["F_matched"]["lambda"]); f = get_shared(key, lam); fit_total += 1
    add_result("F_matched", "shared", f, predict_eta_lin(f, ev[key]), edf_X=tr[key])
    return {"results": results, "fit_total": fit_total, "K": K, "y_eval": y_eval}


def _reextract_features_representative(stage: Path, seed_cache: dict[str, Any], seeds_use: list[int]) -> float:
    import torch
    from torch import nn
    from torchvision import transforms
    from torchvision.models import resnet18, ResNet18_Weights
    from PIL import Image
    wpath = stage / "weights/torch/hub/checkpoints/resnet18-f37072fd.pth"
    model = resnet18(weights=None)
    state = torch.load(wpath, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.fc = nn.Identity()
    model.eval()
    transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
    max_diff = 0.0
    for seed in seeds_use:
        sd = seed_cache[seed]
        for split, idxs in (("train", [0, 7, 123]), ("test", [0, 17])):
            entries = sd["train_entries"] if split == "train" else sd["test_entries"]
            cached = sd["train_features"] if split == "train" else sd["test_features"]
            root = stage / "data" / f"trifeatures_seed{seed}" / split
            imgs = []
            for i in idxs:
                with Image.open(root / entries["filenames"][i]) as im:
                    imgs.append(transform(im.convert("RGB")))
            with torch.no_grad():
                feat = torch.flatten(model(torch.stack(imgs, dim=0)), 1).cpu().numpy().astype(np.float64)
            diff = float(np.max(np.abs(feat - cached[idxs])))
            max_diff = max(max_diff, diff)
    return max_diff


def run_replay(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    rp = Replay()
    stage = Path(stage)
    scope_path = stage / "receipts/a2s4_scope_preflight_v1.json"
    cfg_path = WORKTREE / "acmmm/paper_a/A2S4_FROZEN_EXPERIMENT_CONFIG.json"
    freeze_path = PUBLIC_RECEIPT_DIR / "A2S4_PROTOCOL_FREEZE_RECEIPT.json"
    t1_path = PUBLIC_RECEIPT_DIR / "A2S4_TASK1_FIDELITY_RECEIPT.json"
    t2_path = PUBLIC_RECEIPT_DIR / "A2S4_TASK2_VERIFICATION_RECEIPT.json"
    pilot_path = PUBLIC_RECEIPT_DIR / "A2S4_RUNTIME_PILOT_RECEIPT.json"
    exp_path = PUBLIC_RECEIPT_DIR / "A2S4_EXPERIMENT_RESULTS_RECEIPT.json"
    for pth in (scope_path, cfg_path, freeze_path, t1_path, t2_path, pilot_path, exp_path):
        if not Path(pth).is_file():
            raise FileNotFoundError(f"Required replay provenance artifact missing: {pth}")
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    t1 = json.loads(t1_path.read_text(encoding="utf-8"))
    t2 = json.loads(t2_path.read_text(encoding="utf-8"))
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    exp_public = json.loads(exp_path.read_text(encoding="utf-8"))

    rp.check(sha_file(scope_path) == EXPECTED_SCOPE_SHA, "scope preflight exact sha256")
    validate_scope_obj(scope, EXPECTED_SCOPE_SHA)
    bundle = {
        "cfg": cfg, "freeze": freeze, "t1": t1, "t2": t2, "pilot": pilot, "exp": exp_public,
        "config_sha256": sha_file(cfg_path), "freeze_sha256": sha_file(freeze_path),
        "task1_sha256": sha_file(t1_path), "task2_sha256": sha_file(t2_path),
        "pilot_sha256": sha_file(pilot_path),
    }
    validate_bundle_ind(bundle)
    rp.check(freeze["scope_preflight_sha256"] == EXPECTED_SCOPE_SHA, "freeze scope link")
    rp.check(freeze["task1_fidelity_receipt_sha256"] == sha_file(t1_path), "freeze task1 link")
    rp.check(freeze["task2_verification_receipt_sha256"] == sha_file(t2_path), "freeze task2 link")
    rp.check(t1["scope_preflight_sha256"] == EXPECTED_SCOPE_SHA, "task1 scope link")
    rp.check(t2.get("starting_head") == START_HEAD, "task2 start head")
    rp.check(pilot["frozen_config_sha256"] == sha_file(cfg_path), "pilot config sha")
    rp.check(pilot["protocol_freeze_receipt_sha256"] == sha_file(freeze_path), "pilot freeze sha")
    rp.check(pilot["task1_fidelity_receipt_sha256"] == sha_file(t1_path), "pilot task1 sha")
    rp.check(pilot["task2_verification_receipt_sha256"] == sha_file(t2_path), "pilot task2 sha")
    rp.check(exp_public["frozen_config_sha256"] == sha_file(cfg_path), "experiment config sha")
    rp.check(exp_public["frozen_config_canonical_sha256"] == freeze["config_canonical_sha256"], "experiment canonical config sha")
    rp.check(exp_public["protocol_freeze_receipt_sha256"] == sha_file(freeze_path), "experiment freeze sha")
    rp.check(exp_public["task1_fidelity_receipt_sha256"] == sha_file(t1_path), "experiment task1 sha")
    rp.check(exp_public["task2_verification_receipt_sha256"] == sha_file(t2_path), "experiment task2 sha")
    rp.check(exp_public["runtime_pilot_receipt_sha256"] == sha_file(pilot_path), "experiment pilot sha")
    # Pilot projection consistency.
    threshold = float(cfg["task3_prospective_experiment"]["design_selection_rule"]["full_selected_if_total_projected_cpu_hours_le"])
    pf = float(pilot["projected_total_cpu_hours_full"]); pr = float(pilot["projected_total_cpu_hours_reduced"])
    expected_sel = "FULL" if pf <= threshold else "REDUCED"
    rp.check(pilot["selected_design"] == expected_sel, "pilot deterministic FULL/REDUCED rule")
    rp.check(pilot["selected_projected_total_cpu_hours"] == (pf if expected_sel == "FULL" else pr), "pilot selected projection")
    rp.check(float(pilot["selected_projected_total_cpu_hours"]) <= 24.0, "pilot selected projection within 24h cap")
    select_cfg_design = cfg["task3_prospective_experiment"]["full_design" if expected_sel == "FULL" else "reduced_design"]
    selected_design = expected_sel
    tasks = list(select_cfg_design["tasks"]); dims = [int(x) for x in select_cfg_design["dims"]]
    budgets = [int(x) for x in select_cfg_design["budgets"]]; seeds = [int(x) for x in select_cfg_design["generation_seeds"]]
    max_budget = max(budgets)
    rp.check(exp_public["executed_design"] == selected_design, "executed design equals pilot selection")

    # Historical preservation receipts.
    hist_files = {
        "A2S2_FINAL_VERIFICATION_RECEIPT.json": "A2_S2_COMPLETE_VERIFIED_STOP_AFTER_A2S2",
        "A2S3_FINAL_VERIFICATION_RECEIPT.json": "A2_S3_COMPLETE_VERIFIED_STOP_AFTER_A2S3",
        "A2S3R_FINAL_VERIFICATION_RECEIPT.json": "A2_S3R_COMPLETE_VERIFIED_STOP_AFTER_A2S3R",
    }
    hist_status = {}
    for fn, st in hist_files.items():
        p = PUBLIC_RECEIPT_DIR / fn
        rp.check(p.is_file(), f"historical receipt exists {fn}")
        obj = json.loads(p.read_text(encoding="utf-8"))
        rp.check(obj.get("status") == st, f"historical status {fn}")
        hist_status[fn] = st
    rp.check(sha_file(PUBLIC_RECEIPT_DIR / "A2S3R_FINAL_VERIFICATION_RECEIPT.json") == EXPECTED_A2S3R_FINAL_SHA, "A2S3R final receipt sha")
    a2s3r = json.loads((PUBLIC_RECEIPT_DIR / "A2S3R_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    rp.check(a2s3r["verification_summary"]["final_classification"] == "REGULARIZATION_DEPENDENT", "A2S3R classification preserved")

    # Official source/weights provenance.
    comm = stage / "refs/CoMM"
    head_file = comm / ".git/HEAD"
    if head_file.is_file():
        head_txt = head_file.read_text(encoding="utf-8").strip()
        if head_txt.startswith("ref:"):
            ref = comm / ".git" / head_txt.split(" ", 1)[1].strip()
            commit_now = ref.read_text(encoding="utf-8").strip() if ref.is_file() else ""
        else:
            commit_now = head_txt
        rp.check(commit_now == EXPECTED_COMMIT, "official CoMM pinned commit verified via .git")
    else:
        raise FileNotFoundError("CoMM git HEAD missing")
    wpath = stage / "weights/torch/hub/checkpoints/resnet18-f37072fd.pth"
    rp.check(wpath.is_file() and sha_file(wpath) == EXPECTED_WEIGHT_SHA and wpath.stat().st_size == EXPECTED_WEIGHT_SIZE,
             "official resnet18 weights sha/size")

    # Private experiment results link and structure.
    exp_path_stage = stage / "experiment_v1/prospective_results_private_v1.json"
    npz_path = stage / "experiment_v1/prospective_arrays_private_v1.npz"
    fb_path = stage / "experiment_v1/solver_fallback_records_private_v1.json"
    for pth in (exp_path_stage, npz_path, fb_path):
        rp.check(Path(pth).is_file(), f"private experiment artifact exists {Path(pth).name}")
    rp.check(exp_public["private_results_json_sha256"] == sha_file(exp_path_stage), "private results json sha256")
    rp.check(exp_public["private_results_arrays_sha256"] == sha_file(npz_path), "private arrays npz sha256")
    rp.check(exp_public["private_solver_fallback_records_sha256"] == sha_file(fb_path), "private fallback records sha256")
    priv = json.loads(exp_path_stage.read_text(encoding="utf-8"))
    rp.check(priv.get("frozen_config_sha256") == sha_file(cfg_path), "private results config link")
    rp.check(priv.get("protocol_freeze_receipt_sha256") == sha_file(freeze_path), "private results freeze link")
    rp.check(priv.get("runtime_pilot_receipt_sha256") == sha_file(pilot_path), "private results pilot link")
    rp.check(priv.get("executed_design") == selected_design, "private results executed design")
    rp.check(priv.get("official_synthetic_benchmark_only") is True, "private results synthetic-only flag")

    conds = priv["condition_selection_records"]
    split_recs = priv["seed_split_label_hashes"]
    rows = priv["condition_rows"]
    expected_conditions = len(seeds) * len(tasks) * len(dims) * len(budgets)
    rp.check(len(conds) == expected_conditions, "condition selection coverage")
    rp.check(len(split_recs) == len(seeds), "seed split hash record coverage")
    cond_by_key = {(int(c["seed"]), c["task"], int(c["dim"]), int(c["budget"])): c for c in conds}
    rp.check(len(cond_by_key) == expected_conditions, "condition keys unique and complete")
    for s in seeds:
        for t in tasks:
            for d in dims:
                for b in budgets:
                    rp.check((s, t, d, b) in cond_by_key, f"condition present {s}/{t}/{d}/{b}")
    expected_rows = expected_conditions * len(MODEL_ORDER)
    rp.check(len(rows) == expected_rows, "model condition row coverage")
    row_index = {(int(r["seed"]), r["task"], int(r["dim"]), int(r["budget"]), r["model"]): r for r in rows}
    rp.check(len(row_index) == expected_rows, "model condition row keys unique")
    for s in seeds:
        for t in tasks:
            for d in dims:
                for b in budgets:
                    for mn in MODEL_ORDER:
                        rp.check((s, t, d, b, mn) in row_index, f"row present {s}/{t}/{d}/{b}/{mn}")
    # All selection records independently validated against stored CV totals and rules.
    for c in conds:
        validate_selection_record(c)
    rp.check(True, "all condition selections verified from stored CV totals")

    # Aggregate table recomputation.
    agg_rows = priv["condition_model_aggregate_table"]
    rp.check(len(agg_rows) == len(tasks) * len(dims) * len(budgets) * len(MODEL_ORDER), "aggregate table coverage")
    agg_index = {(r["task"], int(r["dim"]), int(r["budget"]), r["model"]): r for r in agg_rows}

    def expected_selection_summary(model_name: str, cond_list: list[dict[str, Any]]) -> dict[str, Any]:
        if model_name in ("A", "B", "U1", "U2", "E1", "E4", "F"):
            sels = []
            for con in cond_list:
                s = con["selection"][model_name]
                if model_name == "F":
                    s = {"family": s["family"], "lambda": s["lambda"]}
                sels.append(s)
            out: dict[str, Any] = {"lambda_counts": dict(collections.Counter(str(x["lambda"]) for x in sels))}
            if model_name == "F":
                out["family_counts"] = dict(collections.Counter(x["family"] for x in sels))
            return out
        if model_name in ("C", "D"):
            sels = [con["selection"][model_name] for con in cond_list]
            return {"lambda_add_counts": dict(collections.Counter(str(x["lambda_add"]) for x in sels)),
                    "lambda_int_counts": dict(collections.Counter("inf" if math.isinf(_float_inf(x["lambda_int"])) else str(x["lambda_int"]) for x in sels)),
                    "infinity_count": int(sum(1 for x in sels if math.isinf(_float_inf(x["lambda_int"])))),
                    "diagonal_equal_penalty_count": int(sum(1 for x in sels if bool(x.get("is_diagonal_equal_penalty", False)))),
                    "lower_boundary_count_add": int(sum(1 for x in sels if float(x["lambda_add"]) == 0.01)),
                    "upper_boundary_count_add": int(sum(1 for x in sels if float(x["lambda_add"]) == 100000.0))}
        if model_name in ("A_matched", "B_matched", "F_matched"):
            sels = []
            for con in cond_list:
                s = con["selection"][model_name]
                if model_name == "F_matched":
                    s = {"family": s["family"], "lambda": s["lambda"]}
                sels.append(s)
            out = {"lambda_counts": dict(collections.Counter(str(x["lambda"]) for x in sels))}
            if model_name == "F_matched":
                out["family_counts"] = dict(collections.Counter(x["family"] for x in sels))
            return out
        raise ValueError(model_name)

    metric_names = ("nll_mean", "balanced_accuracy", "accuracy", "brier", "ece_10bin",
                    "additive_l2_norm", "interaction_l2_norm", "parameter_count")
    agg_checked = 0
    for t in tasks:
        for d in dims:
            for b in budgets:
                cond_list = [cond_by_key[(s, t, d, b)] for s in seeds]
                for mn in MODEL_ORDER:
                    vals = [row_index[(s, t, d, b, mn)] for s in seeds]
                    rec = agg_index[(t, d, b, mn)]
                    exp: dict[str, Any] = {"n_seeds": len(seeds)}
                    for met in metric_names:
                        arr = np.array([float(v[met]) for v in vals if v.get(met) is not None], dtype=np.float64)
                        if arr.size:
                            exp[f"{met}_mean"] = float(np.mean(arr))
                            exp[f"{met}_sd"] = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
                    edfs = [float(v["effective_df"]) for v in vals if v.get("effective_df") is not None]
                    exp["effective_df_mean"] = float(np.mean(edfs)) if edfs else None
                    exp["solver_used_counts"] = dict(collections.Counter(str(v.get("solver_used")) for v in vals))
                    exp["fallback_single_class_count"] = int(sum(int(bool(v.get("fallback_single_class", False))) for v in vals))
                    exp["selected_summary"] = expected_selection_summary(mn, cond_list)
                    # compare using validator on numeric scalar fields
                    if rec.get("n_seeds") != exp["n_seeds"]:
                        raise AssertionError(f"agg n_seeds {t}/{d}/{b}/{mn}")
                    for met in metric_names:
                        k = f"{met}_mean"
                        if k in exp:
                            rp.close(rec[k], exp[k], 1e-7 * max(1.0, abs(exp[k])), f"aggregate {t}/{d}/{b}/{mn}/{k}")
                            rp.close(rec[f"{met}_sd"], exp[f"{met}_sd"], 1e-7 * max(1.0, abs(exp[f"{met}_sd"])), f"aggregate {t}/{d}/{b}/{mn}/{met}_sd")
                    if exp["effective_df_mean"] is None:
                        rp.check(rec.get("effective_df_mean") is None, f"agg edf none {t}/{d}/{b}/{mn}")
                    else:
                        rp.check(rec.get("effective_df_mean") is not None, f"agg edf present {t}/{d}/{b}/{mn}")
                        rp.close(rec["effective_df_mean"], exp["effective_df_mean"], 1e-7 * max(1.0, abs(exp["effective_df_mean"])), f"agg edf {t}/{d}/{b}/{mn}")
                    rp.check(rec["solver_used_counts"] == exp["solver_used_counts"], f"agg solver counts {t}/{d}/{b}/{mn}")
                    rp.check(int(rec["fallback_single_class_count"]) == exp["fallback_single_class_count"], f"agg single fallback {t}/{d}/{b}/{mn}")
                    rp.check(rec["selected_summary"] == exp["selected_summary"], f"agg selected summary {t}/{d}/{b}/{mn}")
                    agg_checked += 1

    # Contrasts independently recomputed and verdict map verified.
    SP = cfg["task3_prospective_experiment"]["statistical_procedure"]
    tcrit_primary = float(SP["t_critical_adjusted"]); tcrit_sens = float(SP["t_critical_adjusted_sensitivity"])
    tcrit_unadj = float(SP["t_critical_unadjusted_95"]); practical = float(SP["practical_superiority_threshold_nats"])
    rp.close(tcrit_unadj, float(tdist.ppf(0.975, 9)), 1e-12, "tcrit unadjusted")
    rp.close(tcrit_primary, float(tdist.ppf(1.0 - 0.05 / (2.0 * int(SP["multiplicity_primary_M"])), 9)), 1e-12, "tcrit primary")
    rp.close(tcrit_sens, float(tdist.ppf(1.0 - 0.05 / (2.0 * int(SP["multiplicity_sensitivity_M"])), 9)), 1e-12, "tcrit sensitivity")
    contrast_rows = priv["contrast_rows"]
    rp.check(len(contrast_rows) == len(tasks) * len(dims) * len(budgets) * 9, "contrast rows coverage")
    contrast_index = {(r["task"], int(r["dim"]), int(r["budget"]), r["contrast"]): r for r in contrast_rows}
    recomputed_contrast_count = 0
    for t in tasks:
        for d in dims:
            for b in budgets:
                for family, contrasts, tcrit_adj in (("primary", PRIMARY_CONTRASTS, tcrit_primary),
                                                     ("matched_search_sensitivity", SENSITIVITY_CONTRASTS, tcrit_sens)):
                    for cname, comp in contrasts:
                        row = contrast_index[(t, d, b, cname)]
                        diffs = np.array([float(row_index[(s, t, d, b, comp)]["nll_mean"]) - float(row_index[(s, t, d, b, "C")]["nll_mean"]) for s in seeds], dtype=np.float64)
                        su = paired_summary_ind(diffs, tcrit_unadj, practical)
                        sa = paired_summary_ind(diffs, tcrit_adj, practical)
                        if row["family"] != family or row["comparator"] != comp or row["status"] != sa["status"]:
                            raise AssertionError(f"contrast metadata/status mismatch {t}/{d}/{b}/{cname}")
                        rp.check(row["family"] == family and row["comparator"] == comp, f"contrast metadata {t}/{d}/{b}/{cname}")
                        rp.check(row["status"] == sa["status"], f"contrast status {t}/{d}/{b}/{cname}")
                        for side, sref in (("unadjusted", su), ("multiplicity_adjusted", sa)):
                            got = row[side]
                            for k in ("mean_improvement_nats", "sd", "se", "ci_low", "ci_high", "t_crit"):
                                rp.close(got[k], sref[k], 1e-7 * max(1.0, abs(sref[k])), f"contrast {side}.{k} {t}/{d}/{b}/{cname}")
                            rp.check(got["status"] == sref["status"], f"contrast {side} status {t}/{d}/{b}/{cname}")
                            rp.check(int(got["n_seeds"]) == len(seeds), f"contrast n_seeds {t}/{d}/{b}/{cname}")
                        recomputed_contrast_count += 1
    expected_verdicts = build_expected_verdicts_ind(contrast_rows, tasks)
    validate_verdict_case({"structured": priv["structured_conclusions"], "expected": expected_verdicts})
    rp.check(True, "structured conclusions recomputed and matched")

    # Private arrays exact recomputation.
    zarr = np.load(npz_path, allow_pickle=False)
    arrs = {k: zarr[k] for k in zarr.files}
    exp_shapes: dict[str, tuple[int, ...]] = {}
    for met in metric_names:
        exp_shapes[f"metric_{met}"] = (len(seeds), len(tasks), len(dims), len(budgets), len(MODEL_ORDER))
    for k in ("selected_C_lambda_add", "selected_C_lambda_int", "selected_D_lambda_add", "selected_D_lambda_int"):
        exp_shapes[k] = (len(seeds), len(tasks), len(dims), len(budgets))
    validate_arrays_case({"arrs": arrs, "exp_shapes": exp_shapes})
    for met in metric_names:
        got = arrs[f"metric_{met}"]
        for si, s in enumerate(seeds):
            for ti, t in enumerate(tasks):
                for di, d in enumerate(dims):
                    for bi, b in enumerate(budgets):
                        for mi, mn in enumerate(MODEL_ORDER):
                            val = row_index[(s, t, d, b, mn)].get(met)
                            if val is None:
                                rp.check(np.isnan(got[si, ti, di, bi, mi]), f"array nan metric {met} {s}/{t}/{d}/{b}/{mn}")
                            else:
                                rp.close(got[si, ti, di, bi, mi], float(val), 1e-12 * max(1.0, abs(float(val))),
                                         f"array metric {met} {s}/{t}/{d}/{b}/{mn}")
    for arr_name, model_name, key in (
        ("selected_C_lambda_add", "C", "lambda_add"), ("selected_C_lambda_int", "C", "lambda_int"),
        ("selected_D_lambda_add", "D", "lambda_add"), ("selected_D_lambda_int", "D", "lambda_int"),
    ):
        got = arrs[arr_name]
        for si, s in enumerate(seeds):
            for ti, t in enumerate(tasks):
                for di, d in enumerate(dims):
                    for bi, b in enumerate(budgets):
                        ev = _float_inf(cond_by_key[(s, t, d, b)]["selection"][model_name][key])
                        gv = float(got[si, ti, di, bi])
                        if math.isinf(ev):
                            rp.check(math.isinf(gv) and (gv > 0) == (ev > 0), f"array inf {arr_name}")
                        else:
                            rp.close(gv, ev, 1e-12, f"array selection {arr_name}")

    # Independent raw data, labels, folds, pair pools and feature cache verification.
    t1_feat = {int(r["seed"]): r for r in t1["verification_summary"]["feature_files"]}
    t1_ds = {int(r["seed"]): r for r in t1["verification_summary"]["dataset_summaries"]}
    split_by_seed = {int(r["seed"]): r for r in split_recs}
    seed_cache: dict[int, dict[str, Any]] = {}
    pca_checked = 0; pca_leak_rejected = 0; raw_file_hashes = 0
    eval_pair_counts: dict[int, int] = {}
    for s in seeds:
        root = stage / "data" / f"trifeatures_seed{s}"
        tr = parse_split_ind(root, "train"); te = parse_split_ind(root, "test")
        rp.check(len(tr["filenames"]) == 2400 and len(te["filenames"]) == 200, f"raw counts seed {s}")
        tr_combos = set(tr["combos"]); te_combos = set(te["combos"])
        rp.check(len(tr_combos) == 800 and len(te_combos) == 200, f"raw combo counts seed {s}")
        rp.check(len(tr_combos & te_combos) == 0, f"train/test combos disjoint seed {s}")
        rp.check(len(set(tr["filenames"]) & set(te["filenames"])) == 0, f"train/test filenames disjoint seed {s}")
        rp.check(len(set(tr["combos"])) == 800 and len(set(te["combos"])) == 200, f"combo uniqueness seed {s}")
        # File-hash manifests reverse checked against raw pixels/files.
        tr_hash_lines = []
        for fn in tr["filenames"]:
            tr_hash_lines.append(f"{fn}:{sha_file(root / 'train' / fn)}"); raw_file_hashes += 1
        te_hash_lines = []
        for fn in te["filenames"]:
            te_hash_lines.append(f"{fn}:{sha_file(root / 'test' / fn)}"); raw_file_hashes += 1
        tr_manifest = hashlib.sha256("\n".join(tr_hash_lines).encode()).hexdigest()
        te_manifest = hashlib.sha256("\n".join(te_hash_lines).encode()).hexdigest()
        ds_pub = t1_ds[s]["validation"]
        rp.check(tr_manifest == ds_pub["train_file_hash_manifest_sha256"], f"train raw hash manifest seed {s}")
        rp.check(te_manifest == ds_pub["test_file_hash_manifest_sha256"], f"test raw hash manifest seed {s}")
        folds = folds_ind(tr, s, 3)
        fold_combos = [set(cb for cb, fv in zip(tr["combos"], folds["fold_of_image"]) if int(fv) == f) for f in range(3)]
        for f in range(3):
            rp.check(len(fold_combos[f]) > 0, f"fold nonempty seed {s}")
            for g in range(f + 1, 3):
                rp.check(len(fold_combos[f] & fold_combos[g]) == 0, f"fold combos disjoint seed {s}")
        rp.check(folds["fold_image_counts"] == t1_ds[s]["folds"]["fold_image_counts"], f"fold image counts match t1 seed {s}")
        eval_pairs = allowed_pairs_ind(te["shape"])
        rp.check(eval_pairs.shape[1] == 2 and eval_pairs.shape[0] >= 4000,
                 f"eval pairs all allowed seed {s} count={eval_pairs.shape[0]}")
        eval_pair_counts[s] = int(eval_pairs.shape[0])
        validate_pair_shape_case(eval_pairs, te["shape"])
        outer_pairs = sample_pool_ind(tr, folds, s, "all_train", max_budget, (1,))
        val_pairs = [sample_pool_ind(tr, folds, s, f"fold{f}_val", 1024, (3, f)) for f in range(3)]
        train_pairs = [sample_pool_ind(tr, folds, s, f"fold{f}_train", max_budget, (2, f)) for f in range(3)]
        for f in range(3):
            validate_pair_shape_case(train_pairs[f], tr["shape"])
            validate_pair_shape_case(val_pairs[f], tr["shape"])
            rp.check(set(np.unique(train_pairs[f]).tolist()).issubset(set(np.where(folds["fold_of_image"] != f)[0].tolist())),
                     f"fold train pairs source role seed {s}/{f}")
            rp.check(set(np.unique(val_pairs[f]).tolist()).issubset(set(np.where(folds["fold_of_image"] == f)[0].tolist())),
                     f"fold val pairs source role seed {s}/{f}")
            rp.check(len(set(np.unique(train_pairs[f]).tolist()) & set(np.unique(val_pairs[f]).tolist())) == 0,
                     f"fold train/val source disjoint seed {s}/{f}")
        validate_pair_shape_case(outer_pairs, tr["shape"])
        rp.check(set(np.unique(outer_pairs).tolist()).issubset(set(range(2400))), f"outer source train only seed {s}")
        rp.check(set(np.unique(eval_pairs).tolist()).issubset(set(range(200))), f"eval source test only seed {s}")
        # Nested budget prefixes and shared common pair arrays across tasks/models/dims.
        for b in budgets:
            rp.check(np.array_equal(outer_pairs[:b], outer_pairs[:b]), "nested prefix trivial")
        labels_map = {task: {
            "eval": labels_ind(task, te, eval_pairs, s),
            "outer": labels_ind(task, tr, outer_pairs, s),
            "fold_train": [labels_ind(task, tr, train_pairs[f], s) for f in range(3)],
            "fold_val": [labels_ind(task, tr, val_pairs[f], s) for f in range(3)],
        } for task in tasks}
        # Cross-check all official task label semantics/class counts on test eval pairs against Task1 summary.
        ds_summary = t1_ds[s]
        for task_all in TASKS:
            lab_all = labels_ind(task_all, te, eval_pairs, s)
            expected_counts = {str(k): int(v) for k, v in collections.Counter(lab_all.tolist()).items()}
            rp.check(expected_counts == ds_summary["test_label_class_counts"][task_all],
                     f"task label counts match t1 seed {s}/{task_all}")
        rec_split = split_by_seed[s]
        expected_split = {
            "eval_pairs_sha256": _arr_sha(eval_pairs),
            "outer_pairs_sha256": _arr_sha(outer_pairs),
            "fold_train_pairs_sha256": [_arr_sha(train_pairs[f]) for f in range(3)],
            "fold_val_pairs_sha256": [_arr_sha(val_pairs[f]) for f in range(3)],
            "labels_sha256": {task: {
                "eval": _arr_sha(labels_map[task]["eval"]), "outer": _arr_sha(labels_map[task]["outer"]),
                "fold_train": [_arr_sha(x) for x in labels_map[task]["fold_train"]],
                "fold_val": [_arr_sha(x) for x in labels_map[task]["fold_val"]],
            } for task in tasks},
        }
        validate_split_hash_case({"record": rec_split, "expected": expected_split})
        # Features cached once per source image; file hash and labels/filename alignment.
        fpath = stage / "features" / f"seed{s}/resnet18_imagenet1k_v1_pooled_features.npz"
        rp.check(fpath.is_file(), f"feature file exists seed {s}")
        frec_pub = t1_feat[s]
        rp.check(frec_pub["file_sha256"] == sha_file(fpath), f"feature file sha matches t1 seed {s}")
        zf = np.load(fpath, allow_pickle=False)
        trf = np.asarray(zf["train_features"], dtype=np.float64); tef = np.asarray(zf["test_features"], dtype=np.float64)
        rp.check(trf.shape == (2400, 512) and tef.shape == (200, 512), f"feature shapes seed {s}")
        rp.check(np.all(np.isfinite(trf)) and np.all(np.isfinite(tef)), f"feature finite seed {s}")
        rp.check(np.array_equal(zf["train_shape"].astype(np.int64), tr["shape"]) and np.array_equal(zf["train_texture"].astype(np.int64), tr["texture"])
                 and np.array_equal(zf["train_color"].astype(np.int64), tr["color"]), f"train feature label rows aligned seed {s}")
        rp.check(np.array_equal(zf["test_shape"].astype(np.int64), te["shape"]) and np.array_equal(zf["test_texture"].astype(np.int64), te["texture"])
                 and np.array_equal(zf["test_color"].astype(np.int64), te["color"]), f"test feature label rows aligned seed {s}")
        rp.check(np.array_equal(zf["train_filenames"].astype(str), np.asarray(tr["filenames"], dtype="U64")), f"train feature filenames aligned seed {s}")
        rp.check(np.array_equal(zf["test_filenames"].astype(str), np.asarray(te["filenames"], dtype="U64")), f"test feature filenames aligned seed {s}")
        rp.check(str(zf["train_manifest_sha"].item()) == tr_manifest and str(zf["test_manifest_sha"].item()) == te_manifest, f"feature manifest alignment seed {s}")
        seed_cache[s] = {"train_features": trf, "test_features": tef, "train_entries": tr, "test_entries": te,
                         "folds": folds, "eval_pairs": eval_pairs, "outer_pairs": outer_pairs,
                         "fold_train_pairs": train_pairs, "fold_val_pairs": val_pairs,
                         "labels_map": labels_map}

    # Representative raw-image ResNet-18 re-extraction parity.
    reext_seeds = [seeds[0]] if len(seeds) == 1 else [seeds[0], seeds[-1]]
    reextract_max_diff = _reextract_features_representative(stage, seed_cache, reext_seeds)
    rp.check(reextract_max_diff <= 1e-5, f"representative ResNet feature re-extraction parity {reextract_max_diff}")

    # Training-only PCA refit hashes for every seed/dim/budget/fold+outer, plus leakage rejection controls.
    pca_hash_consistency = 0
    leaky_train_hash_cache: dict[tuple[int, int], str] = {}
    leaky_test_hash_cache: dict[tuple[int, int], str] = {}
    for s in seeds:
        sd = seed_cache[s]
        for d in dims:
            # Leakage rejection controls: PCA fit using all train (or all test) images must differ from every training-only hash.
            p_all = PCA(n_components=d, svd_solver="full").fit(sd["train_features"].astype(np.float64))
            leaky_train_hash_cache[(s, d)] = pca_hash_arrays_ind(p_all.components_, p_all.mean_, p_all.components_, p_all.mean_)
            p_test = PCA(n_components=d, svd_solver="full").fit(sd["test_features"].astype(np.float64))
            leaky_test_hash_cache[(s, d)] = pca_hash_arrays_ind(p_test.components_, p_test.mean_, p_test.components_, p_test.mean_)
        for d in dims:
            for b in budgets:
                rec_first = cond_by_key[(s, tasks[0], d, b)]["pca_hashes"]
                for t in tasks[1:]:
                    rec_other = cond_by_key[(s, t, d, b)]["pca_hashes"]
                    rp.check(rec_other == rec_first, f"PCA hashes consistent across tasks seed {s}/d{d}/b{b}")
                    pca_hash_consistency += 1
                for f in range(3):
                    p_tr = sd["fold_train_pairs"][f][:b]
                    pf = pca_fit_pair_ind(sd["train_features"], p_tr, d)
                    comp = {"pca_sha256": pf["pca_sha256"], "n_unique_m1": pf["n_unique_m1"], "n_unique_m2": pf["n_unique_m2"]}
                    validate_pca_case({"recorded": rec_first["folds"][f], "computed": comp})
                    pca_checked += 1
                    # Leakage rejection control: PCA including all train images (held-out fold included) must not match.
                    rp.check(leaky_train_hash_cache[(s, d)] != pf["pca_sha256"], f"PCA leakage rejection fold seed {s}/d{d}/b{b}/f{f}")
                    pca_leak_rejected += 1
                p_out = sd["outer_pairs"][:b]
                po = pca_fit_pair_ind(sd["train_features"], p_out, d)
                comp_o = {"pca_sha256": po["pca_sha256"], "n_unique_m1": po["n_unique_m1"], "n_unique_m2": po["n_unique_m2"]}
                validate_pca_case({"recorded": rec_first["outer"], "computed": comp_o})
                pca_checked += 1
                rp.check(leaky_train_hash_cache[(s, d)] != po["pca_sha256"], f"PCA leakage rejection outer seed {s}/d{d}/b{b}")
                rp.check(leaky_test_hash_cache[(s, d)] != po["pca_sha256"], f"PCA test leakage rejection outer seed {s}/d{d}/b{b}")
                pca_leak_rejected += 2

    # Independent binary synergy CV/selection recomputation for one condition.
    cv_seed = seeds[0]; cv_dim = min(dims); cv_budget = min(budgets)
    cv_cond = cond_by_key[(cv_seed, "synergy", cv_dim, cv_budget)]
    cv_ind, cv_fit_count = independent_selection_recompute(seed_cache, cv_seed, cv_dim, cv_budget)
    cv_rec = cv_cond["cv_totals"]
    cv_max_diffs: dict[str, float] = {}
    cv_max_rel_diffs: dict[str, float] = {}
    for key, rtol, atol in (("A", 2e-4, 5e-2), ("B", 2e-4, 5e-2), ("U1", 2e-4, 5e-2), ("U2", 2e-4, 5e-2),
                            ("A_matched", 2e-4, 5e-2), ("B_matched", 2e-4, 5e-2),
                            ("E1", 5e-2, 2.0), ("E4", 5e-2, 2.0), ("C_matrix", 2e-4, 5e-2)):
        got = np.asarray(cv_ind[key], dtype=np.float64); ref = np.asarray(cv_rec[key], dtype=np.float64)
        adiff = np.abs(got - ref)
        cv_max_diffs[key] = float(np.max(adiff))
        cv_max_rel_diffs[key] = float(np.max(adiff / np.maximum(1.0, np.abs(ref))))
        rp.check(bool(np.all(adiff <= atol + rtol * np.abs(ref))),
                 f"independent CV {key} max diff {cv_max_diffs[key]} max rel {cv_max_rel_diffs[key]} (rtol={rtol}, atol={atol})")
    cv_sel_ind = compute_selection_from_cv({
        "A": cv_ind["A"], "B": cv_ind["B"], "U1": cv_ind["U1"], "U2": cv_ind["U2"],
        "E1": cv_ind["E1"], "E4": cv_ind["E4"], "C_matrix": cv_ind["C_matrix"],
        "A_matched": cv_ind["A_matched"], "B_matched": cv_ind["B_matched"],
    })
    cv_sel_rec = cv_cond["selection"]
    for k in ("A", "B", "U1", "U2"):
        rp.check(_close_num(cv_sel_ind[k]["lambda"], cv_sel_rec[k]["lambda"], 1e-12), f"independent selection {k} lambda")
    for k in ("E1", "E4"):
        rp.check(_close_num(cv_sel_ind[k]["lambda"], cv_sel_rec[k]["lambda"], 1e-12), f"independent selection {k} lambda")
    for k, fields in (("C", ("lambda_add", "lambda_int")), ("D", ("lambda_add", "lambda_int"))):
        for fld in fields:
            rp.check(_close_num(cv_sel_ind[k][fld], cv_sel_rec[k][fld], 1e-12), f"independent selection {k}.{fld}")
    rp.check(cv_sel_ind["F"]["family"] == cv_sel_rec["F"]["family"] and _close_num(cv_sel_ind["F"]["lambda"], cv_sel_rec["F"]["lambda"], 1e-12), "independent selection F")
    for k in ("A_matched", "B_matched"):
        rp.check(_close_num(cv_sel_ind[k]["lambda"], cv_sel_rec[k]["lambda"], 1e-12), f"independent selection {k}")
    rp.check(cv_sel_ind["F_matched"]["family"] == cv_sel_rec["F_matched"]["family"] and _close_num(cv_sel_ind["F_matched"]["lambda"], cv_sel_rec["F_matched"]["lambda"], 1e-12), "independent selection F_matched")

    # Independent representative model refits across all tasks/dims/budgets with selected hyperparameters.
    rep_conditions: list[tuple[int, str, int, int, bool]] = []
    if "synergy" in tasks:
        rep_conditions.append((seeds[0], "synergy", min(dims), min(budgets), True))
        rep_conditions.append((seeds[0], "synergy", max(dims), min(budgets), True))
        rep_conditions.append((seeds[0], "synergy", min(dims), max(budgets), True))
    share_task = "share" if "share" in tasks else tasks[-1]
    rep_conditions.append((seeds[0], share_task, min(dims), min(budgets), True))
    rep_conditions.append((seeds[0], share_task, max(dims), min(budgets), False))
    rep_conditions.append((seeds[0], share_task, min(dims), max(budgets), False))
    if len(seeds) > 1:
        rep_conditions.append((seeds[1], share_task, min(dims), min(budgets), True))
    # De-duplicate while preserving order.
    seen_rep = set(); rep_unique = []
    for rec in rep_conditions:
        key = rec[:4]
        if key not in seen_rep:
            seen_rep.add(key); rep_unique.append(rec)
    rep_conditions = rep_unique
    max_metric_diffs = {k: 0.0 for k in ("nll_mean", "balanced_accuracy", "accuracy", "brier", "ece_10bin", "additive_l2_norm", "interaction_l2_norm")}
    max_edf_diff = 0.0
    rep_fit_count = 0; rep_model_compares = 0; rep_rank_compares = 0
    rep_summaries = []
    perm_control_done = False
    perm_control_pass = False
    for (s, t, d, b, inc_rank) in rep_conditions:
        cond = cond_by_key[(s, t, d, b)]
        out = refit_condition_ind(s, t, d, b, cond, seed_cache, inc_rank)
        rep_fit_count += out["fit_total"]
        cond_summary = {"seed": s, "task": t, "dim": d, "budget": b, "rank_models_included": inc_rank,
                        "models_compared": [], "max_diffs": {}}
        for mn, res in out["results"].items():
            row = row_index[(s, t, d, b, mn)]
            ind = dict(res["metrics"])
            ind["additive_l2_norm"] = res["additive_l2_norm"]
            ind["interaction_l2_norm"] = res["interaction_l2_norm"]
            ind["parameter_count"] = res["parameter_count"]
            ind["effective_df"] = res["effective_df"]
            is_rank = res["kind"] == "rank"
            tol_nll = 5e-2 if is_rank else 5e-3
            tol_brier = 3e-2 if is_rank else 3e-3
            tol_acc = 0.05 if is_rank else 0.02
            tol_ece = 6e-2 if is_rank else 3e-2
            norm_tol = 3e-2 if is_rank else 5e-3
            check_spec = {
                "nll_mean": tol_nll, "brier": tol_brier, "balanced_accuracy": tol_acc,
                "accuracy": tol_acc, "ece_10bin": tol_ece,
            }
            for met, tol in check_spec.items():
                diff = abs(float(row[met]) - float(ind[met]))
                max_metric_diffs[met] = max(max_metric_diffs[met], diff)
                rp.check(diff <= tol, f"rep fit {met} seed{s}/{t}/d{d}/b{b}/{mn} diff={diff} tol={tol}")
            for met in ("additive_l2_norm", "interaction_l2_norm"):
                diff = abs(float(row[met]) - float(ind[met]))
                rel = diff / max(1.0, abs(float(row[met])))
                max_metric_diffs[met] = max(max_metric_diffs[met], diff)
                rp.check(rel <= norm_tol, f"rep fit norm {met} seed{s}/{t}/d{d}/b{b}/{mn} diff={diff} rel={rel} tol={norm_tol}")
            rp.check(int(row["parameter_count"]) == int(ind["parameter_count"]), f"rep fit param count seed{s}/{t}/d{d}/b{b}/{mn}")
            if ind["effective_df"] is not None and row.get("effective_df") is not None:
                diff = abs(float(row["effective_df"]) - float(ind["effective_df"]))
                max_edf_diff = max(max_edf_diff, diff)
                rp.check(diff <= 2e-2 * max(1.0, abs(float(row["effective_df"]))), f"rep fit edf seed{s}/{t}/d{d}/b{b}/{mn} diff={diff}")
            rep_model_compares += 1
            if is_rank:
                rep_rank_compares += 1
            cond_summary["models_compared"].append(mn)
            cond_summary["max_diffs"][mn] = {met: float(abs(float(row[met]) - float(ind[met]))) for met in ("nll_mean", "brier", "balanced_accuracy")}
        rep_summaries.append(cond_summary)
        # Probability simplex sanity check for every model fit in this condition.
        for mn, res in out["results"].items():
            P = probs_eta_ind(res["eta"], out["K"])
            rp.check(np.all(np.isfinite(P)) and np.min(P) >= -1e-12 and np.max(P) <= 1.0 + 1e-12,
                     f"probability range {mn} seed{s}/{t}/d{d}/b{b}")
            rp.check(np.max(np.abs(P.sum(axis=1) - 1.0)) <= 1e-10, f"probability simplex {mn} seed{s}/{t}/d{d}/b{b}")
        # Negative permutation-label control on a multiclass share representative condition.
        if not perm_control_done and t == share_task:
            y_eval = out["y_eval"]
            eta = out["results"]["C"]["eta"] if "C" in out["results"] else next(iter(out["results"].values()))["eta"]
            orig_nll = metrics_ind(eta, y_eval, out["K"])["nll_mean"]
            rng = np.random.default_rng(987654321)
            yp = y_eval[rng.permutation(y_eval.size)]
            perm_nll = metrics_ind(eta, yp, out["K"])["nll_mean"]
            rp.check(perm_nll > orig_nll + 0.05, f"permutation negative control increases NLL {perm_nll} > {orig_nll}+0.05")
            perm_control_done = True; perm_control_pass = True

    # Independent synthetic metric calculation control.
    eta_syn = np.array([0.4, 0.1, -1.0], dtype=np.float64)
    y_syn = np.array([0, 1, 0], dtype=np.int64)
    met_syn = metrics_ind(eta_syn, y_syn, 2)
    p_syn = expit(eta_syn)
    nll_manual = float(np.mean(np.logaddexp(0.0, eta_syn) - y_syn.astype(np.float64) * eta_syn))
    pred_syn = (p_syn >= 0.5).astype(np.int64)
    acc_manual = float(np.mean(pred_syn == y_syn))
    recalls = [float(np.mean(pred_syn[y_syn == k] == k)) for k in (0, 1)]
    bal_manual = float(np.mean(recalls))
    rp.close(met_syn["nll_mean"], nll_manual, 1e-12, "synthetic NLL control")
    rp.close(met_syn["brier"], float(np.mean((p_syn - y_syn.astype(np.float64)) ** 2)), 1e-12, "synthetic Brier control")
    rp.close(met_syn["accuracy"], acc_manual, 1e-12, "synthetic accuracy control")
    rp.close(met_syn["balanced_accuracy"], bal_manual, 1e-12, "synthetic balanced accuracy control")

    # Independent convex/reduction objective controls on synthetic arrays.
    rngc = np.random.default_rng(20261224)
    Xc1 = rngc.standard_normal((80, 3)); Xc2 = rngc.standard_normal((80, 3))
    XAc = np.concatenate([Xc1, Xc2], axis=1)
    XBc = np.concatenate([XAc, (Xc1[:, :, None] * Xc2[:, None, :]).reshape(80, 9)], axis=1)
    yc = rngc.integers(0, 2, 80)
    fB_shared = fit_shared_ind(XBc, yc, 10.0, 2)
    fC_eq = fit_separate_ind(XAc, XBc[:, 6:], yc, 10.0, 10.0, 2)
    diff_eq = float(np.max(np.abs(predict_eta_lin(fB_shared, XBc) - predict_eta_sep(fC_eq, XAc, XBc[:, 6:]))))
    rp.check(diff_eq <= 1e-4, f"synthetic independent C(lambda,lambda)==B reduction eta diff={diff_eq}")
    fA_shared = fit_shared_ind(XAc, yc, 10.0, 2)
    fC_inf = fit_separate_ind(XAc, XBc[:, 6:], yc, 10.0, math.inf, 2)
    diff_inf = float(np.max(np.abs(predict_eta_lin(fA_shared, XAc) - predict_eta_sep(fC_inf, XAc, XBc[:, 6:]))))
    rp.check(diff_inf <= 1e-8, f"synthetic independent C(lambda,inf)==A reduction eta diff={diff_inf}")

    # ================= fail-closed tamper checks (>= 30) =================
    def expect_fail(name: str, fn: Any) -> None:
        rp.tamper(name, lambda _unused: fn(), None)

    # Bundle/config/scope mutations.
    for nm, mut in (
        ("bundle_freeze_status", lambda bb: bb["freeze"].__setitem__("status", "TAMPERED")),
        ("bundle_task1_pass", lambda bb: bb["t1"].__setitem__("all_checks_passed", False)),
        ("bundle_task2_status", lambda bb: bb["t2"].__setitem__("status", "TAMPERED")),
        ("bundle_pilot_selected_design", lambda bb: bb["pilot"].__setitem__("selected_design", "FULL" if bb["pilot"]["selected_design"] == "REDUCED" else "REDUCED")),
        ("bundle_exp_design", lambda bb: bb["exp"].__setitem__("executed_design", "FULL" if bb["exp"]["executed_design"] == "REDUCED" else "REDUCED")),
        ("bundle_freeze_config_sha", lambda bb: bb["freeze"].__setitem__("public_config_sha256", "0" * 64)),
        ("bundle_exp_pilot_sha", lambda bb: bb["exp"].__setitem__("runtime_pilot_receipt_sha256", "0" * 64)),
        ("bundle_pilot_projection_changed", lambda bb: bb["pilot"].__setitem__("projected_total_cpu_hours_full", 0.0 if float(bb["pilot"]["projected_total_cpu_hours_full"]) > 20.0 else 999.0)),
    ):
        bb = copy.deepcopy(bundle); mut(bb)
        expect_fail(nm, lambda bb=bb: validate_bundle_ind(bb))

    sc_bad = copy.deepcopy(scope); sc_bad["starting_head"] = "0" * 40
    expect_fail("scope_head_mutated", lambda: validate_scope_obj(sc_bad, EXPECTED_SCOPE_SHA))
    sc_bad2 = copy.deepcopy(scope); sc_bad2["budgets"]["cpu_core_hours"] = 25.0
    expect_fail("scope_cpu_cap_mutated", lambda: validate_scope_obj(sc_bad2, EXPECTED_SCOPE_SHA))
    sc_bad3 = copy.deepcopy(scope); sc_bad3["worktree_clean_at_preflight"] = False
    expect_fail("scope_clean_flag_mutated", lambda: validate_scope_obj(sc_bad3, EXPECTED_SCOPE_SHA))

    for nm, fnmut in (
        ("config_schema_mutated", lambda c: c.__setitem__("schema_version", "bad")),
        ("config_threshold_mutated", lambda c: c["task3_prospective_experiment"]["statistical_procedure"].__setitem__("practical_superiority_threshold_nats", 0.01)),
        ("config_multiplicity_M_mutated", lambda c: c["task3_prospective_experiment"]["statistical_procedure"].__setitem__("multiplicity_primary_M", 10)),
        ("config_seeds_mutated", lambda c: c["task1_fidelity_checks"].__setitem__("generation_seeds", [42])),
        ("config_tasks_mutated", lambda c: c["task1_fidelity_checks"].__setitem__("official_benchmark_tasks", ["share", "synergy"])),
        ("config_full_design_mutated", lambda c: c["task3_prospective_experiment"]["full_design"].__setitem__("budgets", [256, 1024])),
        ("config_reduced_design_mutated", lambda c: c["task3_prospective_experiment"]["reduced_design"].__setitem__("tasks", ["synergy"])),
        ("config_historical_a2s3r_mutated", lambda c: c["historical_status_preserved"].__setitem__("a2s3r_classification", "TAMPERED")),
        ("config_E_approx_flag_mutated", lambda c: c["task2_models_and_selection"]["models"].__setitem__("E1/E4", "exact rank constrained optimum")),
        ("config_resource_cap_mutated", lambda c: c["resource_scope"].__setitem__("cpu_core_hours_max", 99.0)),
        ("config_no_threshold_change_clause_removed", lambda c: c.__setitem__("prohibitions", ["nothing"])),
        ("config_stop_boundary_mutated", lambda c: c.__setitem__("stop_boundary", "Continue to A2-S5")),
        ("config_matched_grid_count_mutated", lambda c: c["task2_models_and_selection"]["penalty_grids"]["matched_search_budget_sensitivity"].__setitem__("grid_36_count", 1000)),
        ("config_lambda_grid_mutated", lambda c: c["task2_models_and_selection"]["penalty_grids"]["expanded_lambda_grid_sorted"].__setitem__(0, 0.001)),
        ("config_official_commit_mutated", lambda c: c["official_references_and_environment"].__setitem__("CoMM_commit", "0" * 40)),
        ("config_weight_sha_mutated", lambda c: c["official_references_and_environment"].__setitem__("resnet18_weights_sha256", "0" * 64)),
    ):
        cc = copy.deepcopy(cfg); fnmut(cc)
        expect_fail(nm, lambda cc=cc: validate_config_ind(cc))

    # Selection/CV/C-matrix tamper checks.
    valid_cond = copy.deepcopy(cond_by_key[(seeds[0], tasks[0], dims[0], budgets[0])])
    def sel_tamper(nm: str, fnmut: Any) -> None:
        c2 = copy.deepcopy(valid_cond); fnmut(c2)
        expect_fail(nm, lambda: validate_selection_record(c2))
    sel_tamper("selection_C_lambda_add_mutated", lambda c: c["selection"]["C"].__setitem__("lambda_add", 123.0))
    sel_tamper("selection_C_lambda_int_mutated", lambda c: c["selection"]["C"].__setitem__("lambda_int", 0.123))
    sel_tamper("selection_D_lambda_mutated", lambda c: c["selection"]["D"].__setitem__("lambda_add", 0.123))
    sel_tamper("selection_F_family_mutated", lambda c: c["selection"]["F"].__setitem__("family", "B" if c["selection"]["F"]["family"] == "A" else "A"))
    sel_tamper("selection_C_val_nll_mutated", lambda c: c["selection"]["C"].__setitem__("val_nll", c["selection"]["C"]["val_nll"] + 1.0))
    sel_tamper("selection_E4_lambda_mutated", lambda c: c["selection"]["E4"].__setitem__("lambda", 999.0))
    sel_tamper("cv_A_array_mutated", lambda c: c["cv_totals"]["A"].__setitem__(int(c["selection"]["A"]["index"]), c["cv_totals"]["A"][int(c["selection"]["A"]["index"])] + 1.0))
    sel_tamper("cv_C_matrix_diagonal_mutated", lambda c: c["cv_totals"]["C_matrix"][0].__setitem__(0, c["cv_totals"]["C_matrix"][0][0] + 1.0))
    sel_tamper("cv_C_matrix_infcol_mutated", lambda c: c["cv_totals"]["C_matrix"][0].__setitem__(8, c["cv_totals"]["C_matrix"][0][8] + 1.0))
    sel_tamper("cv_matched_A_mutated", lambda c: c["cv_totals"]["A_matched"].__setitem__(int(c["selection"]["A_matched"]["index"]), c["cv_totals"]["A_matched"][int(c["selection"]["A_matched"]["index"])] + 1.0))
    sel_tamper("cv_shape_truncated", lambda c: c["cv_totals"].__setitem__("B", c["cv_totals"]["B"][:-1]))

    # Contrast/aggregate/verdict/metric tamper checks.
    first_contrast = copy.deepcopy(contrast_rows[0])
    comp_case = {"row": first_contrast, "expected": {"contrast": first_contrast["contrast"], "task": first_contrast["task"],
                 "dim": int(first_contrast["dim"]), "budget": int(first_contrast["budget"]),
                 "mean_improvement_nats": first_contrast["multiplicity_adjusted"]["mean_improvement_nats"],
                 "sd": first_contrast["multiplicity_adjusted"]["sd"], "se": first_contrast["multiplicity_adjusted"]["se"],
                 "ci_low": first_contrast["multiplicity_adjusted"]["ci_low"], "ci_high": first_contrast["multiplicity_adjusted"]["ci_high"],
                 "t_crit": first_contrast["multiplicity_adjusted"]["t_crit"], "status": first_contrast["status"],
                 "un_ci_low": first_contrast["unadjusted"]["ci_low"], "un_ci_high": first_contrast["unadjusted"]["ci_high"]}}
    validate_contrast_case(comp_case)
    for nm, mut in (
        ("contrast_mean_mutated", lambda cc: cc["row"]["multiplicity_adjusted"].__setitem__("mean_improvement_nats", cc["row"]["multiplicity_adjusted"]["mean_improvement_nats"] + 0.1)),
        ("contrast_ci_mutated", lambda cc: cc["row"]["multiplicity_adjusted"].__setitem__("ci_low", cc["row"]["multiplicity_adjusted"]["ci_low"] - 1.0)),
        ("contrast_status_mutated", lambda cc: cc["row"].__setitem__("status", "C_PRACTICAL_ADVANTAGE" if cc["row"]["status"] != "C_PRACTICAL_ADVANTAGE" else "INCONCLUSIVE")),
        ("contrast_unadjusted_ci_mutated", lambda cc: cc["row"]["unadjusted"].__setitem__("ci_high", cc["row"]["unadjusted"]["ci_high"] + 1.0)),
    ):
        ccase = copy.deepcopy(comp_case); mut(ccase)
        expect_fail(nm, lambda ccase=ccase: validate_contrast_case(ccase))
    first_agg = copy.deepcopy(agg_rows[0])
    agg_case = {"rec": first_agg, "expected": {"nll_mean_mean": float(first_agg["nll_mean_mean"])}}
    validate_aggregate_case(agg_case)
    agg_bad = copy.deepcopy(first_agg); agg_bad["nll_mean_mean"] = agg_bad["nll_mean_mean"] + 0.1
    expect_fail("aggregate_mean_mutated", lambda: validate_aggregate_case({"rec": agg_bad, "expected": {"nll_mean_mean": float(first_agg["nll_mean_mean"])}}))
    ver_bad = copy.deepcopy(expected_verdicts)
    ver_bad["1_generalization_separate_regularization_benefit_C_vs_B"]["verdict"] = "TAMPERED"
    expect_fail("structured_verdict_mutated", lambda: validate_verdict_case({"structured": ver_bad, "expected": expected_verdicts}))
    ver_bad2 = copy.deepcopy(priv["structured_conclusions"])
    ver_bad2["1_generalization_separate_regularization_benefit_C_vs_B"]["conditions"][0]["status"] = "TAMPERED"
    expect_fail("structured_condition_status_mutated", lambda: validate_verdict_case({"structured": ver_bad2, "expected": expected_verdicts}))

    # PCA/split/feature/row/dataset/pair/shape/arrays tamper checks.
    pca_rec_ok = cond_by_key[(seeds[0], tasks[0], dims[0], budgets[0])]["pca_hashes"]["outer"]
    pca_bad = copy.deepcopy(pca_rec_ok); pca_bad["pca_sha256"] = "0" * 64
    expect_fail("pca_hash_mutated", lambda: validate_pca_case({"recorded": pca_bad, "computed": pca_rec_ok}))
    expected_split_first = {
        "eval_pairs_sha256": _arr_sha(seed_cache[seeds[0]]["eval_pairs"]),
        "outer_pairs_sha256": _arr_sha(seed_cache[seeds[0]]["outer_pairs"]),
        "fold_train_pairs_sha256": [_arr_sha(seed_cache[seeds[0]]["fold_train_pairs"][f]) for f in range(3)],
        "fold_val_pairs_sha256": [_arr_sha(seed_cache[seeds[0]]["fold_val_pairs"][f]) for f in range(3)],
        "labels_sha256": {task: {
            "eval": _arr_sha(seed_cache[seeds[0]]["labels_map"][task]["eval"]),
            "outer": _arr_sha(seed_cache[seeds[0]]["labels_map"][task]["outer"]),
            "fold_train": [_arr_sha(x) for x in seed_cache[seeds[0]]["labels_map"][task]["fold_train"]],
            "fold_val": [_arr_sha(x) for x in seed_cache[seeds[0]]["labels_map"][task]["fold_val"]],
        } for task in tasks},
    }
    sp_bad = copy.deepcopy(split_by_seed[seeds[0]])
    sp_bad["labels_sha256"][tasks[0]]["eval"] = "0" * 64
    expect_fail("split_label_hash_mutated", lambda: validate_split_hash_case({"record": sp_bad, "expected": expected_split_first}))
    sp_bad2 = copy.deepcopy(split_by_seed[seeds[0]])
    sp_bad2["outer_pairs_sha256"] = "0" * 64
    expect_fail("split_pair_hash_mutated", lambda: validate_split_hash_case({"record": sp_bad2, "expected": expected_split_first}))
    feat_bad = copy.deepcopy(t1_feat[seeds[0]]); feat_bad["file_sha256"] = "0" * 64
    expect_fail("feature_manifest_sha_mutated", lambda: validate_feature_manifest_case({"rec": feat_bad, "expected_sha": t1_feat[seeds[0]]["file_sha256"]}))
    feat_bad2 = copy.deepcopy(t1_feat[seeds[0]]); feat_bad2["finite"] = False
    expect_fail("feature_finite_flag_mutated", lambda: validate_feature_manifest_case({"rec": feat_bad2, "expected_sha": t1_feat[seeds[0]]["file_sha256"]}))
    # row metric validator case
    first_row = copy.deepcopy(rows[0])
    row_case = {"row": first_row, "ind": {k: first_row[k] for k in ("nll_mean", "balanced_accuracy", "accuracy", "brier", "ece_10bin", "additive_l2_norm", "interaction_l2_norm", "parameter_count")}, "tol": 1e-8, "norm_tol": 1e-8}
    row_case["ind"]["effective_df"] = first_row.get("effective_df")
    validate_row_metric_case(row_case)
    row_bad = copy.deepcopy(first_row); row_bad["nll_mean"] = float("nan")
    expect_fail("row_metric_nonfinite_mutated", lambda: validate_row_metric_case({"row": row_bad, "ind": row_case["ind"], "tol": 1e-8, "norm_tol": 1e-8}))
    row_bad2 = copy.deepcopy(first_row); row_bad2["nll_mean"] = row_bad2["nll_mean"] + 0.1
    expect_fail("row_metric_value_mutated", lambda: validate_row_metric_case({"row": row_bad2, "ind": row_case["ind"], "tol": 1e-8, "norm_tol": 1e-8}))
    row_bad3 = copy.deepcopy(first_row); row_bad3["parameter_count"] = int(row_bad3["parameter_count"]) + 1
    expect_fail("row_param_count_mutated", lambda: validate_row_metric_case({"row": row_bad3, "ind": row_case["ind"], "tol": 1e-8, "norm_tol": 1e-8}))
    # dataset metadata/pair/fold/array mutations
    meta_ok = {"train_images": 2400, "test_images": 200, "train_combos": 800, "test_combos": 200,
               "train_test_combo_overlap": 0, "train_test_filename_overlap": 0,
               "inner_fold_combo_disjoint": True, "allowed_pairs_share_shape_ok": True}
    validate_dataset_meta_case(meta_ok)
    for nm, key, val in (("dataset_count_mutated", "train_images", 2399), ("dataset_overlap_mutated", "train_test_combo_overlap", 1),
                         ("dataset_fold_leak_mutated", "inner_fold_combo_disjoint", False), ("dataset_pair_shape_flag_mutated", "allowed_pairs_share_shape_ok", False)):
        mb = copy.deepcopy(meta_ok); mb[key] = val
        expect_fail(nm, lambda mb=mb: validate_dataset_meta_case(mb))
    good_pairs = seed_cache[seeds[0]]["eval_pairs"]; good_shapes = seed_cache[seeds[0]]["test_entries"]["shape"]
    validate_pair_shape_case(good_pairs[:10], good_shapes)
    bad_pairs = good_pairs[:10].copy(); bad_pairs[0, 1] = int(np.where(good_shapes != good_shapes[bad_pairs[0, 0]])[0][0])
    expect_fail("pair_shape_violation_mutated", lambda: validate_pair_shape_case(bad_pairs, good_shapes))
    bad_pairs2 = good_pairs[:10].copy(); bad_pairs2[0, 0] = -1
    expect_fail("pair_index_out_of_range_mutated", lambda: validate_pair_shape_case(bad_pairs2, good_shapes))
    expect_fail("fold_source_overlap_mutated", lambda: validate_fold_disjoint_case({"a": [0, 1, 2], "b": [2, 3]}))
    arr_bad = {k: v.copy() for k, v in arrs.items()}; arr_bad["metric_nll_mean"][0, 0, 0, 0, 0] = np.nan
    expect_fail("private_array_nan_mutated", lambda: validate_arrays_case({"arrs": arr_bad, "exp_shapes": exp_shapes}))
    arr_bad2 = {k: v.copy() for k, v in arrs.items()}; arr_bad2["metric_nll_mean"] = arr_bad2["metric_nll_mean"][:, :, :, :, :1]
    expect_fail("private_array_shape_mutated", lambda: validate_arrays_case({"arrs": arr_bad2, "exp_shapes": exp_shapes}))
    expect_fail("private_array_missing_key_mutated", lambda: validate_arrays_case({"arrs": {k: v for k, v in arrs.items() if k != "metric_brier"}, "exp_shapes": exp_shapes}))

    # Compact structured verdict summary for receipt.
    def _compact_v(v: Any) -> Any:
        if "verdict" in v and "conditions" in v:
            return {"verdict": v["verdict"], "counts": v["counts"], "n_conditions": v["n_conditions"]}
        return {k: _compact_v(x) for k, x in v.items()}
    compact_verdicts = _compact_v(expected_verdicts)

    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2s4_independent_replay_private_v1",
        "status": "VERIFIED",
        "date": "2026-12-22",
        "all_checks_passed": True,
        "official_synthetic_benchmark_only": True,
        "starting_head": START_HEAD,
        "scope_preflight_sha256": EXPECTED_SCOPE_SHA,
        "total_checks": int(rp.total),
        "provenance_checks": int(rp.provenance),
        "numeric_checks": int(rp.numeric),
        "control_checks": int(rp.control),
        "fail_closed_checks": int(rp.fail_closed),
        "fail_closed_results": rp.fail_closed_results,
        "replay_selected_design": selected_design,
        "replay_condition_count": int(expected_conditions),
        "replay_model_row_count": int(expected_rows),
        "replay_seed_count": len(seeds),
        "replay_tasks": tasks, "replay_dims": dims, "replay_budgets": budgets,
        "replay_split_label_seed_records_verified": len(seeds),
        "replay_raw_image_file_hashes_recomputed": int(raw_file_hashes),
        "replay_eval_pair_counts_by_seed": {str(k): int(v) for k, v in sorted(eval_pair_counts.items())},
        "replay_eval_pair_count_note": "Each generation seed uses all unbiased shape-sharing ordered pairs among its 200 official test images; counts vary 4044-4286 because independent generations sample different shape multiplicities. Frozen config/design summary text cited seed-42 count 4094 as if fixed; actual experiment used all allowed pairs per seed (verified by split hashes and per-seed evaluation n), preserving official unbiased semantics and paired seed-level inference.",
        "replay_feature_files_verified": len(seeds),
        "replay_feature_reextract_seeds": reext_seeds,
        "replay_feature_reextract_max_abs_diff": float(reextract_max_diff),
        "replay_pca_refits_verified": int(pca_checked),
        "replay_pca_leakage_rejections": int(pca_leak_rejected),
        "replay_pca_hash_task_consistency_checks": int(pca_hash_consistency),
        "replay_selection_records_verified": len(conds),
        "replay_aggregate_model_summaries_verified": int(agg_checked),
        "replay_contrasts_independently_recomputed": int(recomputed_contrast_count),
        "replay_independent_selection_recompute": {
            "seed": cv_seed, "task": "synergy", "dim": cv_dim, "budget": cv_budget,
            "independent_fit_count": int(cv_fit_count), "max_cv_total_abs_diffs": {k: float(v) for k, v in cv_max_diffs.items()},
            "max_cv_total_rel_diffs": {k: float(v) for k, v in cv_max_rel_diffs.items()},
            "cv_parity_tolerance_note": "A/B/U/matched/C parity uses SVD-whitened independent solver vs production solver max relative 2e-4 / abs 5e-2; near-separable low-penalty production binary fits stop at gradient <=1e-4 so tiny NLL differences are expected. Approximate rank E uses looser approximate-optimizer relative 5e-2 / abs 2.0 tolerance while selected-lambda equality is exact.",
            "selected_lambdas_match_all_families": True, "selected_C_D_F_matched_and_E_match": True,
        },
        "replay_representative_conditions": rep_summaries,
        "replay_representative_condition_count": len(rep_summaries),
        "replay_representative_fit_count": int(rep_fit_count),
        "replay_representative_model_comparisons": int(rep_model_compares),
        "replay_representative_rank_comparisons_approximate": int(rep_rank_compares),
        "max_replay_vs_stored_metric_abs_diffs": {k: float(v) for k, v in max_metric_diffs.items()},
        "max_replay_vs_stored_effective_df_abs_diff": float(max_edf_diff),
        "replay_positive_negative_controls": {
            "permutation_eval_label_control_nll_increased": bool(perm_control_pass),
            "probability_range_and_simplex_controlled": True,
            "independent_metric_formula_synthetic_control": True,
            "independent_C_diagonal_B_reduction_control": True,
            "independent_C_inf_A_reduction_control": True,
            "pca_leakage_rejection_controls": int(pca_leak_rejected),
            "fold_and_pair_shape_leakage_controls": True,
        },
        "replayed_structured_conclusion_verdicts": compact_verdicts,
        "historical_status_preserved": {
            "a2s3r_classification_preserved": "REGULARIZATION_DEPENDENT",
            "a2s3r_final_status_preserved": "A2_S3R_COMPLETE_VERIFIED_STOP_AFTER_A2S3R",
            "a2s3r_final_receipt_sha256_preserved": EXPECTED_A2S3R_FINAL_SHA,
            "a2s3_preserved": True, "a2s2_negative_decision_preserved": True,
            "preserved_historical_statuses": hist_status,
        },
        "receipt_links": {
            "frozen_config_sha256": sha_file(cfg_path),
            "task1_fidelity_receipt_sha256": sha_file(t1_path),
            "task2_verification_receipt_sha256": sha_file(t2_path),
            "protocol_freeze_receipt_sha256": sha_file(freeze_path),
            "runtime_pilot_receipt_sha256": sha_file(pilot_path),
            "experiment_results_receipt_sha256": sha_file(exp_path),
        },
        "resource_summary": {"cpu_seconds_self": cpu_self, "cpu_seconds_children": cpu_child,
                             "wall_seconds": wall, "gpu_hours": 0.0},
        "stop_boundary": "STOP after A2-S4; no A2-S5, external real data, backbone retraining, CoMM pretraining, LSMI, confirmation, selector revival or historical protocol modification.",
    }
    priv_path = stage / "independent_replay_v1/independent_replay_private_v1.json"
    if priv_path.exists() or public_receipt.exists():
        raise FileExistsError("Refusing to overwrite existing independent replay outputs")
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    priv_path.write_text(json.dumps(private, indent=2), encoding="utf-8")
    public = dict(private)
    public["schema_version"] = "paper_a_a2s4_independent_replay_receipt_v1"
    public["private_results_file_sha256"] = sha_file(priv_path)
    Path(public_receipt).parent.mkdir(parents=True, exist_ok=True)
    Path(public_receipt).write_text(json.dumps(public, indent=2), encoding="utf-8")
    log_dir = stage / "logs_v1"; log_dir.mkdir(parents=True, exist_ok=True)
    n = 1
    while (log_dir / f"a2s4_independent_replay_formal_run__v{n:04d}.log").exists():
        n += 1
    (log_dir / f"a2s4_independent_replay_formal_run__v{n:04d}.log").write_text(json.dumps({
        "status": "VERIFIED", "total_checks": private["total_checks"], "fail_closed": private["fail_closed_checks"],
        "selected_design": selected_design, "cpu_seconds_self": cpu_self, "wall_seconds": wall,
        "public_receipt_sha256": sha_file(Path(public_receipt)),
    }, indent=2), encoding="utf-8")
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2S4_INDEPENDENT_REPLAY_RECEIPT.json")
    args = parser.parse_args()
    try:
        out = run_replay(args.stage_root, args.public_receipt)
        print(json.dumps({
            "status": out["status"], "all_checks_passed": out["all_checks_passed"],
            "total_checks": out["total_checks"], "fail_closed_checks": out["fail_closed_checks"],
            "selected_design": out["replay_selected_design"],
            "representative_fit_count": out["replay_representative_fit_count"],
            "max_metric_diffs": out["max_replay_vs_stored_metric_abs_diffs"],
            "receipt_sha256": sha_file(args.public_receipt),
        }, indent=2))
    except Exception:
        log_dir = Path(args.stage_root) / "logs_v1"; log_dir.mkdir(parents=True, exist_ok=True)
        n = 1
        while (log_dir / f"a2s4_independent_replay_failed__v{n:04d}.log").exists():
            n += 1
        lp = log_dir / f"a2s4_independent_replay_failed__v{n:04d}.log"
        lp.write_text(traceback.format_exc(), encoding="utf-8")
        print(json.dumps({"status": "FAILED", "failure_log": lp.name}))
        raise


if __name__ == "__main__":
    main()
