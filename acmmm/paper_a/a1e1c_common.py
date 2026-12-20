"""A1-E1C shared production utilities (native analysis environment).

Reuses verified Protocol R/A1-E1A/A1-E1B artifacts and official reference paths.
No existing production file is modified. All private artifacts are managed by
callers outside Git; public receipts are aggregate-only.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1c"
)
E1B_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1b"
)
E1A_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1a"
)
E0R2_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
E0_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0"
)
PID_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/PID"
)
LSMI_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/LSMI_Estimator"
)
EMAP_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/EMAP_EMNLP2020"
)
PID_PY_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0/envs/pid_cvxpy/bin/python"
)
LSMI_PY_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0/envs/lsmi_hydra/bin/python"
)
NATIVE_PY_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r/envs/native_preproc/bin/python"
)

ROLES = ("source_train", "source_select", "source_assess", "development_assess")
EVAL_ROLES = ("source_select", "source_assess", "development_assess")
OUTCOME_ROLES = ("source_assess", "development_assess")
SEEDS = (0, 1, 2, 3, 4)
N_CLASSES = 7
CLASS_NAMES = ("NEU", "HAP", "SAD", "FEA", "DIS", "ANG", "SAR")
IRONY_CLASS = 6
PRIMARY_ROLE = "source_assess"
SECONDARY_ROLE = "development_assess"
BASE_HEAD = "acaf116df11f904b7211ff14ed2ae184316fc9c6"

EXPECTED_PROTOCOL_SHA = "27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55"
EXPECTED_FEATURE_RECEIPT_SHA = "a32bd87631e7b95ae3bd16a68741e07497f786fcc4a6c8173eda66b5fd2cbfb2"
EXPECTED_E1B_FINAL_RECEIPT_SHA = "e5e5859d306fc003dcea938f78a98c8096bc2c9cb8422875d98444dd80c7ca28"
EXPECTED_E1B_PRED_RECEIPT_SHA = "24ba4c0e8998eb046d71d1a4ac86c94cb17b93ae94fcda643078b7034a2a116e"
EXPECTED_E1B_NUIS_RECEIPT_SHA = "1939018c472356764c2f0bd1d5a7fb50edcd218570c7b421c319f43d7d8aed9f"
EXPECTED_E1B_REPLAY_RECEIPT_SHA = "3524545a9a2b9622209ee04c09015fdef6dde67012b9b8e9d92def346617b67b"
EXPECTED_E1B_FREEZE_RECEIPT_SHA = "7d5f8e1a99c1ff8c966d45dd69105d70bd57e8f24b202b4e18734dcc377c3b39"  # corrected below if needed

EXPECTED_PID_SOURCE_HASHES = {
    "LICENSE": "f0c79bdaac2da9c99bb64c8662fb4b7f3e12aacc8e840f735a0a44e45a0357da",
    "README.md": "6974abecfe0ae4aa2b67a6a1ebf2195ca3185b0da7e86b1af855d7866988944d",
    "synthetic/rus.py": "03dc67829c8bca496370143d59459dc5cca9df1f5c7ee0e5b1e5d173e2d622d9",
    "bounds/bounds.py": "8b1865bb9915f77e10d69a07ea4979fef53507aa59c98dd50cf99e8b82418e82",
    "estimators/ce_alignment_information.py": "5b66e55dc4d1dea0f27144034afeef51b9217f2e1ebf74f9241130d6d84f7d36",
}
EXPECTED_LSMI_SOURCE_HASHES = {
    "README.md": "abe6acd718ffc048673b9bb6a519caf01b019c1ab751c2fa58241cb2717a2f9b",
    "requirements.txt": "9d0a4137e02fb61c5f240c8c62e6e4efafd8a6ba72b7590285f5cbfc7f69093c",
    "main_lsmi.py": "74218e5dffc6d1978ba1d267e7eb748da94e8f11e41cc05f9a22be3a20549431",
    "entropy_estimation.py": "c82de686a2d75a5546f1b92032edb7dbf61afe255a676252a6e6f0a8c2a3576b",
    "utils.py": "6dd7065cce443f325637b1419e5d03d92c646c650d0ec76b72ffd13328392ad4",
    "gaussian_data.py": "3431a08807a0d755fc9b65c26e493485a275b0c86e5e5f421aad509cbf0d3f5e",
}

# Frozen E1C protocol constants (also embedded in pre-score freeze contract).
C1_GROUP_MACRO_KEY = "nll_unclipped_group_macro"
C1_IDENTITY_TOL = 1e-12
C1_CAL_TEMP_BOUNDS = (-3.0, 3.0)
C2_SMOOTHING_ALPHA_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
C2_L2_LAMBDA_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
C2_OPTIMIZER_OPTIONS = {"gtol": 1e-8, "ftol": 1e-12, "maxiter": 5000, "maxfun": 50000}
C3_DISCRETIZATION_RESOLUTION_GRID = ((2, 2), (3, 3), (4, 4))
C3_DISCRETIZATION_SEEDS = SEEDS
C3_KMEANS_PARAMS = {
    "init": "k-means++",
    "n_init": 1,
    "max_iter": 300,
    "tol": 1e-4,
    "algorithm": "lloyd",
    "copy_x": True,
}
C3_DISCRETIZATION_STD_FLOOR = 1e-6
C3_PID_PRIMARY_SOLVER = "ECOS"
C3_PID_FALLBACK_SOLVER = "CLARABEL"
C3_PID_ECOS_MAX_ITERS = 10000
C3_PID_CONSTRAINT_TOL = 1e-5
C3_PID_SUM_TOL = 1e-5
C3_PID_IDENTITY_TOL = 1e-5
C3_PID_SOLVER_AGREEMENT_TOL = 1e-4
C3_PID_CONTROLS_TOL_NATS = 1e-5
C4_MECHANISM_MAG_TOL = 0.005
C4_PRIMARY_ROLES = OUTCOME_ROLES
LSMI_CONFIG = {
    "seeds": list(SEEDS),
    "input_size_1": 512,
    "input_size_2": 512,
    "embed_size": 64,
    "n_classes": 7,
    "batch_size": 32,
    "num_epochs_discriminator": 30,
    "num_epochs_entropy_estimator": 30,
    "device": "cpu",
    "dtype": "float32",
    "shuffle": False,
    "num_workers": 0,
    "threads": 1,
    "feature_standardization": "source_train_only_per_feature_zscore_std_floor_1e-6",
}
LSMI_E0_CONTROL_SIZES = (64, 256)
LSMI_E0_CONTROL_SEEDS = (0, 1, 2)
LSMI_E0_CONTROL_VAL_SIZE = 256
LSMI_E0_CONTROL_VAL_SEED_BASE = 2000
LSMI_E0_CONTROL_EMBED_SIZE = 64
LSMI_E0_CONTROL_BATCH_SIZE = 32
LSMI_E0_CONTROL_DISC_EPOCHS = 30
LSMI_E0_CONTROL_ENT_EPOCHS = 30
LSMI_E0_CONTROL_TOL = 1e-5
LSMI_IDENTITY_TOL = 1e-5
LSMI_CONVERGENCE_DISC_JOINT_DECREASE_MIN = 0.01
LSMI_CONVERGENCE_DISC_UNI_INCREASE_MAX = 0.05
LSMI_CONVERGENCE_ENTROPY_FINAL_MINUS_FIRST_MAX = 1e-4
LSMI_DETERMINISM_CONTROL_TOL = 1e-6
LSMI_CONTROL_TRAIN_SEED_BASE = 1000
LSMI_EVALUATION_ROLES = ("source_train", "source_select", "source_assess", "development_assess")
EXPECTED_ADDITIONAL_RECEIPT_SHAS = {
    "A1E1B_RESOURCE_ACCOUNTING_RECEIPT.json": "cc837c919628dfc660a479a75307d42dbd927ac1035216a0bdf7fa13f9b39d97",
    "A1E0_PID_QUALIFICATION_RECEIPT.json": "cf0a14ed48bf712ce9f894f77c3fc13f1f5554ac1a2ca1803618dafdccabaf73",
    "A1E0_LSMI_QUALIFICATION_RECEIPT.json": "2d88ec1ddef0377b9196c80eda5d0ee724bf6445a32ef43e38e0c09f8e1952da",
    "A1E0R_PID_RESOLUTION_RECEIPT.json": "cf1a21485757465d803387ba2af2f7dc108797756fede5d949abd5dd31d1a681",
    "A1Q_ORACLE_RECEIPT.json": "c37f69f9682d5e1813e288d89d6f77fb3b81746f739e965661fbe946d4c515cd",
}
E1C_CPU_CAP_HOURS = 24.0
E1C_GPU_CAP_HOURS = 2.0
E1C_STORAGE_CAP_BYTES = 3 * 1024 ** 3


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    raise TypeError(f"Unsupported JSON-safe type: {type(obj)}")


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


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(obj), indent=2), encoding="utf-8")


def load_protocol_manifest() -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    path = E0R2_ROOT_DEFAULT / "role_dataset/protocol_r_role_manifest_private_v1.json"
    if sha256_file(path) != EXPECTED_PROTOCOL_SHA:
        raise ValueError("Protocol R manifest hash mismatch")
    man = json.loads(path.read_text(encoding="utf-8"))
    roles_seen = {r["role"] for r in man["rows"]}
    if roles_seen != set(ROLES):
        raise ValueError(f"Protocol R roles mismatch: {roles_seen}")
    rows_by_role = {
        r: sorted([x for x in man["rows"] if x["role"] == r], key=lambda z: int(z["row_index_in_role"]))
        for r in ROLES
    }
    if {r: len(rows_by_role[r]) for r in ROLES} != {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}:
        raise ValueError("Protocol R row counts mismatch")
    for r in ROLES:
        rr = rows_by_role[r]
        if [int(x["row_index_in_role"]) for x in rr] != list(range(len(rr))):
            raise ValueError(f"Non-contiguous row order {r}")
    all_rows = [x for r in ROLES for x in rows_by_role[r]]
    return all_rows, rows_by_role, man


def load_role_arrays() -> dict[str, Any]:
    """Load protocol arrays aligned to role concatenation order: source_train..development."""
    all_rows, rows_by_role, man = load_protocol_manifest()
    n = len(all_rows)
    role = np.asarray([r["role"] for r in all_rows], dtype=str)
    sample_id = np.asarray([r["video_clip_id"] for r in all_rows], dtype=str)
    group_id = np.asarray([str(r["video_speaker_id"]) for r in all_rows], dtype=str)
    target = np.asarray([int(r["label"]) for r in all_rows], dtype=np.int64)
    original_emotion = np.asarray([int(r["original_emotion"]) for r in all_rows], dtype=np.int64)
    is_ironic = np.asarray([bool(r["is_ironic"]) for r in all_rows], dtype=bool)
    # donor audio emotion = original_emotion of the audio-source clip inside same role (role-closed)
    clip_orig = {r: {x["video_clip_id"]: int(x["original_emotion"]) for x in rows_by_role[r]} for r in ROLES}
    donor_emotion = np.asarray(
        [clip_orig[r["role"]][r["audio_source_clip_id"]] for r in all_rows], dtype=np.int64
    )
    for i, r in enumerate(all_rows):
        if original_emotion[i] == donor_emotion[i]:
            if target[i] != original_emotion[i] or is_ironic[i]:
                raise ValueError(f"Diagonal cell label/irony inconsistency at row {i}")
        else:
            if target[i] != IRONY_CLASS or not is_ironic[i]:
                raise ValueError(f"Off-diagonal cell label/irony inconsistency at row {i}")
        if r["audio_source_clip_id"] not in clip_orig[r["role"]]:
            raise ValueError("Donor closure error")
    role_indices = {r: np.where(role == r)[0].astype(np.int64) for r in ROLES}
    return {
        "rows": all_rows,
        "rows_by_role": rows_by_role,
        "manifest": man,
        "role": role,
        "sample_id": sample_id,
        "group_id": group_id,
        "target": target,
        "original_emotion": original_emotion,
        "donor_emotion": donor_emotion,
        "is_ironic": is_ironic,
        "role_indices": role_indices,
        "n": n,
    }


def unclipped_nll_obs(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    if x.ndim != 2 or len(x) != len(y) or len(x) == 0:
        raise ValueError("Invalid logits/targets shape")
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite logits")
    if int(y.min()) < 0 or int(y.max()) >= x.shape[1]:
        raise ValueError("Targets out of bounds")
    m = np.max(x, axis=1, keepdims=True)
    log_z = m[:, 0] + np.log(np.sum(np.exp(x - m), axis=1))
    return log_z - x[np.arange(len(y)), y]


def group_macro_nll(logits: np.ndarray, targets: np.ndarray, groups: np.ndarray) -> float:
    ell = unclipped_nll_obs(logits, targets)
    g = np.asarray(groups, dtype=str)
    if g.ndim != 1 or len(g) != len(ell) or len(g) == 0:
        raise ValueError("Invalid groups")
    uniq = np.unique(g)
    if len(uniq) == 0:
        raise ValueError("Empty groups")
    return float(np.mean([float(np.mean(ell[g == u])) for u in uniq]))


def micro_nll(logits: np.ndarray, targets: np.ndarray) -> float:
    return float(np.mean(unclipped_nll_obs(logits, targets)))


def compute_extended_metrics(logits: np.ndarray, targets: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    """Independent-format extended metrics (same definition as E1B core)."""
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    g = np.asarray(groups, dtype=str)
    ell = unclipped_nll_obs(x, y)
    m = np.max(x, axis=1, keepdims=True)
    probs = np.exp(x - m) / np.sum(np.exp(x - m), axis=1, keepdims=True)
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0 - 1e-7)
    clip = -np.log(p_true)
    onehot = np.eye(N_CLASSES, dtype=np.float64)[y]
    brier = np.sum((probs - onehot) ** 2, axis=1)
    uniq = np.unique(g)
    pred = np.argmax(x, axis=1)
    per_class = {}
    recalls, f1s = [], []
    for c in range(N_CLASSES):
        mask = y == c
        sup = int(np.sum(mask))
        tp = int(np.sum((pred == c) & mask))
        fp = int(np.sum((pred == c) & (~mask)))
        fn = int(np.sum((pred != c) & mask))
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[str(c)] = {
            "name": CLASS_NAMES[c], "support": sup, "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1,
            "nll_unclipped_mean": float(np.mean(ell[mask])) if sup > 0 else None,
        }
        recalls.append(rec)
        f1s.append(f1)
    classes_present = [c for c in range(N_CLASSES) if np.any(y == c)]
    out = {
        "nll_unclipped_micro": float(np.mean(ell)),
        "nll_unclipped_group_macro": float(np.mean([float(np.mean(ell[g == u])) for u in uniq])),
        "nll_unclipped_class_balanced": float(np.mean([float(np.mean(ell[y == c])) for c in classes_present])),
        "nll_clipped_micro": float(np.mean(clip)),
        "nll_clipped_group_macro": float(np.mean([float(np.mean(clip[g == u])) for u in uniq])),
        "nll_clipped_class_balanced": float(np.mean([float(np.mean(clip[y == c])) for c in classes_present])),
        "brier_micro": float(np.mean(brier)),
        "brier_group_macro": float(np.mean([float(np.mean(brier[g == u])) for u in uniq])),
        "bacc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "accuracy": float(np.mean(pred == y)),
        "per_class": per_class,
        "irony_class": {
            "class_index": IRONY_CLASS, "name": "SAR",
            "precision": per_class[str(IRONY_CLASS)]["precision"],
            "recall": per_class[str(IRONY_CLASS)]["recall"],
            "f1": per_class[str(IRONY_CLASS)]["f1"],
            "support": per_class[str(IRONY_CLASS)]["support"],
        },
    }
    return out


def fit_scalar_temperature(logits_sel: np.ndarray, y_sel: np.ndarray, g_sel: np.ndarray, objective: str, bounds=(-3.0, 3.0)) -> dict[str, Any]:
    from scipy.optimize import minimize_scalar
    x = np.asarray(logits_sel, dtype=np.float64)
    y = np.asarray(y_sel, dtype=np.int64)
    g = np.asarray(g_sel, dtype=str)
    uniq = np.unique(g)

    def obj(logt: float) -> float:
        ell = unclipped_nll_obs(x / np.exp(float(logt)), y)
        if objective == "micro":
            return float(np.mean(ell))
        if objective == "group_macro":
            return float(np.mean([float(np.mean(ell[g == u])) for u in uniq]))
        raise ValueError(f"Unknown objective {objective}")

    res = minimize_scalar(obj, bounds=bounds, method="bounded")
    log_t = float(res.x)
    temp = float(np.exp(log_t))
    opt = float(res.fun)
    return {
        "objective": objective,
        "temperature": temp,
        "log_temperature": log_t,
        "objective_opt": opt,
        "objective_at_T_1": obj(0.0),
        "bounds_logT": [float(bounds[0]), float(bounds[1])],
        "boundary_hit_abs_logT_ge_2_99": bool(abs(log_t) >= 2.99),
        "near_flat_objective_lt_1e-4": bool(max(obj(bounds[0]), obj(bounds[1])) - opt < 1e-4),
    }


def require_pre_score_freeze(stage_root: Path = STAGE_ROOT_DEFAULT) -> dict[str, Any]:
    pub = PUBLIC_RECEIPT_DIR / "A1E1C_PRE_SCORE_FREEZE_RECEIPT.json"
    if not pub.is_file():
        raise FileNotFoundError("A1-E1C pre-score freeze receipt missing; run C0 audit/freeze first")
    receipt = json.loads(pub.read_text(encoding="utf-8"))
    if receipt.get("status") != "E1C_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED" or receipt.get("all_pre_score_checks_passed") is not True:
        raise ValueError("A1-E1C pre-score freeze receipt not passing")
    priv_path = Path(stage_root) / "freeze_v1/pre_score_freeze_private_v1.json"
    if not priv_path.is_file() or sha256_file(priv_path) != receipt.get("private_results_sha256"):
        raise ValueError("A1-E1C pre-score freeze private hash mismatch")
    if sha256_file(PUBLIC_RECEIPT_DIR / "A1E1C_IMPLEMENTATION_AUDIT_RECEIPT.json") != receipt.get("audit_receipt_sha256"):
        raise ValueError("A1-E1C audit receipt hash mismatch")
    return receipt
