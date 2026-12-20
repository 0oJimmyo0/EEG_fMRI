"""A2-L shared constants and utilities (LSMI generalization qualification).

Synthetic/audit/protocol plumbing only; no private data is stored here. Official
LSMI implementations are loaded/reused by a2l_lsmi_adapters.py.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
PAPER_A_DIR = WORKTREE / "acmmm/paper_a"
PROJECT_DATA_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore")

STAGE_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a2l"
E1A_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1e1a"
E1C_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1e1c"
E0_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1e0"
E0R2_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1e0r2"
A1Q_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1q"
LSMI_REF_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/til-refs/LSMI_Estimator"
LSMI_PY_DEFAULT = E0_ROOT_DEFAULT / "envs/lsmi_hydra/bin/python"
NATIVE_PY_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1e0r/envs/native_preproc/bin/python"
LEGACY_NIFTI_PY_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/natview-mm2a2/mm2f-work/venv-nifti/bin/python"

EXPECTED_BASE_HEAD = "fdc7b06fe9baa2496d044230d4b1dcb42f286123"
EXPECTED_OFFICIAL_LSMI_COMMIT = "13e4db2e033a3721d5ea7c0e31c540b3445a5532"
EXPECTED_OFFICIAL_LSMI_URL = "https://github.com/GeWu-Lab/LSMI_Estimator/tree/13e4db2e033a3721d5ea7c0e31c540b3445a5532"
EXPECTED_LSMI_SOURCE_HASHES = {
    "README.md": "abe6acd718ffc048673b9bb6a519caf01b019c1ab751c2fa58241cb2717a2f9b",
    "requirements.txt": "9d0a4137e02fb61c5f240c8c62e6e4efafd8a6ba72b7590285f5cbfc7f69093c",
    "main_lsmi.py": "74218e5dffc6d1978ba1d267e7eb748da94e8f11e41cc05f9a22be3a20549431",
    "entropy_estimation.py": "c82de686a2d75a5546f1b92032edb7dbf61afe255a676252a6e6f0a8c2a3576b",
    "utils.py": "6dd7065cce443f325637b1419e5d03d92c646c650d0ec76b72ffd13328392ad4",
    "gaussian_data.py": "3431a08807a0d755fc9b65c26e493485a275b0c86e5e5f421aad509cbf0d3f5e",
}

EXPECTED_PRIOR_BLOCKER_RECEIPT_SHA = "d8468eec6b70533f2cdfdb2e8c6e184078d4e435c366eba25feed32124500242"
EXPECTED_PRIOR_BLOCKER_CLOSEOUT_SHA = "cdae3cdc44a7eb4d68d02af829885ce3f3906a5064ebcfdcd7a6d7442450da2e"
EXPECTED_A1E1C_FINAL_SHA = "a66f164d1682b6cbabe36c2a2a02f5b245d1f15bd1eb43ff01faf19654e0872c"
EXPECTED_A1Q_FINAL_SHA = "2c889cd52075a813cb5b7f1870775d197c7c6d72b7781313a29be631d2640031"
EXPECTED_A2P_FINAL_SHA = "55647dd63f30509d75228c4e44795266fcecb48a1f33463d10dbbe57c184a557"
EXPECTED_A1E1C_LSMI_PUBLIC_SHA = "8b9d7b989b91a45e05ff9f46b8feca488c4270cd2e167bdc5a74f774b913778e"
EXPECTED_E0_LSMI_PUBLIC_SHA = "2d88ec1ddef0377b9196c80eda5d0ee724bf6445a32ef43e38e0c09f8e1952da"
EXPECTED_E1A_FEATURE_RECEIPT_SHA = "a32bd87631e7b95ae3bd16a68741e07497f786fcc4a6c8173eda66b5fd2cbfb2"
EXPECTED_E1C_STANDARDIZED_NPZ_SHA = "0a3ec24efdea2e2cde813d36f601f85653c1e574af68762a5a181d6acdcfe090"
EXPECTED_PROTOCOL_MANIFEST_SHA = "27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55"
EXPECTED_E0_LSMI_PRIVATE_SHA = ""

ROLES = ("source_train", "source_select", "source_assess", "development_assess")
SELECTION_ROLES = ("source_train", "source_select")
ASSESSMENT_ROLES = ("source_assess", "development_assess")
OUTCOME_ROLES = ASSESSMENT_ROLES
ROLE_COUNTS = {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}
SEEDS = (0, 1, 2)
DIMS = (32, 128, 512)
HIDDEN_DIMS = (16, 64)
WEIGHT_DECAYS = (0.0, 0.01)
CHECKPOINT_EPOCHS = (5, 10, 20, 30)
TOTAL_TRAJECTORIES = 36
N_CLASSES = 7
BATCH_SIZE = 32
DISC_EPOCHS = 30
ENT_EPOCHS = 30
LR = 1e-3
DISC_STEP_SIZE = 15
ENT_STEP_SIZE = 20
STEP_GAMMA = 0.1
STD_FLOOR = 1e-6
HELDOUT_CE_MARGIN = 0.10
HELDOUT_CE_CEILING = float(math.log(N_CLASSES) + HELDOUT_CE_MARGIN)
SELECT_TRAIN_GAP_MAX = 0.50
IDENTITY_TOL = 1e-5
RECOMPUTE_TOL = 1e-5
UNIT_TOL = 1e-5
RUS_PROBE_TOL = 1e-6
E0_CONTROL_TOL = 1e-5
DETERMINISM_TOL = 1e-6
E1C_COMPARATOR_TOL = 1e-4
REPLAY_FORWARD_TOL = 1e-4
REPLAY_NUMERIC_TOL = 1e-6
LN2 = float(math.log(2.0))

FIXTURES = {
    "OR": [[0.0, 1.0], [1.0, 1.0]],
    "AND": [[0.0, 0.0], [0.0, 1.0]],
    "XOR": [[0.0, 1.0], [1.0, 0.0]],
    "NOISY_XOR_0P1": [[0.1, 0.9], [0.9, 0.1]],
    "ADDITIVE_LOGIT_SYNERGY_BETA4": [
        [0.5, float(1.0 / (1.0 + np.exp(-4.0)))],
        [float(1.0 / (1.0 + np.exp(4.0))), 0.5],
    ],
}
LSMI_E0_CONTROL_SIZES = (64, 256)
LSMI_E0_CONTROL_SEEDS = (0, 1, 2)
LSMI_E0_CONTROL_VAL_SIZE = 256
LSMI_E0_CONTROL_VAL_SEED_BASE = 2000
LSMI_CONTROL_TRAIN_SEED_BASE = 1000
LSMI_E0_CONTROL_EMBED_SIZE = 64
LSMI_E0_CONTROL_BATCH_SIZE = 32
LSMI_E0_CONTROL_DISC_EPOCHS = 30
LSMI_E0_CONTROL_ENT_EPOCHS = 30
LSMI_CONVERGENCE_DISC_JOINT_DECREASE_MIN = 0.01
LSMI_CONVERGENCE_DISC_UNI_INCREASE_MAX = 0.05
LSMI_CONVERGENCE_ENTROPY_FINAL_MINUS_FIRST_MAX = 1e-4

CPU_CAP_HOURS = 12.0
GPU_CAP_HOURS = 2.0
MAX_CONCURRENT_GPUS = 2
STORAGE_CAP_BYTES = 2 * (1024 ** 3)
PLANNED_CPU_WORKERS = 8

FROZEN_CODE_FILES = [
    "acmmm/paper_a/a2l_common.py",
    "acmmm/paper_a/a2l_lsmi_adapters.py",
    "acmmm/paper_a/a2l_authorization_and_freeze.py",
    "acmmm/paper_a/a2l_prepare_features.py",
    "acmmm/paper_a/a2l_synthetic_qualification.py",
    "acmmm/paper_a/a2l_real_data_qualification.py",
    "acmmm/paper_a/a2l_evaluate_selected.py",
    "acmmm/paper_a/a2l_independent_replay.py",
    "acmmm/paper_a/a2l_resource_accounting.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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


def require_freeze(stage_root: Path = STAGE_ROOT_DEFAULT) -> dict[str, Any]:
    pub = PUBLIC_RECEIPT_DIR / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"
    if not pub.is_file():
        raise FileNotFoundError("A2-L pre-score freeze receipt missing")
    receipt = json.loads(pub.read_text(encoding="utf-8"))
    if receipt.get("status") != "A2L_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED" or receipt.get("all_pre_score_checks_passed") is not True:
        raise ValueError("A2-L pre-score freeze receipt not passing")
    priv = Path(stage_root) / "freeze_v6/a2l_pre_score_freeze_private_v6.json"
    if not priv.is_file() or sha256_file(priv) != receipt.get("private_results_sha256"):
        raise ValueError("A2-L pre-score freeze private hash mismatch")
    return receipt


def load_protocol_role_labels(roles: tuple[str, ...] = ROLES) -> dict[str, np.ndarray]:
    """Load Protocol R label arrays aligned to role row order (public metadata statics)."""
    path = E0R2_ROOT_DEFAULT / "role_dataset/protocol_r_role_manifest_private_v1.json"
    if sha256_file(path) != EXPECTED_PROTOCOL_MANIFEST_SHA:
        raise ValueError("Protocol R manifest hash mismatch")
    man = json.loads(path.read_text(encoding="utf-8"))
    rows = man["rows"]
    if any(str(r.get("role")) == "confirmation_assess" for r in rows):
        raise ValueError("Unexpected confirmation role in Protocol R manifest")
    out: dict[str, np.ndarray] = {}
    for role in roles:
        rr = sorted([x for x in rows if x["role"] == role], key=lambda z: int(z["row_index_in_role"]))
        if len(rr) != ROLE_COUNTS[role]:
            raise ValueError(f"Protocol R role row count mismatch {role}: {len(rr)}")
        if [int(x["row_index_in_role"]) for x in rr] != list(range(len(rr))):
            raise ValueError(f"Protocol R role order mismatch {role}")
        y = np.asarray([int(x["label"]) for x in rr], dtype=np.int64)
        if sorted(set(y.tolist())) != list(range(N_CLASSES)):
            raise ValueError(f"Protocol R role class coverage incomplete {role}")
        out[role] = y
    return out


def all_trajectory_specs() -> list[dict[str, Any]]:
    specs = []
    idx = 0
    for D in DIMS:
        for H in HIDDEN_DIMS:
            for wd in WEIGHT_DECAYS:
                for seed in SEEDS:
                    specs.append({
                        "candidate_order": idx,
                        "trajectory_id": f"D{D}_H{H}_wd{wd:.2f}_s{seed}".replace(".", "p"),
                        "D": int(D),
                        "H": int(H),
                        "weight_decay": float(wd),
                        "seed": int(seed),
                    })
                    idx += 1
    if len(specs) != TOTAL_TRAJECTORIES:
        raise RuntimeError(f"Expected {TOTAL_TRAJECTORIES} trajectories, got {len(specs)}")
    return specs
