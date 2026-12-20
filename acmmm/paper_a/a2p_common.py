"""A2-P shared constants and utilities (synthetic/audit/protocol preparation only).

No real-data execution, new benchmark acquisition, checkpoint download, package
installation, backbone training, confirmation access or TIL-2 is authorized.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2p"
)
E0R2_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
E1A_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1a"
)
E1B_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1b"
)
E1C_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1c"
)
E0_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0"
)
A1Q_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q"
)
A1Q_PRIVATE_METADATA_DEFAULT = A1Q_ROOT_DEFAULT / "metadata_v1/metadata_private_v1.json"
SYNIB_REF_DEFAULT = A1Q_ROOT_DEFAULT / "refs/SynIB"
EMAP_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/EMAP_EMNLP2020"
)
PID_REF_DEFAULT = A1Q_ROOT_DEFAULT / "refs/PID"
LSMI_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/LSMI_Estimator"
)
PID_PY_DEFAULT = E0_ROOT_DEFAULT / "envs/pid_cvxpy/bin/python"
LSMI_PY_DEFAULT = E0_ROOT_DEFAULT / "envs/lsmi_hydra/bin/python"
NATIVE_PY_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r/envs/native_preproc/bin/python"
)
LEGACY_NIFTI_PY_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/natview-mm2a2/mm2f-work/venv-nifti/bin/python"
)

EXPECTED_BASE_HEAD = "29d0e02725df66b408259e4cc9354e5265787c4c"
ROLES = ("source_train", "source_select", "source_assess", "development_assess")
OUTCOME_ROLES = ("source_assess", "development_assess")
SEEDS = (0, 1, 2, 3, 4)
N_CLASSES = 7

EXPECTED_PROTOCOL_SHA = "27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55"
EXPECTED_A1Q_METADATA_PUBLIC_SHA = "ce25c5dbf28228eb4e44efa177550c641732eb6d4b4ca9899ef8612e834753c0"
EXPECTED_A1Q_PRIVATE_METADATA_SHA = "8058625aa44daf003a33d9acfa8128a53d93ad3837310cbe7816479ee514a234"
EXPECTED_A1Q_ORACLE_SHA = "c37f69f9682d5e1813e288d89d6f77fb3b81746f739e965661fbe946d4c515cd"
EXPECTED_E1B_FINAL_SHA = "e5e5859d306fc003dcea938f78a98c8096bc2c9cb8422875d98444dd80c7ca28"
EXPECTED_E1B_PRED_SHA = "24ba4c0e8998eb046d71d1a4ac86c94cb17b93ae94fcda643078b7034a2a116e"
EXPECTED_E1B_FREEZE_SHA = "7d5f8e1a99c1ff8c966d45dd69105d70bd57e8f24b202b4e18734dcc377c3b39"
EXPECTED_E1C_FINAL_SHA = "a66f164d1682b6cbabe36c2a2a02f5b245d1f15bd1eb43ff01faf19654e0872c"
EXPECTED_E1C_FREEZE_SHA = "be73ff22deb09ade11197739426a08aa031ddf6c1d9823820aee1a49307bbd47"
EXPECTED_E1C_AUDIT_SHA = "3ab7d40e6cda68f0ed08b807b04f2d1999b1c69eb34b528055b21fb31b405d0d"
EXPECTED_E1C_CONSTRUCTION_SHA = "55ea6613224183792d909c96670fe294c6aa538b8cbe508a71989596bbfaa673"
EXPECTED_E1C_PID_SHA = "006964f730a024be51163859085bb94cee1195ece26f0922d0bfe088969ca162"
EXPECTED_E1C_LSMI_SHA = "8b9d7b989b91a45e05ff9f46b8feca488c4270cd2e167bdc5a74f774b913778e"
EXPECTED_E1C_GATED_SHA = "1901d9c2fdce622e1e8c9fe79a465a66732de4f3b157fcd6e6663bc061de2210"
EXPECTED_E1C_REPLAY_SHA = "a3a6ae3c99ef591e9e7a7d60d3cb9a7b772490e17c16b35cc09adc3244211fdd"
EXPECTED_E1C_RESOURCE_SHA = "f3ab8ea57899680c01a1520331d66af1d59cea6dc089f2a2b7a3c409951675d9"
EXPECTED_E1C_CODE_HASHES = {
    "acmmm/paper_a/a1e1c_common.py": "2baa09ce2d4800e1f21e9c69f004f6133b929d5968d560552fd070ff6786abe6",
    "acmmm/paper_a/a1e1c_construction_oracle.py": "d32e38a9aeced1968e40e923347dc360b65502c28e002cf29bcfcdf2170550e8",
    "acmmm/paper_a/a1e1c_pid_information.py": "e867157d1e4991a35731672530aa5ecf313c79a95f850a445475fef161af1077",
    "acmmm/paper_a/a1e1c_lsmi_information.py": "72e909eccee822d3ef72e98bdc24e748c3640e0bf2b814305d300f6ac3228906",
}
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

# Resource ceilings for A2-P.
CPU_CAP_HOURS = 8.0
GPU_CAP_HOURS = 0.0
STORAGE_CAP_BYTES = 1024 ** 3

# P1 additive certificate protocol constants (frozen before formal execution).
P1_UNIT_MARGIN = 1.0
P1_PRIMAL_MARGIN_TOL = 1e-8
P1_FARKAS_RESIDUAL_TOL = 1e-9
P1_RATIONAL_LIMIT_DENOMINATOR = 10 ** 6
P1_SYNTHETIC_EXPECTED = {
    "OR": "FEASIBLE_PRIMAL",
    "AND": "FEASIBLE_PRIMAL",
    "XOR": "INFEASIBLE_FARKAS",
    "NOISY_XOR_0P1": "NOT_APPLICABLE_STOCHASTIC",
    "ADDITIVE_LOGIT_SYNERGY_BETA4": "ADDITIVE_LOG_ODDS_IDENTITY_CERTIFIED",
    "ADDITIVE_MULTICLASS_SLOPE4": "FEASIBLE_PRIMAL",
}
P1_FIXTURES_P1 = {
    "OR": [[0.0, 1.0], [1.0, 1.0]],
    "AND": [[0.0, 0.0], [0.0, 1.0]],
    "XOR": [[0.0, 1.0], [1.0, 0.0]],
    "NOISY_XOR_0P1": [[0.1, 0.9], [0.9, 0.1]],
    "ADDITIVE_LOGIT_SYNERGY_BETA4": [
        [0.5, float(1.0 / (1.0 + np.exp(-4.0)))],
        [float(1.0 / (1.0 + np.exp(4.0))), 0.5],
    ],
}
P1_ADDITIVE_MULTICLASS_CELLS = [
    (0, 0, 0),
    (0, 1, 1),
    (1, 0, 1),
    (1, 1, 2),
]
P1_ADDITIVE_MULTICLASS_WITNESS = {
    "classes": 3,
    "b": [8.0, 5.0, 0.0],
    "U": [[0.0, 0.0, 0.0], [-4.0, 0.0, 4.0]],
    "V": [[0.0, 0.0, 0.0], [-4.0, 0.0, 4.0]],
}

# P2 synthetic PID sensitivity protocol constants (frozen before formal execution).
P2_EPSILON = 0.125  # 1/8 label-flip noise for fine states
P2_FINE_CARDINALITY = 4
P2_SAMPLE_SIZES = (64, 256, 1024)
P2_SEEDS = (0, 1, 2, 3, 4)
P2_POPULATIONS = ("fine_4x4", "coarse_mapA_2x2", "coarse_mapAprime_2x2")
P2_CLUSTER_SIZES = (256, 1024)
P2_CLUSTER_SAMPLE_SEEDS = (0, 1, 2, 3, 4)
P2_CLUSTER_INIT_SEEDS = (0, 1, 2, 3, 4)
P2_CLUSTER_K = 2
P2_CLUSTER_SIGMA = 0.5
P2_CLUSTER_MAX_ITER = 100
P2_CLUSTER_TOL = 1e-8
P2_CLUSTER_CENTERS = np.asarray([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=np.float64)
P2_KMEANS_INIT_SEED_BASE = 50000
P2_CLUSTER_SAMPLE_SEED_BASE = 30000
P2_PID_SUM_TOL = 1e-5
P2_PID_CONSTRAINT_TOL = 1e-5
P2_PID_IDENTITY_TOL = 1e-5
P2_PID_SOLVER_AGREEMENT_TOL = 1e-4
P2_CONTROL_REF_TOL = 1e-5
P2_PID_ECOS_MAX_ITERS = 10000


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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(obj), indent=2), encoding="utf-8")


def require_a2p_freeze(stage_root: Path = STAGE_ROOT_DEFAULT) -> dict[str, Any]:
    pub = PUBLIC_RECEIPT_DIR / "A2P_PRE_SCORE_FREEZE_RECEIPT.json"
    if not pub.is_file():
        raise FileNotFoundError("A2-P pre-score freeze receipt missing; run freeze protocol first")
    receipt = json.loads(pub.read_text(encoding="utf-8"))
    if receipt.get("status") != "A2P_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED" or receipt.get("all_pre_score_checks_passed") is not True:
        raise ValueError("A2-P pre-score freeze receipt not passing")
    priv_path = Path(stage_root) / "freeze_v1/a2p_pre_score_freeze_private_v1.json"
    if not priv_path.is_file() or sha256_file(priv_path) != receipt.get("private_results_sha256"):
        raise ValueError("A2-P pre-score freeze private hash mismatch")
    return receipt


def verify_historical_baseline_preserved() -> dict[str, str]:
    """Verify historical E1C/E1B receipts and code hashes are unchanged."""
    expected = {
        "A1E1B_FINAL_VERIFICATION_RECEIPT.json": EXPECTED_E1B_FINAL_SHA,
        "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json": EXPECTED_E1B_PRED_SHA,
        "A1E1B_PRE_SCORE_FREEZE_RECEIPT.json": EXPECTED_E1B_FREEZE_SHA,
        "A1E1C_FINAL_VERIFICATION_RECEIPT.json": EXPECTED_E1C_FINAL_SHA,
        "A1E1C_PRE_SCORE_FREEZE_RECEIPT.json": EXPECTED_E1C_FREEZE_SHA,
        "A1E1C_IMPLEMENTATION_AUDIT_RECEIPT.json": EXPECTED_E1C_AUDIT_SHA,
        "A1E1C_CONSTRUCTION_ORACLE_RECEIPT.json": EXPECTED_E1C_CONSTRUCTION_SHA,
        "A1E1C_PID_INFORMATION_RECEIPT.json": EXPECTED_E1C_PID_SHA,
        "A1E1C_LSMI_INFORMATION_RECEIPT.json": EXPECTED_E1C_LSMI_SHA,
        "A1E1C_GATE_D_RECEIPT.json": EXPECTED_E1C_GATED_SHA,
        "A1E1C_INDEPENDENT_REPLAY_RECEIPT.json": EXPECTED_E1C_REPLAY_SHA,
        "A1E1C_RESOURCE_ACCOUNTING_RECEIPT.json": EXPECTED_E1C_RESOURCE_SHA,
    }
    out = {}
    for name, exp in expected.items():
        p = PUBLIC_RECEIPT_DIR / name
        got = sha256_file(p)
        if got != exp:
            raise ValueError(f"Historical receipt hash changed: {name}")
        out[name] = got
    for rel, exp in EXPECTED_E1C_CODE_HASHES.items():
        p = WORKTREE / rel
        got = sha256_file(p)
        if got != exp:
            raise ValueError(f"Historical E1C code hash changed: {rel}")
        out[rel] = got
    final = json.loads((PUBLIC_RECEIPT_DIR / "A1E1C_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if final.get("verification_summary", {}).get("gate_d_scientifically_established") is not False:
        raise ValueError("Historical E1C Gate D scientific flag not preserved")
    if final.get("verification_summary", {}).get("gate_i_outcome_preserved") != "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET":
        raise ValueError("Historical Gate I NOT_MET outcome not preserved")
    return out
