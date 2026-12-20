"""A2-M MUStARD benchmark qualification shared constants and helpers.

This module is qualification/audit-only: no real-data fitting or scoring, no
confirmation access, no GPU use, no new packages or backbone training.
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
PROJECT_DATA_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore")
STAGE_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a2m"
A1Q_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1q"
E0_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1e0"
E1C_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1e1c"
A2P_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a2p"
A2L_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a2l"
NATIVE_PY_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1e0r/envs/native_preproc/bin/python"
LEGACY_NIFTI_PY_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/natview-mm2a2/mm2f-work/venv-nifti/bin/python"

MUSTARD_REF_DEFAULT = STAGE_ROOT_DEFAULT / "refs/MUStARD"
MUSTARD_PICKLE_DEFAULT = STAGE_ROOT_DEFAULT / "raw_features/mustard_multibench_sarcasm.pkl"
REMOTE_METADATA_DEFAULT = STAGE_ROOT_DEFAULT / "acquisition/remote_metadata_snapshot_v1.json"
SYNIB_REF_DEFAULT = A1Q_ROOT_DEFAULT / "refs/SynIB"
PID_REF_DEFAULT = A1Q_ROOT_DEFAULT / "refs/PID"
MULTIBENCH_REF_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/gt0-refs/MultiBench"
EMAP_REF_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/til-refs/EMAP_EMNLP2020"

EXPECTED_BASE_HEAD = "ae771b4f8f48213ba91904127bd4f80a761dcf24"
EXPECTED_OFFICIAL_MUSTARD_COMMIT = "b34b5134beeec42a36cdac79330637de9cc9894e"
EXPECTED_MULTIBENCH_COMMIT = "49f9be224f342de005b7f001281f33df4301eb22"
EXPECTED_PID_COMMIT = "a4d9eef88a389da8ac75bd6376c76404988332d0"
EXPECTED_SYNIB_COMMIT = "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"
EXPECTED_EMAP_COMMIT = "b14bed3dbb4b2bba417fa4974f113506e596483c"
EXPECTED_HF_MUSTARD_SHA = "c1f7c88cf6caa9beb67a5b8550436e20a911bace"
EXPECTED_MUSTARD_PICKLE_SHA = "dc92424f98f1ac4adca3ec50291f442b08efbad0d741307ed06c50eec74c95d5"
EXPECTED_MUSTARD_PICKLE_BYTES = 207565218
EXPECTED_SCOPE_PREFLIGHT_SHA = "ffd87adb83b5c65de71cc9eb8c21389e0fd2334cc197fb38f4f71c07bd7587d1"
EXPECTED_ACQUISITION_PLAN_SHA = "4fcbf06984ea2a195d21d7aea786b27019b6af1168dfb8bb42c73e9deae4486a"
EXPECTED_REMOTE_METADATA_SHA = "8594e903775e4f6bdae1e658e4b2bc932f8766c5fa8dcc8e174f78e1732ae4cf"
EXPECTED_MUSTARD_REPO_APPARENT_BYTES = 176014532

# Historical artifacts preserved unchanged by A2-M.
EXPECTED_A1E1C_FINAL_SHA = "a66f164d1682b6cbabe36c2a2a02f5b245d1f15bd1eb43ff01faf19654e0872c"
EXPECTED_A2P_FINAL_SHA = "55647dd63f30509d75228c4e44795266fcecb48a1f33463d10dbbe57c184a557"
EXPECTED_A2L_FINAL_SHA = "fbcffa5d9208a475df24245081e7df12668591575a5ff1f12eb8d9ab46b59677"
EXPECTED_A2L_L2_QUALIFICATION_SHA = "eb54ca8847ff1dc44287fa0a3c2414b064a773945428d30856fefd10b30f0f45"
EXPECTED_A2L_L3_REPLAY_SHA = "5aaa8a1fa8588531f8023d4cf710c279f03dbff634c305275bdc77b632c4b803"
EXPECTED_A2L_RESOURCE_SHA = "77ea2eb1107260ed0d2e6744165a6b8199e96cff01d1785cb99361f7427ff1b0"

# Resource/compute ceilings (A2-M prompt).
CPU_CAP_HOURS = 6.0
GPU_CAP_HOURS = 0.0
FEATURE_TRANSFER_CAP_BYTES = 500_000_000
STORAGE_CAP_BYTES = 2 * (1024 ** 3)

ROLE_NAMES = (
    "source_train",
    "source_select",
    "source_assess",
    "development_assess",
    "confirmation_assess",
)
REQUIRED_FIT_ROLES = (
    "source_train",
    "source_select",
    "source_assess",
    "development_assess",
)
OFFICIAL_SPLITS = ("train", "valid", "test")
OFFICIAL_SPLIT_EXPECTED_ROWS = {"train": 414, "valid": 138, "test": 138}
OFFICIAL_FOLD_COUNT = 5
MODALITY_ORDER = ("vision", "audio", "text")
MODALITY_DIMENSIONS = {"vision": 371, "audio": 81, "text": 300}
MODALITY_PAIR_NAMES = {
    "sarcasm01": ("vision", "audio"),
    "sarcasm02": ("vision", "text"),
    "sarcasm12": ("audio", "text"),
}

EXPECTED_MUSTARD_SOURCE_HASHES = {
    "LICENSE": "10e7bcb5d78f416ea866620581ec09f779094f4eaa08331c15b91a3b781439b7",
    "README.md": "cfcaa6e70c1b48f28ff0636d32b070cc619d9a5623dab74dadc491fc6c42f310",
    "config.py": "90e9316a0777a255a528ec143f2c38fccb1f35035ce4746e3fffb6689e06097b",
    "data_loader.py": "f8d433c3fcd45d31c7589893cd04e4649e30bc8f0e89d4acdba11d65bbed4782",
    "train_svm.py": "d871ab9133865a37fbe1b56e6e8c5abd8a606385efaffa07401274d9ac07d88c",
    "extract_audio_features.py": "9f5202cd034340717c22403225f0c736b6bcdc8ce092f70e744500163ee23505",
    "environment.yml": "70e038dae1474999201cbd305962a97290678121ab1fbb6d03043feb85243cdd",
    "data/sarcasm_data.json": "ec9533032c5f143f197cb5fa5d4b29ab9bf56a20b0dc05d5b31d052f5957d39c",
    "data/split_indices.p": "2adea94590e2ab49cde5e96543c75ec4006fd1e9cbd556a82382692c8b045306",
    "data/audio_features.p": "4204435c31cf062bc11ef1d0da512221e19f3d248167ba742a93eeed260a649c",
    "data/glove_full_dict.p": "a04e4f91083f2ceaec215625704307c38b6e1a2da62c168d150bac5e8a419b25",
    "data/bert-input.txt": "c76963e526a616f9d84bb733bf3799df841b61e63378649fd9357e0b76db7098",
    "visual/README.md": "c5257e54c213a1ed5a33691f4da183c6abe1232f7a4d85b7ad673984076c2eea",
    "visual/extract_features.py": "5e7cc8c37c810af763cc5ff10454c8584bc2f056b4c51652ffc28397994bb628",
    "visual/dataset.py": "3290f47fda063f902921386510821a5a454bdb2051348f3f865571179ceb0500",
    "visual/save_frames.sh": "ee29e90fc2690ce706ed00cde7e4394663b6af8f2def02d74ece1cf51f0c765e",
    "visual/c3d.py": "341203f80f1cead5530d7bdda2b669c9492ff098dd1f7a998652a11c3d0dcb42",
    "visual/i3d.py": "0b431d85fa4a9b67c32e3c1c027c9a221da8e460b8543be548c67f19608b5542",
    "extract_audio_files.sh": "361d7a972ae3ea0a2afc5b08195053a507cf0d4ea239b2469b75bd02b40c632d",
}

EXPECTED_REFERENCE_HASHES = {
    "MultiBench/LICENSE": "cb232c55f33ab8b9e789df8627c7adb637f62b0825349970e620e62986cdb833",
    "MultiBench/README.md": "ba2ba92a18b7c82ab8501e4d94c5b5f436b9ce782debcecc09cfdc2940fa8a28",
    "MultiBench/datasets/affect/get_data.py": "032531dd949c032c6e6ac7e4368474bc0d7c2c2955e22c9b04332ab48aee960f",
    "MultiBench/datasets/affect/get_raw_data.py": "8d49becba24eafb7081b3aeae8ab0de2d6f3610e868051386604e01e28aca3d0",
    "MultiBench/datasets/affect/get_bert_embedding.py": "80e9e2887b12725873fa972b24d5e4a444a86e8c0704a23977c5eb427cc7012f",
    "MultiBench/sphinx/source/start/datadownload.rst": "f3e5e35f550313cdbebb8d50ab028939863e099e7edb5be8abd22b91dcd9a0e5",
    "MultiBench/examples/affect/affect_early_fusion.py": "733cf21d81517cc232268f33ec8b98dc041f7d127bc2c6d30be884894abcbc42",
    "PID/LICENSE": "f0c79bdaac2da9c99bb64c8662fb4b7f3e12aacc8e840f735a0a44e45a0357da",
    "PID/estimators/batch_estimates.ipynb": "2dd539359937e26c173dab69788012dfc05cac01e09573b39037c012ad348a14",
    "PID/estimators/ce_alignment_information.py": "5b66e55dc4d1dea0f27144034afeef51b9217f2e1ebf74f9241130d6d84f7d36",
    "PID/bounds/clustering.ipynb": "4ffcbd9fbc4e3565cf431b7de2f884616bf0d18d085fcc4a432103c86aec99dd",
    "PID/bounds/bounds_real.ipynb": "9c80d215f6bf9a92daf702ce7dc8a1547ebb3dbfaab462b8b05431b060e97b27",
    "PID/datasets/affect/get_data.py": "43ab9b52bd2d609433afc957785c3d0ebc5aa3272220c0926ff90143258f0467",
    "PID/synthetic/model_selection/results.csv": "14b9b427ef1b8ea3436460447522a0e18635fc442c44fe5ce9a9f3284c62b80b",
    "PID/synthetic/model_selection/analysis.ipynb": "304f1df7cff5a231a5155918207cf58f059257e1471d2a2c81847dbce0e82fbd",
    "PID/synthetic/model_selection/model_selection.ipynb": "9b54da54f5f45c5a565b588b1aebd6742b937897a53bcd8a9ca2b2b59ccf7f11",
    "SynIB/LICENSE": "ba0e9cae79facc8854909e98760950df88962163fc94a517ff47446028c83e34",
    "SynIB/docs/REPRODUCE.md": "9ce02186d2f954b62d2079f0d3f14ec89a05d5b8b5b0a3563b15023077cee136",
    "SynIB/src/synib/mydatasets/Factor_CL_Datasets/FactorCL_Datasets_MustardFiltered.py": "c2b744a22bdc3b567eafe6df96548bf9db6729d669693cf709ab65a251104079",
    "SynIB/src/synib/mydatasets/Factor_CL_Datasets/FactorCL_Raw_CodeBook.py": "2ef8c9531ce921e5c72f515741853b0697fb36076d63549d2a4703199d505a4e",
    "SynIB/src/synib/mydatasets/Factor_CL_Datasets/downloaders/download_mustard.py": "87391fdab59ba31b177309cb704254c3eb89960a2ff6fe807499b5722d1c3ec9",
    "SynIB/run/configs/multibench/mustard/default.json": "9e76936a497a1237a337320e333c28789d5e4651a2fc97260f52a9d4b53f351b",
    "SynIB/run/configs/multibench/mustard/synib.json": "d1300a39d216555a9e679d1d374ce1b54c5411097f0ed7a4acd76cae58f9727b",
    "SynIB/run/configs/multibench/mustard/synib_u.json": "579e58dcedbfdf5ec40d88928a45b43a3c466d551cc4b63e2df2740dfc40557c",
    "SynIB/run/configs/multibench/mustard/uni_text.json": "679bf1f90efeb0f155064c393e7cde8bf0c1d2c3eb6b98063b3abbda200ad286",
    "SynIB/run/configs/multibench/mustard/uni_video.json": "1586af1fabeeccfaa29838e51fd394ce434b2f2ef09ae4f8728f7a9be1013b56",
    "EMAP/emap.py": "7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e",
    "EMAP/README.md": "e2553723062ac0c3e5ff64e5bb2dacd66d54f29183ddae2686c3c8fc3862f0a6",
}

FROZEN_A2M_CODE_FILES = [
    "acmmm/paper_a/a2m_common.py",
    "acmmm/paper_a/a2m_adapter.py",
    "acmmm/paper_a/a2m_provenance_audit.py",
    "acmmm/paper_a/a2m_benchmark_partition_audit.py",
    "acmmm/paper_a/a2m_baseline_fidelity.py",
    "acmmm/paper_a/a2m_adapter_qualification.py",
    "acmmm/paper_a/a2m_proposed_evaluation_freeze.py",
    "acmmm/paper_a/a2m_independent_replay.py",
    "acmmm/paper_a/a2m_resource_accounting.py",
]

# Classification rubric (frozen in A2M scope/receipts before closeout).
CLASSIFICATION_READY = "READY"
CLASSIFICATION_PARTIALLY_READY = "PARTIALLY_READY"
CLASSIFICATION_BLOCKED = "BLOCKED"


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


def stage_root(stage: str | None = None) -> Path:
    return Path(stage) if stage else STAGE_ROOT_DEFAULT


def require_scope_and_plan(stage: Path | None = None) -> dict[str, Any]:
    root = stage_root(str(stage) if stage else None)
    scope_p = root / "receipts/a2m_scope_preflight_v1.json"
    plan_p = root / "receipts/a2m_acquisition_plan_v1.json"
    if not scope_p.is_file() or not plan_p.is_file():
        raise FileNotFoundError("A2-M scope/acquisition receipts missing")
    if sha256_file(scope_p) != EXPECTED_SCOPE_PREFLIGHT_SHA:
        raise ValueError("A2-M scope preflight receipt hash mismatch")
    if sha256_file(plan_p) != EXPECTED_ACQUISITION_PLAN_SHA:
        raise ValueError("A2-M acquisition plan receipt hash mismatch")
    scope = json.loads(scope_p.read_text(encoding="utf-8"))
    plan = json.loads(plan_p.read_text(encoding="utf-8"))
    if scope.get("budgets", {}).get("cpu_core_hours") != CPU_CAP_HOURS:
        raise ValueError("Scope CPU cap mismatch")
    if scope.get("budgets", {}).get("gpu_a6000_hours") != GPU_CAP_HOURS:
        raise ValueError("Scope GPU cap mismatch")
    if scope.get("budgets", {}).get("feature_transfer_bytes") != FEATURE_TRANSFER_CAP_BYTES:
        raise ValueError("Scope transfer cap mismatch")
    if scope.get("budgets", {}).get("additional_storage_bytes") != STORAGE_CAP_BYTES:
        raise ValueError("Scope storage cap mismatch")
    return {"scope": scope, "plan": plan, "scope_path": str(scope_p), "plan_path": str(plan_p)}


def file_tree_bytes(path: Path) -> int:
    total = 0
    for p in Path(path).rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def preserved_historical_hashes() -> dict[str, str]:
    expected = {
        "A1E1C_FINAL_VERIFICATION_RECEIPT.json": EXPECTED_A1E1C_FINAL_SHA,
        "A2P_FINAL_VERIFICATION_RECEIPT.json": EXPECTED_A2P_FINAL_SHA,
        "A2L_FINAL_VERIFICATION_RECEIPT.json": EXPECTED_A2L_FINAL_SHA,
        "A2L_L2_REAL_DATA_QUALIFICATION_RECEIPT.json": EXPECTED_A2L_L2_QUALIFICATION_SHA,
        "A2L_L3_INDEPENDENT_REPLAY_RECEIPT.json": EXPECTED_A2L_L3_REPLAY_SHA,
        "A2L_RESOURCE_ACCOUNTING_RECEIPT.json": EXPECTED_A2L_RESOURCE_SHA,
    }
    got = {}
    for name, exp in expected.items():
        p = PUBLIC_RECEIPT_DIR / name
        if not p.is_file():
            raise FileNotFoundError(f"Preserved historical receipt missing: {name}")
        h = sha256_file(p)
        if h != exp:
            raise ValueError(f"Preserved historical receipt hash mismatch: {name}")
        got[name] = h
    a2l = json.loads((PUBLIC_RECEIPT_DIR / "A2L_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if a2l.get("status") != "A2_L_COMPLETE_VERIFIED_STOP_AFTER_A2L":
        raise ValueError("A2-L final status not preserved")
    if a2l.get("verification_summary", {}).get("final_classification") != "NOT_QUALIFIED":
        raise ValueError("A2-L NOT_QUALIFIED classification not preserved")
    if a2l.get("verification_summary", {}).get("gate_i_outcome_preserved") != "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET":
        raise ValueError("Gate I outcome not preserved")
    if a2l.get("verification_summary", {}).get("gate_d_scientifically_established") is not False:
        raise ValueError("Gate D false not preserved")
    return got

# END a2m_common.py
