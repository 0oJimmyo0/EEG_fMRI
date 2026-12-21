"""A2-H shared constants/utilities: protocol revision + Hateful Memes qualification.

Qualification/audit only: no benchmark image payload, checkpoint downloads, new
packages, feature extraction, real-data fitting/scoring, or confirmation access.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
PROJECT_DATA_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore")
STAGE_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a2h"
A1Q_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1q"
SYNIB_REF_DEFAULT = A1Q_ROOT_DEFAULT / "refs/SynIB"
PID_REF_DEFAULT = A1Q_ROOT_DEFAULT / "refs/PID"
EMAP_REF_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/til-refs/EMAP_EMNLP2020"
A1E0_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1e0"
E1C_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1e1c"
NATIVE_PY_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1e0r/envs/native_preproc/bin/python"
LEGACY_NIFTI_PY_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/natview-mm2a2/mm2f-work/venv-nifti/bin/python"

EXPECTED_BASE_HEAD = "d2525577713c2daaa6600d3db9af402ba18765d2"
EXPECTED_SCOPE_PREFLIGHT_SHA = "560eba1ff64faea9d7f6382b441d7ac4bd68ce4cb8f14487342f3e45464fe744"
EXPECTED_REMOTE_SNAPSHOT_SHA = "e30d5a9b7633b9162890bd6843546801e7a8f7e8e1e91a24e5da19b0f2f13290"
EXPECTED_OFFICIAL_SOURCE_MANIFEST_SHA = "c75e85c7ca68a3476cad83ebab6a91f4ffd9f7a392c990914186e43da921c7e1"
EXPECTED_SYNIB_COMMIT = "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"
EXPECTED_PID_COMMIT = "a4d9eef88a389da8ac75bd6376c76404988332d0"
EXPECTED_EMAP_COMMIT = "b14bed3dbb4b2bba417fa4974f113506e596483c"
EXPECTED_MMF_COMMIT = "8dbafaeadd60d66867d682752e005eb3daf3bf61"
EXPECTED_FG_COMMIT = "845c5f8628209ae6f8d2f391aeb6eea2bb007a07"
EXPECTED_HF_DEBERTA_SHA = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"
EXPECTED_HF_CLIP_SHA = "57c216476eefef5ab752ec549e440a49ae4ae5f3"

# Resource/qualification limits (A2-H prompt).
CPU_CAP_HOURS = 6.0
GPU_CAP_HOURS = 0.0
METADATA_SOURCE_TRANSFER_CAP_BYTES = 100_000_000
STORAGE_CAP_BYTES = 1024 ** 3
PERSISTED_METADATA_SOURCE_BYTES = 714_834 + 53_929  # remote metadata snapshot + official source files
MAX_METADATA_SOURCE_TRANSFER_UPPER_BOUND_BYTES = PERSISTED_METADATA_SOURCE_BYTES + 100_000  # conservative live query allowance

ROLE_NAMES = (
    "source_train",
    "source_select",
    "source_assess",
    "development_assess",
    "confirmation_assess",
)
HM_SPLITS = ("train", "dev_seen", "dev_unseen", "test_seen", "test_unseen")
HM_LABELLED_SPLITS = ("train", "dev_seen", "dev_unseen", "test_seen")
HM_REQUIRED_GROUP_FAMILIES = (
    "group_id",
    "template_group_id",
    "phrase_group_id",
    "source_group_id",
    "image_sha256",
    "normalized_text",
)
SYNIB_HM_SOURCE_HASHES = {
    "src/synib/mydatasets/HatefulMemes/HM_CodeBook.py": "4bfb61f03e7ede712f0476e093d47dfe9d1a29d62ffbf27ca09e14c302abceb5",
    "src/synib/mydatasets/HatefulMemes/HM_CB.py": "13a77bf4fe4cd050f3eaa84758b808ce2fb4076cdd6500903093cf35e2d46c3b",
    "src/synib/mydatasets/HatefulMemes/HMDataset.py": "f3889737bda92fbea943495c61549d32a20f1979850bdeb7c1de4b5174c13c01",
    "src/synib/mydatasets/HatefulMemes/hm_utils.py": "0c37e4891ec63531bfa28689b6d23eae7b38bc581a41994b9e96784070a1834c",
    "run/configs/hateful_memes/default_config_hm.json": "b5c417ba669a0cd5987e0c0ac6ca1c7c524ebb6313ab45e7e34ed6fc44aa0635",
    "run/configs/hateful_memes/tiers/small_tf_deberta.json": "2d30c9e45ed3c3fb87f5b676c2636971493988526d5d96a4a26987e13e34426c",
    "run/hateful_memes/build_cache.sh": "a2937ccd061f039873e58b83bb6d33775ea12a4ca34d23a5214b34c6f1ec4ace",
    "run/hateful_memes/phase_a_small_tf_deberta.sh": "1c16e4e7ae208509680bfaec3c0263ecc8b9d9117b69f22d8b38c969c81ad616",
    "run/hateful_memes/pipeline_smoke.sh": "3cb8d16179287c5dc73197d3d1a2e9f997f2cf84a19860f57732540bbce08c3a",
    "docs/REPRODUCE.md": "9ce02186d2f954b62d2079f0d3f14ec89a05d5b8b5b0a3563b15023077cee136",
    "src/synib/models/vision_text/hf_text.py": "7a81eaa8b21d4b9250626293c8f0dc7dbe4bd4a550d6faf26a09773234d7da0f",
    "src/synib/models/vision_text/clip_vision.py": "ad802b969eed0ab54a1f860426abae6b1585b6a46efce6538d4106e5358b3364",
    "src/synib/models/vlm/synib_mask_model.py": "5d40c11f8440ba0426440a77c7792b24cb2d70440f8c82e426f40821a6efee49",
    "src/synib/entrypoints/train.py": "f4bbac61babdfdfc8fa28fe35d60838c8ba9e0fa9e9f6e2570c3df8f806b019b",
    "src/synib/training/pipeline/agent.py": "16510973253509d5da0d5ae481185a31f2848b2940d871c436b29f2349af19f1",
    "src/synib/training/pipeline/helpers/Trainer.py": "a75c199ae6c0163dd6fb181aaa2b3ea38b6172287fbf5a84e4a4b53cc5e73091",
    "src/synib/models/vision_text/fusion_adapters.py": "1ebd9873e9ab5478e2bd62317a6a04d32727abd47c15ca8678d6950d9b0d7745",
    "src/synib/models/README.md": "a62aaccd688226a195e8f12d2aaa8699a8f8661fdacb175acc46a9f4c853f82f",
    "run/configs/hateful_memes/methods/dnr.json": "1dbf985ac2c6f07928232cc6f310ee8cef82390966385bedccaf54d671f78031",
    "run/configs/hateful_memes/methods/masking_only_learned.json": "7cd8841d6dd95eecc9d93b3df29e279b57626b69c355849635fd015ac10d5860",
    "run/configs/hateful_memes/methods/masking_only_random.json": "e7ac70350205f289e9f2ae596265d85160a297cd4d219916d3fd855f36fa693d",
    "run/configs/hateful_memes/methods/mcr.json": "84b0f411d28df944e71992c6e6b7fb2619de84cceaf9deadffcab47db966a734",
    "run/configs/hateful_memes/methods/mmpareto.json": "61b7b0d22a3fbaa641c5864d9a8161d943893b14dac21052bc0db8ae3e139333",
    "run/configs/hateful_memes/methods/reconboost.json": "679d831be963b9954f66ef20874e9dd8bd0e32bc4772178b96bb758c24542999",
    "run/configs/hateful_memes/methods/synib.json": "e1cf80d2a46c0bbdaf97703a617a53257eaa87e80f081188b17d1f8719c03311",
    "run/configs/hateful_memes/methods/synib_u.json": "a9f441d00e174dcb230798e0e052a9fbf663ea43cf6f4ba17a693fc8361b3aa8",
    "run/configs/hateful_memes/methods/uni_image.json": "e8a9177564d559caa0c4ddcc3bd50b7429f4bdf92b6d0f37b83512a093575830",
    "run/configs/hateful_memes/methods/uni_text.json": "6d885aaad9732939f78b4e8e049230b9a87092ec98ec505d40513d3a8d009438",
    "run/configs/hateful_memes/methods/vanilla.json": "64a693102944754cf37ecc5212da5d39a93a814c43ee17d4aba360619a7c1773",
}
# Note: SynIB non-HM source hashes above are re-verified in pipeline audit and stored in receipt;
# HM/config/docs hashes are the authoritative A1Q/A2P list.

EXPECTED_HISTORICAL_HASHES = {
    "A1Q_METADATA_RECEIPT.json": "ce25c5dbf28228eb4e44efa177550c641732eb6d4b4ca9899ef8612e834753c0",
    "A1E1C_FINAL_VERIFICATION_RECEIPT.json": "a66f164d1682b6cbabe36c2a2a02f5b245d1f15bd1eb43ff01faf19654e0872c",
    "A2P_FINAL_VERIFICATION_RECEIPT.json": "55647dd63f30509d75228c4e44795266fcecb48a1f33463d10dbbe57c184a557",
    "A2P_SECOND_BENCHMARK_AUDIT_RECEIPT.json": "46837e1522273af01cf9fa87bbf87ca674de260b41250dd4e8cc51770daa8981",
    "A2L_FINAL_VERIFICATION_RECEIPT.json": "fbcffa5d9208a475df24245081e7df12668591575a5ff1f12eb8d9ab46b59677",
    "A2M_FINAL_VERIFICATION_RECEIPT.json": "2c44f5aeac2e99c074251762c93ad2f298e62e59010ef20aee1aeac862de5558",
    "A2M_PROVENANCE_RECEIPT.json": "6a5084aa513caf41c4d655429a18783cbc3bf0031211262156bc2dd214b05ace",
    "A2M_BENCHMARK_PARTITION_AUDIT_RECEIPT.json": "161d83f45ea9382450cb2ca445c33f36fc43420fe17ac506e7b45afc3edd5a7a",
    "A2M_RESOURCE_ACCOUNTING_RECEIPT.json": "3eebf60afae75f897cf9f70f8654acdb0bd8d2133d58cfe646986c025774fbb6",
}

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


def require_scope(stage: Path) -> dict[str, Any]:
    p = Path(stage) / "receipts/a2h_scope_preflight_v1.json"
    if not p.is_file():
        raise FileNotFoundError("A2-H scope preflight receipt missing")
    if sha256_file(p) != EXPECTED_SCOPE_PREFLIGHT_SHA:
        raise ValueError("A2-H scope preflight receipt hash mismatch")
    scope = json.loads(p.read_text(encoding="utf-8"))
    b = scope["budgets"]
    if b["cpu_core_hours"] != CPU_CAP_HOURS or b["gpu_a6000_hours"] != GPU_CAP_HOURS:
        raise ValueError("A2-H CPU/GPU scope cap mismatch")
    if b["metadata_source_transfer_bytes"] != METADATA_SOURCE_TRANSFER_CAP_BYTES:
        raise ValueError("A2-H metadata/source transfer cap mismatch")
    if b["additional_storage_bytes"] != STORAGE_CAP_BYTES:
        raise ValueError("A2-H storage cap mismatch")
    return scope


def verify_historical_preserved() -> dict[str, str]:
    out = {}
    for name, exp in EXPECTED_HISTORICAL_HASHES.items():
        p = PUBLIC_RECEIPT_DIR / name
        if not p.is_file():
            raise FileNotFoundError(f"Preserved historical receipt missing: {name}")
        h = sha256_file(p)
        if h != exp:
            raise ValueError(f"Preserved historical receipt hash mismatch: {name}")
        out[name] = h
    a2l = json.loads((PUBLIC_RECEIPT_DIR / "A2L_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if a2l["verification_summary"]["final_classification"] != "NOT_QUALIFIED":
        raise ValueError("A2-L NOT_QUALIFIED not preserved")
    if a2l["verification_summary"]["gate_i_outcome_preserved"] != "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET":
        raise ValueError("Gate I NOT_MET not preserved")
    if a2l["verification_summary"]["gate_d_scientifically_established"] is not False:
        raise ValueError("Gate D false not preserved")
    a2m = json.loads((PUBLIC_RECEIPT_DIR / "A2M_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if a2m["verification_summary"]["benchmark_classification"] != "PARTIALLY_READY":
        raise ValueError("A2-M PARTIALLY_READY not preserved")
    if a2m["verification_summary"]["strict_group_disjoint_roles_feasible"] is not False:
        raise ValueError("A2-M strict role blocker not preserved")
    return out

# END a2h_common.py
