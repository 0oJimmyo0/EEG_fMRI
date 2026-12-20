"""A1-E1B shared production library for real-data predictive interaction diagnostics.

Additive on top of verified A1-P/A1-Q/A1-E1A components. Reuses:
- PaperABundle / CremaDIronyAdapter / Q0 safeguards / A1-P diagnostic adapter
- approved models_v3p readout families and official EMAP projection
- frozen A1-E1A 512-D source-only backbone features and Protocol R manifest

No existing production file is modified. Private artifacts are caller-managed
outside Git; this module returns JSON-safe aggregate results and private arrays.
No real-data PID/LSMI, backbone training, calibration on assessment roles,
confirmation access, or performance-based model selection is implemented here.
"""

from __future__ import annotations

import collections
import copy
import csv
import hashlib
import importlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from acmmm.paper_a.adapter import (
    PaperABundle,
    compute_metrics,
    fit_temperature_source_only,
    unclipped_nll_obs,
    validate_logits,
)
from acmmm.paper_a.q0_safeguards import (
    DiagnosticConfig,
    fit_temperature_objectives_q0,
    run_q0_diagnostic,
)
from acmmm.paper_a.benchmark_adapters import CremaDIronyAdapter
from acmmm.til.baselines.models_v3p import (
    ADD_POOL,
    APPROVED_MODELS,
    UNI_POOL,
    UnimodalMLP,
    count_params,
    fit_and_predict_arrays_v3p,
    train_model_v3,
)
from acmmm.til.baselines.models_v2 import select_group_stratified_subset

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1b"
)
A1E1A_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1a"
)
E0R2_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
E0R_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r"
)
SYNIB_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
META_CSV_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0/derived/authorized_development_metadata_private_v1.csv"
)
EMAP_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/EMAP_EMNLP2020/emap.py"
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

EXPECTED_ROLE_COUNTS = {
    "source_train": 2753,
    "source_select": 628,
    "source_assess": 661,
    "development_assess": 878,
}
EXPECTED_PROTOCOL_SHA = "27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55"
EXPECTED_METADATA_CSV_SHA = "8192d5faaeabf1bda31871a673b27ab71ad58e4da30c0628e61b8b3527ce9bef"
EXPECTED_FEATURE_RECEIPT_SHA = "a32bd87631e7b95ae3bd16a68741e07497f786fcc4a6c8173eda66b5fd2cbfb2"
EXPECTED_CHECKPOINT_PROVENANCE = {
    "audio": {
        "selected_checkpoint_file_sha256": "92ced4cd7d24b30a938352a88ea252f40ad9251fff8ca8dfc0102a5fc7dc93da",
        "selected_state_sha256": "3aa1c9b0e29aa76039f15873aedd4879d447d68402a0cc387a6c96be59ab3854",
        "checkpoint_sha256": "1a56cd924af63d41bc562f954a90f09f5a3d439517a0422e8a56ac048ee0e81c",
    },
    "video": {
        "selected_checkpoint_file_sha256": "8ca89d0c3e98c90362e6790e5c327d1a9f0bd5f943330ea4d68db4a62f814657",
        "selected_state_sha256": "d5da0a675d3c1b312c9900cd650159a5fb71b586a8d062d2512bf334d573aaac",
        "checkpoint_sha256": "ab46c2d63412eb9f87b4f5327df6efa947e9e9cd954b1b01a0beb45a271552e2",
    },
}
SYNIB_MASK_MODEL_REL = "src/synib/models/vlm/synib_mask_model.py"
EXPECTED_SYNIB_MASK_MODEL_SHA = "5d40c11f8440ba0426440a77c7792b24cb2d70440f8c82e426f40821a6efee49"
EXPECTED_SYNIB_CONFIG_SHA = "ea78252e22cc3023f9f8b7c4dba8a043adf8ccb94970174beb8313de138d7ca2"
EXPECTED_EMAP_SHA = "7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e"

HYPERPARAMS = {
    "hidden_dim": 64,
    "epochs": 80,
    "lr": 1e-3,
    "weight_decay": 1e-3,
    "capacity_tol": 0.05,
    "residual_rank": 16,
    "record_history": True,
    "return_model_states": True,
    "temp_log_bounds": [-3.0, 3.0],
    "emap_max_n": 300,
    "cc_seed_offset": 3000,
    "gc_seed_offset": 4000,
    "confirmation_authorized": False,
    "run_emap": True,
    "run_cc": True,
    "run_gc": True,
}
SYNIB_REFERENCE_KEY = "synib_vanilla_frozen_feature"
SYNIB_REFERENCE_EPOCHS = 80
SYNIB_REFERENCE_LR = 1e-3
SYNIB_REFERENCE_WD = 1e-3
MATERIAL_SHORTCUT_MARGIN_NATS = 0.02

NUISANCE_COLUMNS = (
    "wav_duration_seconds",
    "frame_count",
    "wav_rms",
    "wav_zero_crossing_rate",
    "wav_bytes",
    "frames_total_bytes",
    "wav_sample_rate",
    "wav_channels",
    "wav_bits_per_sample",
)
AUDIO_SHORTCUT_COLUMNS = (
    "wav_duration_seconds",
    "wav_rms",
    "wav_zero_crossing_rate",
    "wav_bytes",
    "wav_sample_rate",
    "wav_channels",
    "wav_bits_per_sample",
)
VIDEO_SHORTCUT_COLUMNS = ("frame_count", "frames_total_bytes")
NUISANCE_FEATURE_SETS = {
    "metadata_only_nuisance_9": list(NUISANCE_COLUMNS),
    "audio_construction_shortcut_7": list(AUDIO_SHORTCUT_COLUMNS),
    "video_construction_shortcut_2": list(VIDEO_SHORTCUT_COLUMNS),
    "speaker_donor_frequency_2": ["speaker_role_frequency", "donor_role_frequency"],
}
ORACLE_KEYS = (
    "oracle_original_emotion",
    "oracle_donor_original_emotion",
    "oracle_is_ironic",
    "oracle_metadata_joint",
    "oracle_true_label_identity",
)
FORBIDDEN_ORDINARY_FEATURES = (
    "label",
    "is_ironic",
    "donor_clip",
    "audio_clip",
    "audio_source_clip_id",
    "original_emotion",
    "donor_original_emotion",
    "video_speaker_id",
    "audio_speaker_id",
    "speaker",
    "speaker_id",
    "donor",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def state_dict_sha256(sd: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(np.asarray(t.numpy()).tobytes())
    return h.hexdigest()


def json_safe(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        x = obj.detach().cpu()
        return x.tolist() if x.numel() > 1 else float(x.item())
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


def connected_components(nodes: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:
    adj = {n: set() for n in nodes}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    seen: set[str] = set()
    comps: list[list[str]] = []
    for n in sorted(adj):
        if n in seen:
            continue
        stack = [n]
        seen.add(n)
        comp: list[str] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comps.append(sorted(comp))
    return comps


def make_diagnostic_config(seed: int) -> DiagnosticConfig:
    return DiagnosticConfig(
        n_classes=N_CLASSES,
        seed=int(seed),
        hidden_dim=int(HYPERPARAMS["hidden_dim"]),
        epochs=int(HYPERPARAMS["epochs"]),
        lr=float(HYPERPARAMS["lr"]),
        weight_decay=float(HYPERPARAMS["weight_decay"]),
        capacity_tol=float(HYPERPARAMS["capacity_tol"]),
        residual_rank=int(HYPERPARAMS["residual_rank"]),
        record_history=bool(HYPERPARAMS["record_history"]),
        return_model_states=bool(HYPERPARAMS["return_model_states"]),
        temp_log_bounds=tuple(float(x) for x in HYPERPARAMS["temp_log_bounds"]),
        emap_max_n=int(HYPERPARAMS["emap_max_n"]),
        run_emap=bool(HYPERPARAMS["run_emap"]),
        run_cc=bool(HYPERPARAMS["run_cc"]),
        run_gc=bool(HYPERPARAMS["run_gc"]),
        cc_seed_offset=int(HYPERPARAMS["cc_seed_offset"]),
        gc_seed_offset=int(HYPERPARAMS["gc_seed_offset"]),
        confirmation_authorized=bool(HYPERPARAMS["confirmation_authorized"]),
    )


def load_and_verify_dataset(
    *,
    a1e1a_root: Path = A1E1A_ROOT_DEFAULT,
    e0r2_root: Path = E0R2_ROOT_DEFAULT,
    e0r_root: Path = E0R_ROOT_DEFAULT,
    meta_csv: Path = META_CSV_DEFAULT,
    public_receipt_dir: Path = PUBLIC_RECEIPT_DIR,
) -> tuple[PaperABundle, dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    """Verify frozen A1-E1A features/checkpoints/Protocol R and build the real PaperABundle.

    Returns bundle, aligned metadata arrays, manifest summary, provenance.
    modality_a = frozen 512-D video features; modality_b = frozen 512-D audio features.
    """
    a1e1a_root = Path(a1e1a_root)
    e0r2_root = Path(e0r2_root)
    e0r_root = Path(e0r_root)
    public_receipt_dir = Path(public_receipt_dir)
    protocol_path = e0r2_root / "role_dataset/protocol_r_role_manifest_private_v1.json"
    protocol_sha = sha256_file(protocol_path)
    if protocol_sha != EXPECTED_PROTOCOL_SHA:
        raise ValueError(f"Protocol R manifest hash mismatch: {protocol_sha}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if set(protocol.get("role_summary", {}).keys()) != set(ROLES):
        raise ValueError("Protocol R manifest roles differ from frozen four roles")
    if "confirmation_assess" in {str(r.get("role")) for r in protocol["rows"]}:
        raise ValueError("Confirmation role present in manifest")

    feature_pub_path = public_receipt_dir / "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json"
    feature_pub_sha = sha256_file(feature_pub_path)
    if feature_pub_sha != EXPECTED_FEATURE_RECEIPT_SHA:
        raise ValueError(f"Feature qualification receipt hash mismatch: {feature_pub_sha}")
    feature_pub = json.loads(feature_pub_path.read_text(encoding="utf-8"))
    if feature_pub["status"] != "FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED":
        raise ValueError("Feature qualification receipt status mismatch")
    if feature_pub["protocol_role_manifest_sha256"] != protocol_sha:
        raise ValueError("Feature receipt protocol hash mismatch")
    if feature_pub.get("confirmation_or_test_accessed") is not False:
        raise ValueError("Feature receipt confirmation/test flag mismatch")
    if feature_pub.get("no_readout_fit_scoring_calibration_pid_lsmi_or_assessment_metrics") is not True:
        raise ValueError("Feature receipt scope flag mismatch")
    feature_priv_path = a1e1a_root / "features/feature_provenance_private_v1.json"
    if sha256_file(feature_priv_path) != feature_pub["private_results_sha256"]:
        raise ValueError("Feature private provenance hash mismatch")
    feature_priv = json.loads(feature_priv_path.read_text(encoding="utf-8"))
    if feature_priv["protocol_role_manifest_sha256"] != protocol_sha:
        raise ValueError("Feature private protocol hash mismatch")
    if feature_priv.get("confirmation_or_test_accessed") is not False:
        raise ValueError("Feature private confirmation/test access flag mismatch")

    train_ver_path = public_receipt_dir / "A1E1A_BACKBONE_TRAINING_VERIFICATION_RECEIPT.json"
    train_ver = json.loads(train_ver_path.read_text(encoding="utf-8"))
    if train_ver.get("all_checks_passed") is not True or train_ver.get("status") != "FULL_BACKBONE_TRAINING_TECHNICALLY_VERIFIED":
        raise ValueError("Backbone training verification receipt not passing")
    if feature_priv["training_verification_receipt_sha256"] != sha256_file(train_ver_path):
        raise ValueError("Feature private training verification receipt hash mismatch")

    rows_by_role = {
        role: sorted([r for r in protocol["rows"] if r["role"] == role], key=lambda z: int(z["row_index_in_role"]))
        for role in ROLES
    }
    if {r: len(rows_by_role[r]) for r in ROLES} != EXPECTED_ROLE_COUNTS:
        raise ValueError("Protocol R role counts mismatch")
    all_rows = [r for role in ROLES for r in rows_by_role[role]]
    if len(all_rows) != 4920 or len({r["video_clip_id"] for r in all_rows}) != 4920:
        raise ValueError("Protocol R row/clip uniqueness mismatch")
    for role in ROLES:
        if sorted(int(r["label"]) for r in rows_by_role[role]) != sorted(int(r["label"]) for r in rows_by_role[role]):
            raise ValueError("label sort unexpected")
        if {int(r["label"]) for r in rows_by_role[role]} != set(range(N_CLASSES)):
            raise ValueError(f"Role {role} lacks full 7-class coverage")
        if [int(r["row_index_in_role"]) for r in rows_by_role[role]] != list(range(len(rows_by_role[role]))):
            raise ValueError(f"Role {role} row indices non-contiguous")

    # Feature arrays and row-mapping provenance.
    features_by_modality_role: dict[str, dict[str, np.ndarray]] = {}
    feature_hashes: dict[str, dict[str, str]] = {}
    row_order_hashes: dict[str, str] = {}
    for modality in ("audio", "video"):
        features_by_modality_role[modality] = {}
        feature_hashes[modality] = {}
        for role in ROLES:
            rinfo = feature_pub["results"][modality]["roles"][role]
            rr = rows_by_role[role]
            if int(rinfo["n_rows"]) != len(rr):
                raise ValueError("Feature role row count mismatch")
            if int(rinfo["feature_shape"][0]) != len(rr) or int(rinfo["feature_shape"][1]) != 512:
                raise ValueError("Feature role shape mismatch")
            if rinfo.get("confirmation_accessed") is not False:
                raise ValueError("Feature role confirmation flag mismatch")
            if rinfo.get("reconstructed_ironic_audio_swap_pairs") != int(sum(1 for r in rr if r["audio_source_clip_id"] != r["video_clip_id"])):
                raise ValueError("Feature swap count mismatch")
            if rinfo.get("role_row_order_hash") != hashlib.sha256("\n".join(r["video_clip_id"] for r in rr).encode()).hexdigest():
                raise ValueError("Feature role row order hash mismatch")
            fpath = a1e1a_root / "features/features_v1" / modality / f"{role}_features.npy"
            fsha = sha256_file(fpath)
            if fsha != rinfo["feature_array_sha256"]:
                raise ValueError(f"Feature array file hash mismatch {modality} {role}")
            arr = np.load(fpath, allow_pickle=False)
            if arr.dtype != np.float32 or tuple(arr.shape) != (len(rr), 512) or not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Feature array content mismatch {modality} {role}")
            # Private row mapping exact identity/order.
            priv_r = feature_priv["row_mapping_private"][modality][role]
            if priv_r["row_order_hash"] != rinfo["role_row_order_hash"]:
                raise ValueError("Feature private row order hash mismatch")
            prows = priv_r["rows"]
            if len(prows) != len(rr):
                raise ValueError("Feature private row mapping length mismatch")
            for i, (pr, mrow) in enumerate(zip(prows, rr)):
                if (
                    int(pr["row_index"]) != i
                    or pr["video_clip_id"] != mrow["video_clip_id"]
                    or pr["audio_source_clip_id"] != mrow["audio_source_clip_id"]
                    or int(pr["label"]) != int(mrow["label"])
                    or bool(pr["is_ironic"]) != bool(mrow["is_ironic"])
                ):
                    raise ValueError(f"Feature private row mapping mismatch {modality} {role} row {i}")
            features_by_modality_role[modality][role] = arr
            feature_hashes[modality][role] = fsha
            row_order_hashes[role] = rinfo["role_row_order_hash"]

    # Checkpoint provenance: verify selected state files and actual tensor hashes.
    checkpoint_prov: dict[str, Any] = {}
    for modality in ("audio", "video"):
        summary_path = a1e1a_root / f"training/runs/{modality}_seed0/training_run_summary_private.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        selected_path = Path(summary["selected_state_dict_path"])
        expected = EXPECTED_CHECKPOINT_PROVENANCE[modality]
        if sha256_file(selected_path) != summary["selected_state_dict_file_sha256"]:
            raise ValueError(f"Selected checkpoint file hash mismatch {modality}")
        if summary["selected_state_dict_file_sha256"] != expected["selected_checkpoint_file_sha256"]:
            raise ValueError(f"Selected checkpoint expected hash mismatch {modality}")
        if summary["selected_state_dict_sha256"] != expected["selected_state_sha256"]:
            raise ValueError(f"Selected state expected hash mismatch {modality}")
        if summary["official_checkpoint_sha256"] != expected["checkpoint_sha256"]:
            raise ValueError(f"Official checkpoint expected hash mismatch {modality}")
        obj = torch.load(selected_path, map_location="cpu", weights_only=False)
        sd = obj["state_dict"]
        if state_dict_sha256(sd) != expected["selected_state_sha256"]:
            raise ValueError(f"Selected state tensor hash mismatch {modality}")
        vinfo = feature_priv["results"][modality]
        if vinfo["selected_checkpoint_file_sha256"] != expected["selected_checkpoint_file_sha256"]:
            raise ValueError("Feature private selected file hash mismatch")
        if vinfo["selected_state_sha256"] != expected["selected_state_sha256"]:
            raise ValueError("Feature private selected state hash mismatch")
        if vinfo["checkpoint_sha256"] != expected["checkpoint_sha256"]:
            raise ValueError("Feature private checkpoint hash mismatch")
        checkpoint_prov[modality] = {
            "selected_state_dict_path_namespace": f"acmmm-data/paper_a-a1e1a/training/runs/{modality}_seed0/{selected_path.name}",
            "selected_state_dict_file_sha256": expected["selected_checkpoint_file_sha256"],
            "selected_state_sha256": expected["selected_state_sha256"],
            "official_checkpoint_sha256": expected["checkpoint_sha256"],
            "selected_state_file_bytes": int(selected_path.stat().st_size),
            "n_state_keys": int(len(sd)),
        }

    # Build records in frozen role order and validate through verified adapter.
    records = []
    for role in ROLES:
        for r in rows_by_role[role]:
            records.append(
                {
                    "sample_id": r["video_clip_id"],
                    "video_clip_id": r["video_clip_id"],
                    "video_speaker_id": r["video_speaker_id"],
                    "audio_source_clip_id": r["audio_source_clip_id"],
                    "donor_clip": r["audio_source_clip_id"],
                    "audio_speaker_id": r["audio_speaker_id"],
                    "original_emotion": int(r["original_emotion"]),
                    "label": int(r["label"]),
                    "is_ironic": bool(r["is_ironic"]),
                    "role": role,
                    "split": r["file_split"],
                    "fold": int(r["fold"]),
                }
            )
    adapter = CremaDIronyAdapter(n_classes=N_CLASSES)
    val = adapter.validate_records(records)
    if val["n_rows"] != 4920 or not val["all_donor_role_closed"] or not val["contradiction_map_verified"]:
        raise ValueError("Real Protocol R manifest failed verified adapter donor validation")
    if set(val["roles"]) != set(ROLES):
        raise ValueError("Unexpected roles after adapter validation")
    # Role-disjointness families must be pairwise disjoint (validate_records enforces).
    mod_a = np.concatenate([features_by_modality_role["video"][r] for r in ROLES], axis=0)
    mod_b = np.concatenate([features_by_modality_role["audio"][r] for r in ROLES], axis=0)
    sample_ids = np.asarray([rec["sample_id"] for rec in records], dtype=str)
    manifest_for_adapter = {
        "records": records,
        "provenance": {
            "source_version": "paper_a_a1e1b_protocol_r_a1e1a_frozen_512d_features_v1",
            "note": "Protocol R frozen roles; video features modality_a, audio donor-source features modality_b; confirmation absent.",
        },
    }
    features_for_adapter = {
        "sample_id": sample_ids,
        "modality_a": mod_a,
        "modality_b": mod_b,
    }
    bundle, conv_meta = adapter.convert(manifest_for_adapter, features_for_adapter)
    if tuple(bundle.split_role.tolist()) != tuple([r for r in ROLES for _ in rows_by_role[r]]):
        raise ValueError("Bundle role order mismatch")
    if np.any(bundle.split_role == "confirmation_assess"):
        raise ValueError("Confirmation role unexpectedly present in real bundle")
    if "confirmation_assess" in set(conv_meta.get("roles", [])):
        raise ValueError("Confirmation role in adapter meta")
    if tuple(bundle.sample_id.tolist()) != tuple(sample_ids.tolist()):
        raise ValueError("Bundle sample order mismatch")
    if not np.array_equal(np.asarray(bundle.modality_a), mod_a) or not np.array_equal(np.asarray(bundle.modality_b), mod_b):
        raise ValueError("Bundle feature tensor mismatch")

    # Role speaker/donor connected components.
    role_components: dict[str, Any] = {}
    for role in ROLES:
        rr = rows_by_role[role]
        nodes = sorted({r["video_speaker_id"] for r in rr} | {r["audio_speaker_id"] for r in rr})
        edges = [(r["video_speaker_id"], r["audio_speaker_id"]) for r in rr]
        comps = connected_components(nodes, edges)
        role_components[role] = {
            "n_speakers": len(nodes),
            "n_components": len(comps),
            "component_sizes_sorted": sorted([len(c) for c in comps], reverse=True),
            "single_donor_connected_component": bool(len(comps) == 1),
            "n_unique_video_speakers": len({r["video_speaker_id"] for r in rr}),
            "n_unique_audio_speakers": len({r["audio_speaker_id"] for r in rr}),
            "n_unique_donor_audio_sources": len({r["audio_source_clip_id"] for r in rr}),
        }
        if len(comps) != 1:
            raise ValueError(f"Expected one donor-connected speaker component for role {role}, got {len(comps)}")

    # Metadata CSV provenance and aligned observable nuisance features.
    meta_csv = Path(meta_csv)
    csv_sha = sha256_file(meta_csv)
    if csv_sha != EXPECTED_METADATA_CSV_SHA:
        raise ValueError(f"Authorized metadata CSV hash mismatch: {csv_sha}")
    e0r_r3_path = PUBLIC_RECEIPT_DIR / "A1E0R_REAL_DATA_ADAPTER_RECEIPT.json"
    if e0r_r3_path.is_file():
        e0r_r3 = json.loads(e0r_r3_path.read_text(encoding="utf-8"))
        if e0r_r3.get("metadata_csv_sha256") != csv_sha:
            raise ValueError("Metadata CSV hash disagrees with A1-E0R adapter receipt")
    meta_rows = list(csv.DictReader(open(meta_csv, newline="", encoding="utf-8")))
    meta_by_clip: dict[str, dict[str, str]] = {}
    for mr in meta_rows:
        if mr["clip"] in meta_by_clip:
            raise ValueError("Duplicate clip in metadata CSV")
        meta_by_clip[mr["clip"]] = mr
    if len(meta_by_clip) != 4921:
        raise ValueError("Metadata CSV row count mismatch")
    for c in NUISANCE_COLUMNS:
        if c not in meta_rows[0]:
            raise ValueError(f"Missing observable nuisance column {c}")
        if c in FORBIDDEN_ORDINARY_FEATURES:
            raise ValueError(f"Forbidden privileged column in observable nuisance set: {c}")
    nuisance = np.zeros((len(records), len(NUISANCE_COLUMNS)), dtype=np.float64)
    original_emotion = np.zeros(len(records), dtype=np.int64)
    donor_original_emotion = np.zeros(len(records), dtype=np.int64)
    is_ironic = np.zeros(len(records), dtype=bool)
    label = np.zeros(len(records), dtype=np.int64)
    video_speaker = np.empty(len(records), dtype=object)
    audio_speaker = np.empty(len(records), dtype=object)
    video_clip = np.empty(len(records), dtype=object)
    audio_source_clip = np.empty(len(records), dtype=object)
    role_of_row = np.empty(len(records), dtype=object)
    # role clip -> original_emotion for donor lookup (role-closed donor closure verified above).
    for i, (rec, mrow) in enumerate(zip(records, all_rows := [r for role in ROLES for r in rows_by_role[role]])):
        mr = meta_by_clip.get(rec["video_clip_id"])
        if mr is None:
            raise ValueError(f"Manifest clip missing from metadata CSV: row {i}")
        if int(mr["original_emotion"]) != int(rec["original_emotion"]):
            raise ValueError(f"CSV original_emotion mismatch at row {i}")
        vals = []
        for j, c in enumerate(NUISANCE_COLUMNS):
            try:
                v = float(mr[c])
            except Exception as exc:
                raise ValueError(f"Non-numeric nuisance value {c} at row {i}") from exc
            if not np.isfinite(v):
                raise ValueError(f"Non-finite nuisance value {c} at row {i}")
            vals.append(v)
        nuisance[i] = vals
        original_emotion[i] = int(rec["original_emotion"])
        is_ironic[i] = bool(rec["is_ironic"])
        label[i] = int(rec["label"])
        video_speaker[i] = rec["video_speaker_id"]
        audio_speaker[i] = rec["audio_speaker_id"]
        video_clip[i] = rec["video_clip_id"]
        audio_source_clip[i] = rec["audio_source_clip_id"]
        role_of_row[i] = rec["role"]
    # Donor original emotion lookup within role (role closure verified).
    for role in ROLES:
        rr = rows_by_role[role]
        clip_orig = {r["video_clip_id"]: int(r["original_emotion"]) for r in rr}
        for r in rr:
            if r["audio_source_clip_id"] not in clip_orig:
                raise ValueError(f"Donor clip not inside role {role}")
    for i in range(len(records)):
        role = records[i]["role"]
        rr = rows_by_role[role]
        clip_orig = {r["video_clip_id"]: int(r["original_emotion"]) for r in rr}
        donor_original_emotion[i] = int(clip_orig[records[i]["audio_source_clip_id"]])

    metadata = {
        "nuisance_9": nuisance,
        "nuisance_columns": list(NUISANCE_COLUMNS),
        "original_emotion": original_emotion,
        "donor_original_emotion": donor_original_emotion,
        "is_ironic": is_ironic,
        "label": label,
        "video_speaker": bundle.group_id.astype(str),
        "audio_speaker": audio_speaker.astype(str),
        "video_clip": video_clip.astype(str),
        "audio_source_clip": audio_source_clip.astype(str),
        "role": bundle.split_role.astype(str),
        "environment_id": bundle.environment_id.astype(str),
        "target": bundle.target.astype(np.int64),
        "groups": bundle.group_id.astype(str),
    }
    manifest_summary = {
        "protocol_manifest_sha256": protocol_sha,
        "protocol_rows_total": len(records),
        "role_rows": {r: len(rows_by_role[r]) for r in ROLES},
        "role_label_counts": {
            r: {CLASS_NAMES[c]: int(sum(1 for x in rows_by_role[r] if int(x["label"]) == c)) for c in range(N_CLASSES)}
            for r in ROLES
        },
        "role_component_counts": role_components,
        "role_family_disjointness": val["role_family_summary"],
        "n_ironic": int(is_ironic.sum()),
        "n_ironic_by_role": {r: int(sum(1 for x in rows_by_role[r] if bool(x["is_ironic"]))) for r in ROLES},
        "all_donor_role_closed": True,
        "contradiction_map_verified": True,
        "confirmation_roles_present": 0,
        "confirmation_rows_accessed": 0,
        "all_roles_full_class_coverage": True,
        "metadata_csv_sha256": csv_sha,
        "metadata_csv_rows_total": len(meta_by_clip),
        "manifest_rows_matched_metadata_csv": len(records),
        "nuisance_columns": list(NUISANCE_COLUMNS),
        "forbidden_ordinary_features": list(FORBIDDEN_ORDINARY_FEATURES),
        "feature_row_order_hashes": row_order_hashes,
    }
    provenance = {
        "bundle_manifest_sha256": conv_meta["manifest_sha256"],
        "feature_sha256": conv_meta["feature_sha256"],
        "feature_receipt_sha256": feature_pub_sha,
        "feature_private_provenance_sha256": sha256_file(feature_priv_path),
        "training_verification_receipt_sha256": sha256_file(train_ver_path),
        "checkpoint_provenance": checkpoint_prov,
        "feature_hashes": feature_hashes,
        "role_row_order_hashes": row_order_hashes,
        "feature_shapes": {mod: {r: list(features_by_modality_role[mod][r].shape) for r in ROLES} for mod in ("audio", "video")},
        "modality_a_meaning": "frozen A1-E1A 512-D video features",
        "modality_b_meaning": "frozen A1-E1A 512-D audio (donor-source) features",
    }
    return bundle, metadata, manifest_summary, provenance


def _safe_float_dict(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[str(k)] = _safe_float_dict(v)
        elif isinstance(v, (list, tuple)):
            out[str(k)] = [json_safe(x) for x in v]
        elif isinstance(v, (np.floating, float)):
            val = float(v)
            if not np.isfinite(val):
                raise ValueError(f"Non-finite metric {k}")
            out[str(k)] = val
        else:
            out[str(k)] = json_safe(v)
    return out


def compute_extended_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    n_classes: int = N_CLASSES,
) -> dict[str, Any]:
    """Extended float64 metrics: A1-P 10 metrics + accuracy + per-class + irony class."""
    y = np.asarray(targets, dtype=np.int64)
    g = np.asarray(groups, dtype=str)
    base = compute_metrics(logits, y, g, int(n_classes))
    x = validate_logits(logits, y, int(n_classes))
    unclip = unclipped_nll_obs(x, y, n_classes)
    pred = np.argmax(x, axis=1)
    per_class: dict[str, Any] = {}
    for c in range(int(n_classes)):
        mask = y == c
        sup = int(np.sum(mask))
        tp = int(np.sum((pred == c) & mask))
        fp = int(np.sum((pred == c) & (~mask)))
        fn = int(np.sum((pred != c) & mask))
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[str(c)] = {
            "name": CLASS_NAMES[c] if c < len(CLASS_NAMES) else str(c),
            "support": sup,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "nll_unclipped_mean": float(np.mean(unclip[mask])) if sup > 0 else None,
        }
    out: dict[str, Any] = {
        **base,
        "accuracy": float(np.mean(pred == y)),
        "per_class": per_class,
        "irony_class": {
            "class_index": IRONY_CLASS,
            "name": "SAR",
            "precision": per_class[str(IRONY_CLASS)]["precision"],
            "recall": per_class[str(IRONY_CLASS)]["recall"],
            "f1": per_class[str(IRONY_CLASS)]["f1"],
            "support": per_class[str(IRONY_CLASS)]["support"],
        },
    }
    return _safe_float_dict(out)


def compute_temperature_and_calibrated_metrics(
    logits_by_model_role: dict[str, dict[str, np.ndarray]],
    targets_by_role: dict[str, np.ndarray],
    groups_by_role: dict[str, np.ndarray],
    models: tuple[str, ...] | list[str],
    bounds: tuple[float, float] = (-3.0, 3.0),
) -> dict[str, Any]:
    """Fit source_select-only micro/group_macro temperatures and compute calibrated metrics."""
    y_sel = np.asarray(targets_by_role["source_select"], dtype=np.int64)
    g_sel = np.asarray(groups_by_role["source_select"], dtype=str)
    temps: dict[str, Any] = {}
    metrics_by_objective: dict[str, dict[str, dict[str, Any]]] = {"raw": {}, "micro": {}, "group_macro": {}}
    for objective in ("raw", "micro", "group_macro"):
        for role in ("source_select", "source_assess", "development_assess"):
            metrics_by_objective[objective][role] = {}
    for model in models:
        obj = fit_temperature_objectives_q0(
            logits_by_model_role[model]["source_select"], y_sel, g_sel, N_CLASSES, bounds=bounds
        )
        temps[model] = obj
        for objective in ("micro", "group_macro"):
            T = float(obj["objectives"][objective]["temperature"])
            for role in ("source_select", "source_assess", "development_assess"):
                z = np.asarray(logits_by_model_role[model][role], dtype=np.float64) / T
                metrics_by_objective[objective][role][model] = compute_extended_metrics(
                    z, targets_by_role[role], groups_by_role[role], N_CLASSES
                )
        for role in ("source_select", "source_assess", "development_assess"):
            metrics_by_objective["raw"][role][model] = compute_extended_metrics(
                logits_by_model_role[model][role], targets_by_role[role], groups_by_role[role], N_CLASSES
            )
    return {"temperature_objectives": temps, "metrics": metrics_by_objective}


def decomposition_from_role_metrics(
    metrics_for_role_models: dict[str, dict[str, Any]],
    selected_uni: str,
    selected_add: str,
    *,
    key: str = "nll_unclipped_group_macro",
) -> dict[str, float]:
    r_u = float(metrics_for_role_models[selected_uni][key])
    r_a = float(metrics_for_role_models[selected_add][key])
    r_i = float(metrics_for_role_models["int_erm"][key])
    u = r_u - r_a
    i = r_a - r_i
    m = r_u - r_i
    if abs(m - (u + i)) > 1e-12:
        raise ValueError("Decomposition identity M=U+I violated")
    return {"selected_uni": selected_uni, "selected_add": selected_add, "R_uni": r_u, "R_add": r_a, "R_int": r_i, "U": u, "I": i, "M": m}


def build_class_prior_baseline(bundle: PaperABundle, metadata: dict[str, np.ndarray]) -> dict[str, Any]:
    tr = bundle.role_indices("source_train")
    y_tr = bundle.target[tr]
    counts = np.bincount(y_tr, minlength=N_CLASSES).astype(np.float64)
    probs = (counts + 1e-6) / (counts.sum() + 1e-6 * N_CLASSES)
    logits_const = np.log(probs).astype(np.float64)
    metrics = {}
    for role in EVAL_ROLES:
        idx = bundle.role_indices(role)
        logits = np.tile(logits_const, (len(idx), 1))
        metrics[role] = compute_extended_metrics(logits, bundle.target[idx], bundle.group_id[idx], N_CLASSES)
    return {
        "name": "class_prior_source_train",
        "source_train_class_counts": {CLASS_NAMES[c]: int(counts[c]) for c in range(N_CLASSES)},
        "source_train_class_probabilities": [float(p) for p in probs],
        "source_train_logits": [float(x) for x in logits_const],
        "metrics_raw": metrics,
        "note": "Source-train empirical class-prior constant-logit baseline; no fitted parameters.",
    }


def build_control_feature_matrices(
    metadata: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Build separate diagnostic control matrices (never ordinary model features)."""
    role = metadata["role"]
    n = len(role)
    freq = np.zeros((n, 2), dtype=np.float64)
    for r in ROLES:
        mask = role == r
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        speakers = metadata["video_speaker"][idx]
        sources = metadata["audio_source_clip"][idx]
        sp_counts = collections.Counter(speakers.tolist())
        src_counts = collections.Counter(sources.tolist())
        for j, i in enumerate(idx):
            freq[i, 0] = float(sp_counts[speakers[j]] / max(len(idx), 1))
            freq[i, 1] = float(src_counts[sources[j]] / max(len(idx), 1))
    out = {
        "metadata_only_nuisance_9": np.asarray(metadata["nuisance_9"], dtype=np.float64),
        "speaker_donor_frequency_2": freq,
    }
    col_idx = {c: i for i, c in enumerate(NUISANCE_COLUMNS)}
    out["audio_construction_shortcut_7"] = np.asarray(
        metadata["nuisance_9"][:, [col_idx[c] for c in AUDIO_SHORTCUT_COLUMNS]], dtype=np.float64
    )
    out["video_construction_shortcut_2"] = np.asarray(
        metadata["nuisance_9"][:, [col_idx[c] for c in VIDEO_SHORTCUT_COLUMNS]], dtype=np.float64
    )
    return out


def fit_control_mlp(
    X: np.ndarray,
    bundle: PaperABundle,
    seed: int,
    *,
    epochs: int = 80,
    hidden_dim: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
) -> dict[str, Any]:
    """Fit an approved UnimodalMLP control readout on source_train only."""
    X = np.asarray(X, dtype=np.float64)
    tr = bundle.role_indices("source_train")
    sel = bundle.role_indices("source_select")
    mean = X[tr].mean(axis=0, keepdims=True)
    std = np.maximum(X[tr].std(axis=0, keepdims=True), 1e-6)
    Xn = ((X - mean) / std).astype(np.float32)
    x_tr_t = torch.from_numpy(Xn[tr])
    x_sel_t = torch.from_numpy(Xn[sel])
    torch.manual_seed(int(seed))
    model = UnimodalMLP(int(X.shape[1]), int(hidden_dim), N_CLASSES)
    model, summary = train_model_v3(
        model,
        lambda m, sp: m(x_tr_t if sp == "train" else x_sel_t),
        bundle.target[tr],
        bundle.target[sel],
        seed=int(seed),
        epochs=int(epochs),
        lr=float(lr),
        weight_decay=float(weight_decay),
        record_history=False,
    )
    model.eval()
    logits: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for role in EVAL_ROLES:
            idx = bundle.role_indices(role)
            logits[role] = model(torch.from_numpy(Xn[idx])).detach().cpu().numpy().astype(np.float32)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return {
        "model_state": state,
        "model_state_sha256": state_dict_sha256(state),
        "normalization_mean": mean.astype(np.float64),
        "normalization_std": std.astype(np.float64),
        "logits": logits,
        "training_summary": {k: v for k, v in summary.items() if k != "history"},
        "param_count": count_params(model),
        "config": {"hidden_dim": hidden_dim, "epochs": epochs, "lr": lr, "weight_decay": weight_decay, "seed": seed, "record_history": False},
    }


def _empirical_lookup_logits(
    source_keys: np.ndarray,
    y_source: np.ndarray,
    all_keys: np.ndarray,
    *,
    laplace: float = 1e-6,
) -> np.ndarray:
    counts: dict[Any, np.ndarray] = {}
    totals = np.zeros(N_CLASSES, dtype=np.float64)
    for k, y in zip(source_keys.tolist(), y_source.tolist()):
        kk = k if not isinstance(k, list) else tuple(k)
        if kk not in counts:
            counts[kk] = np.zeros(N_CLASSES, dtype=np.float64)
        counts[kk][int(y)] += 1.0
        totals[int(y)] += 1.0
    prior = (totals + laplace) / (totals.sum() + laplace * N_CLASSES)
    out = np.zeros((len(all_keys), N_CLASSES), dtype=np.float64)
    for i, k in enumerate(all_keys.tolist()):
        kk = k if not isinstance(k, list) else tuple(k)
        c = counts.get(kk)
        if c is None:
            p = prior
        else:
            p = (c + laplace) / (c.sum() + laplace * N_CLASSES)
        out[i] = np.log(p)
    return out.astype(np.float32)


def build_oracle_control_logits(
    metadata: dict[str, np.ndarray],
    bundle: PaperABundle,
) -> dict[str, dict[str, np.ndarray]]:
    """Privileged oracle/control diagnostics only; never ordinary predictive features."""
    tr = bundle.role_indices("source_train")
    y_tr = bundle.target[tr]
    keys = {
        "oracle_original_emotion": metadata["original_emotion"].astype(np.int64),
        "oracle_donor_original_emotion": metadata["donor_original_emotion"].astype(np.int64),
        "oracle_is_ironic": metadata["is_ironic"].astype(np.int64),
        "oracle_metadata_joint": np.asarray(
            [f"{int(a)}|{int(b)}|{int(c)}" for a, b, c in zip(metadata["original_emotion"], metadata["donor_original_emotion"], metadata["is_ironic"])],
            dtype=object,
        ),
    }
    out: dict[str, dict[str, np.ndarray]] = {}
    for name, arr in keys.items():
        all_logits = _empirical_lookup_logits(arr[tr], y_tr, arr)
        by_role = {}
        for role in EVAL_ROLES:
            idx = bundle.role_indices(role)
            by_role[role] = all_logits[idx].astype(np.float32)
        out[name] = by_role
    # True-label identity oracle (upper-bound construction check only).
    label_logits = np.zeros((len(bundle.target), N_CLASSES), dtype=np.float32)
    label_logits[np.arange(len(bundle.target)), bundle.target] = 30.0
    out["oracle_true_label_identity"] = {role: label_logits[bundle.role_indices(role)].copy() for role in EVAL_ROLES}
    return out


def residualize_features_nuisance(
    bundle: PaperABundle,
    nuisance_9: np.ndarray,
) -> tuple[PaperABundle, dict[str, Any]]:
    """Source_train-only linear nuisance residualization sensitivity bundle."""
    tr = bundle.role_indices("source_train")
    X = np.asarray(nuisance_9, dtype=np.float64)
    X_design = np.column_stack([np.ones((len(X), 1), dtype=np.float64), X])
    coefs = {}
    residual_arrays = {}
    for name, raw in (("modality_a", np.asarray(bundle.modality_a, dtype=np.float64)), ("modality_b", np.asarray(bundle.modality_b, dtype=np.float64))):
        coef, _res, _rank, _sv = np.linalg.lstsq(X_design[tr], raw[tr], rcond=None)
        pred = X_design @ coef
        resid = (raw - pred).astype(np.float32)
        coefs[name] = coef.astype(np.float64)
        residual_arrays[name] = resid
    new_bundle = PaperABundle(
        dataset_id=bundle.dataset_id,
        sample_id=np.asarray(bundle.sample_id, dtype=str).copy(),
        group_id=np.asarray(bundle.group_id, dtype=str).copy(),
        environment_id=np.asarray(bundle.environment_id, dtype=str).copy(),
        modality_a=residual_arrays["modality_a"].copy(),
        modality_b=residual_arrays["modality_b"].copy(),
        target=np.asarray(bundle.target, dtype=np.int64).copy(),
        split_role=np.asarray(bundle.split_role, dtype=str).copy(),
        observation_provenance=bundle.observation_provenance + "|source_train_only_linear_nuisance_residualized_v1",
        n_classes=int(bundle.n_classes),
        extra=dict(bundle.extra),
    )
    return new_bundle, {
        "residualizer": "source_train_only OLS with intercept on 9 observable nuisance predictors for each of 512 audio and 512 video feature dimensions",
        "coefficients_sha256": {
            k: sha256_bytes(np.ascontiguousarray(v).tobytes()) for k, v in coefs.items()
        },
        "coefficients": coefs,
        "max_abs_residual_a": float(np.max(np.abs(residual_arrays["modality_a"]))),
        "max_abs_residual_b": float(np.max(np.abs(residual_arrays["modality_b"]))),
        "all_finite": bool(np.all(np.isfinite(residual_arrays["modality_a"])) and np.all(np.isfinite(residual_arrays["modality_b"]))),
    }


def _load_official_synib_mask_module(synib_root: Path = SYNIB_ROOT_DEFAULT):
    from acmmm.paper_a import a1e1a_train_launcher as launcher
    synib_root = Path(synib_root)
    mask_path = synib_root / SYNIB_MASK_MODEL_REL
    if sha256_file(mask_path) != EXPECTED_SYNIB_MASK_MODEL_SHA:
        raise ValueError("Pinned official synib_mask_model.py hash mismatch")
    cfg_path = synib_root / "run/configs/cremad/synib.json"
    if sha256_file(cfg_path) != EXPECTED_SYNIB_CONFIG_SHA:
        raise ValueError("Pinned official synib.json hash mismatch")
    launcher.install_runtime_shims()
    src = str(synib_root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    mod = importlib.import_module("synib.models.vlm.synib_mask_model")
    if Path(mod.__file__).resolve() != mask_path.resolve():
        raise ValueError("Wrong official synib_mask_model module loaded")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return mod, cfg


class SynIBFrozenFeatureEncoderAdapter(nn.Module):
    """Frozen-feature encoder adapter for official FusionIBModel_Mask (no backbone training)."""

    def __init__(self, feature_key: str, head: nn.Module) -> None:
        super().__init__()
        self.feature_key = str(feature_key)
        self.head = head

    def forward(self, x: dict[str, torch.Tensor], **kwargs: Any) -> dict[str, Any]:
        z = x[self.feature_key]
        pred = self.head(z)
        return {
            "preds": {"combined": pred},
            "features": {"combined": z},
            "nonaggr_features": {"combined": z},
        }

    def forward_uni(self, x: torch.Tensor, na_x: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        return self.head(x)


def fit_synib_vanilla_reference(
    bundle: PaperABundle,
    seed: int,
    *,
    synib_root: Path = SYNIB_ROOT_DEFAULT,
    epochs: int = SYNIB_REFERENCE_EPOCHS,
    lr: float = SYNIB_REFERENCE_LR,
    weight_decay: float = SYNIB_REFERENCE_WD,
) -> dict[str, Any]:
    """Adapted frozen-feature official FusionIBModel_Mask vanilla reference (l=0)."""
    from easydict import EasyDict
    mod, cfg = _load_official_synib_mask_module(synib_root)
    args = copy.deepcopy(cfg["model"]["args"])
    args["num_classes"] = N_CLASSES
    args["cls_type"] = "mlp"
    args["norm_decision"] = False
    args["dropout"] = 0.1
    args["synergy_type"] = "gaussian"
    args["bias_infusion"] = dict(args.get("bias_infusion", {}))
    args["bias_infusion"]["l"] = 0.0  # official --l 0 vanilla penalty-off reference
    args["multi_loss"] = {"multi_supervised_w": {"combined": 1, "c": 1, "g": 1}}
    args_ed = EasyDict(args)
    tr = bundle.role_indices("source_train")
    sel = bundle.role_indices("source_select")
    a_tr = np.asarray(bundle.modality_a[tr], dtype=np.float64)
    b_tr = np.asarray(bundle.modality_b[tr], dtype=np.float64)
    ma = a_tr.mean(axis=0, keepdims=True)
    sa = np.maximum(a_tr.std(axis=0, keepdims=True), 1e-6)
    mb = b_tr.mean(axis=0, keepdims=True)
    sb = np.maximum(b_tr.std(axis=0, keepdims=True), 1e-6)
    # Official synib.json enc_4/enc_5 MLPHead uses in_dim=512, hidden_dim=64,
    # num_classes=7, dropout=0.1; the model-level args['in_dim']=64 is not the
    # 512-D frozen-feature dimension, so build unimodal heads from that official
    # per-encoder interface explicitly for the frozen-feature adaptation.
    head_args = EasyDict(copy.deepcopy(args))
    head_args.in_dim = 512
    head_args.hidden_dim = 64
    head_args.num_classes = N_CLASSES
    head_args.dropout = 0.1
    ein = {
        "enc_0": mod.MLPHead(head_args),
        "enc_1": mod.MLPHead(head_args),
        "trunk": mod.FusionTrunkLinear(args_ed),
        "head": mod.LinearHead(args_ed),
        "u4": mod.MLPHead(head_args),
        "u5": mod.MLPHead(head_args),
    }
    adapter_a = SynIBFrozenFeatureEncoderAdapter("a", ein["enc_0"])
    adapter_b = SynIBFrozenFeatureEncoderAdapter("b", ein["enc_1"])
    torch.manual_seed(int(seed))
    model = mod.FusionIBModel_Mask(
        args_ed,
        encs=[adapter_a, adapter_b, ein["trunk"], ein["head"], ein["u4"], ein["u5"]],
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=float(lr), weight_decay=float(weight_decay))
    y_tr_t = torch.from_numpy(np.asarray(bundle.target[tr], dtype=np.int64))
    y_sel = np.asarray(bundle.target[sel], dtype=np.int64)
    multi_w = args_ed["multi_loss"]["multi_supervised_w"]

    def make_x(idx: np.ndarray) -> dict[str, torch.Tensor]:
        a = ((np.asarray(bundle.modality_a[idx], dtype=np.float64) - ma) / sa).astype(np.float32)
        b = ((np.asarray(bundle.modality_b[idx], dtype=np.float64) - mb) / sb).astype(np.float32)
        return {"a": torch.from_numpy(a), "b": torch.from_numpy(b)}

    x_tr = make_x(tr)
    x_sel = make_x(sel)
    best_nll = float("inf")
    best_epoch = -1
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: list[dict[str, Any]] = []
    for epoch in range(int(epochs)):
        model.train()
        opt.zero_grad()
        out = model(x_tr)
        loss = None
        for k, w in multi_w.items():
            if float(w) != 0.0 and k in out["preds"]:
                term = float(w) * F.cross_entropy(out["preds"][k], y_tr_t)
                loss = term if loss is None else loss + term
        if loss is None or not torch.isfinite(loss):
            raise ValueError("SynIB reference loss invalid")
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            sel_out = model(x_sel)
            sel_logits = sel_out["preds"]["combined"].detach().cpu().numpy().astype(np.float32)
        sel_nll = float(np.mean(unclipped_nll_obs(sel_logits, y_sel, N_CLASSES)))
        history.append({"epoch": int(epoch), "train_loss": float(loss.detach().item()), "selection_nll_micro_after_step": sel_nll})
        if sel_nll < best_nll:
            best_nll = sel_nll
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state, strict=True)
    model.eval()
    logits: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for role in EVAL_ROLES:
            idx = bundle.role_indices(role)
            out = model(make_x(idx))
            arr = out["preds"]["combined"].detach().cpu().numpy().astype(np.float32)
            if arr.shape != (len(idx), N_CLASSES) or not np.all(np.isfinite(arr)):
                raise ValueError(f"Invalid SynIB reference logits {role}")
            logits[role] = arr
    state_out = {k: v.detach().cpu().clone() for k, v in best_state.items()}
    return {
        "model_state": state_out,
        "model_state_sha256": state_dict_sha256(state_out),
        "normalization_stats": {"mean_a": ma, "std_a": sa, "mean_b": mb, "std_b": sb},
        "logits": logits,
        "training_summary": {
            "best_epoch": best_epoch,
            "n_epochs": int(epochs),
            "best_selection_nll_micro": best_nll,
            "param_count_trainable_initial": int(sum(p.numel() for p in trainable)),
            "param_count_all": int(sum(p.numel() for p in model.parameters())),
            "official_class": "synib.models.vlm.synib_mask_model.FusionIBModel_Mask",
            "official_l_value": 0.0,
            "multi_supervised_w": dict(multi_w),
        },
        "history": history,
        "config": {
            "synib_config_sha256": EXPECTED_SYNIB_CONFIG_SHA,
            "synib_mask_model_sha256": EXPECTED_SYNIB_MASK_MODEL_SHA,
            "num_classes": N_CLASSES,
            "d_model": int(args_ed["d_model"]),
            "fc_inner": int(args_ed["fc_inner"]),
            "dropout": float(args_ed["dropout"]),
            "cls_type": "mlp",
            "bias_infusion_l": 0.0,
            "synergy_type": "gaussian",
            "epochs": int(epochs),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "seed": int(seed),
            "standardization": "source_train_only_zscore_a_b",
            "unimodal_heads": "official MLPHead in_dim=512 hidden_dim=64 num_classes=7 dropout=0.1 per synib.json enc_4/enc_5 interface",
            "fusion_trunk": "official FusionTrunkLinear d_model=512 fc_inner=64 dropout=0.1",
            "fusion_head": "official LinearHead in_dim=64 num_classes=7",
            "explicitly_not_official_end_to_end_training": True,
        },
    }


def fit_residualized_primary(
    bundle: PaperABundle,
    nuisance_9: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    """Fit approved readouts on source_train-only nuisance-residualized features."""
    resid_bundle, resid_info = residualize_features_nuisance(bundle, nuisance_9)
    tr = resid_bundle.role_indices("source_train")
    sel = resid_bundle.role_indices("source_select")
    # fit_and_predict_arrays_v3p always predicts source_select internally; pass only outcome eval sets.
    eval_sets = {role: (resid_bundle.modality_a[resid_bundle.role_indices(role)], resid_bundle.modality_b[resid_bundle.role_indices(role)]) for role in OUTCOME_ROLES}
    torch.manual_seed(int(seed))
    fit = fit_and_predict_arrays_v3p(
        a_tr=resid_bundle.modality_a[tr],
        b_tr=resid_bundle.modality_b[tr],
        y_tr=resid_bundle.target[tr],
        a_sel=resid_bundle.modality_a[sel],
        b_sel=resid_bundle.modality_b[sel],
        y_sel=resid_bundle.target[sel],
        g_sel=resid_bundle.group_id[sel],
        eval_sets=eval_sets,
        n_classes=N_CLASSES,
        hidden_dim=int(HYPERPARAMS["hidden_dim"]),
        seed=int(seed),
        epochs=int(HYPERPARAMS["epochs"]),
        lr=float(HYPERPARAMS["lr"]),
        weight_decay=float(HYPERPARAMS["weight_decay"]),
        capacity_tol=float(HYPERPARAMS["capacity_tol"]),
        residual_rank=int(HYPERPARAMS["residual_rank"]),
        record_history=bool(HYPERPARAMS["record_history"]),
        return_model_states=bool(HYPERPARAMS["return_model_states"]),
    )
    logits_by_model_role: dict[str, dict[str, np.ndarray]] = {
        m: {role: np.asarray(fit["preds"][m][role], dtype=np.float32) for role in EVAL_ROLES} for m in APPROVED_MODELS
    }
    targets_by_role = {role: bundle.target[bundle.role_indices(role)] for role in EVAL_ROLES}
    groups_by_role = {role: bundle.group_id[bundle.role_indices(role)] for role in EVAL_ROLES}
    cal = compute_temperature_and_calibrated_metrics(logits_by_model_role, targets_by_role, groups_by_role, APPROVED_MODELS)
    selected_uni = fit["selected_uni"]
    selected_add = fit["selected_add"]
    decomp = {"raw": {}, "micro": {}, "group_macro": {}}
    for objective in ("raw", "micro", "group_macro"):
        for role in OUTCOME_ROLES:
            decomp[objective][role] = decomposition_from_role_metrics(cal["metrics"][objective][role], selected_uni, selected_add)
    state_obj = {
        "schema_version": "paper_a_a1e1b_residualized_state_v1",
        "seed": int(seed),
        "selected_uni": selected_uni,
        "selected_add": selected_add,
        "model_states": fit["model_states"],
        "normalization_stats": fit["normalization_stats"],
        "residualization_coefficients": resid_info["coefficients"],
        "capacity": fit["capacity"],
        "config": fit["config"],
        "config_hash": fit["config_hash"],
    }
    return {
        "seed": int(seed),
        "state_obj": state_obj,
        "logits": logits_by_model_role,
        "calibration": cal,
        "decomposition": decomp,
        "selected_uni": selected_uni,
        "selected_add": selected_add,
        "capacity": fit["capacity"],
        "param_counts": fit["param_counts"],
        "total_param_counts": fit["total_param_counts"],
        "source_select_nll_by_model": fit["source_select_nll_by_model"],
        "training_summary": {k: {kk: vv for kk, vv in v.items() if kk != "history"} for k, v in fit["training_summaries"].items()},
        "residualization": {k: v for k, v in resid_info.items() if k != "coefficients"},
        "state_sha256": sha256_bytes(json.dumps(json_safe({k: v for k, v in state_obj.items() if k not in ("model_states", "normalization_stats")}), sort_keys=True).encode()),
    }


def compute_dependence_uncertainty_summaries(
    primary_seed_results: dict[int, dict[str, Any]],
    metadata: dict[str, np.ndarray],
    bundle_role_indices: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Paired descriptive group effects + readout-seed variability; no independent bootstrap."""
    out: dict[str, Any] = {
        "single_donor_connected_component_per_role": True,
        "independent_speaker_bootstrap_valid": False,
        "inferential_bootstrap_claims": False,
        "note": "Each Protocol R role has one donor-connected speaker component. Values are descriptive paired group effects and readout-seed variability only; no naive independent-speaker bootstrap or significance claims.",
        "roles": {},
    }
    for role in OUTCOME_ROLES:
        idx = bundle_role_indices[role]
        y = metadata["target"][idx]
        g = metadata["groups"][idx].astype(str)
        uniq_groups = sorted(set(g.tolist()))
        per_seed_i: list[float] = []
        per_seed_u: list[float] = []
        per_seed_m: list[float] = []
        group_i_by_seed: list[np.ndarray] = []
        per_seed_selected_add: list[str] = []
        for s in SEEDS:
            res = primary_seed_results[s]
            sel_add = res["selected_add"]
            sel_uni = res["selected_uni"]
            logits = res["predicted_logits"][role]
            nll_u = unclipped_nll_obs(logits[sel_uni], y, N_CLASSES)
            nll_a = unclipped_nll_obs(logits[sel_add], y, N_CLASSES)
            nll_i = unclipped_nll_obs(logits["int_erm"], y, N_CLASSES)
            I = float(np.mean([float(np.mean((nll_a - nll_i)[g == grp])) for grp in uniq_groups]))
            U = float(np.mean([float(np.mean((nll_u - nll_a)[g == grp])) for grp in uniq_groups]))
            M = float(np.mean([float(np.mean((nll_u - nll_i)[g == grp])) for grp in uniq_groups]))
            per_seed_i.append(I)
            per_seed_u.append(U)
            per_seed_m.append(M)
            group_vec = np.asarray([float(np.mean((nll_a - nll_i)[g == grp])) for grp in uniq_groups], dtype=np.float64)
            group_i_by_seed.append(group_vec)
            per_seed_selected_add.append(sel_add)
        group_mat = np.asarray(group_i_by_seed, dtype=np.float64)
        group_mean_across_seeds = np.mean(group_mat, axis=0)
        out["roles"][role] = {
            "n_rows": int(len(idx)),
            "n_groups": int(len(uniq_groups)),
            "n_seed_positive_I": int(sum(1 for v in per_seed_i if v > 0.0)),
            "readout_seed_variability": {
                "seeds": list(SEEDS),
                "selected_add_by_seed": per_seed_selected_add,
                "I_by_seed": [float(v) for v in per_seed_i],
                "U_by_seed": [float(v) for v in per_seed_u],
                "M_by_seed": [float(v) for v in per_seed_m],
                "I_mean": float(np.mean(per_seed_i)),
                "I_std_readout_seed": float(np.std(per_seed_i)),
                "I_min": float(np.min(per_seed_i)),
                "I_max": float(np.max(per_seed_i)),
                "U_mean": float(np.mean(per_seed_u)),
                "M_mean": float(np.mean(per_seed_m)),
            },
            "paired_descriptive_group_effects_I": {
                "n_groups": int(len(uniq_groups)),
                "mean_of_group_means": float(np.mean(group_mean_across_seeds)),
                "median_of_group_means": float(np.median(group_mean_across_seeds)),
                "min_group_mean": float(np.min(group_mean_across_seeds)),
                "max_group_mean": float(np.max(group_mean_across_seeds)),
                "group_positive_fraction": float(np.mean(group_mean_across_seeds > 0.0)),
                "per_seed_group_positive_fraction": [float(np.mean(v > 0.0)) for v in group_i_by_seed],
                "group_ids_public_safe": False,
            },
        }
    return out


def compute_nuisance_sensitivity(
    primary_seed_results: dict[int, dict[str, Any]],
    metadata: dict[str, np.ndarray],
    role_indices: dict[str, np.ndarray],
    control_feature_matrices: dict[str, np.ndarray],
    control_results_by_seed: dict[int, dict[str, Any]],
    residualized_results_by_seed: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Stratified, leave-one-speaker/donor, controls, and residualization summaries."""
    # Source-train quartile bins for duration and frame count.
    tr = role_indices["source_train"]
    bins_info = {}
    bin_assign = {}
    for name, col in (("duration", "wav_duration_seconds"), ("frame_count", "frame_count")):
        ci = NUISANCE_COLUMNS.index(col)
        vals_tr = control_feature_matrices["metadata_only_nuisance_9"][tr, ci]
        edges = np.unique(np.quantile(vals_tr, [0.25, 0.5, 0.75]))
        allv = control_feature_matrices["metadata_only_nuisance_9"][:, ci]
        assign = np.digitize(allv, edges, right=False)
        bins_info[name] = {"column": col, "edges_source_train_quartiles": [float(x) for x in edges], "n_bins": int(len(edges) + 1)}
        bin_assign[name] = assign
    strat: dict[str, Any] = {"roles": {}, "bin_definitions": bins_info}
    leave_one: dict[str, Any] = {"roles": {}}
    for role in OUTCOME_ROLES:
        idx = role_indices[role]
        y = metadata["target"][idx]
        g = metadata["groups"][idx].astype(str)
        uniq_g = sorted(set(g.tolist()))
        sources = metadata["audio_source_clip"][idx].astype(str)
        uniq_s = sorted(set(sources.tolist()))
        role_strat = {}
        role_leave = {}
        for s in SEEDS:
            res = primary_seed_results[s]
            sel_add = res["selected_add"]
            logits = res["predicted_logits"][role]
            nll_a = unclipped_nll_obs(logits[sel_add], y, N_CLASSES)
            nll_i = unclipped_nll_obs(logits["int_erm"], y, N_CLASSES)
            diff = nll_a - nll_i
            rec_s = {}
            for bname in ("duration", "frame_count"):
                assign = bin_assign[bname][idx]
                bins = []
                for b in sorted(set(assign.tolist())):
                    m = assign == b
                    groups_b = sorted(set(g[m].tolist()))
                    rec_b = {
                        "bin": int(b),
                        "support": int(np.sum(m)),
                        "n_groups": len(groups_b),
                        "micro_I_selected_add_minus_int_erm": float(np.mean(diff[m])) if np.any(m) else 0.0,
                        "group_macro_I_selected_add_minus_int_erm": float(np.mean([float(np.mean(diff[m & (g == gr)])) for gr in groups_b])) if groups_b else 0.0,
                        "suppressed_descriptive_if_small": bool(int(np.sum(m)) < 20 or len(groups_b) < 5),
                    }
                    bins.append(rec_b)
                micro_weighted = float(np.sum([b["support"] * b["micro_I_selected_add_minus_int_erm"] for b in bins]) / max(len(idx), 1))
                gm_weighted = float(np.sum([b["support"] * b["group_macro_I_selected_add_minus_int_erm"] for b in bins]) / max(len(idx), 1))
                rec_s[bname] = {"bins": bins, "support_weighted_mean_group_macro_I": gm_weighted, "support_weighted_mean_micro_I": micro_weighted}
            role_strat[str(s)] = rec_s
            # Leave-one speaker group and leave-one donor audio source.
            gm_all = float(np.mean([float(np.mean(diff[g == gr])) for gr in uniq_g]))
            loo_g = {}
            for gr in uniq_g:
                rem = [x for x in uniq_g if x != gr]
                if len(rem) < 1:
                    continue
                loo_g[gr] = float(np.mean([float(np.mean(diff[g == x])) for x in rem]))
            loo_s = {}
            for src in uniq_s:
                m = sources != src
                groups_rem = sorted(set(g[m].tolist()))
                if not groups_rem:
                    continue
                loo_s[src] = float(np.mean([float(np.mean(diff[m & (g == x)])) for x in groups_rem]))
            vals_g = np.asarray(list(loo_g.values()), dtype=np.float64)
            vals_s = np.asarray(list(loo_s.values()), dtype=np.float64)
            role_leave[str(s)] = {
                "selected_add": sel_add,
                "full_group_macro_I": gm_all,
                "leave_one_speaker_group": {
                    "n_held_out": int(len(vals_g)),
                    "mean": float(np.mean(vals_g)),
                    "min": float(np.min(vals_g)),
                    "max": float(np.max(vals_g)),
                    "std": float(np.std(vals_g)),
                    "all_positive": bool(np.all(vals_g > 0.0)),
                },
                "leave_one_donor_audio_source": {
                    "n_held_out": int(len(vals_s)),
                    "mean": float(np.mean(vals_s)),
                    "min": float(np.min(vals_s)),
                    "max": float(np.max(vals_s)),
                    "std": float(np.std(vals_s)),
                    "all_positive": bool(np.all(vals_s > 0.0)),
                },
            }
        strat["roles"][role] = role_strat
        leave_one["roles"][role] = role_leave
    # Aggregate control readout metrics and residualized sensitivity across seeds.
    controls_summary: dict[str, Any] = {}
    for cname in NUISANCE_FEATURE_SETS:
        per_seed = {}
        for s in SEEDS:
            cr = control_results_by_seed[s][cname]
            per_seed[str(s)] = {
                "metrics_raw": cr["metrics_raw"],
                "metrics_calibrated_micro": cr["metrics_calibrated_micro"],
                "training_summary": cr["training_summary"],
                "model_state_sha256": cr["model_state_sha256"],
            }
        # Mean source_assess group-macro raw NLL across seeds.
        mean_nll_sa = float(np.mean([control_results_by_seed[s][cname]["metrics_raw"][PRIMARY_ROLE]["nll_unclipped_group_macro"] for s in SEEDS]))
        controls_summary[cname] = {
            "feature_names": NUISANCE_FEATURE_SETS[cname],
            "per_seed": per_seed,
            "mean_source_assess_group_macro_nll_raw": mean_nll_sa,
        }
    residualized_summary: dict[str, Any] = {}
    for s in SEEDS:
        rr = residualized_results_by_seed[s]
        mm = rr["calibration"]["metrics"]["raw"]
        residualized_summary[str(s)] = {
            "selected_uni": rr["selected_uni"],
            "selected_add": rr["selected_add"],
            "decomposition": rr["decomposition"],
            "capacity": rr["capacity"],
            "source_assess_selected_add_group_macro_nll_raw": float(mm[PRIMARY_ROLE][rr["selected_add"]]["nll_unclipped_group_macro"]),
            "source_assess_int_erm_group_macro_nll_raw": float(mm[PRIMARY_ROLE]["int_erm"]["nll_unclipped_group_macro"]),
            "state_obj_path_namespace": None,
        }
    res_I = [residualized_results_by_seed[s]["decomposition"]["raw"][PRIMARY_ROLE]["I"] for s in SEEDS]
    residualized_gate_summary = {
        "source_assess_raw_I_by_seed": [float(v) for v in res_I],
        "source_assess_raw_I_mean": float(np.mean(res_I)),
        "n_positive_seeds": int(sum(1 for v in res_I if v > 0.0)),
        "per_seed": residualized_summary,
    }
    return {
        "stratified_primary_I": strat,
        "leave_one_speaker_donor": leave_one,
        "nuisance_control_readouts": controls_summary,
        "residualized_sensitivity": residualized_gate_summary,
        "residualization_rule": "OLS on 9 observable nuisance predictors fit source_train only with intercept; all approved readouts refit on residualized 512-D audio/video features with same frozen protocol.",
    }


def compute_fixed_unimodal_error_subsets(
    primary_seed_results: dict[int, dict[str, Any]],
    synib_logits_by_seed: dict[int, dict[str, np.ndarray]],
    metadata: dict[str, np.ndarray],
    role_indices: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Fixed all-wrong and majority-wrong unimodal-error subsets (evaluation-only)."""
    out: dict[str, Any] = {"roles": {}}
    for role in OUTCOME_ROLES:
        idx = role_indices[role]
        y = metadata["target"][idx]
        g = metadata["groups"][idx].astype(str)
        n = len(idx)
        wrong_by_model_seed: dict[str, list[np.ndarray]] = {m: [] for m in APPROVED_MODELS}
        wrong_a: list[np.ndarray] = []
        wrong_b: list[np.ndarray] = []
        for s in SEEDS:
            logits = primary_seed_results[s]["predicted_logits"][role]
            for m in APPROVED_MODELS:
                pred = np.argmax(logits[m], axis=1)
                wrong = pred != y
                wrong_by_model_seed[m].append(wrong)
            wrong_a.append(np.argmax(logits["unimodal_a"], axis=1) != y)
            wrong_b.append(np.argmax(logits["unimodal_b"], axis=1) != y)
        all_wrong = np.all(np.stack(wrong_a + wrong_b, axis=0), axis=0)
        a_maj = np.sum(np.stack(wrong_a, axis=0), axis=0) >= 3
        b_maj = np.sum(np.stack(wrong_b, axis=0), axis=0) >= 3
        subsets = {
            "primary_all_source_unimodal_predictors_wrong": all_wrong,
            "sensitivity_unimodal_a_majority_wrong": a_maj,
            "sensitivity_unimodal_b_majority_wrong": b_maj,
            "sensitivity_both_modalities_majority_wrong": a_maj & b_maj,
        }
        role_out: dict[str, Any] = {}
        for sname, mask in subsets.items():
            support = int(np.sum(mask))
            group_counts = collections.Counter(g[mask].tolist())
            ngroups = int(len(group_counts))
            suppressed = bool(support < 20 or ngroups < 5)
            model_summary: dict[str, Any] = {}
            for m in APPROVED_MODELS:
                accs = []
                f1s = []
                briers = []
                nlls = []
                for s in SEEDS:
                    if support == 0:
                        accs.append(None); f1s.append(None); briers.append(None); nlls.append(None)
                        continue
                    z = primary_seed_results[s]["predicted_logits"][role][m][mask]
                    y_sub = y[mask]
                    g_sub = g[mask]
                    met = compute_extended_metrics(z, y_sub, g_sub, N_CLASSES)
                    accs.append(met["accuracy"]); f1s.append(met["macro_f1"]); briers.append(met["brier_micro"]); nlls.append(met["nll_unclipped_group_macro"])
                def _agg(vals: list[float | None]):
                    if support == 0:
                        return {"mean": None, "min": None, "max": None, "per_seed": vals}
                    return {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "per_seed": [float(v) for v in vals]}
                model_summary[m] = {
                    "accuracy": _agg(accs),
                    "macro_f1": _agg(f1s),
                    "brier_micro": _agg(briers),
                    "nll_unclipped_group_macro": _agg(nlls),
                }
            # SynIB reference metrics on subset (separation note: reference only, not selected).
            synib_summary = {}
            syn_acc = []
            for s in SEEDS:
                if support == 0:
                    syn_acc.append(None)
                else:
                    pred = np.argmax(synib_logits_by_seed[s][role], axis=1)
                    syn_acc.append(float(np.mean(pred[mask] == y[mask])))
            synib_summary[SYNIB_REFERENCE_KEY] = {"accuracy": {"mean": float(np.mean(syn_acc)) if support else None, "per_seed": syn_acc}}
            role_out[sname] = {
                "support": support,
                "n_groups": ngroups,
                "group_count_min": int(min(group_counts.values())) if group_counts else 0,
                "group_count_max": int(max(group_counts.values())) if group_counts else 0,
                "comparative_claims_suppressed_lt20_rows_or_lt5_groups": suppressed,
                "assignment_uses_only_frozen_predictions_and_true_labels": True,
                "models": model_summary,
                "synib_reference": synib_summary,
            }
        out["roles"][role] = role_out
    return out


def gate_i_decision(
    *,
    primary_seed_summaries: dict[int, dict[str, Any]],
    structural_checks: dict[str, bool],
    nuisance_sensitivity: dict[str, Any],
) -> dict[str, Any]:
    """Frozen descriptive Gate I screening criteria (no statistical confirmation)."""
    seeds = list(SEEDS)
    raw_I = [float(primary_seed_summaries[s]["decomposition"]["raw"][PRIMARY_ROLE]["I"]) for s in seeds]
    cal_micro_I = [float(primary_seed_summaries[s]["decomposition"]["micro"][PRIMARY_ROLE]["I"]) for s in seeds]
    cal_gm_I = [float(primary_seed_summaries[s]["decomposition"]["group_macro"][PRIMARY_ROLE]["I"]) for s in seeds]
    mean_raw = float(np.mean(raw_I))
    n_pos_raw = int(sum(1 for v in raw_I if v > 0.0))
    mean_cal_micro = float(np.mean(cal_micro_I))
    mean_cal_gm = float(np.mean(cal_gm_I))
    shortcut_means = {
        name: float(info["mean_source_assess_group_macro_nll_raw"])
        for name, info in nuisance_sensitivity["nuisance_control_readouts"].items()
    }
    best_shortcut_name = min(shortcut_means, key=lambda k: shortcut_means[k])
    best_shortcut_nll = float(shortcut_means[best_shortcut_name])
    mean_selected_add_nll = float(
        np.mean([
            float(primary_seed_summaries[s]["metrics"]["raw"]["source_assess"][primary_seed_summaries[s]["selected_add"]]["nll_unclipped_group_macro"])
            for s in seeds
        ])
    )
    shortcut_advantage = float(mean_selected_add_nll - best_shortcut_nll)
    shortcut_material = bool(shortcut_advantage >= MATERIAL_SHORTCUT_MARGIN_NATS)
    res_check = nuisance_sensitivity["residualized_sensitivity"]
    criteria = {
        "C1_mean_source_assess_raw_I_ge_0p02": {"passed": bool(mean_raw >= 0.02), "value": mean_raw, "threshold": 0.02, "per_seed": raw_I},
        "C2_positive_raw_I_ge_4_of_5_seeds": {"passed": bool(n_pos_raw >= 4), "value": n_pos_raw, "threshold": 4, "per_seed_positive": [bool(v > 0.0) for v in raw_I]},
        "C3_mean_calibrated_I_positive_both_objectives": {
            "passed": bool(mean_cal_micro > 0.0 and mean_cal_gm > 0.0),
            "mean_calibrated_I_micro": mean_cal_micro,
            "mean_calibrated_I_group_macro": mean_cal_gm,
            "threshold": "> 0 under both micro and group_macro source_select temperature objectives",
            "per_seed_micro": cal_micro_I,
            "per_seed_group_macro": cal_gm_I,
        },
        "C4_all_comparator_provenance_leakage_capacity_checks_pass": {
            "passed": bool(all(bool(v) for v in structural_checks.values())),
            "checks": {k: bool(v) for k, v in structural_checks.items()},
        },
        "C5_no_unresolved_material_shortcut_confounding": {
            "passed": bool((not shortcut_material) and bool(res_check["source_assess_raw_I_mean"] >= 0.02) and bool(res_check["n_positive_seeds"] >= 4)),
            "material_margin_nats": MATERIAL_SHORTCUT_MARGIN_NATS,
            "shortcut_advantage_selected_add_minus_best_shortcut_nll": shortcut_advantage,
            "best_shortcut": best_shortcut_name,
            "best_shortcut_mean_nll": best_shortcut_nll,
            "mean_selected_add_nll": mean_selected_add_nll,
            "shortcut_advantage_lt_0p02": bool(not shortcut_material),
            "residualized_mean_raw_I": float(res_check["source_assess_raw_I_mean"]),
            "residualized_positive_seeds": int(res_check["n_positive_seeds"]),
            "residualized_I_mean_ge_0p02": bool(res_check["source_assess_raw_I_mean"] >= 0.02),
            "residualized_positive_seeds_ge_4": bool(res_check["n_positive_seeds"] >= 4),
            "residualized_I_by_seed": [float(v) for v in res_check["source_assess_raw_I_by_seed"]],
        },
    }
    passed = bool(all(c["passed"] for c in criteria.values()))
    return {
        "gate": "Gate_I_descriptive_screening_primary_source_assess",
        "passed": passed,
        "outcome": "GATE_I_DESCRIPTIVE_SCREENING_PASSED" if passed else "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
        "criteria": criteria,
        "interpretation": "Descriptive screening criteria frozen before assessment scoring; not statistical confirmation, not prospective confirmation, not proof of PID synergy. Confirmation role remains unsealed/unacquired. Gate D remains incomplete pending E1C.",
        "development_assess_is_secondary_not_gate": True,
    }


def public_emap_summary(primary_seed_results: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate matched-support EMAP gaps and subset variability across seeds."""
    out: dict[str, Any] = {"roles": {}}
    for role in OUTCOME_ROLES:
        records = []
        subsets = {}
        for s in SEEDS:
            res = primary_seed_results[s]
            em = res["emap"][role]
            subsets[s] = list(em["subset_indices"])
            records.append({
                "seed": int(s),
                "n_subset": int(em["n_subset"]),
                "subset_sha256": em["subset_sha256"],
                "gap_group_macro_nll_raw": float(em["gap_group_macro_nll"]),
                "gap_group_macro_nll_calibrated_micro": float(em["gap_group_macro_nll_calibrated_micro"]),
                "gap_group_macro_nll_calibrated_group_macro": float(em["gap_group_macro_nll_calibrated_group_macro"]),
                "same_subset_rows_original_and_projected": True,
            })
        jaccards = []
        pairs = []
        for i in range(len(SEEDS)):
            for j in range(i + 1, len(SEEDS)):
                s1 = set(subsets[SEEDS[i]])
                s2 = set(subsets[SEEDS[j]])
                jac = len(s1 & s2) / len(s1 | s2) if (s1 | s2) else 1.0
                jaccards.append(jac)
                pairs.append({"seed_i": int(SEEDS[i]), "seed_j": int(SEEDS[j]), "jaccard": float(jac)})
        gaps = [r["gap_group_macro_nll_raw"] for r in records]
        out["roles"][role] = {
            "per_seed": records,
            "gap_raw_mean": float(np.mean(gaps)),
            "gap_raw_min": float(np.min(gaps)),
            "gap_raw_max": float(np.max(gaps)),
            "gap_calibrated_micro_mean": float(np.mean([r["gap_group_macro_nll_calibrated_micro"] for r in records])),
            "gap_calibrated_group_macro_mean": float(np.mean([r["gap_group_macro_nll_calibrated_group_macro"] for r in records])),
            "pairwise_subset_jaccard": {
                "pairs": pairs,
                "min": float(min(jaccards)) if jaccards else None,
                "max": float(max(jaccards)) if jaccards else None,
                "mean": float(np.mean(jaccards)) if jaccards else None,
            },
            "subset_size": int(records[0]["n_subset"]),
            "support_limit_note": "Matched support <=300 rows; original and projected evaluated on identical subset rows; not equal to full-role support.",
        }
    return out
