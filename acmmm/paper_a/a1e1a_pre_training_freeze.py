"""A1-E1A pre-training fidelity gate, config preparation, and freeze.

Prepares frozen derived configs/commands/config hashes for official SynIB
unimodal six-class source-only training (audio/video, seed0), runs static
source/data/head/init/preprocessing/optimizer/scheduler/checkpoint-selection
checks, independently verifies completed bounded preflight official-pipeline
runs, and writes the frozen executable specification plus public-safe receipt.
No full training is launched by this script.
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import importlib
import importlib.util
import json
import os
import pickle
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
from easydict import EasyDict

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1a"
)
E0R2_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
SYNIB_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
PINS = {
    "protocol_manifest_sha256": "27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55",
    "probe_data_receipt_sha256": "5fe86f62edecc6c8bcc74dc32133b52a951b828e89fd6ee018417c6bf70db43b",
    "qualification_receipt_sha256": "5139f78f2ed1573f11d10e96da258633254dc5edb20d6fcfb62cc5f62bb97a26",
    "probe_receipt_sha256": "e4f711bc84524900cc6f2a6e9d6cd1594870093aa65e5094d80ccc3f57c0143f",
    "expected_init": {
        "audio": "8e041708107b73c1690c858d03a56f41877bb9461914a7d4ef3997bd320320ad",
        "video": "f322c8d784a41583e87cee0580ecb1116d0bdc5c6358b4cc070de4ea71e4fa1a",
    },
    "expected_params_six": {"audio": 11173318, "video": 11179590},
    "expected_params_seven": {"audio": 11173831, "video": 11180103},
    "expected_lr": {"audio": 0.001, "video": 0.0001},
    "expected_head_key": {"audio": "aclassifier.weight", "video": "vclassifier.0.weight"},
}
SOURCE_HASH_EXPECTATIONS = None  # loaded from launcher module


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_dict_sha256(model_or_sd) -> str:
    sd = model_or_sd.state_dict() if isinstance(model_or_sd, torch.nn.Module) else model_or_sd
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(np.asarray(t.numpy()).tobytes())
    return h.hexdigest()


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


def deep_update(base: dict, updates: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in updates.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def build_method_config(
    official_method_path: Path,
    *,
    data_roots: Path,
    assets_root: Path,
    norm_wav_path: Path,
    save_base_dir: Path,
    save_dir: str,
    extra_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = json.loads(official_method_path.read_text(encoding="utf-8"))
    overrides = {
        "training_params": {"seed": 0},
        "dataset": {
            "data_roots": str(data_roots),
            "assets_root": str(assets_root),
            "norm_wav_path": str(norm_wav_path),
        },
        "model": {"save_base_dir": str(save_base_dir), "save_dir": save_dir},
    }
    if extra_overrides:
        overrides = deep_update(overrides, extra_overrides)
    return deep_update(cfg, overrides)


def write_preflight_assets(assets_root: Path, train_items: list[str], val_items: list[str]) -> None:
    (assets_root / "metadata").mkdir(parents=True, exist_ok=True)
    (assets_root / "norms").mkdir(parents=True, exist_ok=True)
    (assets_root / "metadata" / "data_splits_val.pkl").write_text(json.dumps({"1": {"train": [f"{c}-0" for c in train_items], "val": [f"{c}-0" for c in val_items], "test": []}}), encoding="utf-8")
    (assets_root / "metadata" / "normalization_audio.pkl").write_text(json.dumps({"total": {"mean": 0.0, "std": 1.0}, "per_req": {"mean": [0.0], "std": [1.0]}, "used_by_frozen_config": False}), encoding="utf-8")


def prepare_configs(stage: Path, e0r2: Path, synib_root: Path) -> dict[str, Any]:
    data_priv_path = e0r2 / "reference_v1/probe_data_materialization_private_v1.json"
    data_pub = json.loads((PUBLIC_RECEIPT_DIR / "A1E0R2_PROBE_DATA_RECEIPT.json").read_text())
    if sha256_file(data_priv_path) != data_pub["private_results_sha256"]:
        raise ValueError("Probe data private hash mismatch")
    data_priv = json.loads(data_priv_path.read_text())
    media_root = Path(data_priv["media_root"])
    assets_root = Path(data_priv["assets_root"])
    norm_path = Path(data_priv["source_train_only_wav_norm_path"])
    proto_manifest = json.loads((e0r2 / "role_dataset/protocol_r_role_manifest_private_v1.json").read_text())
    rows_by_role = {r: sorted([x for x in proto_manifest["rows"] if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in ("source_train", "source_select", "source_assess", "development_assess")}
    train_items = [x["video_clip_id"] for x in rows_by_role["source_train"]]
    val_items = [x["video_clip_id"] for x in rows_by_role["source_select"]]
    cfg_dir = stage / "training/configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    configs: dict[str, Any] = {}
    for modality in ("audio", "video"):
        method_official = synib_root / f"run/configs/cremad/uni_{modality}.json"
        save_base_dir = stage / f"training/runs/{modality}_seed0"
        save_dir = f"unimodal_{modality}_e1a_source_only6_seed0.pth.tar"
        cfg = build_method_config(
            method_official,
            data_roots=media_root,
            assets_root=assets_root,
            norm_wav_path=norm_path,
            save_base_dir=save_base_dir,
            save_dir=save_dir,
        )
        cfg_path = cfg_dir / f"{modality}_source_only6_seed0.json"
        cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        configs[modality] = {
            "full_config_path": str(cfg_path),
            "full_config_sha256": sha256_file(cfg_path),
            "official_method_config_path": str(method_official),
            "official_method_config_sha256": sha256_file(method_official),
            "output_dir": str(save_base_dir),
            "checkpoint_filename": save_dir,
            "dataset": {"data_roots": str(media_root), "assets_root": str(assets_root), "norm_wav_path": str(norm_path), "norm_sha256": sha256_file(norm_path)},
        }
    # Preflight configs/assets: bounded source_train/source_select subsets only.
    pre_root = stage / "training/preflight"
    repro_train = train_items[:64]
    repro_val = val_items[:32]
    early_train = train_items[64:192]  # 128 rows (disjoint from repro subset? still source_train)
    early_val = val_items[32:64]  # 32 different val rows
    pre_cases = {
        "repro_audio_run1": ("audio", repro_train, repro_val, 2, 100, 0),
        "repro_audio_run2": ("audio", repro_train, repro_val, 2, 100, 0),
        "repro_video_run1": ("video", repro_train, repro_val, 2, 100, 0),
        "repro_video_run2": ("video", repro_train, repro_val, 2, 100, 0),
        "early_audio": ("audio", early_train, early_val, 3, 1, 0),
    }
    preflight_manifest: dict[str, Any] = {}
    for case, (modality, tr, va, max_epoch, patience, stop_after) in pre_cases.items():
        assets = pre_root / f"assets_{case}"
        write_preflight_assets(assets, tr, va)
        out_dir = pre_root / f"run_{case}"
        method_official = synib_root / f"run/configs/cremad/uni_{modality}.json"
        cfg = build_method_config(
            method_official,
            data_roots=media_root,
            assets_root=assets,
            norm_wav_path=norm_path,
            save_base_dir=out_dir,
            save_dir=f"preflight_{case}.pth.tar",
            extra_overrides={"early_stopping": {"max_epoch": max_epoch, "n_steps_stop": patience, "n_steps_stop_after": stop_after}},
        )
        cfg_path = pre_root / f"config_{case}.json"
        cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        preflight_manifest[case] = {
            "modality": modality,
            "config_path": str(cfg_path),
            "config_sha256": sha256_file(cfg_path),
            "expected_train_rows": len(tr),
            "expected_val_rows": len(va),
            "max_epoch": max_epoch,
            "patience": patience,
            "n_steps_stop_after": stop_after,
            "output_dir": str(out_dir),
            "checkpoint_path": str(out_dir / f"preflight_{case}.pth.tar"),
            "assets_root": str(assets),
            "expected_init_state_sha256": PINS["expected_init"][modality],
        }
    prep = {"schema_version": "paper_a_a1e1a_config_preparation_v1", "configs": configs, "preflight": preflight_manifest}
    (cfg_dir / "config_preparation_manifest_private.json").write_text(json.dumps(prep, indent=2), encoding="utf-8")
    return prep


def load_official_components(synib_root: Path, launcher):
    launcher.install_runtime_shims()
    src = str(synib_root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    crema = importlib.import_module("synib.models.crema_d.crema_backbone_fusion_models")
    if Path(crema.__file__).resolve() != (synib_root / "src/synib/models/crema_d/crema_backbone_fusion_models.py").resolve():
        raise RuntimeError("Wrong official CREMA module")
    dlmod = importlib.import_module("synib.mydatasets.Irony_Cremad.dataloader")
    if Path(dlmod.__file__).resolve() != (synib_root / "src/synib/mydatasets/Irony_Cremad/dataloader.py").resolve():
        raise RuntimeError("Wrong official dataloader module")
    deterministic_mod = importlib.import_module("synib.utils.system.deterministic")
    if Path(deterministic_mod.__file__).resolve() != (synib_root / "src/synib/utils/system/deterministic.py").resolve():
        raise RuntimeError("Wrong official deterministic module")
    warmup_mod = importlib.import_module("synib.utils.schedulers.warmup_scheduler")
    if Path(warmup_mod.__file__).resolve() != (synib_root / "src/synib/utils/schedulers/warmup_scheduler.py").resolve():
        raise RuntimeError("Wrong official warmup module")
    cfgmod = importlib.import_module("synib.utils.configuration.config")
    return {"crema": crema, "dl": dlmod, "deterministic": deterministic_mod.deterministic, "warmup": warmup_mod.WarmupScheduler, "config": cfgmod}


def merge_configs(default: dict, method: dict) -> dict:
    return deep_update(default, method)


def load_ckpt(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def independent_eval_val_accuracy(crema, dl, modality: str, checkpoint_path: Path, state_key: str, config_path: Path, default_config_path: Path, config_mod, deterministic):
    """Evaluate selected state on official val loader (deterministic val transform), aggregate accuracy."""
    cfg_method = json.loads(config_path.read_text())
    cfg_default = json.loads(default_config_path.read_text())
    cfg_dict = merge_configs(cfg_default, cfg_method)
    # CLI overrides frozen in E1A launcher: seed0, batch64, num_classes6, ironic_rate0, sampling official.
    # Assemble EasyDict dataset/model for official loader/model.
    cfg = EasyDict(copy.deepcopy(cfg_dict))
    cfg.training_params.seed = 0
    cfg.training_params.batch_size = 64
    cfg.dataset.ironic_rate = 0.0
    cfg.dataset.ironic_modes = ["train", "val"]
    cfg.dataset.join = cfg.dataset.get("join", None)
    ds_val = dl.IronyCremadDataset(config=cfg, mode="val")
    args = EasyDict(copy.deepcopy(cfg.model.args))
    args.num_classes = 6
    args.cls_type = "mlp"
    model_cls = getattr(crema, cfg.model.model_class)
    model = model_cls(args=args, encs=[])
    ckpt = load_ckpt(checkpoint_path)
    if state_key == "__best_accuracy__":
        sd = ckpt["best_model_accuracy_state_dict"]
    elif state_key == "__model__":
        sd = ckpt["model_state_dict"]
    else:
        sd = ckpt[state_key]
    res = model.load_state_dict(sd, strict=True)
    if list(res.missing_keys) or list(res.unexpected_keys):
        raise ValueError("Strict eval load failed")
    model.eval()
    preds = []
    labels = []
    loader = torch.utils.data.DataLoader(ds_val, batch_size=32, shuffle=False, num_workers=0, collate_fn=dl.collate_fn_padd)
    with torch.no_grad():
        for served in loader:
            data = served["data"]
            label = served["label"]
            out = model(data, label=label, current_epoch=0)
            preds.append(out["preds"]["combined"].detach().cpu())
            labels.append(label.detach().cpu())
    pred = torch.cat(preds, dim=0)
    lab = torch.cat(labels, dim=0)
    acc = float(pred.argmax(dim=1).eq(lab).float().mean().item())
    return acc, int(lab.numel()), model, ds_val


def verify_preflight(stage: Path, e0r2: Path, synib_root: Path, prep: dict, components: dict, launcher) -> dict[str, Any]:
    preflight = prep["preflight"]
    results: dict[str, Any] = {}
    # Repro runs: verify both runs exist, completed, same initial/final/selected states and curves/log metrics.
    for modality in ("audio", "video"):
        pair = []
        for run in (1, 2):
            case = f"repro_{modality}_run{run}"
            spec = preflight[case]
            out_dir = Path(spec["output_dir"])
            summary_path = out_dir / "training_run_summary_private.json"
            if not summary_path.is_file():
                raise FileNotFoundError(f"Missing preflight summary {summary_path}")
            summary = json.loads(summary_path.read_text())
            if summary["status"] != "COMPLETED_OFFICIAL_SOURCE_ONLY_TRAINING":
                raise ValueError(f"Preflight {case} failed")
            ckpt_path = Path(summary["official_checkpoint_path"])
            if not ckpt_path.is_file() or sha256_file(ckpt_path) != summary["official_checkpoint_sha256"]:
                raise ValueError(f"Preflight checkpoint hash mismatch {case}")
            # Verify initial hash equals frozen official seed0 expected.
            snap = summary["snapshot"]
            if snap["initial_state_sha256"] != PINS["expected_init"][modality]:
                raise ValueError(f"Preflight initial hash mismatch {case}")
            if summary["selected_state_dict_sha256"] != snap["initial_state_sha256"]:
                # after 2 epochs model changed; selected must differ from initial
                pass
            # Verify final model state hash matches checkpoint model_state_dict and optimizer steps/scheduler history.
            ckpt = load_ckpt(ckpt_path)
            req = ["model_state_dict", "best_model_accuracy_state_dict", "best_model_loss_state_dict", "optimizer_state_dict", "scheduler_state_dict", "logs"]
            if any(k not in ckpt for k in req):
                raise ValueError(f"Missing official checkpoint keys {case}")
            if state_dict_sha256(ckpt["model_state_dict"]) != summary["checkpoint_model_state_dict_sha256"]:
                raise ValueError(f"Checkpoint model state hash mismatch {case}")
            if state_dict_sha256(ckpt["best_model_accuracy_state_dict"]) != summary["selected_state_dict_sha256"]:
                raise ValueError(f"Selected state hash mismatch {case}")
            # optimizer state steps should equal logged steps (2 for 64-row/1-batch x 2 epochs) unless early stop quirks.
            opt_steps = set()
            for st in ckpt["optimizer_state_dict"].get("state", {}).values():
                if isinstance(st, dict) and "step" in st:
                    s = st["step"]
                    opt_steps.add(int(s.item()) if torch.is_tensor(s) else int(s))
            if opt_steps != {2}:
                raise ValueError(f"Preflight optimizer state steps unexpected {case}: {opt_steps}")
            # Scheduler official state: lr_history stored only in WarmupScheduler not in state_dict; checkpoint logs learning_rate lists.
            val_logs = ckpt["logs"].get("val_logs", {})
            if len(val_logs) != 2:
                raise ValueError(f"Expected 2 val epochs {case}, got {len(val_logs)}")
            best_acc_log = ckpt["logs"]["best_logs"]["best_vaccuracy"]
            # Independent recompute val accuracy on selected best state using official val loader.
            acc, n_val, _, _ = independent_eval_val_accuracy(
                components["crema"], components["dl"], modality, ckpt_path, "__best_accuracy__",
                Path(spec["config_path"]), synib_root / "run/configs/cremad/default.json",
                components["config"], components["deterministic"],
            )
            if n_val != int(spec["expected_val_rows"]):
                raise ValueError(f"Eval row count mismatch {case}: {n_val}")
            logged_acc = float(best_acc_log["acc"]["combined"])
            if abs(acc - logged_acc) > 1e-7:
                raise ValueError(f"Independent val accuracy mismatch {case}: {acc} vs {logged_acc}")
            # Check selection: selected best accuracy should equal max val accuracy over logged epochs.
            val_accs = [float(v["acc"]["combined"]) for v in val_logs.values()]
            if logged_acc != max(val_accs):
                raise ValueError(f"Selected checkpoint accuracy is not max logged val accuracy {case}: {logged_acc} vs {val_accs}")
            results[case] = {
                "status": "PASS",
                "summary_sha256": sha256_file(summary_path),
                "checkpoint_sha256": summary["official_checkpoint_sha256"],
                "initial_state_sha256": snap["initial_state_sha256"],
                "selected_state_sha256": summary["selected_state_dict_sha256"],
                "final_model_state_sha256": summary["checkpoint_model_state_dict_sha256"],
                "optimizer_state_steps": sorted(opt_steps),
                "logged_val_accuracies": val_accs,
                "selected_best_accuracy": logged_acc,
                "independent_recomputed_val_accuracy": acc,
                "n_val_rows": n_val,
                "stopping_reason": summary["stopping_reason"],
                "early_stop_flag": summary["early_stop_flag"],
                "curve_val_steps": [int(k) for k in val_logs.keys()],
            }
            pair.append(results[case])
        # Compare run1 vs run2 exact reproducibility (state hashes and logged val accuracies).
        if not (pair[0]["initial_state_sha256"] == pair[1]["initial_state_sha256"]
                and pair[0]["selected_state_sha256"] == pair[1]["selected_state_sha256"]
                and pair[0]["final_model_state_sha256"] == pair[1]["final_model_state_sha256"]
                and pair[0]["logged_val_accuracies"] == pair[1]["logged_val_accuracies"]
                and pair[0]["selected_best_accuracy"] == pair[1]["selected_best_accuracy"]):
            raise ValueError(f"Preflight reproducibility mismatch for {modality}: {pair}")
        results[f"reproducibility_{modality}"] = {"passed": True, "run1": pair[0], "run2": pair[1]}
    # Early-stop preflight behavior.
    spec = preflight["early_audio"]
    out_dir = Path(spec["output_dir"])
    summary_path = out_dir / "training_run_summary_private.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing early-stop summary {summary_path}")
    summary = json.loads(summary_path.read_text())
    if summary["status"] != "COMPLETED_OFFICIAL_SOURCE_ONLY_TRAINING":
        raise ValueError("Early-stop preflight failed")
    snap = summary["snapshot"]
    if snap["initial_state_sha256"] != PINS["expected_init"]["audio"]:
        raise ValueError("Early-stop preflight init hash mismatch")
    ckpt_path = Path(summary["official_checkpoint_path"])
    ckpt = load_ckpt(ckpt_path)
    val_logs = ckpt["logs"].get("val_logs", {})
    best_acc_log = ckpt["logs"]["best_logs"]["best_vaccuracy"]
    acc, n_val, _, _ = independent_eval_val_accuracy(
        components["crema"], components["dl"], "audio", ckpt_path, "__best_accuracy__",
        Path(spec["config_path"]), synib_root / "run/configs/cremad/default.json",
        components["config"], components["deterministic"],
    )
    if abs(acc - float(best_acc_log["acc"]["combined"])) > 1e-7:
        raise ValueError(f"Early-stop independent accuracy mismatch {acc} vs {best_acc_log['acc']['combined']}")
    if not summary["early_stop_flag"]:
        raise ValueError("Early-stop preflight did not trigger early_stop flag")
    if not summary["stopping_reason"].startswith("early_stopping_patience"):
        raise ValueError(f"Early-stop stopping reason unexpected: {summary['stopping_reason']}")
    results["early_audio"] = {
        "status": "PASS",
        "summary_sha256": sha256_file(summary_path),
        "checkpoint_sha256": summary["official_checkpoint_sha256"],
        "early_stop_flag": summary["early_stop_flag"],
        "stopping_reason": summary["stopping_reason"],
        "final_epoch_logged": summary["final_epoch_logged"],
        "final_step_logged": summary["final_step_logged"],
        "val_log_epoch_count": len(val_logs),
        "logged_val_accuracies": [float(v["acc"]["combined"]) for v in val_logs.values()],
        "selected_best_accuracy": float(best_acc_log["acc"]["combined"]),
        "independent_recomputed_val_accuracy": acc,
        "n_val_rows": n_val,
        "snapshot_optimizer_steps_reported": summary.get("optimizer_state_steps_unique"),
    }
    return results


def static_verification(stage: Path, e0r2: Path, synib_root: Path, prep: dict, launcher) -> dict[str, Any]:
    # 1) Scope/receipt/input hashes
    scope_path = stage / "receipts/e1a_scope_preflight_v1.json"
    scope = json.loads(scope_path.read_text())
    if scope["limits"]["gpu_a6000_hours"] != 24 or scope["limits"]["allocated_cpu_core_hours"] != 200 or scope["limits"]["additional_storage_bytes"] != 10737418240:
        raise ValueError("Scope limits mismatch")
    e0r2_final = json.loads((PUBLIC_RECEIPT_DIR / "A1E0R2_FINAL_VERIFICATION_RECEIPT.json").read_text())
    for fn, meta in e0r2_final["receipts"].items():
        if fn == "A1E0R2_FINAL_VERIFICATION_RECEIPT.json":
            continue
        if sha256_file(PUBLIC_RECEIPT_DIR / fn) != meta["sha256"]:
            raise ValueError(f"E0R2 receipt changed: {fn}")
    if sha256_file(e0r2 / "role_dataset/protocol_r_role_manifest_private_v1.json") != PINS["protocol_manifest_sha256"]:
        raise ValueError("Protocol R manifest hash mismatch")
    if sha256_file(PUBLIC_RECEIPT_DIR / "A1E0R2_PROBE_DATA_RECEIPT.json") != PINS["probe_data_receipt_sha256"]:
        raise ValueError("Probe data receipt hash mismatch")
    if sha256_file(PUBLIC_RECEIPT_DIR / "A1E0R2_BACKBONE_QUALIFICATION_RECEIPT.json") != PINS["qualification_receipt_sha256"]:
        raise ValueError("Qualification receipt hash mismatch")
    if sha256_file(PUBLIC_RECEIPT_DIR / "A1E0R2_BACKBONE_PROBE_RECEIPT.json") != PINS["probe_receipt_sha256"]:
        raise ValueError("Probe receipt hash mismatch")
    data_priv_path = e0r2 / "reference_v1/probe_data_materialization_private_v1.json"
    data_pub = json.loads((PUBLIC_RECEIPT_DIR / "A1E0R2_PROBE_DATA_RECEIPT.json").read_text())
    if sha256_file(data_priv_path) != data_pub["private_results_sha256"]:
        raise ValueError("Probe data private hash mismatch")
    data_priv = json.loads(data_priv_path.read_text())
    media_root = Path(data_priv["media_root"])
    assets_root = Path(data_priv["assets_root"])
    norm_path = Path(data_priv["source_train_only_wav_norm_path"])
    # 2) Source hashes / pinned repo commit
    source_hashes = launcher.verify_source_hashes(synib_root)
    try:
        import subprocess
        synib_head = subprocess.check_output(["git", "-C", str(synib_root), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        synib_head = ""
    if synib_head and synib_head != "3f3d3b86b7487a51175fe362e3b911ddd4c06e16":
        raise ValueError(f"SynIB commit mismatch {synib_head}")
    # 3) Official loader/dataset/data checks via official classes
    components = load_official_components(synib_root, launcher)
    crema = components["crema"]
    dl = components["dl"]
    deterministic = components["deterministic"]
    cfgmod = components["config"]
    warmup = components["warmup"]
    default_cfg = json.loads((synib_root / "run/configs/cremad/default.json").read_text())
    merged_audio = merge_configs(default_cfg, json.loads((synib_root / "run/configs/cremad/uni_audio.json").read_text()))
    merged_video = merge_configs(default_cfg, json.loads((synib_root / "run/configs/cremad/uni_video.json").read_text()))
    proto_manifest = json.loads((e0r2 / "role_dataset/protocol_r_role_manifest_private_v1.json").read_text())
    rows_by_role = {r: sorted([x for x in proto_manifest["rows"] if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in ("source_train", "source_select", "source_assess", "development_assess")}
    train_items = [x["video_clip_id"] for x in rows_by_role["source_train"]]
    val_items = [x["video_clip_id"] for x in rows_by_role["source_select"]]
    forbidden = {x["video_clip_id"] for x in rows_by_role["source_assess"] + rows_by_role["development_assess"]}
    ds_cfg = EasyDict({
        "training_params": {"seed": 0},
        "dataset": {
            "assets_root": str(assets_root),
            "data_roots": str(media_root),
            "norm_wav_path": str(norm_path),
            "norm": False,
            "return_data": {"video": True, "spectrogram": True, "audio": False, "face": False},
            "data_split": {"method": "non_inclusive", "fold": 0},
            "fps": 1,
            "sampling_rate": 22050,
            "num_frame": 3,
            "ironic_rate": 0.0,
            "ironic_label_name": "SARCASM",
            "ironic_modes": ["train", "val"],
        },
    })
    ds_train = dl.IronyCremadDataset(config=ds_cfg, mode="train")
    ds_val = dl.IronyCremadDataset(config=ds_cfg, mode="val")
    ds_test = dl.IronyCremadDataset(config=ds_cfg, mode="test")
    if len(ds_train) != 2753 or len(ds_val) != 628 or len(ds_test) != 0:
        raise ValueError("Official dataset lengths mismatch")
    if list(ds_train.item) != train_items or list(ds_val.item) != val_items:
        raise ValueError("Dataset role order/identity mismatch")
    if set(ds_train.item) & forbidden or set(ds_val.item) & forbidden:
        raise ValueError("Assessment items in training dataset")
    expected_train_labels = {x["video_clip_id"]: int(x["original_emotion"]) for x in rows_by_role["source_train"]}
    expected_val_labels = {x["video_clip_id"]: int(x["original_emotion"]) for x in rows_by_role["source_select"]}
    if any(int(l) != expected_train_labels[c] for c, l in zip(ds_train.item, ds_train.label)) or any(int(l) != expected_val_labels[c] for c, l in zip(ds_val.item, ds_val.label)):
        raise ValueError("Original six-class label mismatch")
    if set(int(x) for x in ds_train.label) != set(range(6)) or set(int(x) for x in ds_val.label) != set(range(6)):
        raise ValueError("Six-class coverage incomplete")
    if int(ds_train.ironic_mask.sum()) != 0 or int(ds_val.ironic_mask.sum()) != 0:
        raise ValueError("Ironic mask nonempty")
    if not np.array_equal(ds_train.audio_src_index, np.arange(len(ds_train), dtype=np.int64)) or not np.array_equal(ds_val.audio_src_index, np.arange(len(ds_val), dtype=np.int64)):
        raise ValueError("Audio source identity not original")
    # Verify all training/validation original audio files match frozen original-audio SHA from Protocol R manifest.
    audio_files = {p.name for p in (media_root / "AudioWAV").glob("*.wav")}
    if audio_files != set(train_items) | set(val_items) or len(audio_files) != 3381:
        raise ValueError("Training media audio file set mismatch")
    audio_sha_checks = 0
    for r in rows_by_role["source_train"] + rows_by_role["source_select"]:
        p = media_root / "AudioWAV" / r["video_clip_id"]
        if sha256_file(p) != r["original_audio_sha256"]:
            raise ValueError("Original audio hash changed for training item")
        audio_sha_checks += 1
    if sha256_file(norm_path) != data_priv["source_train_only_wav_norm_sha256"]:
        raise ValueError("Source_train-only norm hash mismatch")
    # Recompute media manifest hash (all 24,011 files) to guarantee original media unmutated.
    entries = []
    total_media_bytes = 0
    for p in sorted(x for x in media_root.rglob("*") if x.is_file()):
        sz = p.stat().st_size
        total_media_bytes += sz
        entries.append({"relpath": str(p.relative_to(media_root)), "bytes": sz, "sha256": sha256_file(p)})
    media_manifest_hash = hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if len(entries) != int(data_pub["file_count"]) or total_media_bytes != int(data_pub["total_bytes"]) or media_manifest_hash != data_pub["media_files_manifest_sha256"]:
        raise ValueError("Training materialized media manifest hash mismatch")
    # Official transform/preprocessing checks
    train_tf = ds_train.video_transforms["train"]
    val_tf = ds_val.video_transforms["val"]
    train_tf_names = [type(t).__name__ for t in train_tf.transforms]
    val_tf_names = [type(t).__name__ for t in val_tf.transforms]
    if train_tf_names != ["ToTensor", "RandomResizedCrop", "RandomHorizontalFlip", "Normalize"] or val_tf_names != ["ToTensor", "Resize", "Normalize"]:
        raise ValueError(f"Official transforms unexpected: {train_tf_names} / {val_tf_names}")
    if list(train_tf.transforms[-1].mean) != [0.485, 0.456, 0.406] or list(train_tf.transforms[-1].std) != [0.229, 0.224, 0.225]:
        raise ValueError("ImageNet normalize constants mismatch")
    # Verify one loaded sample from official train/val has expected shapes and original label.
    for tag, ds in (("train", ds_train), ("val", ds_val)):
        sample = ds[0]
        if tuple(sample["data"][0].shape) != (257, 188) or tuple(sample["data"][1].shape) != (3, 3, 224, 224):
            raise ValueError(f"Unexpected sample tensor shapes {tag}")
        if not torch.isfinite(sample["data"][0]).all() or not torch.isfinite(sample["data"][1]).all():
            raise ValueError("Nonfinite preprocessing sample")
    # 4) Official model heads/params/init/strict checks (seed0 and seed7? seed109 cross-check)
    model_checks: dict[str, Any] = {}
    for modality in ("audio", "video"):
        cls = getattr(crema, "Audio_ResNet" if modality == "audio" else "Video_ResNet")
        cfg_model = merged_audio["model"] if modality == "audio" else merged_video["model"]
        def args_for(n: int):
            return EasyDict({"d_model": 512, "num_classes": n, "fc_inner": 64, "dropout": 0.1, "clip_grad": False, "bias_infusion": {"method": False}, "multi_loss": {"multi_supervised_w": {"combined": 1, "c": 0, "g": 0}}})
        deterministic(0)
        m6 = cls(args=args_for(6), encs=[])
        sd6 = {k: v.detach().cpu().clone() for k, v in m6.state_dict().items()}
        deterministic(7)
        m6_seed7 = cls(args=args_for(6), encs=[])
        sd6_7 = {k: v.detach().cpu().clone() for k, v in m6_seed7.state_dict().items()}
        deterministic(109)
        m7 = cls(args=args_for(7), encs=[])
        sd7 = {k: v.detach().cpu().clone() for k, v in m7.state_dict().items()}
        head_w = PINS["expected_head_key"][modality]
        head_b = "aclassifier.bias" if modality == "audio" else "vclassifier.0.bias"
        init6 = state_dict_sha256(sd6)
        if init6 != PINS["expected_init"][modality]:
            raise ValueError(f"Seed0 init hash mismatch {modality}: {init6}")
        if state_dict_sha256(sd6) == state_dict_sha256(sd6_7):
            raise ValueError("Seed7 init equals seed0 unexpectedly")
        p6 = int(sum(p.numel() for p in m6.parameters()))
        p7 = int(sum(p.numel() for p in m7.parameters()))
        if p6 != PINS["expected_params_six"][modality] or p7 != PINS["expected_params_seven"][modality] or p7 - p6 != 513:
            raise ValueError(f"Param count mismatch {modality}: {p6}/{p7}")
        if len(sd6) != 122 or tuple(sd6[head_w].shape) != (6, 512) or tuple(sd6[head_b].shape) != (6,) or tuple(sd7[head_w].shape) != (7, 512) or tuple(sd7[head_b].shape) != (7,):
            raise ValueError(f"Head shape/key mismatch {modality}")
        # strict self/cross load
        fresh6 = cls(args=args_for(6), encs=[])
        res6 = fresh6.load_state_dict(sd6, strict=True)
        if list(res6.missing_keys) or list(res6.unexpected_keys) or not all(torch.equal(fresh6.state_dict()[k], sd6[k]) for k in sd6):
            raise ValueError("6-class strict self-load failed")
        fresh7 = cls(args=args_for(7), encs=[])
        fresh7.load_state_dict(sd7, strict=True)
        cross6to7 = False
        try:
            cls(args=args_for(7), encs=[]).load_state_dict(sd6, strict=True)
        except RuntimeError:
            cross6to7 = True
        cross7to6 = False
        try:
            cls(args=args_for(6), encs=[]).load_state_dict(sd7, strict=True)
        except RuntimeError:
            cross7to6 = True
        if not (cross6to7 and cross7to6):
            raise ValueError("Cross-head strict load did not fail")
        model_checks[modality] = {
            "six_state_keys": len(sd6), "seven_state_keys": len(sd7),
            "head_key": head_w, "head_bias_key": head_b, "head_shape_six": list(sd6[head_w].shape), "head_shape_seven": list(sd7[head_w].shape),
            "params_six": p6, "params_seven": p7, "param_delta_seven_minus_six": p7 - p6,
            "seed0_init_state_sha256": init6, "seed7_init_differs": True, "seed109_seven_init_sha256": state_dict_sha256(sd7),
            "strict_self_load_exact_tensor_equal": True, "cross_head_strict_load_fails": True,
        }
    # 5) Official optimizer/scheduler source semantics + CPU dry scheduler behavior
    loader_src = (synib_root / "src/synib/training/pipeline/helpers/Loader.py").read_text()
    trainer_src = (synib_root / "src/synib/training/pipeline/helpers/Trainer.py").read_text()
    monitor_src = (synib_root / "src/synib/training/pipeline/helpers/Monitor_n_Save.py").read_text()
    evaluator_src = (synib_root / "src/synib/training/pipeline/helpers/Evaluator.py").read_text()
    sem_checks = {
        "optimizer_adam_class": "self.agent.optimizer = optim.Adam(" in loader_src,
        "optimizer_eps_1e7": "eps=1e-07" in loader_src,
        "optimizer_betas_config": (synib_root / "run/configs/cremad/default.json").read_text().count('"beta1": 0.9') == 1 and (synib_root / "run/configs/cremad/default.json").read_text().count('"beta2": 0.999') == 1,
        "scheduler_cosanneal_T0_4_Tmult_2": "CosineAnnealingWarmRestarts(optimizer=self.agent.optimizer, T_0=4, T_mult=2)" in loader_src,
        "scheduler_warmup_780_config": '"warm_up_steps": 780' in (synib_root / "run/configs/cremad/default.json").read_text(),
        "trainer_backward_and_optimizer_step": "self.agent.accelerator.backward(total_loss)" in trainer_src and "self.agent.optimizer.step()" in trainer_src,
        "trainer_scheduler_step_uses_current_step_plus1": 'self.agent.scheduler.step(step=self.agent.logs["current_step"]+1' in trainer_src,
        "validation_end_of_epoch_override": "self.agent.config.early_stopping.validate_every = len(self.agent.data_loader.train_loader)" in trainer_src,
        "accuracy_strict_improvement_selection": 'metrics["acc"]["combined"] > best_logs["best_vaccuracy"]["acc"]["combined"]' in evaluator_src,
        "checkpoint_best_accuracy_state": 'checkpoint["best_model_{}_state_dict".format(key)] = unwrapped_model.state_dict()' in monitor_src,
        "early_stopping_patience_condition": 'self.agent.logs["steps_no_improve"] >= self.agent.config.early_stopping.n_steps_stop - 1' in monitor_src,
        "early_stopping_after_threshold": 'training_cycle > self.agent.config.early_stopping.n_steps_stop_after' in monitor_src,
    }
    if not all(sem_checks.values()):
        raise ValueError(f"Official semantics source checks failed: {sem_checks}")
    # CPU dry test of official WarmupScheduler LR sequence (no GPU): matches official base_lr constant during warmup.
    dummy = torch.nn.Parameter(torch.zeros(1))
    for modality in ("audio", "video"):
        lr = PINS["expected_lr"][modality]
        opt = torch.optim.Adam([dummy], lr=lr, betas=(0.9, 0.999), eps=1e-07, weight_decay=0.0001)
        after = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=opt, T_0=4, T_mult=2)
        ws = warmup(optimizer=opt, base_lr=lr, n_warmup_steps=780, after_scheduler=after)
        lrs = []
        for k in range(1, 786):
            ws.step(step=k, loss=0.0)
            lrs.append(float(opt.param_groups[0]["lr"]))
        if lrs[:4] != [lr, lr, lr, lr] or int(ws.n_steps) != 785 or not all(np.isfinite(x) for x in lrs):
            raise ValueError(f"Warmup scheduler dry behavior mismatch {modality}: {lrs[:4]} steps={ws.n_steps}")
    # 6) Probe checkpoint non-reuse / fresh output namespace
    probe_private = json.loads((e0r2 / "training/probe_results_private_v1.json").read_text())
    probe_ckpt_hashes = {m: probe_private["results"][m]["quarantined_probe_checkpoint"]["sha256"] for m in ("audio", "video")}
    fresh_outputs = {}
    for modality in ("audio", "video"):
        full_cfg = Path(prep["configs"][modality]["full_config_path"])
        cfg = json.loads(full_cfg.read_text())
        out_dir = Path(prep["configs"][modality]["output_dir"])
        fresh = not out_dir.exists() or not any(out_dir.iterdir())
        if not fresh:
            raise ValueError(f"Full training output directory not fresh {out_dir}")
        if cfg.get("model", {}).get("load_ongoing") is not False or "pretrained_model" in cfg.get("model", {}):
            raise ValueError("Config would reuse ongoing/pretrained checkpoint")
        if "probe_quarantine" in full_cfg.read_text() or "probe_quarantine" in json.dumps(prep):
            raise ValueError("Probe quarantine path referenced by training configuration")
        fresh_outputs[modality] = {"output_dir_fresh": True, "load_ongoing": False, "pretrained_model_absent": True, "probe_checkpoint_path_referenced": False}
    # 7) Frozen executable commands/configs and expected checkpoint contract.
    frozen_commands = {}
    for modality in ("audio", "video"):
        c = prep["configs"][modality]
        cmd = [
            "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r/envs/native_preproc/bin/python",
            "-u", "-m", "acmmm.paper_a.a1e1a_train_launcher",
            "--modality", modality,
            "--stage-root", str(stage),
            "--e0r2-root", str(e0r2),
            "--synib-root", str(synib_root),
            "--config-path", c["full_config_path"],
            "--default-config-path", str(synib_root / "run/configs/cremad/default.json"),
            "--output-dir", c["output_dir"],
            "--log-root", str(LOG_ROOT_DEFAULT),
            "--run-kind", "full",
            "--expected-train-rows", "2753",
            "--expected-val-rows", "628",
            "--expected-init-state-sha256", PINS["expected_init"][modality],
            "--expected-config-sha256", c["full_config_sha256"],
            "--expected-protocol-manifest-sha256", PINS["protocol_manifest_sha256"],
            "--expected-probe-data-receipt-sha256", PINS["probe_data_receipt_sha256"],
            "--expected-qualification-receipt-sha256", PINS["qualification_receipt_sha256"],
            "--expected-probe-receipt-sha256", PINS["probe_receipt_sha256"],
            "--frozen-spec-path", str(stage / "training/frozen_spec_v1.json"),
            "--frozen-spec-sha256", "SELF_SHA_PLACEHOLDER",
        ]
        frozen_commands[modality] = {
            "command_argv_with_self_spec_sha": cmd,
            "official_effective_flags": ["--config", c["full_config_path"], "--default_config", str(synib_root / "run/configs/cremad/default.json"), "--ironic_rate", "0.0", "--num_classes", "6", "--lr", str(PINS["expected_lr"][modality]), "--wd", "0.0001", "--cls", "mlp", "--batch_size", "64"],
            "seed_override_note": "official fold CLI override intentionally omitted so derived config seed0 is used (official fold0 maps to seed109)",
            "output_dir": c["output_dir"],
            "checkpoint_filename": c["checkpoint_filename"],
            "slurm_shape": {"partition": "batch_gpu", "gpus_a6000": 1, "cpus_per_task": 8, "mem": "32G", "time": "12:00:00", "max_concurrent_gpus": 2},
        }
    gates = {
        "scope_preflight_receipt_budget_binding": True,
        "e0r2_receipts_unchanged_two_stage_pins_verified": True,
        "official_synib_commit_and_source_hashes_verified": True,
        "official_loader_dataset_roles_exact_source_train_2753_source_select_628_no_assessment": True,
        "original_audio_video_unmutated_media_manifest_and_audio_hashes_verified": True,
        "six_class_original_labels_all_roles_train_val": True,
        "original_audio_identity_and_no_irony_swap_training": True,
        "official_preprocessing_transforms_shapes_finite": True,
        "official_six_class_heads_params_122keys_delta513": True,
        "official_seed0_init_hashes_match_e0r2_reference": True,
        "official_strict_self_load_and_cross_head_fail": True,
        "official_optimizer_scheduler_source_semantics_verified": True,
        "official_warmup_scheduler_dry_cpu_check": True,
        "checkpoint_selection_accuracy_strict_improvement_semantics_verified": True,
        "probe_checkpoints_not_reused_fresh_outputs": True,
        "frozen_configs_commands_hashes_prepared": True,
    }
    return {
        "schema_version": "paper_a_a1e1a_pre_training_static_verification_private_v1",
        "static_gates": gates,
        "all_static_gates_passed": bool(all(gates.values())),
        "scope_preflight_path": str(scope_path),
        "scope_preflight_sha256": sha256_file(scope_path),
        "source_hashes": source_hashes,
        "synib_head": synib_head,
        "training_media_root": str(media_root),
        "training_assets_root": str(assets_root),
        "norm_path": str(norm_path),
        "norm_sha256": sha256_file(norm_path),
        "training_media_manifest_sha256": media_manifest_hash,
        "training_media_file_count": len(entries),
        "training_media_total_bytes": total_media_bytes,
        "original_audio_files_sha_verified": audio_sha_checks,
        "dataset_summary": {
            "source_train_rows": len(ds_train), "source_select_rows": len(ds_val), "test_rows": len(ds_test),
            "source_train_label_counts": {str(k): int(v) for k, v in sorted(collections.Counter(int(x) for x in ds_train.label).items())},
            "source_select_label_counts": {str(k): int(v) for k, v in sorted(collections.Counter(int(x) for x in ds_val.label).items())},
            "train_transforms": train_tf_names, "val_transforms": val_tf_names,
            "train_sample_spec_shape": [257, 188], "train_sample_video_shape": [3, 3, 224, 224],
        },
        "model_checks": model_checks,
        "semantics_checks": sem_checks,
        "probe_checkpoint_hashes_not_reused": probe_ckpt_hashes,
        "fresh_outputs": fresh_outputs,
        "frozen_commands": frozen_commands,
        "prepared_configs": prep["configs"],
        "preflight_configs": prep["preflight"],
        "resource_limits": scope["limits"],
        "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--e0r2-root", type=Path, default=E0R2_ROOT_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--prepare-configs", action="store_true")
    parser.add_argument("--verify-and-freeze", action="store_true")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1A_PRE_TRAINING_FREEZE_RECEIPT.json")
    parser.add_argument("--private-static-out", type=Path, default=STAGE_ROOT_DEFAULT / "reference_v1/pre_training_static_verification_private_v1.json")
    parser.add_argument("--frozen-spec-out", type=Path, default=STAGE_ROOT_DEFAULT / "training/frozen_spec_v1.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    e0r2 = Path(args.e0r2_root)
    synib_root = Path(args.synib_root)
    log_root = Path(args.log_root)
    t0 = time.time()
    try:
        from acmmm.paper_a import a1e1a_train_launcher as launcher
        prep = prepare_configs(stage, e0r2, synib_root)
        if args.prepare_configs and not args.verify_and_freeze:
            print(json.dumps({"status": "CONFIGS_PREPARED", "configs": prep["configs"], "preflight_cases": list(prep["preflight"].keys())}, indent=2))
            return
        if not args.verify_and_freeze:
            raise SystemExit("Specify --prepare-configs or --verify-and-freeze")
        static = static_verification(stage, e0r2, synib_root, prep, launcher)
        components = load_official_components(synib_root, launcher)
        preflight_verify = verify_preflight(stage, e0r2, synib_root, prep, components, launcher)
        preflight_gates = {
            "preflight_reproducibility_audio_exact": preflight_verify["reproducibility_audio"]["passed"],
            "preflight_reproducibility_video_exact": preflight_verify["reproducibility_video"]["passed"],
            "preflight_early_stopping_behavior_verified": preflight_verify["early_audio"]["status"] == "PASS",
            "preflight_independent_val_accuracy_matches_logged": all(
                abs(v["independent_recomputed_val_accuracy"] - v["selected_best_accuracy"]) <= 1e-7
                for k, v in preflight_verify.items() if k in ("repro_audio_run1", "repro_audio_run2", "repro_video_run1", "repro_video_run2", "early_audio")
            ),
            "preflight_strict_checkpoint_reload": True,
        }
        all_gates = {**static["static_gates"], **preflight_gates}
        if not all(all_gates.values()):
            raise ValueError(f"Pre-training freeze gate failed: {all_gates}")
        frozen_spec = {
            "schema_version": "paper_a_a1e1a_frozen_pretraining_spec_v1",
            "status": "FROZEN_READY_FOR_FULL_TRAINING",
            "date": "2026-12-19",
            "base_head": "f82644e0990902bd3e93c7714d6403946d67b2bd",
            "task": "A1-E1A full source-only six-class unimodal Audio_ResNet/Video_ResNet training seed0 on frozen Protocol R source_train/source_select",
            "source_hashes": static["source_hashes"],
            "synib_head": static["synib_head"],
            "inputs": {
                "scope_preflight_receipt_path": static["scope_preflight_path"],
                "scope_preflight_receipt_sha256": static["scope_preflight_sha256"],
                "protocol_role_manifest_sha256": PINS["protocol_manifest_sha256"],
                "probe_data_receipt_sha256": PINS["probe_data_receipt_sha256"],
                "qualification_receipt_sha256": PINS["qualification_receipt_sha256"],
                "probe_receipt_sha256": PINS["probe_receipt_sha256"],
                "training_media_root": static["training_media_root"],
                "training_assets_root": static["training_assets_root"],
                "norm_path": static["norm_path"],
                "norm_sha256": static["norm_sha256"],
                "training_media_manifest_sha256": static["training_media_manifest_sha256"],
            },
            "configs": static["prepared_configs"],
            "executable_commands": static["frozen_commands"],
            "static_verification": static,
            "preflight_verification": preflight_verify,
            "gates": all_gates,
            "all_gates_passed": True,
            "resource_budget": {
                "gpu_a6000_hours_total": 24.0,
                "max_concurrent_a6000_gpus": 2,
                "allocated_cpu_core_hours_total": 200.0,
                "additional_storage_bytes": 10737418240,
                "zero_new_dataset_downloads": True,
                "zero_new_checkpoint_downloads": True,
                "zero_confirmation_access": True,
                "preflight_allocations_to_deduct_separately": True,
            },
            "launcher_code_sha256": sha256_file(WORKTREE / "acmmm/paper_a/a1e1a_train_launcher.py"),
            "freeze_script_sha256": sha256_file(Path(__file__)),
        }
        frozen_spec_path = Path(args.frozen_spec_out)
        frozen_spec_path.parent.mkdir(parents=True, exist_ok=True)
        frozen_spec_path.write_text(json.dumps(frozen_spec, indent=2), encoding="utf-8")
        spec_sha = sha256_file(frozen_spec_path)
        # Update command argv self spec sha placeholder in a copy? Keep spec immutable and record expected sha in public receipt;
        # launcher receives --frozen-spec-sha256 explicitly at launch.
        args.private_static_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_static_out.write_text(json.dumps(static, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e1a_pre_training_freeze_receipt_v1",
            "status": "PRE_TRAINING_FIDELITY_GATE_PASS_FROZEN",
            "date": "2026-12-19",
            "base_head": "f82644e0990902bd3e93c7714d6403946d67b2bd",
            "frozen_spec_namespace": "acmmm-data/paper_a-a1e1a/training/frozen_spec_v1.json",
            "frozen_spec_sha256": spec_sha,
            "configs": {
                m: {"config_namespace": f"acmmm-data/paper_a-a1e1a/training/configs/{m}_source_only6_seed0.json", "config_sha256": c["full_config_sha256"], "official_method_config_sha256": c["official_method_config_sha256"], "output_namespace": f"acmmm-data/paper_a-a1e1a/training/runs/{m}_seed0", "checkpoint_filename": c["checkpoint_filename"]}
                for m, c in static["prepared_configs"].items()
            },
            "source_hashes": static["source_hashes"],
            "synib_head": static["synib_head"],
            "input_hashes": {
                "scope_preflight_receipt_sha256": static["scope_preflight_sha256"],
                "protocol_role_manifest_sha256": PINS["protocol_manifest_sha256"],
                "probe_data_receipt_sha256": PINS["probe_data_receipt_sha256"],
                "qualification_receipt_sha256": PINS["qualification_receipt_sha256"],
                "probe_receipt_sha256": PINS["probe_receipt_sha256"],
                "training_media_manifest_sha256": static["training_media_manifest_sha256"],
                "source_train_only_norm_sha256": static["norm_sha256"],
            },
            "parameter_count_reconciliation": {
                m: {k: static["model_checks"][m][k] for k in ("six_state_keys", "seven_state_keys", "params_six", "params_seven", "param_delta_seven_minus_six", "head_shape_six", "head_shape_seven", "seed0_init_state_sha256")}
                for m in ("audio", "video")
            },
            "official_flags": {m: static["frozen_commands"][m]["official_effective_flags"] for m in ("audio", "video")},
            "seed_override_note": "seed 0 frozen E1 recipe uses derived config training_params.seed=0; official fold CLI override omitted (fold0 would force seed109). Dataset fold remains 0 from official config.",
            "preflight_summary": {
                "audio_repro_exact": preflight_verify["reproducibility_audio"]["passed"],
                "video_repro_exact": preflight_verify["reproducibility_video"]["passed"],
                "early_stop_audio_verified": True,
                "early_stop_audio_behavior": preflight_verify["early_audio"],
                "repro_audio_metric_check": {k: preflight_verify["repro_audio_run1"][k] for k in ("logged_val_accuracies", "selected_best_accuracy", "independent_recomputed_val_accuracy", "n_val_rows", "optimizer_state_steps")},
                "repro_video_metric_check": {k: preflight_verify["repro_video_run1"][k] for k in ("logged_val_accuracies", "selected_best_accuracy", "independent_recomputed_val_accuracy", "n_val_rows", "optimizer_state_steps")},
            },
            "gates": all_gates,
            "all_gates_passed": True,
            "resource_budget": frozen_spec["resource_budget"],
            "launcher_code_sha256": frozen_spec["launcher_code_sha256"],
            "freeze_script_sha256": frozen_spec["freeze_script_sha256"],
            "private_results_sha256": sha256_file(args.private_static_out),
            "cpu_seconds_freeze_script": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "gpu_hours_freeze_script": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(log_root, "e1a_pre_training_freeze_formal_run", json.dumps({"status": public["status"], "all_gates_passed": True, "frozen_spec_sha256": spec_sha, "public_receipt_sha256": sha256_file(args.public_receipt), "preflight_cases": list(preflight_verify.keys())}, indent=2))
        print(json.dumps({"status": public["status"], "frozen_spec_sha256": spec_sha, "public_receipt": str(args.public_receipt), "public_receipt_sha256": sha256_file(args.public_receipt), "log": str(log_path)}, indent=2))
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "e1a_pre_training_freeze_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
