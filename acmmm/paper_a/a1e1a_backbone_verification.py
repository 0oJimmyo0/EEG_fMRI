"""A1-E1A post-training technical verification for full official unimodal runs.

Verifies full audio/video checkpoints against the frozen pre-training spec,
strict six-class loading and actual tensor values, source-only role isolation,
official optimizer/scheduler state/semantics, validation accuracy aggregation
and checkpoint-selection behavior, reproducibility evidence, and reports
source_select representation-quality diagnostics only (accuracy, macro-F1,
balanced accuracy, per-class support). No assessment metrics are computed.
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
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

EXPECTED_INIT = {
    "audio": "8e041708107b73c1690c858d03a56f41877bb9461914a7d4ef3997bd320320ad",
    "video": "f322c8d784a41583e87cee0580ecb1116d0bdc5c6358b4cc070de4ea71e4fa1a",
}
EXPECTED_PARAMS = {"audio": 11173318, "video": 11179590}
EXPECTED_LR = {"audio": 0.001, "video": 0.0001}
EXPECTED_HEAD = {"audio": "aclassifier.weight", "video": "vclassifier.0.weight"}
EXPECTED_CLASS = {"audio": "Audio_ResNet", "video": "Video_ResNet"}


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


def merge_configs(default: dict, method: dict) -> dict:
    out = copy.deepcopy(default)
    for k, v in method.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = merge_configs(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_official(synib_root: Path, launcher, freeze):
    return freeze.load_official_components(synib_root, launcher)


def evaluate_val(crema, dl, modality: str, state_dict: dict, config_path: Path, default_config_path: Path, expected_val_items: list[str], expected_labels: dict[str, int]):
    cfg_method = json.loads(config_path.read_text())
    cfg_default = json.loads(default_config_path.read_text())
    cfg_dict = merge_configs(cfg_default, cfg_method)
    cfg = EasyDict(copy.deepcopy(cfg_dict))
    cfg.training_params.seed = 0
    cfg.training_params.batch_size = 64
    cfg.dataset.ironic_rate = 0.0
    cfg.dataset.ironic_modes = ["train", "val"]
    ds_val = dl.IronyCremadDataset(config=cfg, mode="val")
    if list(ds_val.item) != expected_val_items or len(ds_val) != 628:
        raise ValueError("Official val dataset identity/order mismatch")
    if any(int(l) != expected_labels[c] for c, l in zip(ds_val.item, ds_val.label)):
        raise ValueError("Val original label mismatch")
    if set(int(x) for x in ds_val.label) != set(range(6)):
        raise ValueError("Val six-class coverage mismatch")
    args = EasyDict(copy.deepcopy(cfg.model.args))
    args.num_classes = 6
    args.cls_type = "mlp"
    model_cls = getattr(crema, cfg.model.model_class)
    model = model_cls(args=args, encs=[])
    res = model.load_state_dict(state_dict, strict=True)
    if list(res.missing_keys) or list(res.unexpected_keys):
        raise ValueError("Strict eval load failed")
    model.eval()
    # Official loader uses batch size test_batch_size=32 and num_workers=8; eval deterministic protocol uses val transform.
    loader = torch.utils.data.DataLoader(ds_val, batch_size=int(cfg.training_params.test_batch_size), shuffle=False, num_workers=0, collate_fn=dl.collate_fn_padd)
    passes = []
    for _ in range(2):
        logits_list = []
        labels_list = []
        with torch.no_grad():
            for served in loader:
                out = model(served["data"], label=served["label"], current_epoch=0)
                logits_list.append(out["preds"]["combined"].detach().cpu())
                labels_list.append(served["label"].detach().cpu())
        logits = torch.cat(logits_list, dim=0)
        labels = torch.cat(labels_list, dim=0)
        passes.append((logits, labels))
    logits1, labels1 = passes[0]
    logits2, labels2 = passes[1]
    if not (torch.equal(logits1, logits2) and torch.equal(labels1, labels2)):
        raise ValueError("Repeated validation forward not bitwise deterministic")
    if not bool(torch.isfinite(logits1).all().item()):
        raise ValueError("Nonfinite validation logits")
    pred = logits1.argmax(dim=1).numpy()
    y = labels1.numpy()
    n = int(y.size)
    acc = float((pred == y).mean())
    labels_all = list(range(6))
    support = {int(c): int((y == c).sum()) for c in labels_all}
    recall = {int(c): float(((pred == c) & (y == c)).sum() / support[c]) if support[c] > 0 else 0.0 for c in labels_all}
    precision = {int(c): float(((pred == c) & (y == c)).sum() / max(1, int((pred == c).sum()))) if int((pred == c).sum()) > 0 else 0.0 for c in labels_all}
    f1_per_class = {int(c): float(2 * precision[c] * recall[c] / (precision[c] + recall[c])) if (precision[c] + recall[c]) > 0 else 0.0 for c in labels_all}
    macro_f1 = float(np.mean([f1_per_class[c] for c in labels_all]))
    balanced_acc = float(np.mean([recall[c] for c in labels_all if support[c] > 0])) if any(support[c] > 0 for c in labels_all) else 0.0
    # Cross-check with sklearn independently.
    from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score
    sk_acc = float(accuracy_score(y, pred))
    sk_f1 = float(f1_score(y, pred, labels=labels_all, average="macro", zero_division=0))
    sk_bacc = float(balanced_accuracy_score(y, pred))
    if abs(sk_acc - acc) > 1e-12 or abs(sk_f1 - macro_f1) > 1e-12 or abs(sk_bacc - balanced_acc) > 1e-12:
        raise ValueError("Independent metric recomputation discrepancy")
    return {
        "n_rows": n,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "per_class_support": support,
        "per_class_recall": recall,
        "per_class_precision": precision,
        "per_class_f1": f1_per_class,
        "logits_sha256": hashlib.sha256(np.ascontiguousarray(logits1.to(torch.float32).numpy()).tobytes()).hexdigest(),
        "repeat_bitwise_deterministic": True,
        "sklearn_crosscheck_exact_match": True,
        "no_assessment_metrics_computed": True,
    }


def verify_modality(modality: str, stage: Path, e0r2: Path, synib_root: Path, spec: dict, components: dict, protocol_manifest: dict) -> dict[str, Any]:
    frozen_spec_path = stage / "training/frozen_spec_v1.json"
    spec_sha = sha256_file(frozen_spec_path)
    summary_dir = stage / f"training/runs/{modality}_seed0"
    summary_path = summary_dir / "training_run_summary_private.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing full training summary {summary_path}")
    summary = json.loads(summary_path.read_text())
    if summary["status"] != "COMPLETED_OFFICIAL_SOURCE_ONLY_TRAINING" or summary["run_kind"] != "full":
        raise ValueError("Full training summary status/run_kind mismatch")
    if summary["frozen_spec_sha256"] != spec_sha:
        raise ValueError("Summary frozen_spec_sha256 mismatch")
    if summary["modality"] != modality or summary["seed"] != 0:
        raise ValueError("Summary modality/seed mismatch")
    if summary["probe_checkpoint_reused"] is not False:
        raise ValueError("Probe checkpoint reuse flag not false")
    snap = summary["snapshot"]
    if snap["initial_state_sha256"] != EXPECTED_INIT[modality]:
        raise ValueError("Full initial state hash mismatch")
    if snap["n_parameters"] != EXPECTED_PARAMS[modality] or snap["n_state_keys"] != 122 or snap["head_shape"] != [6, 512]:
        raise ValueError("Parameter/state/head count mismatch")
    if snap["config"]["max_epoch"] != 1500 or snap["config"]["n_steps_stop"] != 100 or snap["config"]["validate_with"] != "accuracy" or snap["config"]["end_of_epoch_check"] is not True:
        raise ValueError("Training early-stopping/selection config mismatch")
    if snap["train_rows"] != 2753 or snap["val_rows"] != 628 or snap["test_rows"] != 0:
        raise ValueError("Role row counts mismatch")
    if snap["train_audio_source_identity"] is not True or snap["val_audio_source_identity"] is not True or snap["train_ironic_mask_zero"] is not True or snap["val_ironic_mask_zero"] is not True:
        raise ValueError("Source-only original audio/irony flags mismatch")
    # Training media root must contain only source_train/source_select clips (no assessment).
    media_root = Path(spec["inputs"]["training_media_root"])
    rows_by_role = {r: [x for x in protocol_manifest["rows"] if x["role"] == r] for r in ("source_train", "source_select", "source_assess", "development_assess")}
    source_items = {x["video_clip_id"] for x in rows_by_role["source_train"] + rows_by_role["source_select"]}
    forbidden_items = {x["video_clip_id"] for x in rows_by_role["source_assess"] + rows_by_role["development_assess"]}
    actual_audio = {p.name for p in (media_root / "AudioWAV").glob("*.wav")}
    if actual_audio != source_items or len(actual_audio) != 3381 or actual_audio & forbidden_items:
        raise ValueError("Training media root contains non-source or missing clips")
    # Checkpoint / selected state artifact checks.
    ckpt_path = Path(summary["official_checkpoint_path"])
    if not ckpt_path.is_file() or str(ckpt_path).find(f"/training/runs/{modality}_seed0/") < 0:
        raise ValueError("Checkpoint path wrong/missing")
    if sha256_file(ckpt_path) != summary["official_checkpoint_sha256"]:
        raise ValueError("Checkpoint file hash mismatch")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    req = ["model_state_dict", "best_model_accuracy_state_dict", "best_model_loss_state_dict", "optimizer_state_dict", "scheduler_state_dict", "logs", "configs"]
    if any(k not in ckpt for k in req):
        raise ValueError(f"Checkpoint missing required keys: {[k for k in req if k not in ckpt]}")
    selected_path = Path(summary["selected_state_dict_path"])
    if not selected_path.is_file() or sha256_file(selected_path) != summary["selected_state_dict_file_sha256"]:
        raise ValueError("Selected state file missing/hash mismatch")
    selected_obj = torch.load(selected_path, map_location="cpu", weights_only=False)
    selected_sd = selected_obj["state_dict"]
    if selected_obj["state_dict_sha256"] != summary["selected_state_dict_sha256"] or selected_obj["source_checkpoint_sha256"] != summary["official_checkpoint_sha256"]:
        raise ValueError("Selected state object hash provenance mismatch")
    if state_dict_sha256(selected_sd) != summary["selected_state_dict_sha256"]:
        raise ValueError("Selected state tensor hash mismatch")
    if state_dict_sha256(ckpt["best_model_accuracy_state_dict"]) != summary["selected_state_dict_sha256"]:
        raise ValueError("Checkpoint best accuracy state differs from selected state")
    if not all(torch.equal(selected_sd[k], ckpt["best_model_accuracy_state_dict"][k]) for k in selected_sd):
        raise ValueError("Selected state tensor values differ from checkpoint best accuracy state")
    if state_dict_sha256(ckpt["model_state_dict"]) != summary["checkpoint_model_state_dict_sha256"]:
        raise ValueError("Checkpoint model_state_dict hash mismatch")
    if summary["selected_state_dict_sha256"] == snap["initial_state_sha256"]:
        raise ValueError("Selected state equals initial state (training did not update? or suspicious)")
    # Verify no probe code file hash collision/reuse.
    probe_priv = json.loads((e0r2 / "training/probe_results_private_v1.json").read_text())
    probe_hashes = {probe_priv["results"][m]["quarantined_probe_checkpoint"]["sha256"] for m in ("audio", "video")}
    if summary["official_checkpoint_sha256"] in probe_hashes or summary["selected_state_dict_sha256"] in probe_hashes:
        raise ValueError("Full checkpoint collides with probe quarantine checkpoint")
    if "probe_quarantine" in str(ckpt_path):
        raise ValueError("Probe quarantine path referenced")
    # Strict load actual tensor values into fresh official Model + model eval & metrics.
    crema = components["crema"]
    dl = components["dl"]
    cfg_method = json.loads(Path(summary["config_path"]).read_text())
    cfg_default = json.loads(Path(summary["default_config_path"]).read_text())
    cfg_dict = merge_configs(cfg_default, cfg_method)
    model_args = EasyDict(copy.deepcopy(cfg_dict["model"]["args"]))
    model_args.num_classes = 6
    model_args.cls_type = "mlp"
    model_cls = getattr(crema, EXPECTED_CLASS[modality])
    fresh = model_cls(args=model_args, encs=[])
    res = fresh.load_state_dict(selected_sd, strict=True)
    if list(res.missing_keys) or list(res.unexpected_keys):
        raise ValueError("Strict official load of selected state failed")
    reloaded_sd = fresh.state_dict()
    if not all(torch.equal(reloaded_sd[k], selected_sd[k]) for k in selected_sd):
        raise ValueError("Reloaded model tensor values differ from selected state")
    if not all(bool(torch.isfinite(selected_sd[k]).all().item()) for k in selected_sd if selected_sd[k].is_floating_point()):
        raise ValueError("Nonfinite selected weights")
    # 7-class cross-load must fail.
    args7 = EasyDict(copy.deepcopy(cfg_dict["model"]["args"]))
    args7.num_classes = 7
    args7.cls_type = "mlp"
    cross_failed = False
    try:
        getattr(crema, EXPECTED_CLASS[modality])(args=args7, encs=[]).load_state_dict(selected_sd, strict=True)
    except RuntimeError:
        cross_failed = True
    if not cross_failed:
        raise ValueError("Selected 6-class state loaded silently into 7-class model")
    # Seed0 deterministic rerun init hash check.
    det = components["deterministic"]
    det(0)
    fresh0 = model_cls(args=model_args, encs=[])
    if state_dict_sha256(fresh0) != EXPECTED_INIT[modality] or state_dict_sha256(fresh0) != snap["initial_state_sha256"]:
        raise ValueError("Fresh seed0 deterministic init hash mismatch")
    # Optimizer/scheduler state and official semantics.
    opt = ckpt["optimizer_state_dict"]
    pg = opt.get("param_groups", [])
    if len(pg) != 1:
        raise ValueError("Unexpected optimizer param groups")
    if "initial_lr" not in pg[0]:
        raise ValueError("Optimizer param group missing initial_lr")
    opt_defaults = {"initial_lr": float(pg[0]["initial_lr"]), "betas": tuple(pg[0]["betas"]), "eps": float(pg[0]["eps"]), "weight_decay": float(pg[0]["weight_decay"])}
    if opt_defaults != {"initial_lr": EXPECTED_LR[modality], "betas": (0.9, 0.999), "eps": 1e-07, "weight_decay": 0.0001}:
        raise ValueError(f"Optimizer defaults mismatch: {opt_defaults}")
    opt_steps = set()
    for st in opt.get("state", {}).values():
        if isinstance(st, dict) and "step" in st:
            s = st["step"]
            opt_steps.add(int(s.item()) if torch.is_tensor(s) else int(s))
    # Official Trainer early-stop path executes one extra optimizer batch before returning (see preflight);
    # normal completion optimizer steps equal final logged step.
    expected_opt_step = int(snap["final_logs_step"]) + (1 if (summary["early_stop_flag"] and int(summary["final_epoch_logged"]) < int(snap["config"]["max_epoch"])) else 0)
    if opt_steps != {expected_opt_step}:
        raise ValueError(f"Optimizer state step mismatch: {opt_steps} vs expected {expected_opt_step}")
    scheduler_path = Path(summary["scheduler_state_dict_path"])
    if not scheduler_path.is_file() or sha256_file(scheduler_path) != summary["scheduler_state_dict_file_sha256"]:
        raise ValueError("Scheduler state artifact missing/hash mismatch")
    sched_state = torch.load(scheduler_path, map_location="cpu", weights_only=False)
    # Official WarmupScheduler is an nn.Module whose stored optimizer/after_scheduler are plain
    # Python objects, so official state_dict() is an empty OrderedDict (verified across checkpoints).
    # Scheduler LR history is persisted in official logs and independently replayed below.
    if not isinstance(sched_state, dict) or sched_state != ckpt.get("scheduler_state_dict"):
        raise ValueError("Official scheduler state artifact mismatch/checkpoint")
    # Verify learning-rate history matches independent official WarmupScheduler+Cosine replay through logged steps.
    logs = ckpt["logs"]
    train_logs = logs.get("train_logs", {})
    val_logs = logs.get("val_logs", {})
    if len(train_logs) == 0 or len(val_logs) == 0 or set(train_logs.keys()) != set(val_logs.keys()):
        raise ValueError("Training/validation history missing/mismatched keys")
    lr_flat = []
    for key in sorted(train_logs.keys(), key=lambda x: int(x)):
        entry = train_logs[key]
        if "learning_rate" not in entry:
            raise ValueError("Missing learning_rate in train log")
        lr_flat.extend(float(v) for v in entry["learning_rate"])
    if len(lr_flat) != int(snap["final_logs_step"]):
        raise ValueError(f"Flattened learning_rate length {len(lr_flat)} != final_step {snap['final_logs_step']}")
    # Independent CPU dry replay of official WarmupScheduler with exact call sequence step=1..N.
    dummy = torch.nn.Parameter(torch.zeros(1))
    opt_hist = torch.optim.Adam([dummy], lr=EXPECTED_LR[modality], betas=(0.9, 0.999), eps=1e-07, weight_decay=0.0001)
    after_hist = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=opt_hist, T_0=4, T_mult=2)
    ws_hist = components["warmup"](optimizer=opt_hist, base_lr=EXPECTED_LR[modality], n_warmup_steps=780, after_scheduler=after_hist)
    expected_lrs = []
    for k in range(1, len(lr_flat) + 1):
        ws_hist.step(step=k, loss=0.0)
        opt_hist.step()
        expected_lrs.append(float(opt_hist.param_groups[0]["lr"]))
    max_lr_diff = float(np.max(np.abs(np.asarray(lr_flat) - np.asarray(expected_lrs)))) if lr_flat else 0.0
    if max_lr_diff > 1e-12:
        raise ValueError(f"Learning-rate history replay mismatch max_abs_diff={max_lr_diff}")
    if int(ws_hist.n_steps) != len(lr_flat):
        raise ValueError("Independent scheduler step count mismatch")
    # Verify best checkpoint selection: max accuracy over val logs equals logged best accuracy; step matches first max.
    best_acc_log = logs["best_logs"]["best_vaccuracy"]
    logged_best_acc = float(best_acc_log["acc"]["combined"])
    val_key_map = {int(k): k for k in val_logs.keys()}
    val_steps_sorted = sorted(val_key_map.keys())
    accs = {s: float(val_logs[val_key_map[s]]["acc"]["combined"]) for s in val_steps_sorted}
    max_acc = max(accs.values())
    if abs(logged_best_acc - max_acc) > 1e-12:
        raise ValueError(f"Logged best accuracy {logged_best_acc} != max val accuracy {max_acc}")
    best_step_log = int(best_acc_log.get("step", -1))
    if best_step_log not in accs or abs(accs[best_step_log] - logged_best_acc) > 1e-12:
        raise ValueError("Best accuracy log step not in val logs/mismatch")
    # Strict-improvement rule: best log step should be first step attaining max accuracy (ties keep earlier).
    max_seen = -1.0
    expected_best_step = None
    for k in val_steps_sorted:
        if accs[k] > max_seen:
            max_seen = accs[k]
            expected_best_step = k
    if best_step_log != expected_best_step:
        raise ValueError(f"Best step {best_step_log} != first strict-improvement max step {expected_best_step}")
    # Specifically val_logs entry at best step should contain step key equals best_step_log.
    if int(val_logs[val_key_map[best_step_log]].get("step", best_step_log)) != best_step_log:
        raise ValueError("Val log step field mismatch")
    # Independent source_select evaluation + required representation-quality diagnostics.
    expected_val_items = [x["video_clip_id"] for x in sorted(rows_by_role["source_select"], key=lambda z: int(z["row_index_in_role"]))]
    expected_labels = {x["video_clip_id"]: int(x["original_emotion"]) for x in rows_by_role["source_select"]}
    diag = evaluate_val(crema, dl, modality, selected_sd, Path(summary["config_path"]), Path(summary["default_config_path"]), expected_val_items, expected_labels)
    if abs(diag["accuracy"] - logged_best_acc) > 1e-7:
        raise ValueError(f"Independent source_select accuracy {diag['accuracy']} != logged best {logged_best_acc}")
    # Checkpoint configs/log consistency
    if int(logs.get("seed", -1)) != 0 or int(logs.get("current_epoch", -1)) != int(snap["final_logs_epoch"]):
        raise ValueError("Checkpoint logs seed/epoch mismatch snapshot")
    if int(logs.get("current_step", -1)) != int(snap["final_logs_step"]) or int(logs.get("steps_no_improve", -1)) != int(snap["final_logs_steps_no_improve"]):
        raise ValueError("Checkpoint logs step/no-improve mismatch snapshot")
    if summary["early_stop_flag"] is True and not summary["stopping_reason"].startswith("early_stopping_patience"):
        raise ValueError("Early stop stopping reason mismatch")
    if summary["early_stop_flag"] is False and int(summary["final_epoch_logged"]) < 1500 and not summary["stopping_reason"].startswith("max_epoch"):
        raise ValueError("Unexpected stopping reason")
    return {
        "status": "PASS",
        "modality": modality,
        "summary_file_sha256": sha256_file(summary_path),
        "checkpoint_path_namespace": f"acmmm-data/paper_a-a1e1a/training/runs/{modality}_seed0/{ckpt_path.name}",
        "checkpoint_sha256": summary["official_checkpoint_sha256"],
        "checkpoint_bytes": int(ckpt_path.stat().st_size),
        "selected_state_dict_file_sha256": summary["selected_state_dict_file_sha256"],
        "selected_state_sha256": summary["selected_state_dict_sha256"],
        "initial_state_sha256": snap["initial_state_sha256"],
        "final_model_state_sha256": summary["checkpoint_model_state_dict_sha256"],
        "n_state_keys": 122,
        "head_key": EXPECTED_HEAD[modality],
        "head_shape": [6, 512],
        "n_parameters": EXPECTED_PARAMS[modality],
        "strict_load_missing": 0,
        "strict_load_unexpected": 0,
        "strict_load_exact_tensor_equal": True,
        "cross_head_7class_strict_load_failed": True,
        "selected_state_distinct_from_probe_quarantine": True,
        "seed0_init_reproduced_independently": True,
        "optimizer_defaults": {"lr": EXPECTED_LR[modality], "betas": [0.9, 0.999], "eps": 1e-07, "weight_decay": 0.0001},
        "optimizer_state_steps": sorted(opt_steps),
        "expected_optimizer_steps": expected_opt_step,
        "scheduler_state_keys": sorted(sched_state.keys()),
        "scheduler_lr_history_replayed_steps": len(lr_flat),
        "scheduler_lr_history_max_abs_diff": max_lr_diff,
        "train_log_steps_count": len(train_logs),
        "val_log_steps_count": len(val_logs),
        "val_log_steps": val_steps_sorted,
        "best_val_accuracy_logged": logged_best_acc,
        "best_val_accuracy_step": best_step_log,
        "best_val_accuracy_is_first_strict_max_across_epochs": True,
        "early_stop_flag": bool(summary["early_stop_flag"]),
        "stopping_reason": summary["stopping_reason"],
        "final_epoch_logged": int(summary["final_epoch_logged"]),
        "final_step_logged": int(summary["final_step_logged"]),
        "steps_no_improve_logged": int(summary["steps_no_improve_logged"]),
        "source_select_diagnostics": diag,
        "source_only_role_isolation_verified": True,
        "assessment_metrics_computed": False,
        "probe_checkpoint_reused": False,
        "preflight_reproducibility_receipt_linkage": "see A1E1A_PRE_TRAINING_FREEZE_RECEIPT.json: audio/video repro exact and early-stop verified",
        "official_main_wall_seconds": summary["official_main_wall_seconds"],
        "launcher_wall_seconds": summary["launcher_wall_seconds_including_setup"],
        "peak_allocated_bytes": int(snap["peak_allocated_bytes"]),
        "peak_reserved_bytes": int(snap["peak_reserved_bytes"]),
        "process_cpu_self_seconds": float(snap["process_cpu_self_seconds"]),
        "process_cpu_children_seconds": float(snap["process_cpu_children_seconds"]),
        "job": summary["job"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--e0r2-root", type=Path, default=E0R2_ROOT_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "reference_v1/backbone_training_verification_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1A_BACKBONE_TRAINING_VERIFICATION_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    try:
        from acmmm.paper_a import a1e1a_train_launcher as launcher
        from acmmm.paper_a import a1e1a_pre_training_freeze as freeze
        stage = Path(args.stage_root)
        e0r2 = Path(args.e0r2_root)
        synib_root = Path(args.synib_root)
        freeze_receipt = json.loads((PUBLIC_RECEIPT_DIR / "A1E1A_PRE_TRAINING_FREEZE_RECEIPT.json").read_text())
        spec_path = stage / "training/frozen_spec_v1.json"
        if sha256_file(spec_path) != freeze_receipt["frozen_spec_sha256"]:
            raise ValueError("Frozen spec hash mismatch with freeze receipt")
        spec = json.loads(spec_path.read_text())
        if sha256_file(WORKTREE / "acmmm/paper_a/a1e1a_train_launcher.py") != spec["launcher_code_sha256"]:
            raise ValueError("Launcher code changed after pre-training freeze")
        if not freeze_receipt["all_gates_passed"]:
            raise ValueError("Pre-training freeze gates not passed")
        components = load_official(synib_root, launcher, freeze)
        protocol_manifest = json.loads((e0r2 / "role_dataset/protocol_r_role_manifest_private_v1.json").read_text())
        results = {}
        for modality in ("audio", "video"):
            results[modality] = verify_modality(modality, stage, e0r2, synib_root, spec, components, protocol_manifest)
        private = {
            "schema_version": "paper_a_a1e1a_backbone_training_verification_private_v1",
            "status": "FULL_BACKBONE_TRAINING_TECHNICALLY_VERIFIED",
            "freeze_receipt_sha256": sha256_file(PUBLIC_RECEIPT_DIR / "A1E1A_PRE_TRAINING_FREEZE_RECEIPT.json"),
            "frozen_spec_sha256": freeze_receipt["frozen_spec_sha256"],
            "results": results,
            "all_checks_passed": True,
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "elapsed_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(private, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e1a_backbone_training_verification_receipt_v1",
            "status": "FULL_BACKBONE_TRAINING_TECHNICALLY_VERIFIED",
            "date": "2026-12-19",
            "freeze_receipt_sha256": private["freeze_receipt_sha256"],
            "frozen_spec_sha256": private["frozen_spec_sha256"],
            "results": results,
            "all_checks_passed": True,
            "private_results_sha256": sha256_file(args.private_out),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1a",
            "cpu_seconds_self": private["cpu_seconds_self"],
            "elapsed_seconds": private["elapsed_seconds"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(args.log_root, "e1a_backbone_training_verification_formal_run", json.dumps({"status": public["status"], "all_checks_passed": True, "source_select_diagnostics": {m: results[m]["source_select_diagnostics"] for m in results}, "stopping": {m: results[m]["stopping_reason"] for m in results}, "public_receipt_sha256": sha256_file(args.public_receipt)}, indent=2))
        print(json.dumps({"status": public["status"], "public_receipt": str(args.public_receipt), "public_receipt_sha256": sha256_file(args.public_receipt), "source_select_diagnostics": {m: results[m]["source_select_diagnostics"] for m in results}, "stopping": {m: results[m]["stopping_reason"] for m in results}, "log": str(log_path)}, indent=2))
    except Exception:
        import traceback
        path = write_versioned_log(args.log_root, "e1a_backbone_training_verification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
