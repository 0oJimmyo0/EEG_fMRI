"""A1-E1A retrospective learning-curve and alternative-patience audit.

Descriptive analysis only: reads completed frozen-run validation histories and
reports retrospective stopping epochs for alternative patience settings using
the exact official SynIB early-stopping threshold semantics
(``steps_no_improve >= n_steps_stop - 1`` with ``n_steps_stop_after=0`` and
per-epoch validation). Never changes selected checkpoints or training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1a"
)
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
PATIENCE_GRID = [1, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_versioned_log(log_dir: Path, base_name: str, text: str) -> Path:
    root = Path(log_dir); root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = root / f"{base_name}__v{n:04d}.log"
        if not p.exists():
            with open(p, "x", encoding="utf-8") as f:
                f.write(text)
            return p
        n += 1


def retrospective_simulate(epochs: list[tuple[int, float, float]], patience: int) -> dict[str, Any]:
    """Simulate official early stopping over observed prefix using Monitor_n_Save is_best semantics.

    Official Monitor_n_Save resets ``steps_no_improve`` whenever ANY is_best_dict key
    improves: validation ce_loss_combined strict decrease OR validation accuracy strict
    increase (syn_accuracy absent in this config). It saves best accuracy state only on
    accuracy improvement while preserving previous best accuracy state otherwise.
    """
    best_acc = 0.0
    best_loss = 100.0
    best_acc_epoch = None
    best_loss_epoch = None
    no_improve = 0
    trigger_epoch = None
    for epoch, acc, loss in epochs:
        best_acc_flag = acc > best_acc
        best_loss_flag = loss < best_loss
        if best_acc_flag:
            best_acc = acc
            best_acc_epoch = epoch
        if best_loss_flag:
            best_loss = loss
            best_loss_epoch = epoch
        if best_acc_flag or best_loss_flag:
            no_improve = 0
        else:
            no_improve += 1
        # Official Trainer: training_cycle = epoch current_step // validate_every (>0 for epoch>=1).
        # early_stop when training_cycle > n_steps_stop_after(0) and no_improve >= n_steps_stop - 1.
        if no_improve >= patience - 1:
            trigger_epoch = epoch
            break
    return {
        "patience_setting": int(patience),
        "threshold_rule": "steps_no_improve >= patience - 1 (n_steps_stop_after=0, official Trainer condition); improvement is any strict ce_loss_combined decrease OR strict accuracy increase per Monitor_n_Save is_best",
        "triggered": trigger_epoch is not None,
        "trigger_validation_epoch": trigger_epoch,
        "retrospective_selected_best_epoch": best_acc_epoch,
        "retrospective_selected_best_accuracy": best_acc,
        "retrospective_best_loss_epoch": best_loss_epoch,
        "retrospective_best_loss": best_loss,
    }


def audit_modality(modality: str, stage: Path) -> dict[str, Any]:
    run_dir = stage / f"training/runs/{modality}_seed0"
    summary_path = run_dir / "training_run_summary_private.json"
    curves_path = run_dir / "training_curves_private.json"
    summary = json.loads(summary_path.read_text())
    curves = json.loads(curves_path.read_text())
    selected_path = Path(summary["selected_state_dict_path"])
    selected_hash_before = sha256_file(selected_path)
    combo = summary["snapshot"]["config"]
    validate_every = len(curves["train_logs"]) and None  # derive below
    train_steps = sorted(int(k) for k in curves["train_logs"].keys())
    val_steps = sorted(int(k) for k in curves["val_logs"].keys())
    if train_steps != val_steps or len(val_steps) == 0:
        raise ValueError(f"Curves train/val steps mismatch {modality}")
    # validation epoch index and batches per epoch from logged train learning_rate lengths / steps.
    lr_flat_len = sum(len(curves["train_logs"][str(k)]["learning_rate"]) for k in train_steps)
    batches_per_epoch = max(1, lr_flat_len // len(train_steps)) if len(train_steps) > 0 else 44
    epochs_acc: list[tuple[int, float, float]] = []
    for i, step in enumerate(val_steps, start=1):
        entry = curves["val_logs"][str(step)]
        epochs_acc.append((i, float(entry["acc"]["combined"]), float(entry["loss"]["ce_loss_combined"])))
    # Also verify step-to-epoch pattern (first val step should equal batches_per_epoch * 1).
    step_diffs = [val_steps[i] - (val_steps[i - 1] if i > 0 else 0) for i in range(len(val_steps))]
    if any(d != batches_per_epoch for d in step_diffs):
        raise ValueError(f"Validation step spacing mismatch {modality}: batches_per_epoch={batches_per_epoch} diffs={set(step_diffs)}")
    best_epoch, best_acc = max(((ep, acc) for ep, acc, _ in epochs_acc), key=lambda x: x[1])
    # First strict max epoch
    best_seen = -1.0; first_best_epoch = None
    for ep, acc, _ in epochs_acc:
        if acc > best_seen:
            best_seen = acc; first_best_epoch = ep
    actual_last_val_step = val_steps[-1]
    actual_last_epoch = len(epochs_acc)
    actual_best_log_step = int(summary["best_accuracy_log"].get("step", -1))
    actual_best_log_acc = float(summary["best_accuracy_log"]["acc"]["combined"])
    if abs(actual_best_log_acc - best_acc) > 1e-12 or actual_best_log_step != best_epoch * batches_per_epoch:
        raise ValueError(f"Actual best log mismatch in curve audit {modality}: logged={actual_best_log_acc}@{actual_best_log_step}, curve={best_acc}@{best_epoch*batches_per_epoch}")
    if first_best_epoch != best_epoch:
        raise ValueError("Curve strict max epoch mismatch")
    results_patience = {}
    for p in PATIENCE_GRID:
        sim = retrospective_simulate(epochs_acc, p)
        if not sim["triggered"]:
            sim["note"] = "not triggered within observed trajectory prefix; observed trajectory ended at actual early-stopping epoch under patience 100"
            sim["retrospective_selected_best_epoch"] = best_epoch
            sim["retrospective_selected_best_accuracy"] = best_acc
        # Linear wall-time estimate descriptive only: actual official_main_wall_seconds / observed_validation_epochs * retrospective epochs.
        ep_count = sim["trigger_validation_epoch"] if sim["triggered"] else actual_last_epoch
        sim["linear_wall_hours_estimate_descriptive"] = float(summary["official_main_wall_seconds"]) / actual_last_epoch * ep_count / 3600.0
        sim["actual_wall_hours_retained_fraction_estimate"] = float(ep_count / actual_last_epoch)
        results_patience[str(p)] = sim
    # Check official patience 100 matches actual stopping record.
    p100 = results_patience["100"]
    if summary["early_stop_flag"]:
        if not p100["triggered"] or int(p100["trigger_validation_epoch"]) != int(actual_last_epoch):
            raise ValueError(f"Patience-100 retrospective stop {p100} does not match observed actual last validation epoch {actual_last_epoch} for {modality}")
    else:
        if p100["triggered"]:
            raise ValueError(f"Actual run did not early stop but patience-100 simulation triggered: {p100}")
    # Curve shape summaries.
    acc_series = [a for _, a, _ in epochs_acc]
    loss_series = [l for _, _, l in epochs_acc]
    improvements = sum(1 for i in range(1, len(acc_series)) if acc_series[i] > max(acc_series[:i]))
    selected_hash_after = sha256_file(selected_path)
    if selected_hash_after != selected_hash_before:
        raise ValueError("Selected checkpoint changed during descriptive curve audit")
    return {
        "modality": modality,
        "summary_file_sha256": sha256_file(summary_path),
        "curves_file_sha256": sha256_file(curves_path),
        "selected_checkpoint_file_sha256": selected_hash_before,
        "selected_checkpoint_unchanged": True,
        "actual_run": {
            "early_stop_flag": bool(summary["early_stop_flag"]),
            "stopping_reason": summary["stopping_reason"],
            "official_patience_config": int(combo["n_steps_stop"]),
            "observed_validation_epochs": actual_last_epoch,
            "observed_last_validation_step": actual_last_val_step,
            "batches_per_epoch_derived": batches_per_epoch,
            "actual_selected_best_epoch": best_epoch,
            "actual_selected_best_step": best_epoch * batches_per_epoch,
            "actual_selected_best_accuracy": best_acc,
            "actual_logged_best_accuracy": actual_best_log_acc,
            "actual_logged_best_step": actual_best_log_step,
            "final_validation_accuracy": acc_series[-1],
            "first_validation_accuracy": acc_series[0],
            "min_validation_accuracy": float(min(acc_series)),
            "max_validation_accuracy": float(max(acc_series)),
            "first_validation_loss": loss_series[0],
            "min_validation_loss": float(min(loss_series)),
            "max_validation_loss": float(max(loss_series)),
            "best_validation_loss_epoch": int(min(((ep, l) for ep, _, l in epochs_acc), key=lambda x: x[1])[0]),
            "strict_improvement_count": int(improvements),
            "epochs_since_last_improvement_at_observed_end": int(actual_last_epoch - best_epoch),
            "official_main_wall_seconds": float(summary["official_main_wall_seconds"]),
            "actual_extra_optimizer_steps_beyond_last_logged_step": int((summary.get("optimizer_state_steps_unique") or [int(summary["final_step_logged"])])[0] - int(summary["final_step_logged"])),
        },
        "retrospective_patience": results_patience,
        "descriptive_only_no_checkpoint_change_no_retrain": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "reference_v1/learning_curve_audit_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1A_LEARNING_CURVE_AUDIT_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    try:
        stage = Path(args.stage_root)
        results = {"audio": audit_modality("audio", stage), "video": audit_modality("video", stage)}
        private = {
            "schema_version": "paper_a_a1e1a_learning_curve_audit_private_v1",
            "status": "DESCRIPTIVE_LEARNING_CURVE_AUDIT_COMPLETED",
            "date": "2026-12-19",
            "patience_grid": PATIENCE_GRID,
            "official_early_stopping_rule": "Trainer/Monitor_n_Save: early_stop when training_cycle > n_steps_stop_after=0 and steps_no_improve >= n_steps_stop - 1; per-epoch validation via end_of_epoch_check; is_best resets steps_no_improve on any strict ce_loss_combined decrease OR strict accuracy increase (syn_accuracy absent).",
            "results": results,
            "descriptive_only_no_checkpoint_change_no_retrain": True,
            "historical_frozen_checkpoints_preserved": True,
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "elapsed_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(private, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e1a_learning_curve_audit_receipt_v1",
            "status": "DESCRIPTIVE_LEARNING_CURVE_AUDIT_COMPLETED",
            "date": "2026-12-19",
            "patience_grid": PATIENCE_GRID,
            "official_early_stopping_rule": private["official_early_stopping_rule"],
            "results": results,
            "descriptive_only_no_checkpoint_change_no_retrain": True,
            "historical_frozen_checkpoints_preserved": True,
            "private_results_sha256": sha256_file(args.private_out),
            "cpu_seconds_self": private["cpu_seconds_self"],
            "elapsed_seconds": private["elapsed_seconds"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(args.log_root, "e1a_learning_curve_audit_formal_run", json.dumps({"status": public["status"], "results": {m: {"actual_stop_epoch": results[m]["actual_run"]["observed_validation_epochs"], "best_epoch": results[m]["actual_run"]["actual_selected_best_epoch"], "best_accuracy": results[m]["actual_run"]["actual_selected_best_accuracy"], "retrospective": {p: results[m]["retrospective_patience"][p]["trigger_validation_epoch"] for p in map(str, PATIENCE_GRID)}} for m in results}, "public_receipt_sha256": sha256_file(args.public_receipt)}, indent=2))
        print(json.dumps({"status": public["status"], "public_receipt_sha256": sha256_file(args.public_receipt), "log": str(log_path)}, indent=2))
    except Exception:
        import traceback
        path = write_versioned_log(args.log_root, "e1a_learning_curve_audit_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
