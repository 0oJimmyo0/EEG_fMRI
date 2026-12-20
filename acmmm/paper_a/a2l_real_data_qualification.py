"""A2-L L2 bounded 36-trajectory real-data LSMI qualification.

Parent mode orchestrates 36 frozen trajectories (D x H x weight_decay x seed)
using 5 single-thread CPU worker processes (configurable), reading only
source_train/source_select features; workers save checkpoint state trajectories
at epochs 5/10/20/30 and source_select diagnostics. The parent freezes the
per-trajectory and global primary selections into a public receipt without any
source_assess/development_assess access. Assessment-role exploratory scoring is
performed only by the separate a2l_evaluate_selected.py after this selection
receipt exists.

Worker mode runs one trajectory with the adapted official LSMI path.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2l_common as common  # noqa: E402
from acmmm.paper_a import a2l_lsmi_adapters as adapters  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"


def _load_selection_features(stage: Path, D: int) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    pre_path = PUBLIC_RECEIPT_DIR / "A2L_PREPROCESSING_RECEIPT.json"
    if not pre_path.is_file():
        raise FileNotFoundError(f"Preprocessing receipt missing: {pre_path}")
    pre = json.loads(pre_path.read_text(encoding="utf-8"))
    if pre.get("status") != "A2L_SOURCE_ROLE_PREPROCESSING_COMPLETED_ASSESSMENT_UNACCESSED":
        raise ValueError("Unexpected preprocessing receipt status")
    if pre.get("roles_not_loaded") != list(common.ASSESSMENT_ROLES) or pre.get("assessment_raw_feature_files_opened") != 0:
        raise ValueError("Preprocessing role-isolation flags unexpected")
    feat_path = stage / "features_v1/train_select_private_v1.npz"
    if not feat_path.is_file() or common.sha256_file(feat_path) != pre["feature_npz_sha256"]:
        raise ValueError("A2-L source role feature npz missing/hash mismatch")
    z = np.load(feat_path, allow_pickle=False)
    labels = common.load_protocol_role_labels(common.SELECTION_ROLES)
    data: dict[str, dict[str, np.ndarray]] = {}
    for role in common.SELECTION_ROLES:
        a = np.ascontiguousarray(z[f"D{D}__video__{role}"], dtype=np.float32)
        b = np.ascontiguousarray(z[f"D{D}__audio__{role}"], dtype=np.float32)
        y = labels[role]
        expected = (common.ROLE_COUNTS[role], D)
        if a.shape != expected or b.shape != expected or y.shape != (common.ROLE_COUNTS[role],):
            raise ValueError(f"Selection feature shape mismatch D={D} {role}: {a.shape} {b.shape} {y.shape}")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise ValueError(f"Nonfinite selection features D={D} {role}")
        data[role] = {"a": a, "b": b, "y": y.astype(np.int64)}
    meta = {
        "preprocessing_receipt_sha256": common.sha256_file(pre_path),
        "feature_npz_sha256": common.sha256_file(feat_path),
        "roles_loaded": list(common.SELECTION_ROLES),
        "roles_not_loaded": list(common.ASSESSMENT_ROLES),
        "assessment_feature_files_opened": 0,
    }
    return data, meta


def run_worker(args: argparse.Namespace, stage: Path, log_root: Path) -> None:
    w0 = time.time()
    try:
        freeze = common.require_freeze(stage)
        specs = common.all_trajectory_specs()
        idx = int(args.trajectory_index)
        if idx < 0 or idx >= len(specs):
            raise ValueError(f"Invalid trajectory index {idx}")
        spec = specs[idx]
        if args.run_id and str(args.run_id) != str(spec["trajectory_id"]):
            raise ValueError(f"Trajectory id mismatch: {args.run_id} != {spec['trajectory_id']}")
        mods = adapters.load_official_modules(Path(args.lsmi_root))
        torch.set_num_threads(1)
        data, data_meta = _load_selection_features(stage, int(spec["D"]))
        utils = mods["utils"]
        loaders = {role: adapters.make_loader(utils, data[role], common.BATCH_SIZE) for role in common.SELECTION_ROLES}
        loader_checks = {
            "source_train": adapters.verify_loader_order(loaders["source_train"], data["source_train"]),
            "source_select": adapters.verify_loader_order(loaders["source_select"], data["source_select"]),
        }
        if not all(v["order_labels_exact"] for v in loader_checks.values()):
            raise ValueError("Deterministic loader order/label verification failed")
        torch.set_num_threads(1)
        cfg = adapters._Cfg(
            int(spec["seed"]), common.DISC_EPOCHS, common.ENT_EPOCHS,
            int(spec["D"]), int(spec["D"]), common.N_CLASSES, common.BATCH_SIZE, int(spec["H"]),
        )
        train_bundle = adapters.train_adapted_with_pre_entropy_eval(
            mods, cfg, loaders["source_train"], loaders, ("source_train", "source_select"),
            common.CHECKPOINT_EPOCHS, float(spec["weight_decay"])
        )
        disc_res = train_bundle["disc_res"]
        ent_res = train_bundle["ent_res"]
        state_dir = stage / "real_v1" / "checkpoints" / str(spec["trajectory_id"])
        result_dir = stage / "real_v1" / "worker_results" / str(spec["trajectory_id"])
        if state_dir.exists() or result_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing trajectory outputs: {spec['trajectory_id']}")
        state_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)
        saved: dict[str, Any] = {}
        cfg_meta = {
            "trajectory_id": spec["trajectory_id"],
            "D": int(spec["D"]),
            "H": int(spec["H"]),
            "weight_decay": float(spec["weight_decay"]),
            "seed": int(spec["seed"]),
            "n_classes": common.N_CLASSES,
            "batch_size": common.BATCH_SIZE,
            "disc_epochs": common.DISC_EPOCHS,
            "ent_epochs": common.ENT_EPOCHS,
        }
        for e in common.CHECKPOINT_EPOCHS:
            saved[str(e)] = {
                "discriminators": adapters.save_state_bundle(
                    state_dir / f"epoch_{e:02d}_discriminators.pt", str(spec["trajectory_id"]),
                    "discriminators", int(e), cfg_meta, disc_res["states_by_epoch"][e],
                ),
                "entropies": adapters.save_state_bundle(
                    state_dir / f"epoch_{e:02d}_entropies.pt", str(spec["trajectory_id"]),
                    "entropies", int(e), cfg_meta, ent_res["states_by_epoch"][e],
                ),
            }
        checkpoint_metrics: dict[str, Any] = {}
        all_finite = True
        all_identity = True
        all_state_unchanged = True
        for e in common.CHECKPOINT_EPOCHS:
            disc_path = state_dir / f"epoch_{e:02d}_discriminators.pt"
            ent_path = state_dir / f"epoch_{e:02d}_entropies.pt"
            disc_obj = adapters.load_state_bundle(disc_path)
            ent_obj = adapters.load_state_bundle(ent_path)
            d_models, e_models = adapters.build_models_from_state_dicts(mods, cfg, disc_obj["state_dicts"], ent_obj["state_dicts"])
            h_disc_pre = adapters.state_hash_models(d_models)
            h_ent_pre = adapters.state_hash_models(e_models)
            ce_train = adapters.ce_and_acc(d_models, loaders["source_train"])
            ce_select = adapters.ce_and_acc(d_models, loaders["source_select"])
            dec_select = adapters.split_estimate(mods["main_lsmi"], loaders["source_select"], d_models, e_models, cfg)
            h_disc_post = adapters.state_hash_models(d_models)
            h_ent_post = adapters.state_hash_models(e_models)
            state_unchanged = bool(
                h_disc_pre == h_disc_post == disc_obj["state_hash"]
                and h_ent_pre == h_ent_post == ent_obj["state_hash"]
            )
            all_state_unchanged = all_state_unchanged and state_unchanged
            finite_ok = bool(
                all(np.isfinite(v) for v in list(ce_train["ce"].values()) + list(ce_select["ce"].values()) + list(dec_select["estimates"].values()))
                and all(np.all(np.isfinite(a)) for a in dec_select["pointwise"].values())
            )
            all_finite = all_finite and finite_ok
            all_identity = all_identity and bool(dec_select["identity_check"]["ok"])
            selection_score = float(sum(float(v) for v in ce_select["ce"].values()))
            checkpoint_metrics[str(e)] = {
                "epoch": int(e),
                "source_train_metrics": ce_train,
                "source_select_metrics": ce_select,
                "selection_score_sum_ce_nats": selection_score,
                "source_select_estimates_nats": dec_select["estimates"],
                "source_select_estimates_bits": dec_select["estimates_bits"],
                "source_select_identity_check": dec_select["identity_check"],
                "source_select_negative_component_counts": dec_select["negative_component_counts"],
                "finite_ok": finite_ok,
                "identity_ok": bool(dec_select["identity_check"]["ok"]),
                "state_unchanged": state_unchanged,
                "state_file_hashes": saved[str(e)],
            }
        selected_epoch = min(
            common.CHECKPOINT_EPOCHS,
            key=lambda e: (checkpoint_metrics[str(e)]["selection_score_sum_ce_nats"], int(e)),
        )
        selected_metrics = checkpoint_metrics[str(selected_epoch)]
        # Objective fidelity + state immutability check on selected source_select models.
        sel_disc = adapters.load_state_bundle(state_dir / f"epoch_{selected_epoch:02d}_discriminators.pt")
        sel_ent = adapters.load_state_bundle(state_dir / f"epoch_{selected_epoch:02d}_entropies.pt")
        sel_d_models, sel_e_models = adapters.build_models_from_state_dicts(mods, cfg, sel_disc["state_dicts"], sel_ent["state_dicts"])
        sel_h_pre = (adapters.state_hash_models(sel_d_models), adapters.state_hash_models(sel_e_models))
        obj_fidelity = adapters.objective_fidelity(mods["main_lsmi"], loaders["source_select"], sel_d_models, cfg)
        sel_h_post = (adapters.state_hash_models(sel_d_models), adapters.state_hash_models(sel_e_models))
        selected_state_unchanged_extra = bool(sel_h_pre == sel_h_post == (sel_disc["state_hash"], sel_ent["state_hash"]))
        all_state_unchanged = all_state_unchanged and selected_state_unchanged_extra
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - w0)
        result = {
            "schema_version": "paper_a_a2l_real_trajectory_private_v1",
            "status": "REAL_TRAJECTORY_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"),
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "trajectory": spec,
            "config": cfg_meta,
            "roles_loaded": list(common.SELECTION_ROLES),
            "assessment_roles_accessed": False,
            "assessment_feature_files_opened": 0,
            "data_meta": data_meta,
            "loader_checks": loader_checks,
            "selected_epoch": int(selected_epoch),
            "selected_selection_score_sum_ce_nats": float(selected_metrics["selection_score_sum_ce_nats"]),
            "checkpoint_metrics": checkpoint_metrics,
            "selected_objective_fidelity_source_select": obj_fidelity,
            "selected_state_unchanged_extra_eval": selected_state_unchanged_extra,
            "all_checkpoints_finite": bool(all_finite),
            "all_checkpoints_identity_ok": bool(all_identity),
            "all_checkpoints_state_unchanged": bool(all_state_unchanged),
            "pre_entropy_discriminator_metrics": train_bundle["pre_entropy_discriminator_metrics"],
            "discriminator_epoch_losses": disc_res["epoch_losses"],
            "entropy_epoch_losses": ent_res["epoch_losses"],
            "checkpoint_state_files": saved,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        res_path = result_dir / "result_private_v1.json"
        if res_path.exists():
            raise FileExistsError(f"Refusing to overwrite worker result: {res_path}")
        res_path.write_text(json.dumps(common.json_safe(result), indent=2), encoding="utf-8")
        print(json.dumps({
            "status": result["status"],
            "trajectory_id": spec["trajectory_id"],
            "candidate_order": spec["candidate_order"],
            "D": spec["D"],
            "H": spec["H"],
            "weight_decay": spec["weight_decay"],
            "seed": spec["seed"],
            "selected_epoch": int(selected_epoch),
            "selected_score": float(selected_metrics["selection_score_sum_ce_nats"]),
            "all_checkpoints_finite": bool(all_finite),
            "all_checkpoints_identity_ok": bool(all_identity),
            "all_checkpoints_state_unchanged": bool(all_state_unchanged),
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, f"a2l_real_worker_failed_idx{int(args.trajectory_index)}", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


def _verify_frozen_code_matches_freeze(freeze: dict[str, Any]) -> dict[str, Any]:
    frozen = freeze["frozen_contract"]["code_hashes_at_freeze"]
    mismatches = []
    current = {}
    for rel, exp in frozen.items():
        p = WORKTREE / rel
        got = common.sha256_file(p)
        current[rel] = got
        if got != exp:
            mismatches.append(rel)
    if mismatches:
        raise ValueError(f"Frozen A2-L production code hashes changed after freeze: {mismatches}")
    return {"all_frozen_code_hashes_match_freeze": True, "files_checked": len(current)}


def run_parent(args: argparse.Namespace, stage: Path, log_root: Path) -> None:
    t0 = time.time()
    try:
        freeze = common.require_freeze(stage)
        code_check = _verify_frozen_code_matches_freeze(freeze)
        auth_path = PUBLIC_RECEIPT_DIR / "A2L_L0_OFFICIAL_CODE_USE_AUTHORIZATION_RECEIPT.json"
        if not auth_path.is_file() or common.sha256_file(auth_path) != freeze["authorization_receipt_sha256"]:
            raise ValueError("A2-L authorization receipt missing/hash mismatch")
        auth = json.loads(auth_path.read_text(encoding="utf-8"))
        if auth.get("status") != "A2L_OFFICIAL_CODE_USE_AUTHORIZATION_RECORDED_LICENSE_GATE_RESOLVED_UNDER_RESEARCHER_CONFIRMED_AUTHOR_PERMISSION":
            raise ValueError("Unexpected authorization status")
        if auth.get("public_software_license_claimed") is not False or auth.get("private_correspondence_committed") is not False:
            raise ValueError("Authorization public-safe flags invalid")
        # Preprocessing receipt / source feature hash checks.
        pre_path = PUBLIC_RECEIPT_DIR / "A2L_PREPROCESSING_RECEIPT.json"
        pre = json.loads(pre_path.read_text(encoding="utf-8"))
        if pre.get("status") != "A2L_SOURCE_ROLE_PREPROCESSING_COMPLETED_ASSESSMENT_UNACCESSED":
            raise ValueError("Unexpected preprocessing receipt status")
        feat_path = stage / "features_v1/train_select_private_v1.npz"
        if common.sha256_file(feat_path) != pre["feature_npz_sha256"]:
            raise ValueError("Source-role feature npz hash mismatch")
        real_root = stage / "real_v1"
        reuse = bool(getattr(args, "reuse_completed_workers", False))
        if not reuse and real_root.exists() and any(real_root.iterdir()):
            raise FileExistsError(f"Refusing to overwrite existing real_v1 namespace: {real_root}")
        real_root.mkdir(parents=True, exist_ok=True)
        (real_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        (real_root / "worker_results").mkdir(parents=True, exist_ok=True)
        worker_log_root = log_root / "workers"
        worker_log_root.mkdir(parents=True, exist_ok=True)
        specs = common.all_trajectory_specs()
        workers = max(1, int(args.workers))
        env = dict(os.environ)
        env.update({
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        })
        pending = [] if reuse else list(specs)
        running: dict[int, dict[str, Any]] = {}
        worker_logs: dict[str, dict[str, Any]] = {}
        launch_order = []
        if reuse:
            for spec in specs:
                tid = str(spec["trajectory_id"])
                idx = int(spec["candidate_order"])
                log_path = worker_log_root / f"a2l_worker_{idx:02d}_{tid}.log"
                res_path = real_root / "worker_results" / tid / "result_private_v1.json"
                if not log_path.is_file():
                    raise FileNotFoundError(f"Reuse mode missing worker log: {log_path}")
                if not res_path.is_file():
                    raise FileNotFoundError(f"Reuse mode missing worker result: {res_path}")
                result = json.loads(res_path.read_text(encoding="utf-8"))
                rc = 0 if result.get("status") == "REAL_TRAJECTORY_COMPLETED" else 1
                worker_logs[tid] = {
                    "candidate_order": idx,
                    "returncode": int(rc),
                    "wall_seconds_parent_observed": float(result.get("wall_seconds", 0.0)),
                    "log_relative_path": str(log_path.relative_to(stage)),
                    "log_sha256": common.sha256_file(log_path),
                    "reused_completed_worker_result": True,
                }
            launch_order = [str(s["trajectory_id"]) for s in specs]
        while pending or running:
            while pending and len(running) < workers:
                spec = pending.pop(0)
                idx = int(spec["candidate_order"])
                log_path = worker_log_root / f"a2l_worker_{idx:02d}_{spec['trajectory_id']}.log"
                log_file = open(log_path, "x", encoding="utf-8")
                cmd = [
                    sys.executable, "-m", "acmmm.paper_a.a2l_real_data_qualification",
                    "--mode", "worker",
                    "--trajectory-index", str(idx),
                    "--run-id", str(spec["trajectory_id"]),
                    "--stage-root", str(stage),
                    "--log-root", str(log_root),
                    "--lsmi-root", str(args.lsmi_root),
                ]
                t_launch = time.time()
                proc = subprocess.Popen(cmd, cwd=str(WORKTREE), env=env, stdout=log_file, stderr=subprocess.STDOUT)
                running[idx] = {"proc": proc, "log_file": log_file, "log_path": log_path, "spec": spec, "t0": t_launch}
                launch_order.append(spec["trajectory_id"])
            # poll running
            done_idxs = []
            for idx, info in list(running.items()):
                rc = info["proc"].poll()
                if rc is not None:
                    info["log_file"].close()
                    done_idxs.append(idx)
                    spec = info["spec"]
                    worker_logs[spec["trajectory_id"]] = {
                        "candidate_order": int(spec["candidate_order"]),
                        "returncode": int(rc),
                        "wall_seconds_parent_observed": float(time.time() - info["t0"]),
                        "log_relative_path": str(info["log_path"].relative_to(stage)),
                        "log_sha256": common.sha256_file(info["log_path"]),
                    }
            for idx in done_idxs:
                running.pop(idx, None)
            if pending or running:
                time.sleep(0.5)
        # Aggregate worker results.
        trajectory_records: dict[str, Any] = {}
        failed_trajectories: list[dict[str, Any]] = []
        for spec in specs:
            tid = str(spec["trajectory_id"])
            result_path = real_root / "worker_results" / tid / "result_private_v1.json"
            wl = worker_logs.get(tid, {})
            if not result_path.is_file():
                rec = {
                    "trajectory": spec,
                    "status": "FAILED_NO_RESULT",
                    "worker_log": wl,
                    "valid_for_selection": False,
                }
                trajectory_records[tid] = rec
                failed_trajectories.append(rec)
                continue
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result.get("status") != "REAL_TRAJECTORY_COMPLETED" or wl.get("returncode") != 0:
                rec = {
                    "trajectory": spec,
                    "status": "FAILED_WORKER",
                    "worker_log": wl,
                    "valid_for_selection": False,
                }
                trajectory_records[tid] = rec
                failed_trajectories.append(rec)
                continue
            if result.get("roles_loaded") != list(common.SELECTION_ROLES) or result.get("assessment_roles_accessed") is not False:
                raise ValueError(f"Worker role isolation violation {tid}")
            # Independently recompute selected epoch from stored checkpoint metrics.
            recomputed_selected = min(
                common.CHECKPOINT_EPOCHS,
                key=lambda e: (float(result["checkpoint_metrics"][str(e)]["selection_score_sum_ce_nats"]), int(e)),
            )
            if int(recomputed_selected) != int(result["selected_epoch"]):
                raise ValueError(f"Worker selected epoch mismatch {tid}: {recomputed_selected} != {result['selected_epoch']}")
            valid = bool(
                result.get("all_checkpoints_finite") is True
                and result.get("all_checkpoints_identity_ok") is True
                and result.get("all_checkpoints_state_unchanged") is True
                and result.get("selected_objective_fidelity_source_select", {}).get("all_ok") is True
            )
            rec = {
                "trajectory": spec,
                "status": result["status"],
                "worker_log": wl,
                "selected_epoch": int(result["selected_epoch"]),
                "selected_selection_score_sum_ce_nats": float(result["selected_selection_score_sum_ce_nats"]),
                "selected_source_select_estimates_nats": result["checkpoint_metrics"][str(result["selected_epoch"])]["source_select_estimates_nats"],
                "selected_source_select_estimates_bits": result["checkpoint_metrics"][str(result["selected_epoch"])]["source_select_estimates_bits"],
                "checkpoint_selection_scores": {str(e): float(result["checkpoint_metrics"][str(e)]["selection_score_sum_ce_nats"]) for e in common.CHECKPOINT_EPOCHS},
                "checkpoint_source_train_ce": {str(e): result["checkpoint_metrics"][str(e)]["source_train_metrics"]["ce"] for e in common.CHECKPOINT_EPOCHS},
                "checkpoint_source_select_ce": {str(e): result["checkpoint_metrics"][str(e)]["source_select_metrics"]["ce"] for e in common.CHECKPOINT_EPOCHS},
                "checkpoint_source_select_identity_ok": {str(e): bool(result["checkpoint_metrics"][str(e)]["source_select_identity_check"]["ok"]) for e in common.CHECKPOINT_EPOCHS},
                "checkpoint_source_select_negative_counts": {str(e): result["checkpoint_metrics"][str(e)]["source_select_negative_component_counts"] for e in common.CHECKPOINT_EPOCHS},
                "all_checkpoints_finite": bool(result["all_checkpoints_finite"]),
                "all_checkpoints_identity_ok": bool(result["all_checkpoints_identity_ok"]),
                "all_checkpoints_state_unchanged": bool(result["all_checkpoints_state_unchanged"]),
                "selected_objective_fidelity_source_select_ok": bool(result["selected_objective_fidelity_source_select"]["all_ok"]),
                "valid_for_selection": valid,
                "worker_cpu_seconds_self": float(result["cpu_seconds_self"]),
                "worker_cpu_seconds_children": float(result["cpu_seconds_children"]),
                "worker_wall_seconds": float(result["wall_seconds"]),
                "checkpoint_state_files": result["checkpoint_state_files"],
            }
            trajectory_records[tid] = rec
            if not valid:
                failed_trajectories.append(rec)
        # E1C comparator source-role parity at epoch 30 for D512 H64 wd0 seeds0,1,2.
        e1c_pub_path = PUBLIC_RECEIPT_DIR / "A1E1C_LSMI_INFORMATION_RECEIPT.json"
        if common.sha256_file(e1c_pub_path) != common.EXPECTED_A1E1C_LSMI_PUBLIC_SHA:
            raise ValueError("E1C LSMI public receipt hash mismatch")
        e1c_pub = json.loads(e1c_pub_path.read_text(encoding="utf-8"))
        e1c_pairs = {}
        e1c_max = 0.0
        for seed in (0, 1, 2):
            tid = f"D512_H64_wd0p00_s{seed}"
            rec = trajectory_records.get(tid)
            if rec is None or rec.get("status") != "REAL_TRAJECTORY_COMPLETED":
                raise ValueError(f"Missing E1C comparator trajectory {tid}")
            for role, key in (("source_train", "source_train_ce"), ("source_select", "source_select_ce")):
                got = rec["checkpoint_source_train_ce"]["30"] if role == "source_train" else rec["checkpoint_source_select_ce"]["30"]
                ref = e1c_pub["real_data_per_seed"][str(seed)]["final_metrics"][role]["ce"]
                diffs = {}
                for comp in ("uni1", "uni2", "joint"):
                    dd = abs(float(got[comp]) - float(ref[comp]))
                    diffs[comp] = dd
                    e1c_max = max(e1c_max, dd)
                e1c_pairs[f"seed{seed}/{role}"] = {"recomputed_a2l_ce": got, "preserved_e1c_ce": ref, "abs_diffs": diffs}
        if e1c_max > common.E1C_COMPARATOR_TOL:
            raise RuntimeError(f"E1C comparator source-role CE parity exceeded tolerance: {e1c_max} > {common.E1C_COMPARATOR_TOL}")
        valid_records = [(tid, rec) for tid, rec in trajectory_records.items() if rec.get("valid_for_selection") is True]
        if not valid_records:
            raise RuntimeError("No valid completed trajectories available for selection")
        primary_tid, primary_rec = min(
            valid_records,
            key=lambda kv: (float(kv[1]["selected_selection_score_sum_ce_nats"]), int(kv[1]["trajectory"]["candidate_order"])),
        )
        parent_cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        parent_cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        parent_wall = float(time.time() - t0)
        worker_cpu_sum = float(sum(float(r["worker_cpu_seconds_self"]) + float(r["worker_cpu_seconds_children"]) for r in trajectory_records.values() if "worker_cpu_seconds_self" in r))
        selection_status = "A2L_L2_TRAINING_SELECTION_FROZEN_NO_ASSESSMENT_ACCESSED"
        private = {
            "schema_version": "paper_a_a2l_l2_selection_frozen_private_v1",
            "status": selection_status,
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"),
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "authorization_receipt_sha256": common.sha256_file(auth_path),
            "preprocessing_receipt_sha256": common.sha256_file(pre_path),
            "feature_npz_sha256": common.sha256_file(feat_path),
            "code_freeze_check": code_check,
            "grid_specs": specs,
            "worker_launch_order": launch_order,
            "worker_logs": worker_logs,
            "trajectory_records": trajectory_records,
            "failed_trajectories": failed_trajectories,
            "completed_trajectory_count": int(sum(1 for r in trajectory_records.values() if r.get("status") == "REAL_TRAJECTORY_COMPLETED")),
            "valid_for_selection_count": int(len(valid_records)),
            "primary_selected_trajectory_id": primary_tid,
            "primary_selected_epoch": int(primary_rec["selected_epoch"]),
            "primary_selected_selection_score_sum_ce_nats": float(primary_rec["selected_selection_score_sum_ce_nats"]),
            "primary_selected_trajectory": primary_rec["trajectory"],
            "selection_rule": "per-trajectory min (sum source_select CE uni1+uni2+joint, epoch); global primary min (selected score, candidate_order); no assessment roles accessed/read; all 36 trajectories trained once, failures recorded no retry",
            "assessment_feature_files_opened": 0,
            "assessment_roles_accessed": False,
            "roles_loaded_by_all_workers": list(common.SELECTION_ROLES),
            "e1c_comparator_source_ce_parity": {
                "pairs": e1c_pairs,
                "max_abs_diff_nats": float(e1c_max),
                "tolerance_nats": common.E1C_COMPARATOR_TOL,
                "passed": bool(e1c_max <= common.E1C_COMPARATOR_TOL),
            },
            "resources": {
                "parent_cpu_seconds_self": parent_cpu_self,
                "parent_cpu_seconds_children": parent_cpu_child,
                "parent_wall_seconds": parent_wall,
                "worker_cpu_seconds_self_plus_children_sum": worker_cpu_sum,
                "worker_count_attempted": len(specs),
                "worker_count_completed": sum(1 for w in worker_logs.values() if w["returncode"] == 0),
                "worker_count_failed": sum(1 for w in worker_logs.values() if w["returncode"] != 0),
                "gpu_hours": 0.0,
            },
        }
        priv_path = real_root / "selection_frozen_private_v1.json"
        if priv_path.exists():
            raise FileExistsError("Refusing to overwrite existing selection frozen private manifest")
        priv_path.write_text(json.dumps(common.json_safe(private), indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a2l_l2_training_selection_receipt_v1",
            "status": selection_status,
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": private["freeze_receipt_sha256"],
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "authorization_receipt_sha256": private["authorization_receipt_sha256"],
            "preprocessing_receipt_sha256": private["preprocessing_receipt_sha256"],
            "feature_npz_sha256": private["feature_npz_sha256"],
            "grid_specs": specs,
            "worker_launch_order": launch_order,
            "worker_logs": worker_logs,
            "trajectory_records": {
                tid: {k: v for k, v in rec.items() if k != "checkpoint_state_files"} | {"checkpoint_state_files": rec.get("checkpoint_state_files")}
                for tid, rec in trajectory_records.items()
            },
            "failed_trajectories": [{"trajectory_id": r["trajectory"]["trajectory_id"], "status": r["status"]} for r in failed_trajectories],
            "completed_trajectory_count": private["completed_trajectory_count"],
            "valid_for_selection_count": private["valid_for_selection_count"],
            "primary_selected_trajectory_id": primary_tid,
            "primary_selected_epoch": private["primary_selected_epoch"],
            "primary_selected_selection_score_sum_ce_nats": private["primary_selected_selection_score_sum_ce_nats"],
            "primary_selected_trajectory": private["primary_selected_trajectory"],
            "selection_rule": private["selection_rule"],
            "assessment_feature_files_opened": 0,
            "assessment_roles_accessed": False,
            "roles_loaded_by_all_workers": list(common.SELECTION_ROLES),
            "e1c_comparator_source_ce_parity": private["e1c_comparator_source_ce_parity"],
            "code_freeze_check": code_check,
            "resources": private["resources"],
            "private_results_sha256": common.sha256_file(priv_path),
            "private_artifact_namespace": "acmmm-data/paper_a-a2l/real_v1",
            "gpu_hours": 0.0,
        }
        if args.public_selection_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing selection public receipt")
        args.public_selection_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_selection_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log = common.write_versioned_log(log_root, "a2l_real_data_qualification_formal_run", json.dumps({
            "status": selection_status,
            "public_selection_receipt_sha256": common.sha256_file(args.public_selection_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "completed_trajectory_count": private["completed_trajectory_count"],
            "valid_for_selection_count": private["valid_for_selection_count"],
            "primary_selected_trajectory_id": primary_tid,
            "primary_selected_epoch": private["primary_selected_epoch"],
            "e1c_comparator_max_abs_diff_nats": e1c_max,
            "parent_wall_seconds": parent_wall,
            "worker_cpu_sum": worker_cpu_sum,
        }, indent=2))
        print(json.dumps({
            "status": selection_status,
            "public_selection_receipt_sha256": common.sha256_file(args.public_selection_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "completed_trajectory_count": private["completed_trajectory_count"],
            "valid_for_selection_count": private["valid_for_selection_count"],
            "primary_selected_trajectory_id": primary_tid,
            "primary_selected_epoch": private["primary_selected_epoch"],
            "e1c_comparator_max_abs_diff_nats": e1c_max,
            "worker_cpu_sum": worker_cpu_sum,
            "parent_wall_seconds": parent_wall,
            "log": str(log),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "a2l_real_data_qualification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("run", "worker"), required=True)
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--lsmi-root", type=Path, default=common.LSMI_REF_DEFAULT)
    parser.add_argument("--workers", type=int, default=common.PLANNED_CPU_WORKERS)
    parser.add_argument("--trajectory-index", type=int, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--public-selection-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2L_L2_TRAINING_SELECTION_RECEIPT.json")
    parser.add_argument("--reuse-completed-workers", action="store_true")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    if args.mode == "worker":
        if args.trajectory_index is None:
            raise ValueError("--trajectory-index required for worker mode")
        run_worker(args, stage, log_root)
    else:
        run_parent(args, stage, log_root)


if __name__ == "__main__":
    main()
