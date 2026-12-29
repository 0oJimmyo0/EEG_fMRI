"""P5-B0 Stage B — independent training-only refit verification.

This module is a separate reference implementation.  It does not import the
P5-B0 fitting/sampling/common helpers and does not use archived metric replay.
It independently loads only the 15 verified training-role scans/12 discovery
participants, reconstructs all 192 allocations and all Arm-A inner partitions,
refits all 768 outer configurations using scikit-learn StandardScaler + Ridge,
reconstructs all Arm-A selection curves/selected alphas and compares scalers,
coefficients, intercepts, effective df and predictions on authorized outer
training-only inputs against the privately archived fit artifacts.

No locked-test or development signals/features/targets/outcomes or private test
manifests are accessed; no discovery held-out outcome is scored.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge as SklearnRidge
from sklearn.preprocessing import StandardScaler

P5_DIR = Path(__file__).resolve().parent
WORKTREE = P5_DIR.parents[2]
ROOT = P5_DIR.parents[4]
PRIVATE_ROOT = ROOT / ".work/runs/p5b0-confirmatory"
CONFIG_PATH = P5_DIR / "P5B0_CONFIG.json"
T1_DIR = WORKTREE / "pilot/transfer/t1"

SCAN_RE = re.compile(r"^(sub[^-]+)-scan")
PREDICTION_ABS = 1e-5
PREDICTION_REL = 1e-5
P5B0_CODE_FILES = (
    "p5b0_config.py",
    "p5b0_guard.py",
    "p5b0_common.py",
    "p5b0_sampling.py",
    "p5b0_fitting.py",
    "p5b0_stage_a_training.py",
    "p5b0_verify.py",
    "p5b0_statistics.py",
    "p5b0_stage_b_independent_verify.py",
    "p5b0_stage_c_test_qualification.py",
    "p5b0_stage_d_prediction.py",
    "p5b0_stage_e_scoring.py",
    "test_p5b0.py",
)
PROTOCOL_BINDING_FILES = (
    "P5B0_CONFIG.json",
    "P5B0_FROZEN_PROTOCOL.md",
    "P5B0_SOURCE_AUDIT.md",
    "P5B0_EVALUATION_CONFIG.json",
)
PUBLIC_TRAINING_RECEIPT_FILENAME = "P5B0_TRAINING_EXECUTION_RECEIPT.json"


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any, mode: int = 0o600) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, mode)
    os.replace(tmp, path)
    os.chmod(path, mode)


def participant(scan_id: str) -> str:
    m = SCAN_RE.match(str(scan_id))
    if not m:
        raise ValueError("malformed scan identity")
    return m.group(1)


def det_seed(*parts: Any) -> int:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def local_scan_choice(scans_for_person: list[str]) -> str:
    return sorted(scans_for_person)[0]


def load_independent_training_data(cfg: dict[str, Any]) -> dict[str, Any]:
    """Independent role/hash validation and training-only cache decoding."""
    work = ROOT / ".work/runs"
    p0_dir = work / "primary-cohort-p0"
    p0_manifest_path = p0_dir / "manifest.json"
    if not p0_manifest_path.is_file() or sha_file(p0_manifest_path) != cfg["p0_role_manifest_sha256"]:
        raise PermissionError("P0 role manifest hash mismatch in independent loader")
    p0 = read_json(p0_manifest_path)
    if p0.get("release") != cfg["dataset_revision"]:
        raise PermissionError("dataset revision mismatch in independent loader")
    if p0.get("official_neurobolt_revision") != cfg["official_neurobolt_revision"]:
        raise PermissionError("official NeuroBOLT revision mismatch")
    if p0.get("locked_test_scan_count") != 8:
        raise PermissionError("unexpected locked-test scan count in P0 manifest")
    roles = p0.get("roles", {})
    train = list(roles.get("train", []))
    dev = list(roles.get("dev", []))
    if len(train) != 15 or len(set(train)) != 15 or len(dev) != 6 or len(set(dev)) != 6:
        raise PermissionError("unexpected role counts in P0 manifest")
    train_people = {participant(s) for s in train}
    dev_people = {participant(s) for s in dev}
    if len(train_people) != 12 or len(dev_people) != 5 or train_people & dev_people:
        raise PermissionError("participant role overlap/count error in P0 manifest")
    # Independent outer fold reconstruction from sorted participant keys/scan IDs.
    sorted_train = sorted(train)
    people = sorted(train_people)
    order = np.random.default_rng(int(cfg["fold_seed"])).permutation(people).tolist()
    folds = []
    for i in range(int(cfg["universes"])):
        held_people = set(order[i * 3:(i + 1) * 3])
        fit_ids = tuple(s for s in sorted_train if participant(s) not in held_people)
        held_ids = tuple(s for s in sorted_train if participant(s) in held_people)
        folds.append((fit_ids, held_ids))
    if len(folds) != 4 or any(len({s for s in fit}) != len(fit) for fit, _ in folds):
        raise ValueError("fold reconstruction error")
    p0_folds = p0.get("folds", [])
    if len(p0_folds) != 4:
        raise ValueError("P0 fold record missing")
    for (fit_ids, held_ids), rec in zip(folds, p0_folds):
        if {participant(s) for s in fit_ids} != {participant(s) for s in rec["train"]} or {participant(s) for s in held_ids} != {participant(s) for s in rec["validation"]}:
            raise ValueError("independent folds disagree with P0 participant partition")

    # Provenance/seal hashes.
    s1_path = ROOT / ".work/icml-s0r/pilot/icml_privileged/S1_CONFIG_V1.json"
    s1 = read_json(s1_path)
    feature_verification_path = p0_dir / "feature-verification.json"
    identity_path = p0_dir / "correction-v2/feature-identity-v2-private.json"
    seal_path = p0_dir / "correction-v2/baseline-code-seal-v9.json"
    if sha_file(feature_verification_path) != s1["existing_feature_families"]["feature_verification_sha256"]:
        raise ValueError("feature-verification hash mismatch")
    if sha_file(identity_path) != s1["existing_feature_families"]["feature_identity_sha256"]:
        raise ValueError("feature-identity hash mismatch")
    if sha_file(seal_path) != s1["existing_feature_families"]["baseline_code_seal_sha256"]:
        raise ValueError("seal hash mismatch")
    identity = read_json(identity_path)
    if identity.get("status") != "passed" or identity.get("locked_test_read") or identity.get("development_bold_read"):
        raise PermissionError("feature identity receipt not training-only")
    fv = read_json(feature_verification_path)
    extraction = fv["extraction"]
    if extraction.get("official_repository_revision") != "b9e961003214326972c567eff390e75b0287e32a":
        raise ValueError("CBraMod official source revision mismatch")
    if extraction.get("checkpoint_sha256") != "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178":
        raise ValueError("CBraMod checkpoint hash mismatch")
    if int(extraction.get("random_seed", -1)) != 12345:
        raise ValueError("random encoder seed mismatch")
    cb_manifest = read_json(work / "cbramod-pilot/manifest.json")
    chan_hash = hashlib.sha256(json.dumps(cb_manifest["channels"], separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    roi_hash = hashlib.sha256(json.dumps(cb_manifest["roi_order"], separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    if chan_hash != s1["dataset"]["channel_order_sha256"] or roi_hash != s1["dataset"]["roi_order_sha256"]:
        raise ValueError("channel/ROI order registry mismatch")
    if len(cb_manifest.get("roi_order", [])) != 64:
        raise ValueError("ROI order count mismatch")

    stage_d_path = work / "stage-d-v1/upstream-extraction.json"
    stage_d = read_json(stage_d_path)["runs"]
    unebolt = read_json(work / "unebolt-pilot/cbramod-upstream.json")["runs"]
    new_records = fv.get("new_records", {})
    new_root = p0_dir / "cbramod-missing-retry1"
    context_root = work / "neurobolt-round2/context"
    pooled_root = work / "stage-d-v1/upstream"
    pre_root = work / "unebolt-pilot/cbramod-upstream"

    records: dict[str, dict[str, Any]] = {}
    for scan in train:
        if scan not in p0.get("caches", {}) or scan not in p0.get("sources", {}):
            raise ValueError("training scan absent from sealed P0 manifest")
        ctx_hash = p0["caches"][scan]["context_sha256"]
        ctx_path = context_root / f"{scan}.npz"
        if sha_file(ctx_path) != ctx_hash:
            raise ValueError("context cache hash mismatch")
        with np.load(ctx_path, allow_pickle=False) as z:
            frames = np.asarray(z["frames"])
            triggers = np.asarray(z["trigger_samples"])
            target = np.asarray(z["bold"], dtype=np.float64)
        if target.shape != (567, 64) or not np.isfinite(target).all():
            raise ValueError("target shape/finiteness mismatch")
        if frames.shape != (567,) or triggers.shape != (567,) or np.any(np.diff(frames) != 1) or not np.all(np.diff(triggers) > 0) or not np.allclose(np.diff(triggers), 420, atol=2, rtol=0):
            raise ValueError("frame/trigger order mismatch")

        entry = stage_d.get(scan)
        if not entry or entry.get("source") != ctx_hash:
            raise ValueError("stage-D provenance mismatch")
        pooled_path = pooled_root / f"{scan}-pooled.npz"
        if sha_file(pooled_path) != entry["pooled"]:
            raise ValueError("pooled feature cache hash mismatch")
        with np.load(pooled_path, allow_pickle=False) as z:
            spectral = np.asarray(z["spectral"])
            p_frames = np.asarray(z["frames"])
            p_triggers = np.asarray(z["trigger_samples"])
        if not (np.array_equal(p_frames, frames) and np.array_equal(p_triggers, triggers)):
            raise ValueError("band-power frame alignment mismatch")
        if spectral.shape[:1] != (567,) or spectral.ndim != 4:
            raise ValueError("unexpected spectral cache shape")
        band_power = spectral.transpose(0, 2, 1, 3).reshape(567, -1).astype(np.float64, copy=False)
        if band_power.shape != (567, 520) or not np.isfinite(band_power).all():
            raise ValueError("band-power feature shape/finiteness invalid")

        candidates = []
        if scan in unebolt:
            rec = unebolt[scan]
            candidates.append((pre_root / f"{scan}.npz", rec.get("source_context_sha256", rec.get("source")), rec.get("sha256")))
        key = f"pretrained:{scan}"
        if key in new_records:
            rec = new_records[key]
            candidates.append((new_root / f"pretrained-{scan}.npz", rec.get("source_context_sha256", rec.get("source")), rec.get("sha256")))
        if len(candidates) != 1:
            raise ValueError("ambiguous/missing pretrained CBraMod training feature source")
        cb_path, cb_source, cb_sha = candidates[0]
        if cb_source != ctx_hash or sha_file(cb_path) != cb_sha:
            raise ValueError("pretrained CBraMod cache provenance/hash mismatch")
        with np.load(cb_path, allow_pickle=False) as z:
            cb_frames = np.asarray(z["frames"])
            cb_triggers = np.asarray(z["triggers"])
            pretrained = np.asarray(z["features"], dtype=np.float64)
        if not (np.array_equal(cb_frames, frames) and np.array_equal(cb_triggers, triggers)):
            raise ValueError("CBraMod frame/trigger alignment mismatch")
        if pretrained.shape != (567, 800) or not np.isfinite(pretrained).all():
            raise ValueError("pretrained CBraMod feature shape/finiteness invalid")
        records[scan] = {
            "scan_id": scan,
            "participant": participant(scan),
            "frames": frames,
            "triggers": triggers,
            "target": target,
            "features": {"band_power": band_power, "pretrained_cbramod": pretrained},
        }
    if len(records) != 15 or len({r["participant"] for r in records.values()}) != 12:
        raise ValueError("independent training coverage incomplete")
    return {
        "records": records,
        "train_scans": train,
        "folds": folds,
        "p0_manifest_sha256": sha_file(p0_manifest_path),
        "feature_verification_sha256": sha_file(feature_verification_path),
        "identity_sha256": sha_file(identity_path),
        "seal_sha256": sha_file(seal_path),
        "stage_d_manifest_sha256": sha_file(stage_d_path),
        "cbramod_manifest_sha256": sha_file(work / "cbramod-pilot/manifest.json"),
        "roi_order_sha256": roi_hash,
        "channel_order_sha256": chan_hash,
    }


def independent_bibd(universe: int, people: list[str], seed: int) -> list[list[str]]:
    ordered = sorted(people)
    order_seed = det_seed("p5-fold-order", seed, universe)
    perm = [str(x) for x in np.random.default_rng(order_seed).permutation(ordered).tolist()]
    blocks = []
    for m in range(3):
        for b in range(3):
            pts = [3 * x + ((m * x + b) % 3) for x in range(3)]
            blocks.append(sorted(perm[i] for i in pts))
    for c in range(3):
        pts = [3 * c + y for y in range(3)]
        blocks.append(sorted(perm[i] for i in pts))
    return blocks


def independent_quantile(universe: int, draw: int, person: str, seed: int) -> float:
    payload = f"p5-start|{seed}|{universe}|{draw}|{person}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / float(1 << 64)


def independent_inner_parts(people: list[str], seed: int) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    ordered = sorted(people)
    n = len(ordered)
    s = det_seed("p5-inner3", seed, *ordered)
    order = [str(x) for x in np.random.default_rng(s).permutation(ordered).tolist()]
    size = n // 3
    result = []
    for k in range(3):
        val = tuple(order[k * size:(k + 1) * size])
        fit = tuple(p for p in order if p not in set(val))
        result.append((tuple(sorted(fit)), tuple(sorted(val))))
    return result


def independent_allocations(folds, records: dict[str, dict[str, Any]], cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    by_id = records
    allocations = {}
    support_frames = int(cfg["support_frame_count"])
    frames_map = cfg["frames_per_participant"]
    seed = int(cfg["seed"])
    for u, (fit_ids, held_ids) in enumerate(folds):
        held_people = {participant(s) for s in held_ids}
        universe_people = sorted({participant(s) for s in fit_ids})
        if len(universe_people) != 9:
            raise ValueError("universe participant count mismatch")
        blocks = independent_bibd(u, universe_people, seed)
        for d in range(int(cfg["draws"])):
            for budget in cfg["budgets"]:
                for n in cfg["n_participants"]:
                    selected = universe_people if n == 9 else sorted(blocks[d])
                    length = int(frames_map[str(budget)][str(n)])
                    entries = []
                    for person in sorted(selected):
                        choices = sorted(sid for sid in fit_ids if participant(sid) == person)
                        if not choices:
                            raise ValueError("participant has no universe scan")
                        scan_id = local_scan_choice(choices)
                        q = independent_quantile(u, d, person, seed)
                        start = int(math.floor(q * (support_frames - length + 1)))
                        end = start + length
                        entries.append({
                            "participant": person,
                            "scan_id": scan_id,
                            "start_quantile": float(q),
                            "segment_start": start,
                            "segment_end": end,
                            "length": length,
                        })
                    d_id = f"p5b0-u{u}-d{d:02d}-b{budget}-n{n}"
                    payload = {
                        "universe": u,
                        "budget": int(budget),
                        "n_participants": int(n),
                        "frames_per_participant": int(length),
                        "entries": [[e["participant"], e["scan_id"], e["length"], e["segment_start"], e["segment_end"]] for e in sorted(entries, key=lambda x: (x["participant"], x["scan_id"]))],
                    }
                    key = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
                    allocations[d_id] = {
                        "allocation_id": d_id,
                        "universe": int(u),
                        "draw": int(d),
                        "budget": int(budget),
                        "n_participants": int(n),
                        "frames_per_participant": int(length),
                        "allocation_key": key,
                        "entries": entries,
                    }
    if len(allocations) != int(cfg["expected_canonical_allocations"]):
        raise ValueError("independent allocation count mismatch")
    return allocations


def _independent_scaled_nmse(pred: np.ndarray, target: np.ndarray, var_in: np.ndarray) -> float:
    residual = target - pred
    return float(np.mean(np.mean(residual * residual, axis=0) / var_in))


def _independent_svd_ridge_predictions(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    alphas_actual: list[float],
    x_val: np.ndarray,
) -> list[np.ndarray]:
    """Standalone numerically stable SVD Ridge predictions (for inner curves).

    A normal-equations/covariance eigendecomposition loses precision for the
    nearly rank-deficient low-rank band-power design at the tiny inner alpha
    1e-7*n_fit; SVD of the standardized training design avoids squaring its
    condition number.  This routine does not import or call P5-B0 helpers.
    """
    scaler = StandardScaler().fit(x_fit)
    xs = scaler.transform(x_fit)
    xv = scaler.transform(x_val)
    y_mean = y_fit.mean(axis=0)
    u, singular, vt = np.linalg.svd(xs, full_matrices=False)
    projection = u.T @ (y_fit - y_mean)
    s2 = singular * singular
    out = []
    for t in alphas_actual:
        t = float(t)
        if not np.isfinite(t) or t <= 0:
            raise ValueError("invalid independent inner Ridge penalty")
        factors = singular / (s2 + t)
        coef = vt.T @ (factors[:, None] * projection)
        out.append(xv @ coef + y_mean)
    return out


def _independent_solve_df(singular: np.ndarray, target: float) -> float:
    s = np.asarray(singular, dtype=np.float64)
    s2 = s * s
    rank = int(np.sum(s > max(1e-12, 1e-12 * float(s[0]) if len(s) else 1e-12)))
    if not (0.0 < target < rank * (1.0 - 1e-9)):
        raise ValueError("independent complexity target infeasible")
    lo, hi = 0.0, 1.0
    while float(np.sum(s2 / (s2 + hi))) > target:
        hi *= 4.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if float(np.sum(s2 / (s2 + mid))) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _independent_df(singular: np.ndarray, t: float) -> float:
    s2 = np.asarray(singular, dtype=np.float64) ** 2
    return float(np.sum(s2 / (s2 + float(t))))


_IND_WORKER: dict[str, Any] = {}


def _independent_task(task: tuple[str, str]) -> dict[str, Any]:
    dataset_id, family = task
    cfg = _IND_WORKER["cfg"]
    tols = cfg["tolerances_predeclared"]
    records = _IND_WORKER["records"]
    allocation = _IND_WORKER["allocations"][dataset_id]
    run_dir: Path = _IND_WORKER["run_dir"]
    entries_meta: dict[str, Any] = _IND_WORKER["fit_entries"]
    arm_a = "A_selected_alpha"
    arm_cf = "C_fixed_complexity"
    start_cpu = time.process_time()
    start_wall = time.monotonic()
    support_start, support_stop = (int(x) for x in cfg["support_frames_inclusive"])
    support = np.arange(support_start, support_stop + 1, dtype=np.int64)
    segments = {}
    for entry in allocation["entries"]:
        rec = records[entry["scan_id"]]
        idx = support[int(entry["segment_start"]):int(entry["segment_end"])]
        x = np.asarray(rec["features"][family][idx], dtype=np.float64)
        y = np.asarray(rec["target"][idx], dtype=np.float64)
        if x.shape != (int(entry["length"]), int(cfg["family_dimensions"][family])) or y.shape != (int(entry["length"]), 64):
            raise ValueError("independent allocated segment shape mismatch")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("non-finite independent allocated segment")
        segments[entry["participant"]] = {"x": x, "y": y, "scan_id": entry["scan_id"]}
    budget = int(allocation["budget"])
    entries = allocation["entries"]
    x_outer = np.concatenate([segments[e["participant"]]["x"] for e in entries], axis=0)
    y_outer = np.concatenate([segments[e["participant"]]["y"] for e in entries], axis=0)
    if len(x_outer) != budget or len(y_outer) != budget:
        raise ValueError("independent outer frame count mismatch")
    # Independent Arm A inner selection curves via standalone stable SVD solver.
    people = sorted(e["participant"] for e in entries)
    partitions = independent_inner_parts(people, int(cfg["seed"]))
    alpha_grid = [float(x) for x in cfg["alpha_grid_normalized"]]
    inner_points: dict[float, list[float]] = {a: [] for a in alpha_grid}
    inner_records = []
    for fold_idx, (fit_people, val_people) in enumerate(partitions):
        x_fit = np.concatenate([segments[p]["x"] for p in fit_people], axis=0)
        y_fit = np.concatenate([segments[p]["y"] for p in fit_people], axis=0)
        if len(x_fit) != 2 * budget // 3:
            raise ValueError("independent inner fit frame mismatch")
        if sum(len(segments[p]["x"]) for p in val_people) != budget // 3:
            raise ValueError("independent inner val frame mismatch")
        var_in = y_fit.var(axis=0)
        xval = np.concatenate([segments[p]["x"] for p in val_people], axis=0)
        alphas_actual = [a * len(x_fit) for a in alpha_grid]
        preds = _independent_svd_ridge_predictions(x_fit, y_fit, alphas_actual, xval)
        # validation participant slices in val_people order (one scan each)
        offsets = []
        pos = 0
        for p in val_people:
            ln = len(segments[p]["x"])
            offsets.append((p, pos, pos + ln))
            pos += ln
        fold_scores = {}
        for a, pred in zip(alpha_grid, preds):
            per_person = []
            for p, lo, hi in offsets:
                per_person.append(_independent_scaled_nmse(pred[lo:hi], segments[p]["y"], var_in))
            val_score = float(np.mean(per_person))
            fold_scores[str(a)] = val_score
            inner_points[a].append(val_score)
        inner_records.append({"fold_index": fold_idx, "fit_participants": list(fit_people), "val_participants": list(val_people), "scores": fold_scores})
    ind_curves = {str(a): float(np.mean(inner_points[a])) for a in alpha_grid}
    ind_selected = min(alpha_grid, key=lambda a: (float(ind_curves[str(a)]), a))

    scaler = StandardScaler().fit(x_outer)
    xs = scaler.transform(x_outer)
    singular = np.linalg.svd(xs, compute_uv=False)
    y_mean = y_outer.mean(axis=0)
    result: dict[str, Any] = {
        "task": f"{dataset_id}|{family}",
        "dataset_id": dataset_id,
        "family": family,
        "selected_alpha_independent": float(ind_selected),
        "max_curve_diff": 0.0,
        "alpha_match": True,
        "all_ok": True,
        "failures": [],
        "max_scaler_diff": 0.0,
        "max_coef_diff": 0.0,
        "max_intercept_diff": 0.0,
        "max_pred_abs_diff": 0.0,
        "max_pred_rel_diff": 0.0,
        "max_df_diff": 0.0,
        "max_alpha_norm_rel_diff": 0.0,
        "max_target_rel_error": 0.0,
        "inner_fold_mismatches": 0,
    }
    # Verify Arm A inner selection curves and partitions against stored metadata.
    meta_a_stored = entries_meta[f"{dataset_id}-{family}-{arm_a}"]
    sel_stored = meta_a_stored["selection"]
    if int(sel_stored.get("inner_fold_count", -1)) != 3:
        result["failures"].append("arm_a_inner_fold_count")
    stored_curve = {str(k): float(v) for k, v in sel_stored["alpha_curve_by_string"].items()}
    if set(stored_curve) != set(ind_curves):
        result["failures"].append("arm_a_curve_keys")
    else:
        curve_diff = max(abs(float(ind_curves[k]) - stored_curve[k]) for k in ind_curves)
        result["max_curve_diff"] = float(curve_diff)
        if curve_diff > float(tols["selection_curve_max_abs"]):
            result["failures"].append("selection_curve_tolerance")
    if abs(float(sel_stored["selected_alpha_normalized"]) - float(ind_selected)) > 1e-15:
        result["alpha_match"] = False
        result["failures"].append("selected_alpha_mismatch")
    stored_folds = sel_stored.get("inner_folds", [])
    if len(stored_folds) != len(inner_records):
        result["inner_fold_mismatches"] += 1
        result["failures"].append("inner_fold_count")
    else:
        for sf, ind in zip(stored_folds, inner_records):
            if list(sf["fit_participants"]) != ind["fit_participants"] or list(sf["val_participants"]) != ind["val_participants"]:
                result["inner_fold_mismatches"] += 1
                result["failures"].append("inner_partition_mismatch")
            if int(sf["fit_frames"]) != 2 * budget // 3 or int(sf["val_frames"]) != budget // 3:
                result["inner_fold_mismatches"] += 1
                result["failures"].append("inner_frame_budget")
            stored_scores = {str(k): float(v) for k, v in sf["alpha_scores_by_string"].items()}
            if set(stored_scores) != set(ind["scores"]):
                result["failures"].append("inner_score_keys")
            else:
                d = max(abs(float(ind["scores"][k]) - stored_scores[k]) for k in ind["scores"])
                result["max_curve_diff"] = max(float(result["max_curve_diff"]), float(d))
                if d > float(tols["selection_curve_max_abs"]):
                    result["failures"].append("inner_curve_tolerance")

    # Verify both outer fitted artifacts with independent sklearn refits.
    for arm in (arm_a, arm_cf):
        meta = entries_meta[f"{dataset_id}-{family}-{arm}"]
        artifact_path = run_dir / meta["artifact_file"]
        with np.load(artifact_path, allow_pickle=False) as z:
            stored_mean = np.asarray(z["feature_mean"], dtype=np.float64)
            stored_scale = np.asarray(z["feature_scale"], dtype=np.float64)
            stored_coef = np.asarray(z["coef"], dtype=np.float64)
            stored_intercept = np.asarray(z["intercept"], dtype=np.float64)
            stored_singular = np.asarray(z["outer_singular_values"], dtype=np.float64)
        scaler_diff = max(float(np.max(np.abs(scaler.mean_ - stored_mean))), float(np.max(np.abs(scaler.scale_ - stored_scale))))
        result["max_scaler_diff"] = max(float(result["max_scaler_diff"]), scaler_diff)
        if scaler_diff > float(tols["scaler_max_abs"]):
            result["failures"].append(f"scaler_tolerance_{arm}")
        if arm == arm_a:
            alpha_norm = float(meta["alpha_normalized"])
            if abs(alpha_norm - float(ind_selected)) > 1e-15:
                result["alpha_match"] = False
                result["failures"].append("arm_a_outer_alpha_mismatch")
            t_actual = alpha_norm * budget
        else:
            target_df = float(cfg["fixed_complexity_fraction"]) * budget
            t_actual = _independent_solve_df(singular, target_df)
            alpha_norm = t_actual / budget
            rel_target = abs(float(meta["target_df"]) - target_df) / target_df
            result["max_target_rel_error"] = max(float(result["max_target_rel_error"]), float(rel_target))
            if rel_target > 1e-12:
                result["failures"].append("target_df_mismatch")
            ind_df_target = _independent_df(singular, t_actual)
            if abs(ind_df_target - target_df) / target_df > float(tols["complexity_target_max_rel"]):
                result["failures"].append("complexity_target_tolerance")
        if abs(float(meta["alpha_actual"]) - alpha_norm * budget) > 1e-8 * max(1.0, abs(float(meta["alpha_actual"]))):
            result["failures"].append(f"alpha_actual_convention_{arm}")
        alpha_rel = abs(float(meta["alpha_normalized"]) - alpha_norm) / max(1e-300, abs(alpha_norm))
        result["max_alpha_norm_rel_diff"] = max(float(result["max_alpha_norm_rel_diff"]), float(alpha_rel))
        if alpha_rel > float(tols["alpha_norm_max_rel"]):
            result["failures"].append(f"alpha_norm_tolerance_{arm}")
        ind_df = _independent_df(singular, t_actual)
        df_diff = abs(ind_df - float(meta["achieved_df"]))
        result["max_df_diff"] = max(float(result["max_df_diff"]), float(df_diff))
        if df_diff > float(tols["effective_df_max_abs"]):
            result["failures"].append(f"effective_df_tolerance_{arm}")
        # Independent sklearn Ridge reference fit.
        model = SklearnRidge(alpha=float(t_actual), fit_intercept=True, solver="svd")
        model.fit(xs, y_outer)
        ind_coef = np.asarray(model.coef_, dtype=np.float64).T
        ind_intercept = np.asarray(model.intercept_, dtype=np.float64)
        coef_diff = float(np.max(np.abs(ind_coef - stored_coef)))
        int_diff = float(np.max(np.abs(ind_intercept - stored_intercept)))
        result["max_coef_diff"] = max(float(result["max_coef_diff"]), coef_diff)
        result["max_intercept_diff"] = max(float(result["max_intercept_diff"]), int_diff)
        if coef_diff > float(tols["coef_max_abs"]):
            result["failures"].append(f"coef_tolerance_{arm}")
        if int_diff > float(tols["intercept_max_abs"]):
            result["failures"].append(f"intercept_tolerance_{arm}")
        # Predictions on authorized outer training-only feature inputs using stored params.
        stored_pred = ((x_outer - stored_mean) / stored_scale) @ stored_coef + stored_intercept
        ref_pred = model.predict(xs)
        diff = np.abs(stored_pred - ref_pred)
        max_abs = float(np.max(diff))
        max_rel = float(np.max(diff / np.maximum(1.0, np.abs(ref_pred))))
        result["max_pred_abs_diff"] = max(float(result["max_pred_abs_diff"]), max_abs)
        result["max_pred_rel_diff"] = max(float(result["max_pred_rel_diff"]), max_rel)
        if max_abs > float(tols["prediction_max_abs"]) or max_rel > float(tols["prediction_max_rel"]):
            result["failures"].append(f"prediction_tolerance_{arm}")
        if not np.isfinite(stored_coef).all() or not np.isfinite(stored_intercept).all() or not np.isfinite(stored_pred).all():
            result["failures"].append(f"nonfinite_fit_{arm}")

    result["all_ok"] = len(result["failures"]) == 0
    result["wall_seconds"] = float(time.monotonic() - start_wall)
    result["cpu_seconds"] = float(time.process_time() - start_cpu)
    return result


def run_independent_verify(workers: int = 8, run_id: str = "run_01") -> dict[str, Any]:
    start_wall = time.monotonic()
    start_cpu = time.process_time()
    cfg = read_json(CONFIG_PATH)
    if cfg.get("schema") != "p5b0-confirmatory-freeze-v1" or cfg.get("stage") != "P5-B0":
        raise PermissionError("unexpected P5-B0 configuration")
    if cfg.get("public_private_boundary", {}).get("locked_test_read") is not False:
        raise PermissionError("configuration is not locked-test-free")
    run_dir = (PRIVATE_ROOT / run_id).resolve()
    if not run_dir.is_relative_to(PRIVATE_ROOT.resolve()) or not run_dir.is_dir():
        raise PermissionError("missing/outside P5-B0 private run directory")
    private_exec_path = run_dir / "training_execution_private.json"
    fit_manifest_path = run_dir / "fit_manifest_private.json"
    alloc_path = run_dir / "allocations_private.json"
    ref_path = run_dir / "reference_variances_private.npz"
    for path in (private_exec_path, fit_manifest_path, alloc_path, ref_path):
        if not path.is_file():
            raise PermissionError(f"required private artifact missing: {path.name}")
    private_exec = read_json(private_exec_path)
    if private_exec.get("schema") != "p5b0-training-execution-private-v1" or private_exec.get("status") != "TRAINING_ONLY_FITS_COMPLETE":
        raise PermissionError("unexpected private execution receipt schema/status")
    if cfg.get("public_private_boundary", {}).get("locked_test_read") is not False:
        raise PermissionError("locked-test access not allowed")
    if private_exec.get("locked_test_access") is not False or private_exec.get("development_access") is not False:
        raise PermissionError("private execution receipt is not training-only")
    if private_exec.get("starting_commit") != cfg.get("starting_commit") or private_exec.get("dataset_revision") != cfg.get("dataset_revision"):
        raise PermissionError("private execution receipt provenance mismatch")
    readiness_path = Path(private_exec["readiness_receipt_path"])
    if not readiness_path.is_file() or sha_file(readiness_path) != private_exec["readiness_receipt_sha256"]:
        raise PermissionError("training readiness receipt missing/stale")
    readiness = read_json(readiness_path)
    if readiness.get("schema") != "p5b0-readiness-receipt-v1" or readiness.get("readiness_verdict") != "PASS":
        raise PermissionError("readiness receipt not PASS")
    if readiness.get("training_only") is not True:
        raise PermissionError("readiness receipt training-only flag invalid")
    if readiness.get("locked_test_access") is not False or readiness.get("development_access") is not False:
        raise PermissionError("readiness receipt reports unauthorized role access")
    if readiness.get("scientific_outcomes_examined_for_gate") is not False:
        raise PermissionError("readiness receipt is not outcome-independent")
    if readiness.get("starting_commit") != cfg.get("starting_commit"):
        raise PermissionError("readiness starting commit mismatch")
    code_hashes = readiness.get("code_sha256")
    if not isinstance(code_hashes, dict) or set(code_hashes) != set(P5B0_CODE_FILES):
        raise PermissionError("readiness receipt code hash coverage invalid")
    for name in P5B0_CODE_FILES:
        p = P5_DIR / name
        if not p.is_file() or sha_file(p) != code_hashes.get(name):
            raise PermissionError(f"current P5-B0 code differs from readiness freeze: {name}")
    protocol_hashes = readiness.get("protocol_sha256")
    if not isinstance(protocol_hashes, dict) or set(protocol_hashes) != set(PROTOCOL_BINDING_FILES):
        raise PermissionError("readiness receipt protocol hash coverage invalid")
    for name in PROTOCOL_BINDING_FILES:
        p = P5_DIR / name
        if not p.is_file() or sha_file(p) != protocol_hashes.get(name):
            raise PermissionError(f"current P5-B0 protocol/config differs from readiness freeze: {name}")
    canonical_freeze = json.dumps(
        {"code_sha256": code_hashes, "protocol_sha256": protocol_hashes},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    current_freeze_digest = hashlib.sha256(canonical_freeze).hexdigest()
    if readiness.get("freeze_digest") != current_freeze_digest:
        raise PermissionError("readiness freeze digest mismatch")
    if private_exec.get("freeze_digest") != current_freeze_digest:
        raise PermissionError("private execution freeze digest mismatch")
    if private_exec.get("config_sha256") != sha_file(CONFIG_PATH):
        raise PermissionError("private execution config hash mismatch")
    if sha_file(fit_manifest_path) != private_exec["fit_manifest_sha256"]:
        raise PermissionError("fit manifest hash mismatch")
    fit_manifest = read_json(fit_manifest_path)
    if fit_manifest.get("schema") != "p5b0-fit-manifest-private-v1" or fit_manifest.get("stage") != "P5-B0":
        raise PermissionError("unexpected fit manifest schema/stage")
    if fit_manifest.get("config_sha256") != sha_file(CONFIG_PATH):
        raise PermissionError("fit manifest config hash mismatch")
    if fit_manifest.get("freeze_digest") != current_freeze_digest:
        raise PermissionError("fit manifest freeze digest mismatch")
    if fit_manifest.get("readiness_receipt_sha256") != private_exec["readiness_receipt_sha256"]:
        raise PermissionError("fit manifest readiness receipt binding mismatch")
    if fit_manifest.get("dataset_revision") != cfg.get("dataset_revision") or fit_manifest.get("p0_role_manifest_sha256") != cfg.get("p0_role_manifest_sha256"):
        raise PermissionError("fit manifest provenance mismatch")
    if fit_manifest.get("tolerances_predeclared") != cfg.get("tolerances_predeclared"):
        raise PermissionError("fit manifest predeclared tolerances differ from freeze")
    design = fit_manifest.get("design")
    if not isinstance(design, dict) or design.get("passed") is not True:
        raise PermissionError("fit manifest design verification missing/not PASS")
    if (
        int(design.get("canonical_allocations", -1)) != int(cfg["expected_canonical_allocations"])
        or int(design.get("outer_fit_configurations", -1)) != int(cfg["expected_outer_fit_configurations"])
        or int(design.get("arm_a_inner_fold_partitions_total", -1)) != int(cfg["expected_arm_a_inner_partitions"])
    ):
        raise PermissionError("fit manifest design counts differ from freeze")
    if sha_file(alloc_path) != fit_manifest["allocation_manifest_sha256"]:
        raise PermissionError("allocation manifest hash mismatch")
    if sha_file(ref_path) != fit_manifest["reference_variances_sha256"]:
        raise PermissionError("reference variance hash mismatch")
    public_receipt_path = P5_DIR / PUBLIC_TRAINING_RECEIPT_FILENAME
    if not public_receipt_path.is_file():
        raise PermissionError("public training execution receipt missing")
    public_receipt = read_json(public_receipt_path)
    if (
        public_receipt.get("schema") != "p5b0-training-execution-receipt-v1"
        or public_receipt.get("status") != "TRAINING_ONLY_FITS_COMPLETE"
        or public_receipt.get("verdict") != "PASS_TRAINING_ONLY_EXECUTION"
    ):
        raise PermissionError("public training execution receipt schema/status/verdict invalid")
    if public_receipt.get("training_execution_private_receipt_sha256") != sha_file(private_exec_path):
        raise PermissionError("public receipt does not match private execution receipt hash")
    if public_receipt.get("fit_manifest_sha256") != private_exec["fit_manifest_sha256"]:
        raise PermissionError("public receipt fit manifest hash mismatch")
    if public_receipt.get("freeze_digest") != current_freeze_digest:
        raise PermissionError("public receipt freeze digest mismatch")
    if public_receipt.get("locked_test_access") is not False or public_receipt.get("development_access") is not False:
        raise PermissionError("public training receipt is not training-only")
    public_counts = public_receipt.get("counts", {})
    if (
        int(public_counts.get("outer_fit_configurations", -1)) != int(cfg["expected_outer_fit_configurations"])
        or int(public_counts.get("fit_artifact_count", -1)) != int(cfg["expected_outer_fit_configurations"])
        or int(public_counts.get("arm_a_inner_fold_partitions", -1)) != int(cfg["expected_arm_a_inner_partitions"])
    ):
        raise PermissionError("public training receipt counts differ from freeze")
    entries = fit_manifest["entries"]
    if len(entries) != int(cfg["expected_outer_fit_configurations"]):
        raise ValueError("unexpected archived fit entry count")
    expected_arms = set(cfg["arms"])
    if {e["arm"] for e in entries.values()} != expected_arms:
        raise ValueError("unexpected archived arm set")
    # Verify entry artifact hashes/sizes and no unexpected artifact files.
    fit_dir = run_dir / "fit_artifacts"
    expected_files = {Path(e["artifact_file"]).name for e in entries.values()}
    actual_files = {p.name for p in fit_dir.glob("*.npz")}
    if actual_files != expected_files:
        raise ValueError("unexpected or missing fit artifact files")
    for e in entries.values():
        artifact_path = run_dir / e["artifact_file"]
        if sha_file(artifact_path) != e["artifact_sha256"] or artifact_path.stat().st_size != int(e["artifact_bytes"]):
            raise ValueError("fit artifact hash/size mismatch")
    # Independent data loading/role/source/cache/feature/target verification.
    data = load_independent_training_data(cfg)
    records = data["records"]
    folds = data["folds"]
    allocations = independent_allocations(folds, records, cfg)
    stored_alloc_doc = read_json(alloc_path)
    if stored_alloc_doc.get("schema") != "p5b0-allocations-private-v1":
        raise ValueError("unexpected archived allocation manifest schema")
    if stored_alloc_doc.get("config_sha256") != sha_file(CONFIG_PATH):
        raise ValueError("archived allocation manifest config hash mismatch")
    if stored_alloc_doc.get("counts", {}).get("canonical_allocations") != len(allocations):
        raise ValueError("archived allocation manifest count mismatch")
    stored_alloc_payload = stored_alloc_doc["allocations"]
    if set(stored_alloc_payload) != set(allocations):
        raise ValueError("independent allocation ids differ from archived allocations")
    for aid, alloc in allocations.items():
        stored = stored_alloc_payload[aid]
        for key in ("universe", "draw", "budget", "n_participants", "frames_per_participant", "allocation_key", "entries", "allocation_id"):
            if stored.get(key) != alloc.get(key):
                raise ValueError(f"independent allocation mismatch for {aid}/{key}")
    # Reference variances independent reconstruction.
    support = np.arange(int(cfg["support_frames_inclusive"][0]), int(cfg["support_frames_inclusive"][1]) + 1, dtype=np.int64)
    with np.load(ref_path, allow_pickle=False) as z:
        ref_arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
    max_ref_abs = 0.0
    max_ref_rel = 0.0
    for u, (fit_ids, _) in enumerate(folds):
        joined = np.concatenate([records[sid]["target"][support] for sid in fit_ids], axis=0)
        mean = joined.mean(axis=0)
        var = joined.var(axis=0)
        for suffix, expected in (("mean", mean), ("variance", var)):
            actual = ref_arrays[f"universe_{u}_{suffix}"]
            diff = np.max(np.abs(actual - expected))
            rel = float(np.max(np.abs(actual - expected) / np.maximum(1.0, np.abs(expected))))
            max_ref_abs = max(max_ref_abs, float(diff))
            max_ref_rel = max(max_ref_rel, float(rel))
            if diff > float(cfg["tolerances_predeclared"]["reference_variance_max_abs"]) or rel > float(cfg["tolerances_predeclared"]["reference_variance_max_rel"]):
                raise ValueError("training reference variance mismatch")
    # Verify fit manifest metadata fields and expected config map.
    expected_configs = {}
    for aid, alloc in allocations.items():
        for family in cfg["families"]:
            for arm in cfg["arms"]:
                artifact_id = f"{aid}-{family}-{arm}"
                config_id = f"{aid}|{family}|{arm}"
                expected_configs[artifact_id] = {
                    "config_id": config_id, "dataset_id": aid,
                    "universe": alloc["universe"], "draw": alloc["draw"],
                    "budget": alloc["budget"], "n_participants": alloc["n_participants"],
                    "family": family, "arm": arm, "allocation_key": alloc["allocation_key"],
                }
    if set(entries) != set(expected_configs):
        raise ValueError("archived configurations differ from expected 768")
    for artifact_id, exp in expected_configs.items():
        e = entries[artifact_id]
        for key, val in exp.items():
            if e.get(key) != val:
                raise ValueError(f"fit manifest metadata mismatch for {artifact_id}/{key}")
    if len({e["config_id"] for e in entries.values()}) != len(entries):
        raise ValueError("duplicate config id in fit manifest")
    if int(private_exec.get("fit_artifact_count", -1)) != len(entries):
        raise ValueError("private execution artifact count mismatch")

    tasks = [(aid, family) for aid in sorted(allocations) for family in cfg["families"]]
    if len(tasks) != int(cfg["expected_dataset_family_combinations"]):
        raise ValueError("independent task count mismatch")
    global _IND_WORKER
    _IND_WORKER = {
        "cfg": cfg,
        "records": records,
        "allocations": allocations,
        "run_dir": run_dir,
        "fit_entries": entries,
    }
    results = []
    failed_receipt_path = run_dir / "independent_refit_failed_private.json"
    try:
        if int(workers) == 1:
            for idx, task in enumerate(tasks, start=1):
                results.append(_independent_task(task))
                if idx % 32 == 0 or idx == len(tasks):
                    print(f"P5-B0 independent refit progress {idx}/{len(tasks)}", flush=True)
        else:
            with mp.get_context("fork").Pool(processes=int(workers)) as pool:
                for idx, row in enumerate(pool.imap_unordered(_independent_task, tasks, chunksize=1), start=1):
                    results.append(row)
                    if idx % 32 == 0 or idx == len(tasks):
                        print(f"P5-B0 independent refit progress {idx}/{len(tasks)}", flush=True)
    except Exception as exc:
        write_json(failed_receipt_path, {
            "schema": "p5b0-independent-refit-failed-v1",
            "status": "INDEPENDENT_REFIT_FAILED",
            "error": f"{type(exc).__name__}: {exc}",
            "completed_tasks": len(results),
            "planned_tasks": len(tasks),
        })
        raise
    if len(results) != len(tasks):
        raise RuntimeError("independent refit tasks incomplete")
    failures = []
    for r in results:
        if not r["all_ok"]:
            failures.extend([f"{r['task']}:{f}" for f in r["failures"]])
    aggregate = {
        "schema": "p5b0-independent-refit-private-v1",
        "stage": "P5-B0",
        "status": "INDEPENDENT_REFIT_COMPLETE" if not failures else "INDEPENDENT_REFIT_FAILED",
        "verdict": "PASS" if not failures else "FAIL",
        "independent_reference": "Separately coded loader/allocation/inner-partition/effective-df implementation plus scikit-learn StandardScaler + Ridge(solver='svd') for all 768 outer refits; standalone numerically stable SVD Ridge solver for all Arm-A inner curves; no shared P5-B0 fitting/sampling helpers, no archived metric replay",
        "starting_commit": cfg["starting_commit"],
        "config_sha256": sha_file(CONFIG_PATH),
        "freeze_digest": current_freeze_digest,
        "fit_manifest_sha256": private_exec["fit_manifest_sha256"],
        "training_execution_public_receipt_sha256": sha_file(public_receipt_path),
        "training_execution_private_sha256": sha_file(private_exec_path),
        "readiness_receipt_sha256": private_exec["readiness_receipt_sha256"],
        "independent_loader_sha256s": {
            "p0_manifest": data["p0_manifest_sha256"],
            "feature_verification": data["feature_verification_sha256"],
            "feature_identity": data["identity_sha256"],
            "baseline_seal": data["seal_sha256"],
            "stage_d_manifest": data["stage_d_manifest_sha256"],
            "cbramod_manifest": data["cbramod_manifest_sha256"],
            "roi_order_sha256": data["roi_order_sha256"],
            "channel_order_sha256": data["channel_order_sha256"],
        },
        "counts": {
            "training_participants": 12,
            "training_scans": 15,
            "universes": 4,
            "draws": 12,
            "canonical_allocations_reconstructed": len(allocations),
            "outer_configurations_refit": len(results) * len(cfg["arms"]),
            "arm_a_inner_partitions_reconstructed": len(tasks) * 3,
            "arm_a_selection_curves_reconstructed": len(tasks),
            "dataset_family_tasks": len(tasks),
        },
        "predeclared_tolerances": cfg["tolerances_predeclared"],
        "max_differences": {
            "scaler_max_abs": max(float(r["max_scaler_diff"]) for r in results),
            "coef_max_abs": max(float(r["max_coef_diff"]) for r in results),
            "intercept_max_abs": max(float(r["max_intercept_diff"]) for r in results),
            "prediction_max_abs": max(float(r["max_pred_abs_diff"]) for r in results),
            "prediction_max_rel": max(float(r["max_pred_rel_diff"]) for r in results),
            "selection_curve_max_abs": max(float(r["max_curve_diff"]) for r in results),
            "effective_df_max_abs": max(float(r["max_df_diff"]) for r in results),
            "alpha_norm_max_rel": max(float(r["max_alpha_norm_rel_diff"]) for r in results),
            "complexity_target_max_rel": max(float(r["max_target_rel_error"]) for r in results),
            "reference_variance_max_abs": float(max_ref_abs),
            "reference_variance_max_rel": float(max_ref_rel),
        },
        "selection_alpha_all_exact_match": all(bool(r["alpha_match"]) for r in results),
        "inner_fold_mismatches_total": int(sum(int(r["inner_fold_mismatches"]) for r in results)),
        "failure_count": len(failures),
        "failures": failures[:100],
        "per_task_records": results,
        "resource": {
            "workers": int(workers),
            "wall_seconds": float(time.monotonic() - start_wall),
            "parent_cpu_seconds": float(time.process_time() - start_cpu),
            "sum_worker_cpu_seconds": float(sum(float(r["cpu_seconds"]) for r in results)),
            "sum_worker_wall_seconds": float(sum(float(r["wall_seconds"]) for r in results)),
            "max_rss_kb_parent": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "allocated_equivalent_cpu_core_hours": float((time.monotonic() - start_wall) * int(workers) / 3600.0),
        },
        "locked_test_access": False,
        "development_access": False,
        "discovery_heldout_scoring": False,
    }
    aggregate["resource"]["total_measured_cpu_seconds"] = float(
        aggregate["resource"]["parent_cpu_seconds"] + aggregate["resource"]["sum_worker_cpu_seconds"]
    )
    aggregate["resource"]["measured_cpu_core_hours"] = float(
        aggregate["resource"]["total_measured_cpu_seconds"] / 3600.0
    )
    agg_path = run_dir / "independent_refit_private.json"
    write_json(agg_path, aggregate, mode=0o600)
    aggregate["report_path"] = str(agg_path)
    aggregate["report_sha256"] = sha_file(agg_path)
    if failures:
        print(f"P5-B0 independent refit FAIL: {len(failures)} failures", flush=True)
        raise RuntimeError(f"P5-B0 independent refit failed with {len(failures)} failures")
    print(
        f"P5-B0 independent refit PASS: refit={aggregate['counts']['outer_configurations_refit']} "
        f"inner={aggregate['counts']['arm_a_inner_partitions_reconstructed']} "
        f"max_coef_abs={aggregate['max_differences']['coef_max_abs']:.3e} "
        f"max_pred_abs={aggregate['max_differences']['prediction_max_abs']:.3e} "
        f"report_sha256={aggregate['report_sha256']}",
        flush=True,
    )
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run-id", default="run_01")
    args = parser.parse_args()
    run_independent_verify(workers=args.workers, run_id=args.run_id)


if __name__ == "__main__":
    main()
