"""P5-B0 Stage E — future one-shot target decoding, scoring and frozen statistics.

Implemented and tested on synthetic fixtures only during P5-B0.  Production
calls fail closed unless a valid future P5-B1 authorization/readiness receipt
and exact private locked-test allowlist exist, and unless a hash-bound Stage D
prediction manifest is bound by both authorization and readiness receipts before
target decoding.  Uses the unchanged P5-A SAP and frozen classification.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

P5_DIR = Path(__file__).resolve().parent
if str(P5_DIR) not in sys.path:
    sys.path.insert(0, str(P5_DIR))

from p5b0_guard import (
    PRIVATE_ROOT,
    json_read,
    require_future_authorization,
    sha256_file,
    write_json,
)
from p5b0_statistics import (
    bootstrap_participant_statistic,
    classify_internal_result,
    exact_sign_flip,
    participant_macro_scores,
)


def _support_indices(cfg: dict[str, Any]) -> list[int]:
    if "support_frame_indices" in cfg:
        return [int(x) for x in cfg["support_frame_indices"]]
    lo, hi = (int(x) for x in cfg["support_frames_inclusive"])
    return list(range(lo, hi + 1))


def _mean_participant_values(by_participant: dict[str, float]) -> dict[str, float]:
    return {p: float(by_participant[p]) for p in sorted(by_participant)}


def _interaction_summary(
    entries: dict[str, Any],
    scores: dict[str, dict[str, float]],
    *,
    cfg: dict[str, Any],
    arm: str,
    budget: int,
) -> dict[str, Any]:
    families = list(cfg["families"])
    n_values = list(cfg["n_participants"])
    if set(families) != {"band_power", "pretrained_cbramod"} or set(n_values) != {3, 9}:
        raise PermissionError("unexpected primary family/N evaluation config")
    universes = int(cfg["expected_universes"])
    draws = int(cfg["expected_draws"])
    condition: dict[tuple[str, int], dict[str, float]] = {}
    for fam in ("band_power", "pretrained_cbramod"):
        for n in (3, 9):
            relevant = [
                aid for aid, meta in entries.items()
                if meta["arm"] == arm and int(meta["budget"]) == int(budget)
                and meta["family"] == fam and int(meta["n_participants"]) == int(n)
            ]
            expected = universes * draws
            if len(relevant) != expected:
                raise PermissionError(f"incomplete evaluation condition arm={arm} budget={budget} fam={fam} n={n}: {len(relevant)} != {expected}")
            pairs = {(int(entries[aid]["universe"]), int(entries[aid]["draw"])) for aid in relevant}
            if pairs != {(u, d) for u in range(universes) for d in range(draws)}:
                raise PermissionError("universe/draw grid incomplete for evaluation condition")
            people = sorted(scores[relevant[0]])
            if any(set(scores[aid]) != set(people) for aid in relevant):
                raise PermissionError("participant coverage differs across evaluation artifacts")
            condition[(fam, n)] = {
                p: float(np.mean([scores[aid][p] for aid in relevant])) for p in people
            }
    people = sorted(condition[("band_power", 3)])
    if len(people) != 5:
        raise PermissionError("evaluation must cover exactly five participants")
    participant_interactions = {
        p: (
            (condition[("band_power", 9)][p] - condition[("pretrained_cbramod", 9)][p])
            - (condition[("band_power", 3)][p] - condition[("pretrained_cbramod", 3)][p])
        )
        for p in people
    }
    values = [float(participant_interactions[p]) for p in people]
    interaction = float(np.mean(values))
    sign = exact_sign_flip(values)
    boot = bootstrap_participant_statistic(
        np.asarray(values, dtype=np.float64),
        n_resamples=int(cfg.get("bootstrap_resamples", 10000)),
        seed=int(cfg.get("bootstrap_seed", 20261221)),
    )
    classification = classify_internal_result(interaction, values)
    return {
        "arm": arm,
        "budget": int(budget),
        "participant_interactions_sorted": sorted(values),
        "participant_interactions_by_anonymous_index": values,
        "participant_count": len(values),
        "interaction": interaction,
        "negative_participant_count": sum(1 for v in values if v < 0.0),
        "exact_sign_flip": sign,
        "participant_bootstrap_descriptive": boot,
        "classification": classification,
        "condition_nmse_mean": {
            f"BP_N{n}": float(np.mean(list(condition[("band_power", n)].values())))
            for n in (3, 9)
        } | {
            f"PT_N{n}": float(np.mean(list(condition[("pretrained_cbramod", n)].values())))
            for n in (3, 9)
        },
        "absolute_N3_minus_N9_BP": float(
            np.mean([condition[("band_power", 3)][p] - condition[("band_power", 9)][p] for p in people])
        ),
        "absolute_N3_minus_N9_PT": float(
            np.mean([condition[("pretrained_cbramod", 3)][p] - condition[("pretrained_cbramod", 9)][p] for p in people])
        ),
    }


def run_stage_e(
    config_path: Path | None = None,
    prediction_manifest_path: Path | None = None,
    target_archive_path: Path | None = None,
    qualification_receipt_path: Path | None = None,
    fit_manifest_path: Path | None = None,
    reference_variances_path: Path | None = None,
    auth_path: Path | None = None,
    readiness_path: Path | None = None,
    allowlist_path: Path | None = None,
    private_root: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    guard = require_future_authorization(
        "E", config_path=config_path, auth_path=auth_path,
        readiness_path=readiness_path, allowlist_path=allowlist_path,
        private_root=private_root,
    )
    cfg = json_read(guard["config_path"])
    auth = guard["authorization"]
    readiness = guard["readiness"]
    allowed_root = Path(private_root) if private_root is not None else PRIVATE_ROOT
    if prediction_manifest_path is None or target_archive_path is None or qualification_receipt_path is None:
        raise PermissionError("Stage E requires frozen prediction manifest, qualification receipt and target archive")
    prediction_manifest_path = Path(prediction_manifest_path)
    target_archive_path = Path(target_archive_path)
    qualification_receipt_path = Path(qualification_receipt_path)
    for p in (prediction_manifest_path, target_archive_path, qualification_receipt_path):
        if not p.is_file():
            raise PermissionError("Stage E required file missing")
    pred_sha = sha256_file(prediction_manifest_path)
    if pred_sha != auth.get("prediction_manifest_sha256") or pred_sha != readiness.get("prediction_manifest_sha256"):
        raise PermissionError("prediction manifest hash not bound in Stage E authorization/readiness")
    if fit_manifest_path is None:
        if not isinstance(auth.get("frozen_fit_manifest_sha256"), str):
            raise PermissionError("frozen fit manifest path missing")
        # caller must provide fit manifest path for scoring; fail closed
        raise PermissionError("Stage E requires frozen fit manifest path")
    fit_manifest_path = Path(fit_manifest_path)
    if not fit_manifest_path.is_file():
        raise PermissionError("frozen fit manifest missing")
    fit_sha = sha256_file(fit_manifest_path)
    if fit_sha != auth.get("frozen_fit_manifest_sha256") or fit_sha != readiness.get("frozen_fit_manifest_sha256"):
        raise PermissionError("frozen fit manifest hash mismatch")
    fit_manifest = json_read(fit_manifest_path)
    if fit_manifest.get("schema") != "p5b0-fit-manifest-private-v1":
        raise PermissionError("unexpected frozen fit manifest schema")
    if reference_variances_path is None:
        ref_rel = fit_manifest.get("reference_variances_file")
        if not ref_rel:
            raise PermissionError("reference variances file missing")
        reference_variances_path = fit_manifest_path.parent / str(fit_manifest.get("reference_variances_file"))
    reference_variances_path = Path(reference_variances_path)
    if not reference_variances_path.is_file():
        raise PermissionError("reference variances file missing")
    if "reference_variances_sha256" in fit_manifest and sha256_file(reference_variances_path) != fit_manifest["reference_variances_sha256"]:
        raise PermissionError("reference variances hash mismatch")
    qual_receipt = json_read(qualification_receipt_path)
    if qual_receipt.get("schema") != "p5b0-stage-c-qualification-receipt-private-v1" or qual_receipt.get("status") != "TECHNICAL_QUALIFICATION_PASSED_FEATURES_AND_TARGETS_PACKAGED":
        raise PermissionError("Stage C qualification receipt is not a PASS")
    if qual_receipt.get("config_sha256") != guard["config_hash"] or qual_receipt.get("allowlist_sha256") != readiness.get("allowlist_sha256"):
        raise PermissionError("qualification receipt config/allowlist mismatch")
    target_sha = sha256_file(target_archive_path)
    targ_meta = qual_receipt.get("target_archive", {})
    if target_sha != targ_meta.get("sha256") or target_archive_path.stat().st_size != int(targ_meta.get("bytes", -1)):
        raise PermissionError("target archive hash/size mismatch")
    pred_manifest = json_read(prediction_manifest_path)
    if pred_manifest.get("schema") != "p5b0-stage-d-prediction-manifest-private-v1" or pred_manifest.get("status") != "FROZEN_PREDICTIONS_ARCHIVED_BEFORE_TARGET_DECODING":
        raise PermissionError("unexpected prediction manifest schema/status")
    if pred_manifest.get("target_read") is not False or pred_manifest.get("target_archive_read") is not False:
        raise PermissionError("prediction manifest does not certify target-free prediction generation")
    if pred_manifest.get("config_sha256") != guard["config_hash"] or pred_manifest.get("allowlist_sha256") != readiness["allowlist_sha256"]:
        raise PermissionError("prediction manifest config/allowlist mismatch")
    if pred_manifest.get("frozen_fit_manifest_sha256") != fit_sha:
        raise PermissionError("prediction manifest frozen fit hash mismatch")
    if pred_manifest.get("feature_archive_sha256") != qual_receipt.get("feature_archive", {}).get("sha256"):
        raise PermissionError("prediction manifest feature archive hash mismatch")
    if pred_manifest.get("qualification_receipt_sha256") != sha256_file(qualification_receipt_path):
        raise PermissionError("prediction manifest qualification receipt hash mismatch")
    entries = pred_manifest.get("entries")
    fit_entries = fit_manifest.get("entries")
    if not isinstance(entries, dict) or not isinstance(fit_entries, dict) or set(entries) != set(fit_entries):
        raise PermissionError("prediction manifest entries differ from frozen fit manifest")
    if len(entries) != int(cfg["expected_frozen_fit_artifact_count"]):
        raise PermissionError("prediction manifest artifact count differs from evaluation freeze")
    for artifact_id, meta in entries.items():
        fit_meta = fit_entries[artifact_id]
        if not isinstance(meta, dict) or not isinstance(fit_meta, dict):
            raise PermissionError("prediction/fit manifest entry malformed")
        for key in (
            "config_id", "dataset_id", "universe", "draw", "budget",
            "n_participants", "family", "arm", "allocation_key",
        ):
            if meta.get(key) != fit_meta.get(key):
                raise PermissionError(
                    f"prediction manifest metadata differs from frozen fit manifest: {artifact_id}/{key}"
                )
    allow = list(guard["allowlist_scan_ids"])
    support = _support_indices(cfg)
    frame_count = int(cfg["frame_count_per_scan"])
    if any(i < 0 or i >= frame_count for i in support):
        raise PermissionError("support indices outside target frame count")
    # Verify prediction files first (still before target archive is decoded).
    pred_root = prediction_manifest_path.parent
    prediction_arrays: dict[str, dict[str, np.ndarray]] = {}
    for artifact_id, meta in sorted(entries.items()):
        rel = meta.get("prediction_file")
        if not rel:
            raise PermissionError("prediction manifest entry missing prediction file")
        path = pred_root / str(rel)
        if not path.is_file():
            raise PermissionError("prediction file missing")
        if sha256_file(path) != meta.get("sha256") or path.stat().st_size != int(meta.get("bytes", -1)):
            raise PermissionError("prediction file hash/size mismatch")
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files)
            file_scans = [str(x) for x in z["scan_ids"].tolist()]
            if sorted(file_scans) != sorted(allow):
                raise PermissionError("prediction scan coverage differs from allowlist")
            arrs = {}
            for sid in allow:
                key = f"pred|{sid}"
                if key not in keys:
                    raise PermissionError("prediction file missing scan prediction")
                arr = np.asarray(z[key], dtype=np.float64)
                if arr.shape != (len(support), 64) or not np.isfinite(arr).all():
                    raise PermissionError("prediction shape/finiteness invalid")
                arrs[sid] = arr
            prediction_arrays[artifact_id] = arrs
    # Decode target archive only after all prediction hashes/coverage verified.
    target_arrays: dict[str, np.ndarray] = {}
    with np.load(target_archive_path, allow_pickle=False) as z:
        keys = set(z.files)
        forbidden = [k for k in keys if any(tok in k.lower() for tok in ("band_power", "pretrained_cbramod", "predict"))]
        if forbidden:
            raise PermissionError("target archive contains non-target feature/prediction material")
        t_scans = [str(x) for x in z["scan_ids"].tolist()]
        if sorted(t_scans) != sorted(allow):
            raise PermissionError("target archive scan coverage differs from allowlist")
        for sid in allow:
            key = f"target|{sid}"
            if key not in keys:
                raise PermissionError("target archive missing scan target")
            arr = np.asarray(z[key], dtype=np.float64)
            if arr.shape != (frame_count, 64) or not np.isfinite(arr).all():
                raise PermissionError("target shape/finiteness invalid")
            target_arrays[sid] = arr[support]
    with np.load(reference_variances_path, allow_pickle=False) as z:
        ref_arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
    participants = sorted({sid.split("-", 1)[0] for sid in allow})
    if len(participants) != 5:
        raise PermissionError("target archive does not cover five participants")
    # Score each frozen prediction artifact on common-reference NMSE.
    artifact_scores: dict[str, dict[str, float]] = {}
    for artifact_id, meta in sorted(entries.items()):
        universe = int(meta["universe"])
        ref_key = f"universe_{universe}_variance"
        if ref_key not in ref_arrays or ref_arrays[ref_key].shape != (64,) or np.any(ref_arrays[ref_key] <= 1e-12):
            raise PermissionError("reference variance missing/invalid")
        var = ref_arrays[ref_key]
        preds = prediction_arrays[artifact_id]
        scan_scores: list[tuple[str, float]] = []
        for sid in allow:
            residual = target_arrays[sid] - preds[sid]
            mse_roi = np.mean(residual * residual, axis=0)
            score = float(np.mean(mse_roi / var))
            if not np.isfinite(score):
                raise PermissionError("non-finite metric")
            scan_scores.append((sid, score))
        participant_scores = participant_macro_scores(scan_scores)
        if set(participant_scores) != set(participants):
            raise PermissionError("participant coverage mismatch in scoring")
        artifact_scores[artifact_id] = participant_scores
    # Merge fit manifest metadata (family/arm/universe/draw/budget/N) from predictions.
    eval_entries = {}
    for artifact_id, meta in entries.items():
        eval_entries[artifact_id] = {
            "family": str(meta["family"]),
            "arm": str(meta["arm"]),
            "universe": int(meta["universe"]),
            "draw": int(meta["draw"]),
            "budget": int(meta["budget"]),
            "n_participants": int(meta["n_participants"]),
        }
    primary = _interaction_summary(eval_entries, artifact_scores, cfg=cfg, arm="A_selected_alpha", budget=int(cfg["primary_budget"]))
    controls = {}
    for arm in cfg["arms"]:
        for budget in cfg["budgets"]:
            if arm == "A_selected_alpha" and int(budget) == int(cfg["primary_budget"]):
                continue
            controls[f"{arm}_B{budget}"] = _interaction_summary(eval_entries, artifact_scores, cfg=cfg, arm=arm, budget=int(budget))
    classification = validate_classification(primary, blocked=False)
    result = {
        "schema": "p5b0-stage-e-scoring-private-v1",
        "stage": "E",
        "status": "ONE_SHOT_SCORING_COMPLETE",
        "config_sha256": guard["config_hash"],
        "allowlist_sha256": readiness["allowlist_sha256"],
        "authorization_sha256": sha256_file(guard["authorization_path"]),
        "readiness_sha256": sha256_file(guard["readiness_path"]),
        "prediction_manifest_sha256": pred_sha,
        "target_archive_sha256": target_sha,
        "fit_manifest_sha256": fit_sha,
        "reference_variances_sha256": sha256_file(reference_variances_path),
        "qualification_receipt_sha256": sha256_file(qualification_receipt_path),
        "primary": primary,
        "controls": controls,
        "classification": classification,
        "one_shot": True,
        "target_read_after_prediction_freeze": True,
        "locked_test_access": True,
        "role_scope": "locked_test_only",
        "no_retuning": True,
        "external_cohort_claim": False,
        "adequate_power_claim": False,
    }
    if output_dir is None:
        out = allowed_root / "stage_e_scoring"
    else:
        out = Path(output_dir)
    out = out.resolve()
    if not out.is_relative_to(allowed_root.resolve()):
        raise PermissionError("Stage E output outside allowed private root")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Stage E output directory must be fresh/empty")
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    result_path = out / "scoring_summary_private.json"
    write_json(result_path, result, mode=0o600)
    return {
        "scoring_summary_path": str(result_path.resolve()),
        "scoring_summary_sha256": sha256_file(result_path),
        "result": result,
    }


def validate_classification(primary_result: dict[str, Any], *, blocked: bool) -> dict[str, Any]:
    classification = primary_result.get("classification")
    if not isinstance(classification, dict):
        raise ValueError("primary result classification missing")
    expected = classify_internal_result(
        float(primary_result["interaction"]),
        [float(x) for x in primary_result["participant_interactions_by_anonymous_index"]],
        blocked=blocked,
    )
    if classification.get("classification") != expected.get("classification"):
        raise PermissionError("frozen decision classification mismatch")
    return classification


def validate_stage_e_fail_closed() -> None:
    """Production defaults must fail closed while P5-B0 is active."""
    require_future_authorization("E")
