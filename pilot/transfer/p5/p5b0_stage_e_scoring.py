"""P5-B0-R Stage E — future one-shot target-source QA, frozen scoring and
unchanged P5-A SAP statistics.

Ordering is enforced by code and checked against the execution trace: complete
Stage D prediction-manifest/file/hash/coverage verification occurs first and
issues a prediction-freeze token; only then may the production target loader
verify target source-object checksums, decode target values, run target QA and
score.  A private one-shot state file is exclusively created before target
access and blocks repeated scientific scoring via any output directory.
Independent read-only replay of frozen outputs remains separate.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence
import uuid

import numpy as np

P5_DIR = Path(__file__).resolve().parent
if str(P5_DIR) not in sys.path:
    sys.path.insert(0, str(P5_DIR))

from p5b0_guard import (
    json_read,
    require_future_authorization,
    sha256_file,
    write_json,
)
from p5b0r_provenance import (
    create_one_shot_state,
    ensure_one_shot_available,
    one_shot_state_path,
    safe_child,
    safe_private_file,
    update_one_shot_state,
)
from p5b0_statistics import (
    bootstrap_participant_statistic,
    classify_internal_result,
    exact_sign_flip,
    participant_macro_scores,
    secondary_scan_metrics,
    summary_descriptives,
)
from p5b1_production_loader import (
    ProductionLoaderError,
    compute_budget_local_variances,
    issue_prediction_freeze_token,
    load_and_decode_targets,
    verify_budget_local_reference_archive,
)


METRIC_NAMES = (
    "mse", "rmse", "normalized_mse", "budget_local_nmse", "pearson_r",
    "prediction_variance", "bias", "r2_evaluation_mean", "r2_training_mean",
    "target_variance", "residual_variance",
)
SECONDARY_CONDITION_METRICS = (
    "mse", "normalized_mse", "budget_local_nmse", "pearson_r",
    "prediction_variance", "bias", "r2_evaluation_mean", "r2_training_mean",
    "target_variance", "residual_variance",
)


class StageETechnicalQAError(RuntimeError):
    """Predeclared Stage E technical/QA failure; one-shot state remains consumed."""


def _support_indices(cfg: Mapping[str, Any]) -> list[int]:
    lo, hi = (int(x) for x in cfg["support_frames_inclusive"])
    return list(range(lo, hi + 1))


def _resolve_private_file(path: Path, root: Path, label: str) -> Path:
    root = Path(root).resolve()
    candidate = Path(path)
    if candidate.is_symlink():
        raise PermissionError(f"{label} path is symlinked")
    if not candidate.is_absolute():
        candidate = root / candidate
    return safe_child(root, candidate.resolve(strict=False).relative_to(root), label)


def _load_reference_variance_arrays(provenance: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, np.ndarray]:
    path = Path(provenance["reference_variances_path"])
    if sha256_file(path) != provenance["reference_variances_sha256"]:
        raise PermissionError("accepted training-only reference variance hash mismatch")
    arrays: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        for u in range(int(cfg["expected_universes"])):
            for suffix in ("mean", "variance"):
                key = f"universe_{u}_{suffix}"
                if key not in z.files:
                    raise PermissionError(f"training-only reference variance key missing: {key}")
                arr = np.asarray(z[key], dtype=np.float64)
                if arr.shape != (64,) or not np.isfinite(arr).all():
                    raise PermissionError("training-only reference variance shape/finiteness invalid")
                if suffix == "variance" and np.any(arr <= 1e-12):
                    raise PermissionError("training-only reference variance contains near-zero ROI")
                arrays[key] = arr
    return arrays


def _load_budget_local_reference(guard: Mapping[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    cfg = guard["config"]
    root = Path(guard["private_root"])
    provenance = guard["provenance"]
    local_cfg = cfg.get("budget_local_reference", {})
    mode = local_cfg.get("mode")
    if mode == "frozen_archive":
        rel = local_cfg.get("relative_path")
        expected = local_cfg.get("sha256")
        expected_bytes = local_cfg.get("bytes")
        metadata_rel = local_cfg.get("metadata_relative_path")
        metadata_sha = local_cfg.get("metadata_sha256")
        if not isinstance(rel, str) or not isinstance(expected, str):
            raise PermissionError("budget-local reference archive binding missing")
        if not isinstance(metadata_rel, str) or not isinstance(metadata_sha, str):
            raise PermissionError("budget-local reference metadata binding missing")
        if local_cfg.get("schema") != "p5b0q-budget-local-reference-archive-v1":
            raise PermissionError("budget-local reference archive schema binding mismatch")
        if not guard.get("is_synthetic_fixture"):
            if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool):
                raise PermissionError("production budget-local reference archive byte size binding missing")
        elif expected_bytes is not None and (not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool)):
            raise PermissionError("fixture budget-local reference archive byte size malformed")
        path = safe_private_file(root, rel, "budget-local reference archive")
        metadata_path = safe_private_file(root, metadata_rel, "budget-local reference metadata")
        if sha256_file(path) != expected:
            raise PermissionError("budget-local reference archive hash mismatch")
        alloc_path = Path(provenance["allocations_path"])
        if sha256_file(alloc_path) != provenance["allocations_sha256"]:
            raise PermissionError("accepted allocations hash mismatch for frozen budget-local archive")
        alloc_doc = json_read(alloc_path)
        expected_count = int(provenance.get("expected_counts", {}).get("canonical_allocations", len(alloc_doc.get("allocations", {}))))
        support = local_cfg.get("support_frames_inclusive", cfg["support_frames_inclusive"])
        try:
            return verify_budget_local_reference_archive(
                path,
                expected_archive_sha256=expected,
                expected_archive_bytes=expected_bytes if expected_bytes is not None else None,
                metadata_path=metadata_path,
                expected_metadata_sha256=metadata_sha,
                allocations_document=alloc_doc,
                expected_allocations_sha256=provenance["allocations_sha256"],
                support_frames_inclusive=support,
                expected_allocation_count=expected_count,
            )
        except ProductionLoaderError as exc:
            raise PermissionError(str(exc)) from exc
    if mode == "verified_training_role_from_allocations":
        if guard.get("is_synthetic_fixture"):
            raise PermissionError("synthetic fixture must not fall back to real training role cache")
        provenance = guard["provenance"]
        alloc_path = Path(provenance["allocations_path"])
        if sha256_file(alloc_path) != provenance["allocations_sha256"]:
            raise PermissionError("accepted allocations hash mismatch for budget-local reference")
        alloc_doc = json_read(alloc_path)
        from p5b0_guard import load_training_scans_guarded  # local import avoids unused training path in synthetic mode
        manifest_path = root / f"budget_local_training_manifest_{uuid.uuid4().hex}_private.json"
        scans, guarded = load_training_scans_guarded(manifest_path, allowed_root=root)
        if guarded["guard"]["training_scan_count"] != 15:
            raise PermissionError("budget-local reference training role coverage mismatch")
        targets = {str(s.scan_id): np.asarray(s.target, dtype=np.float64) for s in scans}
        return compute_budget_local_variances(
            alloc_doc["allocations"],
            targets,
            support_frames_inclusive=local_cfg.get("support_frames_inclusive", cfg["support_frames_inclusive"]),
        )
    raise PermissionError("unsupported budget-local reference mode")


def _verify_qualification_and_feature_archive(
    qualification_receipt_path: Path,
    feature_archive_path: Path | None,
    guard: Mapping[str, Any],
    *,
    expected_feature_sha256: str | None,
    expected_qual_receipt_sha256: str | None,
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    root = Path(guard["private_root"])
    qual_path = _resolve_private_file(qualification_receipt_path, root, "Stage C qualification receipt")
    qual_receipt = json_read(qual_path)
    if qual_receipt.get("schema") != "p5b0r-stage-c-qualification-receipt-private-v1" or qual_receipt.get("status") != "TECHNICAL_QUALIFICATION_PASSED_EEG_FEATURES_PACKAGED":
        raise PermissionError("Stage C qualification receipt is not an EEG-only PASS")
    if (
        qual_receipt.get("config_sha256") != guard["config_hash"]
        or qual_receipt.get("allowlist_sha256") != guard["allowlist_sha256"]
        or qual_receipt.get("evaluation_code_freeze_digest") != guard["evaluation_code_freeze_digest"]
        or qual_receipt.get("release_metadata_sha256") != guard["release_metadata_sha256"]
    ):
        raise PermissionError("Stage C qualification receipt bindings mismatch")
    if expected_qual_receipt_sha256 is not None and sha256_file(qual_path) != expected_qual_receipt_sha256:
        raise PermissionError("Stage E qualification receipt hash differs from prediction freeze binding")
    if qual_receipt.get("target_archive_present") is not False or qual_receipt.get("target_source_opened") is not False or qual_receipt.get("target_values_decoded") is not False:
        raise PermissionError("Stage C receipt does not certify EEG-only extraction")
    feat_meta = qual_receipt.get("feature_archive", {})
    rel = feat_meta.get("relative_path")
    if not isinstance(rel, str) or not rel:
        raise PermissionError("Stage C feature archive relative path missing")
    expected_path = safe_child(qual_path.parent, rel, "Stage C feature archive")
    if feature_archive_path is not None:
        candidate = _resolve_private_file(feature_archive_path, root, "Stage C feature archive")
        if candidate != expected_path:
            raise PermissionError("Stage E feature archive path differs from Stage C receipt")
    feat_path = expected_path
    feat_sha = sha256_file(feat_path)
    if feat_sha != feat_meta.get("sha256") or feat_path.stat().st_size != int(feat_meta.get("bytes", -1)):
        raise PermissionError("Stage C feature archive hash/size mismatch")
    if expected_feature_sha256 is not None and feat_sha != expected_feature_sha256:
        raise PermissionError("Stage C feature archive hash differs from prediction freeze binding")
    from p5b0_stage_d_prediction import load_stage_c_feature_archive
    feature_data = load_stage_c_feature_archive(feat_path, qual_receipt, guard)
    return qual_receipt, qual_path, feature_data


def _verify_complete_prediction_freeze(
    prediction_manifest_path: Path,
    qualification_receipt_path: Path,
    feature_archive_path: Path | None,
    guard: Mapping[str, Any],
) -> dict[str, Any]:
    cfg = guard["config"]
    root = Path(guard["private_root"])
    provenance = guard["provenance"]
    manifest_path = _resolve_private_file(prediction_manifest_path, root, "Stage D prediction manifest")
    manifest_sha = sha256_file(manifest_path)
    auth = guard["authorization"]
    readiness = guard["readiness"]
    if manifest_sha != auth.get("prediction_manifest_sha256") or manifest_sha != readiness.get("prediction_manifest_sha256"):
        raise PermissionError("prediction manifest hash not bound in Stage E authorization/readiness")
    manifest = json_read(manifest_path)
    if manifest.get("schema") != "p5b0r-stage-d-prediction-manifest-private-v1":
        raise PermissionError("unexpected Stage D prediction manifest schema")
    if manifest.get("status") != "FROZEN_PREDICTIONS_ARCHIVED_BEFORE_ANY_TARGET_ACCESS":
        raise PermissionError("prediction manifest is not frozen before target access")
    if manifest.get("config_sha256") != guard["config_hash"] or manifest.get("allowlist_sha256") != guard["allowlist_sha256"]:
        raise PermissionError("prediction manifest config/allowlist mismatch")
    if manifest.get("evaluation_code_freeze_digest") != guard["evaluation_code_freeze_digest"]:
        raise PermissionError("prediction manifest code freeze digest mismatch")
    if manifest.get("release_metadata_sha256") != guard["release_metadata_sha256"]:
        raise PermissionError("prediction manifest release metadata binding mismatch")
    expected_manifest_bindings = {
        "training_execution_receipt_sha256": provenance["training_receipt_sha256"],
        "private_execution_receipt_sha256": provenance["private_execution_receipt_sha256"],
        "frozen_fit_manifest_sha256": provenance["fit_manifest_sha256"],
        "independent_refit_report_sha256": provenance["independent_refit_report_sha256"],
        "frozen_reference_variances_sha256": provenance["reference_variances_sha256"],
    }
    for key, expected in expected_manifest_bindings.items():
        if manifest.get(key) != expected:
            raise PermissionError(f"prediction manifest accepted-training binding mismatch: {key}")
    if manifest.get("target_source_opened") is not False or manifest.get("target_values_decoded") is not False or manifest.get("target_archive_created") is not False:
        raise PermissionError("prediction manifest does not certify target-free Stage D generation")
    if manifest.get("target_source_checksum_verified") is not False:
        raise PermissionError("prediction manifest claims target source checksum access")
    counts = manifest.get("prediction_counts", {})
    support = _support_indices(cfg)
    if (
        int(counts.get("artifacts", -1)) != int(cfg["expected_frozen_fit_artifact_count"])
        or int(counts.get("scans_per_artifact", -1)) != 8
        or int(counts.get("participants", -1)) != 5
        or int(counts.get("support_frames", -1)) != len(support)
        or int(counts.get("roi_count", -1)) != 64
        or counts.get("dtype") != "float64"
    ):
        raise PermissionError("prediction manifest counts/dtype differ from evaluation freeze")
    entries = manifest.get("entries")
    fit_entries = provenance["fit_entries"]
    if not isinstance(entries, dict) or not isinstance(fit_entries, dict) or set(entries) != set(fit_entries):
        raise PermissionError("prediction manifest entries differ from frozen fit manifest")
    if len(entries) != int(cfg["expected_frozen_fit_artifact_count"]):
        raise PermissionError("prediction manifest artifact count mismatch")
    allow = list(guard["allowlist_scan_ids"])
    expected_keys = {"scan_ids"} | {f"pred|{sid}" for sid in allow}
    pred_root = manifest_path.parent
    if pred_root.is_symlink():
        raise PermissionError("prediction root symlinked")
    # Fresh output containment: only manifest + predictions directory allowed at pred_root.
    for child in pred_root.iterdir():
        if child.is_symlink():
            raise PermissionError("symlinked prediction output entry rejected")
        if child.name == manifest_path.name:
            continue
        if child.name == "predictions" and child.is_dir():
            continue
        raise PermissionError("unexpected extra entry in Stage D prediction output directory")
    pred_dir = pred_root / "predictions"
    expected_pred_names = {f"{aid}.npz" for aid in entries}
    actual_pred_names = {p.name for p in pred_dir.iterdir()} if pred_dir.is_dir() else set()
    if any((pred_dir / n).is_symlink() for n in actual_pred_names):
        raise PermissionError("symlinked prediction file rejected")
    if actual_pred_names != expected_pred_names:
        raise PermissionError("prediction file exact coverage differs from manifest")
    for artifact_id, meta in sorted(entries.items()):
        fit_meta = fit_entries[artifact_id]
        for key in (
            "config_id", "dataset_id", "universe", "draw", "budget",
            "n_participants", "family", "arm", "allocation_key",
        ):
            if meta.get(key) != fit_meta.get(key):
                raise PermissionError(f"prediction manifest metadata differs from fit manifest: {artifact_id}/{key}")
        expected_rel = f"predictions/{artifact_id}.npz"
        if meta.get("prediction_file") != expected_rel:
            raise PermissionError("prediction manifest file path malformed")
        sha_expected = meta.get("sha256")
        bytes_expected = meta.get("bytes")
        if not isinstance(sha_expected, str) or len(sha_expected) != 64 or not isinstance(bytes_expected, int) or isinstance(bytes_expected, bool):
            raise PermissionError("prediction manifest mandatory file hash/size missing")
        path = safe_child(pred_root, expected_rel, "frozen prediction file")
        if sha256_file(path) != sha_expected or path.stat().st_size != bytes_expected:
            raise PermissionError(f"frozen prediction file hash/size mismatch: {artifact_id}")
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files)
            if keys != expected_keys:
                raise PermissionError(f"prediction file scan/array coverage invalid: {artifact_id}")
            file_scans = [str(x) for x in z["scan_ids"].tolist()]
            if sorted(file_scans) != sorted(allow) or len(set(file_scans)) != 8:
                raise PermissionError("prediction file scan coverage differs from allowlist")
            for sid in allow:
                key = f"pred|{sid}"
                arr = z[key]
                if arr.dtype != np.float64:
                    raise PermissionError("prediction archive dtype is not float64")
                if arr.shape != (len(support), 64) or not np.isfinite(arr).all():
                    raise PermissionError("prediction shape/finiteness invalid")
    qual_receipt_sha = manifest.get("qualification_receipt_sha256")
    feat_archive_sha = manifest.get("feature_archive_sha256")
    if not isinstance(qual_receipt_sha, str) or not isinstance(feat_archive_sha, str):
        raise PermissionError("prediction manifest qualification/feature hash missing")
    qual_receipt, qual_path, feature_data = _verify_qualification_and_feature_archive(
        qualification_receipt_path, feature_archive_path, guard,
        expected_feature_sha256=feat_archive_sha,
        expected_qual_receipt_sha256=qual_receipt_sha,
    )
    return {
        "manifest_path": manifest_path,
        "manifest_sha256": manifest_sha,
        "manifest": manifest,
        "entries": entries,
        "qualification_receipt": qual_receipt,
        "qualification_receipt_path": qual_path,
        "feature_data": feature_data,
        "support": support,
        "pred_root": pred_root,
    }


def _interaction_summary(
    entries: Mapping[str, Any],
    artifact_metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    fit_entries: Mapping[str, Any],
    *,
    cfg: Mapping[str, Any],
    arm: str,
    budget: int,
) -> dict[str, Any]:
    families = list(cfg["families"])
    n_values = list(cfg["n_participants"])
    if set(families) != {"band_power", "pretrained_cbramod"} or set(n_values) != {3, 9}:
        raise PermissionError("unexpected primary family/N evaluation config")
    universes = int(cfg["expected_universes"])
    draws = int(cfg["expected_draws"])
    cond_specs = {
        "BP_N3": ("band_power", 3), "BP_N9": ("band_power", 9),
        "PT_N3": ("pretrained_cbramod", 3), "PT_N9": ("pretrained_cbramod", 9),
    }
    condition_people: dict[str, dict[str, dict[str, float]]] = {}
    unit_people: dict[tuple[str, str], dict[tuple[int, int], dict[str, dict[str, float]]]] = {}
    condition_artifact_ids: dict[str, list[str]] = {}
    for label, (fam, n) in cond_specs.items():
        relevant = [
            aid for aid, meta in entries.items()
            if meta["arm"] == arm and int(meta["budget"]) == int(budget)
            and meta["family"] == fam and int(meta["n_participants"]) == int(n)
        ]
        if len(relevant) != universes * draws:
            raise PermissionError(f"incomplete evaluation condition arm={arm} budget={budget} fam={fam} n={n}: {len(relevant)} != {universes * draws}")
        pairs = {(int(entries[aid]["universe"]), int(entries[aid]["draw"])) for aid in relevant}
        if pairs != {(u, d) for u in range(universes) for d in range(draws)}:
            raise PermissionError("universe/draw grid incomplete for evaluation condition")
        people = sorted(artifact_metrics[relevant[0]])
        if len(people) != 5:
            raise PermissionError("evaluation condition must cover exactly five participants")
        if any(set(artifact_metrics[aid]) != set(people) for aid in relevant):
            raise PermissionError("participant coverage differs across evaluation artifacts")
        for aid in relevant:
            for p in people:
                if set(artifact_metrics[aid][p]) != set(METRIC_NAMES):
                    raise PermissionError("secondary metric coverage incomplete")
                if any(not math.isfinite(float(artifact_metrics[aid][p][m])) for m in METRIC_NAMES):
                    raise PermissionError("non-finite secondary metric")
        condition_people[label] = {
            m: {p: float(np.mean([artifact_metrics[aid][p][m] for aid in relevant])) for p in people}
            for m in METRIC_NAMES
        }
        unit_people[label] = {
            (int(entries[aid]["universe"]), int(entries[aid]["draw"])): {
                p: {m: float(artifact_metrics[aid][p][m]) for m in METRIC_NAMES}
                for p in people
            }
            for aid in relevant
        }
        condition_artifact_ids[label] = relevant
    people = sorted(condition_people["BP_N3"]["normalized_mse"])
    cond_metric = lambda label, metric: condition_people[label][metric]

    participant_interactions = {
        p: (
            (cond_metric("BP_N9", "normalized_mse")[p] - cond_metric("PT_N9", "normalized_mse")[p])
            - (cond_metric("BP_N3", "normalized_mse")[p] - cond_metric("PT_N3", "normalized_mse")[p])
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
    descriptives = summary_descriptives(values)

    condition_secondary: dict[str, Any] = {}
    for label in cond_specs:
        condition_secondary[label] = {
            m: float(np.mean(list(cond_metric(label, m).values())))
            for m in SECONDARY_CONDITION_METRICS
        }
    condition_nmse_mean = {
        label: float(np.mean(list(cond_metric(label, "normalized_mse").values())))
        for label in cond_specs
    }
    per_universe_condition: dict[str, Any] = {}
    per_draw_condition: dict[str, Any] = {}
    for u in range(universes):
        per_universe_condition[str(u)] = {
            label: {
                m: float(np.mean([
                    unit_people[label][(u, d)][p][m]
                    for d in range(draws) for p in people
                ]))
                for m in SECONDARY_CONDITION_METRICS
            }
            for label in cond_specs
        }
    for d in range(draws):
        per_draw_condition[str(d)] = {
            label: {
                m: float(np.mean([
                    unit_people[label][(u, d)][p][m]
                    for u in range(universes) for p in people
                ]))
                for m in SECONDARY_CONDITION_METRICS
            }
            for label in cond_specs
        }
    per_universe_interaction: dict[str, float] = {}
    per_draw_interaction: dict[str, float] = {}
    for u in range(universes):
        vals_u = []
        for d in range(draws):
            for p in people:
                vals_u.append(
                    (unit_people["BP_N9"][(u, d)][p]["normalized_mse"] - unit_people["PT_N9"][(u, d)][p]["normalized_mse"])
                    - (unit_people["BP_N3"][(u, d)][p]["normalized_mse"] - unit_people["PT_N3"][(u, d)][p]["normalized_mse"])
                )
        per_universe_interaction[str(u)] = float(np.mean(vals_u))
    for d in range(draws):
        vals_d = []
        for u in range(universes):
            for p in people:
                vals_d.append(
                    (unit_people["BP_N9"][(u, d)][p]["normalized_mse"] - unit_people["PT_N9"][(u, d)][p]["normalized_mse"])
                    - (unit_people["BP_N3"][(u, d)][p]["normalized_mse"] - unit_people["PT_N3"][(u, d)][p]["normalized_mse"])
                )
        per_draw_interaction[str(d)] = float(np.mean(vals_d))

    abs_bp = float(np.mean([
        cond_metric("BP_N3", "normalized_mse")[p] - cond_metric("BP_N9", "normalized_mse")[p]
        for p in people
    ]))
    abs_pt = float(np.mean([
        cond_metric("PT_N3", "normalized_mse")[p] - cond_metric("PT_N9", "normalized_mse")[p]
        for p in people
    ]))

    def _rank_label(value_bp: float, value_pt: float) -> str:
        if value_bp < value_pt:
            return "band_power"
        if value_pt < value_bp:
            return "pretrained_cbramod"
        return "tie"

    ranking_participants = {}
    reversal_participants = 0
    for n in (3, 9):
        bp_label = f"BP_N{n}"
        pt_label = f"PT_N{n}"
        p_labels = [
            _rank_label(cond_metric(bp_label, "normalized_mse")[p], cond_metric(pt_label, "normalized_mse")[p])
            for p in people
        ]
        aggregate_label = _rank_label(
            float(np.mean(list(cond_metric(bp_label, "normalized_mse").values()))),
            float(np.mean(list(cond_metric(pt_label, "normalized_mse").values()))),
        )
        ranking_participants[f"N{n}"] = {
            "aggregate_ranking": aggregate_label,
            "participant_rankings_anonymous": p_labels,
        }
    p3 = ranking_participants["N3"]["participant_rankings_anonymous"]
    p9 = ranking_participants["N9"]["participant_rankings_anonymous"]
    for a, b in zip(p3, p9):
        if a != "tie" and b != "tie" and a != b:
            reversal_participants += 1
    unit_rankings = {}
    reversal_units = 0
    for n in (3, 9):
        labels = []
        for u in range(universes):
            for d in range(draws):
                bp_mean = float(np.mean([unit_people[f"BP_N{n}"][(u, d)][p]["normalized_mse"] for p in people]))
                pt_mean = float(np.mean([unit_people[f"PT_N{n}"][(u, d)][p]["normalized_mse"] for p in people]))
                labels.append(_rank_label(bp_mean, pt_mean))
        unit_rankings[f"N{n}"] = labels
    for a, b in zip(unit_rankings["N3"], unit_rankings["N9"]):
        if a != "tie" and b != "tie" and a != b:
            reversal_units += 1

    achieved = {}
    for label in cond_specs:
        a_ids = condition_artifact_ids[label]
        vals = {
            "alpha_normalized": [float(fit_entries[aid]["alpha_normalized"]) for aid in a_ids],
            "alpha_actual": [float(fit_entries[aid]["alpha_actual"]) for aid in a_ids],
            "achieved_df": [float(fit_entries[aid]["achieved_df"]) for aid in a_ids],
        }
        target_vals = [fit_entries[aid].get("target_df") for aid in a_ids]
        target_numeric = [float(x) for x in target_vals if x is not None]
        achieved[label] = {
            "count": len(a_ids),
            **{
                key: {
                    "mean": float(np.mean(v)),
                    "min": float(np.min(v)),
                    "max": float(np.max(v)),
                }
                for key, v in vals.items()
            },
        }
        achieved[label]["target_df"] = (
            {
                "mean": float(np.mean(target_numeric)),
                "min": float(np.min(target_numeric)),
                "max": float(np.max(target_numeric)),
            }
            if target_numeric else None
        )
    return {
        "arm": arm,
        "budget": int(budget),
        "participant_count": 5,
        "participant_interactions_sorted": sorted(values),
        "participant_interactions_by_anonymous_index": values,
        "interaction": interaction,
        "negative_participant_count": sum(1 for v in values if v < 0.0),
        "exact_sign_flip": sign,
        "participant_summary": descriptives,
        "participant_bootstrap_descriptive": boot,
        "classification": classification,
        "condition_nmse_mean": condition_nmse_mean,
        "condition_secondary_metrics": condition_secondary,
        "per_universe_condition_metrics": per_universe_condition,
        "per_draw_condition_metrics": per_draw_condition,
        "per_universe_interaction": per_universe_interaction,
        "per_draw_interaction": per_draw_interaction,
        "absolute_N3_minus_N9_BP": abs_bp,
        "absolute_N3_minus_N9_PT": abs_pt,
        "representation_ranking": ranking_participants,
        "ranking_reversal_counts": {
            "participant_level_strict_reversals": int(reversal_participants),
            "universe_draw_unit_strict_reversals": int(reversal_units),
            "total_universe_draw_units": int(universes * draws),
            "definition": "strict reversal = band_power vs pretrained_cbramod lower-NMSE ranking changes and neither side is a tie; descriptive only",
        },
        "achieved_alpha_effective_df": achieved,
        "universe_note": "four training universes overlap discovery participants and are conditional fixed-fit summaries, not independent population replicates",
    }


def _score_from_frozen_predictions(
    prediction_freeze: Mapping[str, Any],
    targets_full: Mapping[str, np.ndarray],
    reference_arrays: Mapping[str, np.ndarray],
    local_reference: Mapping[str, Mapping[str, np.ndarray]],
    guard: Mapping[str, Any],
    execution_trace: list[str],
) -> dict[str, Any]:
    cfg = guard["config"]
    entries = prediction_freeze["entries"]
    provenance = guard["provenance"]
    fit_entries = provenance["fit_entries"]
    support = prediction_freeze["support"]
    allow = list(guard["allowlist_scan_ids"])
    pred_root = Path(prediction_freeze["pred_root"])
    targets_support = {
        sid: np.asarray(targets_full[sid], dtype=np.float64)[support]
        for sid in allow
    }
    artifact_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for artifact_id, meta in sorted(entries.items()):
        path = safe_child(pred_root, meta["prediction_file"], "frozen prediction file")
        if sha256_file(path) != meta["sha256"] or path.stat().st_size != int(meta["bytes"]):
            raise PermissionError(f"prediction file changed after freeze verification: {artifact_id}")
        with np.load(path, allow_pickle=False) as z:
            preds = {sid: np.asarray(z[f"pred|{sid}"], dtype=np.float64) for sid in allow}
        dataset_id = str(meta["dataset_id"])
        if dataset_id not in local_reference:
            raise PermissionError(f"budget-local reference missing for artifact dataset: {dataset_id}")
        local_var = local_reference[dataset_id]["variance"]
        universe = int(meta["universe"])
        ref_mean = np.asarray(reference_arrays[f"universe_{universe}_mean"], dtype=np.float64)
        ref_var = np.asarray(reference_arrays[f"universe_{universe}_variance"], dtype=np.float64)
        scan_metric_rows: list[tuple[str, dict[str, float]]] = []
        for sid in allow:
            metric = secondary_scan_metrics(
                preds[sid], targets_support[sid], ref_mean, ref_var, local_var
            )
            scan_metric_rows.append((sid, metric))
        by_person: dict[str, list[dict[str, float]]] = {}
        for sid, metric in scan_metric_rows:
            person = sid.split("-", 1)[0]
            by_person.setdefault(person, []).append(metric)
        if len(by_person) != 5 or len({len(v) for v in by_person.values()}) == 0:
            raise PermissionError("participant coverage mismatch in frozen scoring")
        artifact_metrics[artifact_id] = {
            person: {
                metric_name: float(np.mean([row[metric_name] for row in rows]))
                for metric_name in METRIC_NAMES
            }
            for person, rows in sorted(by_person.items())
        }
    eval_entries = {
        aid: {
            "family": str(meta["family"]),
            "arm": str(meta["arm"]),
            "universe": int(meta["universe"]),
            "draw": int(meta["draw"]),
            "budget": int(meta["budget"]),
            "n_participants": int(meta["n_participants"]),
            "dataset_id": str(meta["dataset_id"]),
        }
        for aid, meta in entries.items()
    }
    primary = _interaction_summary(
        eval_entries, artifact_metrics, fit_entries, cfg=cfg,
        arm="A_selected_alpha", budget=int(cfg["primary_budget"]),
    )
    controls = {}
    for arm in cfg["arms"]:
        for budget in cfg["budgets"]:
            if arm == "A_selected_alpha" and int(budget) == int(cfg["primary_budget"]):
                continue
            controls[f"{arm}_B{budget}"] = _interaction_summary(
                eval_entries, artifact_metrics, fit_entries, cfg=cfg, arm=arm, budget=int(budget),
            )
    return {"primary": primary, "controls": controls, "artifact_metrics_count": len(artifact_metrics)}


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
    feature_archive_path: Path | None = None,
    source_root: Path | None = None,
    release_metadata_path: Path | None = None,
) -> dict[str, Any]:
    guard = require_future_authorization(
        "E", config_path=config_path, auth_path=auth_path,
        readiness_path=readiness_path, allowlist_path=allowlist_path,
        private_root=private_root,
    )
    cfg = guard["config"]
    root = Path(guard["private_root"])
    provenance = guard["provenance"]
    if target_archive_path is not None:
        raise PermissionError("Stage E does not accept a pre-decoded target archive; targets are decoded only from source after freeze verification")
    if prediction_manifest_path is None or qualification_receipt_path is None:
        raise PermissionError("Stage E requires prediction manifest and Stage C EEG qualification receipt")
    if source_root is None or release_metadata_path is None:
        raise PermissionError("Stage E requires source_root and release_metadata_path for post-freeze target QA")
    if fit_manifest_path is not None:
        candidate = _resolve_private_file(Path(fit_manifest_path), root, "accepted fit manifest")
        if candidate != Path(provenance["fit_manifest_path"]):
            raise PermissionError("Stage E fit manifest path must resolve to accepted run_04 fit manifest")
    if reference_variances_path is not None:
        candidate = _resolve_private_file(Path(reference_variances_path), root, "accepted reference variances")
        if candidate != Path(provenance["reference_variances_path"]):
            raise PermissionError("Stage E reference variance path must resolve to accepted run_04 archive")

    # Phase 1: complete prediction freeze verification BEFORE any target access.
    execution_trace: list[str] = []
    prediction_freeze = _verify_complete_prediction_freeze(
        Path(prediction_manifest_path), Path(qualification_receipt_path),
        Path(feature_archive_path) if feature_archive_path is not None else None, guard,
    )
    execution_trace.append("prediction_freeze_complete_verified")
    reference_arrays = _load_reference_variance_arrays(provenance, cfg)
    local_reference = _load_budget_local_reference(guard)

    # Phase 2: one-shot state and fresh output directory validation.
    state_path = one_shot_state_path(root, cfg)
    ensure_one_shot_available(state_path)
    if output_dir is None:
        out = root / "stage_e_scoring_output"
    else:
        out = Path(output_dir)
    out = out.resolve()
    if not out.is_relative_to(root):
        raise PermissionError("Stage E output outside allowed private root")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Stage E output directory must be fresh/empty")
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    out_rel = str(out.relative_to(root))
    state = {
        "schema": "p5b1-one-shot-evaluation-state-v1",
        "stage": "E",
        "status": "TARGET_DECODE_STARTED",
        "config_sha256": guard["config_hash"],
        "allowlist_sha256": guard["allowlist_sha256"],
        "prediction_manifest_sha256": prediction_freeze["manifest_sha256"],
        "evaluation_code_freeze_digest": guard["evaluation_code_freeze_digest"],
        "release_metadata_sha256": guard["release_metadata_sha256"],
        "output_directory_relative_path": out_rel,
        "participant_macro_metrics": True,
        "target_source_access_attempted": False,
        "target_source_object_read_started": False,
        "target_source_checksum_verified": False,
        "target_values_decode_attempted": False,
        "target_values_decoded": False,
        "target_archive_created": False,
        "one_shot_consumed": True,
    }
    create_one_shot_state(state_path, state)
    execution_trace.append("one_shot_state_consumed")
    token = issue_prediction_freeze_token(
        config_sha256=guard["config_hash"],
        allowlist_sha256=guard["allowlist_sha256"],
        prediction_manifest_sha256=prediction_freeze["manifest_sha256"],
        scan_ids=guard["allowlist_scan_ids"],
        stage_e_marker=object(),
    )
    timing_records = {sid: prediction_freeze["feature_data"]["timing"][sid] for sid in guard["allowlist_scan_ids"]}
    try:
        targets_full, target_provenance = load_and_decode_targets(
            guard["allowlist_scan_ids"],
            source_root=Path(source_root),
            release_metadata_path=Path(release_metadata_path),
            expected_metadata_sha256=guard["release_metadata_sha256"],
            cfg=cfg,
            timing_records=timing_records,
            freeze_token=token,
            config_sha256=guard["config_hash"],
            allowlist_sha256=guard["allowlist_sha256"],
            prediction_manifest_sha256=prediction_freeze["manifest_sha256"],
            trace_callback=lambda event: execution_trace.append(str(event)),
        )
        execution_trace.append("target_decode_and_qa_complete")
        scoring = _score_from_frozen_predictions(
            prediction_freeze, targets_full, reference_arrays, local_reference, guard, execution_trace
        )
    except Exception as exc:
        # Preserve exact exposure/order status and keep one-shot state consumed.
        flags = {
            "target_source_access_attempted": "target_loader_invoked_after_prediction_freeze" in execution_trace,
            "target_source_object_read_started": "target_source_read_started" in execution_trace,
            "target_source_checksum_verified": "target_source_checksum_verified" in execution_trace,
            "target_values_decode_attempted": "target_values_decode_started" in execution_trace,
            "target_values_decoded": "target_values_decode_completed" in execution_trace,
            "target_archive_created": False,
        }
        failure_state = dict(state)
        failure_state.update({
            "status": "TECHNICAL_FAILURE_AFTER_TARGET_EXPOSURE",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "execution_trace": execution_trace,
            **flags,
        })
        update_one_shot_state(state_path, failure_state)
        failure_receipt = {
            "schema": "p5b0r-stage-e-scoring-failed-private-v1",
            "stage": "E",
            "status": "TECHNICAL_FAILURE_AFTER_TARGET_DECODE_ATTEMPT",
            "classification": "TECHNICAL_INVALID_OR_BLOCKED",
            "technical_reason": f"{type(exc).__name__}: {exc}",
            "config_sha256": guard["config_hash"],
            "allowlist_sha256": guard["allowlist_sha256"],
            "prediction_manifest_sha256": prediction_freeze["manifest_sha256"],
            "evaluation_code_freeze_digest": guard["evaluation_code_freeze_digest"],
            "release_metadata_sha256": guard["release_metadata_sha256"],
            "authorization_sha256": sha256_file(guard["authorization_path"]),
            "readiness_sha256": sha256_file(guard["readiness_path"]),
            "qualification_receipt_sha256": sha256_file(prediction_freeze["qualification_receipt_path"]),
            "execution_trace": execution_trace,
            "prediction_freeze_verified_before_target_loader": (
                "prediction_freeze_complete_verified" in execution_trace
                and "target_loader_invoked_after_prediction_freeze" in execution_trace
                and execution_trace.index("prediction_freeze_complete_verified")
                < execution_trace.index("target_loader_invoked_after_prediction_freeze")
            ),
            **flags,
            "outcome_dependent_exclusions": False,
            "no_substitution": True,
            "no_silent_rerun_or_replacement": True,
            "one_shot_state_consumed": True,
            "role_scope": "locked_test_only",
        }
        write_json(out / "scoring_failed_private.json", failure_receipt, mode=0o600)
        raise StageETechnicalQAError(f"{type(exc).__name__}: {exc}") from exc

    # Phase 3: frozen classification consistency and summary.
    primary = scoring["primary"]
    controls = scoring["controls"]
    classification = validate_classification(primary, blocked=False)
    trace = execution_trace
    pred_idx = trace.index("prediction_freeze_complete_verified")
    target_events = [
        i for i, event in enumerate(trace)
        if event.startswith("target_")
    ]
    order_enforced = bool(target_events) and pred_idx < min(target_events)
    checksum_idx = trace.index("target_source_checksum_verified") if "target_source_checksum_verified" in trace else None
    decode_idx = trace.index("target_values_decode_started") if "target_values_decode_started" in trace else None
    checksum_before_decode = checksum_idx is not None and decode_idx is not None and checksum_idx < decode_idx
    target_decoded = "target_values_decode_completed" in trace
    result = {
        "schema": "p5b0r-stage-e-scoring-private-v1",
        "stage": "E",
        "status": "ONE_SHOT_SCORING_COMPLETE",
        "config_sha256": guard["config_hash"],
        "allowlist_sha256": guard["allowlist_sha256"],
        "authorization_sha256": sha256_file(guard["authorization_path"]),
        "readiness_sha256": sha256_file(guard["readiness_path"]),
        "evaluation_code_freeze_digest": guard["evaluation_code_freeze_digest"],
        "release_metadata_sha256": guard["release_metadata_sha256"],
        "prediction_manifest_sha256": prediction_freeze["manifest_sha256"],
        "fit_manifest_sha256": provenance["fit_manifest_sha256"],
        "independent_refit_report_sha256": provenance["independent_refit_report_sha256"],
        "reference_variances_sha256": provenance["reference_variances_sha256"],
        "qualification_receipt_sha256": sha256_file(prediction_freeze["qualification_receipt_path"]),
        "feature_archive_sha256": prediction_freeze["manifest"]["feature_archive_sha256"],
        "production_target_provenance": target_provenance,
        "primary": primary,
        "controls": controls,
        "classification": classification,
        "one_shot": True,
        "one_shot_state_path_relative": cfg["one_shot_evaluation_state"]["relative_path"],
        "one_shot_state_status": "SCORING_COMPLETE",
        "execution_trace": trace,
        "prediction_freeze_verified_before_first_target_access": order_enforced,
        "target_source_checksum_verified_before_target_value_decode": checksum_before_decode,
        "target_values_decoded_after_prediction_freeze_verified": bool(order_enforced and target_decoded),
        "target_values_decoded": bool(target_decoded),
        "target_archive_created": False,
        "locked_test_access": True,
        "role_scope": "locked_test_only",
        "no_retuning": True,
        "no_rescue_or_alternate_endpoint": True,
        "external_cohort_claim": False,
        "adequate_power_claim": False,
    }
    result_path = out / "scoring_summary_private.json"
    write_json(result_path, result, mode=0o600)
    result_sha = sha256_file(result_path)
    completed_state = dict(state)
    completed_state.update({
        "status": "SCORING_COMPLETE",
        "public_scope_note": "private summary only; publish anonymized aggregate only",
        "scoring_summary_relative_path": str(result_path.resolve().relative_to(root)),
        "scoring_summary_sha256": result_sha,
        "scoring_summary_bytes": int(result_path.stat().st_size),
        "execution_trace": trace,
        "target_source_access_attempted": "target_loader_invoked_after_prediction_freeze" in trace,
        "target_source_object_read_started": "target_source_read_started" in trace,
        "target_source_checksum_verified": "target_source_checksum_verified" in trace,
        "target_values_decode_attempted": "target_values_decode_started" in trace,
        "target_values_decoded": "target_values_decode_completed" in trace,
        "target_archive_created": False,
        "prediction_freeze_verified_before_first_target_access": order_enforced,
    })
    update_one_shot_state(state_path, completed_state)
    return {
        "scoring_summary_path": str(result_path.resolve()),
        "scoring_summary_sha256": result_sha,
        "result": result,
        "one_shot_state_path": str(state_path),
    }


def validate_classification(primary_result: Mapping[str, Any], *, blocked: bool) -> dict[str, Any]:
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
    return dict(classification)


def validate_stage_e_fail_closed() -> None:
    require_future_authorization("E")
