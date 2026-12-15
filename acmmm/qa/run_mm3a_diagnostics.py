"""Run the pre-score-frozen MM-3A D1-D3 diagnostics on a private feature cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from .mm3a_alignment import (
    reduced_rank_ridge_scores,
    regularized_cca_scores,
    ridge_scores,
    score_directions,
)
from .mm3a_evaluation import (
    cyclic_shift_cka_null,
    linear_cka,
    random_ranking_mrr_chance,
)


REPO = Path(__file__).resolve().parents[2]
ROLES = ("DEV-0", "DEV-1")
SCENARIOS = ("C0", "C5")
EEG_D1 = (
    "log_band_power",
    "log_covariance",
    "log_band_power_plus_covariance",
    "CBraMod_pretrained_centered",
    "CBraMod_pretrained_multi42",
    "CBraMod_random_centered",
    "CBraMod_random_multi42",
)
FMRI_D1 = (
    "ROI_450_mean20",
    "SwiFT_pretrained_global288",
    "SwiFT_random_global288",
)
EEG_D3 = (
    "log_band_power",
    "log_band_power_plus_covariance",
    "CBraMod_pretrained_multi42",
)
FMRI_D3 = ("ROI_450_mean20", "SwiFT_pretrained_global288")
METHODS = {
    "ridge_alpha1": ridge_scores,
    "reduced_rank_ridge_rank4": reduced_rank_ridge_scores,
    "regularized_cca_4d": regularized_cca_scores,
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _role_prefix(role: str) -> str:
    if role not in ROLES:
        raise ValueError("only the two authorized development roles are eligible")
    return role.lower().replace("-", "")


def _geometry_record(x: np.ndarray, y: np.ndarray) -> dict[str, object]:
    observed = linear_cka(x, y)
    null = np.asarray(cyclic_shift_cka_null(x, y), dtype=np.float64)
    if null.size != x.shape[0] - 1 or not np.isfinite(null).all():
        raise ValueError("cyclic-shift descriptive null is incomplete or nonfinite")
    return {
        "observations": int(x.shape[0]),
        "x_dimensions": int(x.shape[1]),
        "y_dimensions": int(y.shape[1]),
        "linear_cka": observed,
        "cyclic_shift_null_count": int(null.size),
        "cyclic_shift_null_mean": float(null.mean()),
        "cyclic_shift_null_median": float(np.median(null)),
        "cyclic_shift_null_min": float(null.min()),
        "cyclic_shift_null_max": float(null.max()),
        "observed_minus_shift_null_mean": float(observed - null.mean()),
        "observed_exceeds_all_cyclic_shifts": bool(observed > null.max()),
        "null_is_inferential_p_value": False,
    }


def validate_scoring_preflight(
    receipt: dict[str, object], *, supplied_receipt_sha256: str,
    actual_receipt_sha256: str, cache_sha256: str, cache_receipt_sha256: str,
    protocol_sha256: str, scope_sha256: str, repository_revision: str,
    worktree_clean: bool,
) -> None:
    """Fail closed unless the CPU scoring run is bound to fresh frozen inputs."""
    expected = {
        "feature_cache_sha256": cache_sha256,
        "feature_cache_receipt_sha256": cache_receipt_sha256,
        "protocol_freeze_sha256": protocol_sha256,
        "scope_receipt_sha256": scope_sha256,
        "repository_revision": repository_revision,
    }
    if actual_receipt_sha256 != supplied_receipt_sha256 or receipt.get("status") != "PRELAUNCH_MM3A_D1_D3_AUTHORIZED":
        raise ValueError("execution receipt is stale or not a fresh prelaunch authorization")
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("execution receipt input/source identity mismatch")
    if not worktree_clean or receipt.get("reserved_roles_access") != "DENIED" or receipt.get("locked_data_access") != "DENIED":
        raise ValueError("repository, reserved-role or locked-data guard failed")
    if receipt.get("scientific_scoring_authorized") is not True or receipt.get("training_authorized") is not False:
        raise ValueError("execution scope does not authorize only the frozen diagnostic scoring")


def run_diagnostics(cache: dict[str, np.ndarray]) -> dict[str, object]:
    """Compute frozen descriptive geometry and grouped alignment diagnostics."""
    geometry: dict[str, object] = {}
    d2_temporal_geometry: dict[str, object] = {}
    for role in ROLES:
        prefix = _role_prefix(role)
        k = int(cache[f"{prefix}_candidate_indices"].size)
        if k < 8:
            raise ValueError(f"{role} gallery is below the frozen K>=8 floor")
        for scenario in SCENARIOS:
            for eeg_name in EEG_D1:
                x = cache[f"{prefix}_{scenario}_{eeg_name}"]
                for fmri_name in FMRI_D1:
                    y = cache[f"{prefix}_{fmri_name}"]
                    key = f"{role}/{scenario}/{eeg_name}/{fmri_name}"
                    geometry[key] = _geometry_record(x, y)
            for fmri_name in ("ROI_450_mean20", "SwiFT_pretrained_global288"):
                centered = _geometry_record(
                    cache[f"{prefix}_{scenario}_CBraMod_pretrained_centered"],
                    cache[f"{prefix}_{fmri_name}"],
                )
                multi = _geometry_record(
                    cache[f"{prefix}_{scenario}_CBraMod_pretrained_multi42"],
                    cache[f"{prefix}_{fmri_name}"],
                )
                d2_temporal_geometry[f"{role}/{scenario}/{fmri_name}"] = {
                    "centered_30s": centered,
                    "uniform_two_context_42s": multi,
                    "cka_delta_multi42_minus_centered": multi["linear_cka"] - centered["linear_cka"],
                    "interpretation": "descriptive geometry; timing remains C0/C5-ambiguous",
                }

    d3: list[dict[str, object]] = []
    temporal_ridge: list[dict[str, object]] = []
    for scenario in SCENARIOS:
        for fit_role, eval_role in ((ROLES[0], ROLES[1]), (ROLES[1], ROLES[0])):
            fit_prefix, eval_prefix = _role_prefix(fit_role), _role_prefix(eval_role)
            fit_count = int(cache[f"{fit_prefix}_candidate_indices"].size)
            eval_count = int(cache[f"{eval_prefix}_candidate_indices"].size)
            for eeg_name in EEG_D3:
                for fmri_name in FMRI_D3:
                    train_x = cache[f"{fit_prefix}_{scenario}_{eeg_name}"]
                    train_y = cache[f"{fit_prefix}_{fmri_name}"]
                    eval_x = cache[f"{eval_prefix}_{scenario}_{eeg_name}"]
                    eval_y = cache[f"{eval_prefix}_{fmri_name}"]
                    for method, scorer in METHODS.items():
                        scores_xy, scores_yx = scorer(train_x, train_y, eval_x, eval_y)
                        metrics = score_directions(scores_xy, scores_yx)
                        d3.append({
                            "scenario": scenario,
                            "fit_role": fit_role,
                            "evaluation_role": eval_role,
                            "fit_pairs": fit_count,
                            "evaluation_gallery": eval_count,
                            "random_ranking_mrr_chance": random_ranking_mrr_chance(eval_count),
                            "eeg_feature": eeg_name,
                            "fmri_feature": fmri_name,
                            "method": method,
                            **metrics,
                            "selection_on_evaluation_role": False,
                        })
            for fmri_name in FMRI_D3:
                train_y, eval_y = cache[f"{fit_prefix}_{fmri_name}"], cache[f"{eval_prefix}_{fmri_name}"]
                for view in ("centered", "multi42"):
                    eeg_name = f"CBraMod_pretrained_{view}"
                    scores_xy, scores_yx = ridge_scores(
                        cache[f"{fit_prefix}_{scenario}_{eeg_name}"], train_y,
                        cache[f"{eval_prefix}_{scenario}_{eeg_name}"], eval_y,
                    )
                    temporal_ridge.append({
                        "scenario": scenario,
                        "fit_role": fit_role,
                        "evaluation_role": eval_role,
                        "fit_pairs": fit_count,
                        "evaluation_gallery": eval_count,
                        "random_ranking_mrr_chance": random_ranking_mrr_chance(eval_count),
                        "eeg_view": view,
                        "fmri_feature": fmri_name,
                        **score_directions(scores_xy, scores_yx),
                        "selection_on_evaluation_role": False,
                    })

    return {
        "schema": "mm3a-d1-d3-diagnostic-results-v1",
        "status": "PASS_EXPLORATORY_DIAGNOSTICS_COMPLETE",
        "roles": {role: int(cache[f"{_role_prefix(role)}_candidate_indices"].size) for role in ROLES},
        "timing_scenarios_reported_separately": list(SCENARIOS),
        "d1_geometry": geometry,
        "d2_temporal_geometry": d2_temporal_geometry,
        "d2_ridge_view_comparison": temporal_ridge,
        "d3_conventional_alignment": d3,
        "reserved_roles_accessed": False,
        "locked_data_accessed": False,
        "training_performed": False,
        "method_selected_from_evaluation_scores": False,
        "cka_cyclic_null_interpretation": "descriptive finite-sample calibration; not a p-value",
        "population_inference": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-cache", required=True, type=Path)
    parser.add_argument("--cache-receipt", required=True, type=Path)
    parser.add_argument("--expected-cache-sha256", required=True)
    parser.add_argument("--execution-receipt", required=True, type=Path)
    parser.add_argument("--execution-receipt-sha256", required=True)
    parser.add_argument("--scope-receipt", required=True, type=Path)
    parser.add_argument("--scope-receipt-sha256", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    repo = Path(subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--show-toplevel"], text=True).strip())
    output = args.output.resolve()
    if output.is_relative_to(repo) or not output.is_absolute() or output.exists() or output.is_symlink():
        raise SystemExit("diagnostic output must be a fresh path outside the Git worktree")
    if file_sha256(args.feature_cache) != args.expected_cache_sha256:
        raise SystemExit("feature-cache digest differs from the independent cache audit")
    cache_receipt = json.loads(args.cache_receipt.read_text())
    execution_receipt = json.loads(args.execution_receipt.read_text())
    scope_receipt = json.loads(args.scope_receipt.read_text())
    head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    clean = not subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True).strip()
    validate_scoring_preflight(
        execution_receipt,
        supplied_receipt_sha256=args.execution_receipt_sha256,
        actual_receipt_sha256=file_sha256(args.execution_receipt),
        cache_sha256=args.expected_cache_sha256,
        cache_receipt_sha256=file_sha256(args.cache_receipt),
        protocol_sha256=args.protocol_sha256,
        scope_sha256=file_sha256(args.scope_receipt),
        repository_revision=head,
        worktree_clean=clean,
    )
    if scope_receipt.get("status") != "FRESH_MM3A_D1_D3_CPU_DIAGNOSTICS_AUTHORIZED":
        raise SystemExit("fresh exact MM-3A CPU diagnostic scope is missing")
    if scope_receipt.get("roles_authorized") != list(ROLES) or scope_receipt.get("reserved_roles") != "DENIED":
        raise SystemExit("scope includes an unauthorized participant role")
    if scope_receipt.get("GPU_hours_authorized") != 0 or scope_receipt.get("training_authorized") is not False:
        raise SystemExit("CPU diagnostic scope cannot allocate GPUs or train")
    source_code_hashes = execution_receipt.get("analysis_source_sha256", {})
    for relative, digest in source_code_hashes.items():
        if file_sha256(REPO / relative) != digest:
            raise SystemExit("analysis source changed after receipt: " + relative)
    if cache_receipt.get("status") != "PASS_FROZEN_FEATURES_NO_SCIENTIFIC_SCORING":
        raise SystemExit("frozen feature receipt is not an accepted no-score cache")
    if cache_receipt.get("scientific_scores") is not False or cache_receipt.get("reserved_signal_access") is not False:
        raise SystemExit("cache receipt contains scoring or unauthorized role access")
    with np.load(args.feature_cache, allow_pickle=False) as archive:
        cache = {key: archive[key] for key in archive.files}
    results = run_diagnostics(cache)
    results.update({
        "analysis_source_revision": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        "feature_cache_sha256": file_sha256(args.feature_cache),
        "feature_cache_receipt_sha256": file_sha256(args.cache_receipt),
        "execution_receipt_sha256": file_sha256(args.execution_receipt),
        "scope_receipt_sha256": file_sha256(args.scope_receipt),
        "protocol_freeze_sha256": args.protocol_sha256,
    })
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp = output.with_suffix(output.suffix + ".tmp")
    temp.write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.chmod(temp, 0o600)
    temp.replace(output)
    os.chmod(output, 0o600)
    print(json.dumps({
        "status": results["status"],
        "roles": results["roles"],
        "d1_geometry_entries": len(results["d1_geometry"]),
        "d2_temporal_geometry_entries": len(results["d2_temporal_geometry"]),
        "d2_ridge_entries": len(results["d2_ridge_view_comparison"]),
        "d3_alignment_entries": len(results["d3_conventional_alignment"]),
        "output_sha256": file_sha256(output),
        "reserved_roles_accessed": False,
        "population_inference": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
