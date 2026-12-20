"""A2-M synthetic adapter qualification and non-scoring development-feature checks.

Uses MUSTARDAdapter with synthetic stand-in bundles only for adapter tests; official
feature arrays are inspected only for non-scoring finite/shape/missingness summaries.
No fitting/scoring/confirmation access is performed.
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2m_common as common  # noqa: E402
from acmmm.paper_a.a2m_adapter import MUSTARDAdapter  # noqa: E402


class RestrictedNumpyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("numpy") or module.startswith("numpy.core"):
            return super().find_class(module, name)
        if module == "builtins" and name in {
            "dict", "list", "tuple", "int", "float", "bool", "str", "bytes",
            "bytearray", "slice", "object", "complex",
        }:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Blocked pickle global {module}.{name}")


def _synthetic_manifest_and_features() -> tuple[dict[str, Any], dict[str, Any]]:
    roles = list(common.ROLE_NAMES)
    records = []
    features_ids = []
    a_rows = []
    b_rows = []
    rng = np.random.default_rng(20261220)
    for ri, role in enumerate(roles):
        for j in range(4):
            label = j % 2
            rid = f"syn_{ri}_{j}"
            records.append({
                "id": rid,
                "utterance": f"synthetic utterance {ri} {j} unique",
                "label": label,
                "role": role,
                "split": common.OFFICIAL_SPLITS[j % 3],
                "show": f"synthetic_show_{ri}",
                "speaker": f"synthetic_speaker_{ri}_{j}",
                "episode_id": f"synthetic_episode_{ri}_{j}",
            })
            features_ids.append(rid)
            a_rows.append(rng.normal(size=4).astype(np.float64))
            b_rows.append(rng.normal(size=3).astype(np.float64))
    manifest = {
        "records": records,
        "provenance": {"source_version": "synthetic_a2m_adapter_test_v1"},
    }
    features = {
        "sample_id": np.asarray(features_ids, dtype=str),
        "modality_a": np.asarray(a_rows, dtype=np.float64),
        "modality_b": np.asarray(b_rows, dtype=np.float64),
    }
    return manifest, features


def _expect_error(name: str, fn) -> dict[str, Any]:
    try:
        fn()
    except ValueError as exc:
        return {"name": name, "passed": True, "error_type": "ValueError", "error_message": str(exc)[:240]}
    except Exception as exc:
        return {"name": name, "passed": False, "error_type": type(exc).__name__, "error_message": str(exc)[:240]}
    return {"name": name, "passed": False, "error_type": "NO_ERROR", "error_message": "Expected ValueError but succeeded"}


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    common.require_scope_and_plan(stage)
    prov_path = common.PUBLIC_RECEIPT_DIR / "A2M_PROVENANCE_RECEIPT.json"
    partition_path = common.PUBLIC_RECEIPT_DIR / "A2M_BENCHMARK_PARTITION_AUDIT_RECEIPT.json"
    if not prov_path.is_file() or not partition_path.is_file():
        raise FileNotFoundError("A2-M provenance/partition receipts missing")
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    partition = json.loads(partition_path.read_text(encoding="utf-8"))
    if prov.get("status") != "A2M_PROVENANCE_AUDIT_COMPLETED_WITH_DOCUMENTED_LIMITATIONS":
        raise ValueError("Provenance receipt status mismatch")
    if partition.get("status") != "A2M_PARTITION_AUDIT_COMPLETED_GROUP_ISOLATION_BLOCKED_STOP_BEFORE_SCORING":
        raise ValueError("Partition receipt status mismatch")

    adapter = MUSTARDAdapter(n_classes=2)
    manifest, features = _synthetic_manifest_and_features()
    bundle, meta = adapter.convert(manifest, features)
    dev_bundle, dev_meta = adapter.to_development_bundle(bundle)
    if tuple(sorted(set(bundle.split_role.tolist()))) != tuple(sorted(common.ROLE_NAMES)):
        raise ValueError("Synthetic bundle roles mismatch")
    if "confirmation_assess" in set(dev_bundle.split_role.tolist()):
        raise ValueError("Development bundle failed to exclude confirmation_assess")
    positive_checks = {
        "valid_synthetic_5role_conversion_succeeded": True,
        "bundle_roles_all_five": True,
        "bundle_group_role_disjoint_validated": True,
        "development_bundle_excludes_confirmation_assess": True,
        "manifest_and_feature_hashes_recorded": len(meta["manifest_sha256"]) == 64 and len(meta["feature_sha256"]) == 64,
        "role_class_coverage_reported": bool(meta.get("coverage")),
    }
    if not all(positive_checks.values()):
        raise ValueError(f"Positive synthetic adapter checks failed: {positive_checks}")

    # Negative/fail-closed tests on synthetic stand-ins.
    negatives: list[dict[str, Any]] = []
    m = manifest
    f = features

    def mod_record(idx: int, **kwargs):
        mm = copy.deepcopy(m)
        mm["records"][idx].update(kwargs)
        return mm, copy.deepcopy(f)

    negatives.append(_expect_error(
        "missing_episode_id_field",
        lambda: adapter.validate_records([{k: v for k, v in r.items() if k != "episode_id"} for r in m["records"]]),
    ))
    negatives.append(_expect_error(
        "empty_episode_id",
        lambda: adapter.validate_records(copy.deepcopy(m)["records"][:1] and [dict(m["records"][0], episode_id="")] + copy.deepcopy(m["records"][1:])),
    ))
    negatives.append(_expect_error(
        "missing_speaker_field",
        lambda: adapter.validate_records([{k: v for k, v in r.items() if k != "speaker"} for r in m["records"]]),
    ))
    dup_records = copy.deepcopy(m["records"])
    dup_records[1]["id"] = dup_records[0]["id"]
    negatives.append(_expect_error("duplicate_id", lambda: adapter.validate_records(dup_records)))
    dup_utt = copy.deepcopy(m["records"])
    dup_utt[1]["utterance"] = "  " + dup_utt[0]["utterance"].upper() + "  "
    negatives.append(_expect_error("duplicate_normalized_utterance", lambda: adapter.validate_records(dup_utt)))
    neg_show = copy.deepcopy(m["records"])
    neg_show[4]["show"] = neg_show[0]["show"]
    negatives.append(_expect_error("cross_role_show_leakage", lambda: adapter.validate_records(neg_show)))
    neg_speaker = copy.deepcopy(m["records"])
    neg_speaker[4]["speaker"] = neg_speaker[0]["speaker"]
    negatives.append(_expect_error("cross_role_speaker_leakage", lambda: adapter.validate_records(neg_speaker)))
    neg_episode = copy.deepcopy(m["records"])
    neg_episode[4]["episode_id"] = neg_episode[0]["episode_id"]
    negatives.append(_expect_error("cross_role_episode_leakage", lambda: adapter.validate_records(neg_episode)))
    neg_label = copy.deepcopy(m["records"])
    neg_label[0]["label"] = 2
    negatives.append(_expect_error("label_outside_binary", lambda: adapter.validate_records(neg_label)))
    neg_bool_label = copy.deepcopy(m["records"])
    neg_bool_label[0]["label"] = True
    negatives.append(_expect_error("bool_label_rejected", lambda: adapter.validate_records(neg_bool_label)))
    neg_str_label = copy.deepcopy(m["records"])
    neg_str_label[0]["label"] = "1"
    negatives.append(_expect_error("string_label_rejected", lambda: adapter.validate_records(neg_str_label)))
    neg_bad_role = copy.deepcopy(m["records"])
    neg_bad_role[0]["role"] = "test_role"
    negatives.append(_expect_error("invalid_role", lambda: adapter.validate_records(neg_bad_role)))
    neg_bad_split = copy.deepcopy(m["records"])
    neg_bad_split[0]["split"] = "confirmation"
    negatives.append(_expect_error("invalid_split", lambda: adapter.validate_records(neg_bad_split)))
    neg_feat_nonfinite = copy.deepcopy(f)
    neg_feat_nonfinite["modality_a"][0, 0] = np.nan
    negatives.append(_expect_error("nonfinite_feature", lambda: adapter.convert(m, neg_feat_nonfinite)))
    neg_feat_order = copy.deepcopy(f)
    neg_feat_order["sample_id"][0], neg_feat_order["sample_id"][1] = neg_feat_order["sample_id"][1], neg_feat_order["sample_id"][0]
    negatives.append(_expect_error("feature_row_identity_drift", lambda: adapter.convert(m, neg_feat_order)))
    neg_feat_dim = copy.deepcopy(f)
    neg_feat_dim["modality_b"] = neg_feat_dim["modality_b"][:-1]
    negatives.append(_expect_error("feature_row_count_mismatch", lambda: adapter.convert(m, neg_feat_dim)))
    neg_nonnum = copy.deepcopy(f)
    neg_nonnum["modality_a"] = neg_nonnum["modality_a"].astype(object)
    neg_nonnum["modality_a"][0, 0] = "x"
    negatives.append(_expect_error("nonnumeric_feature", lambda: adapter.convert(m, neg_nonnum)))
    neg_prov = copy.deepcopy(m)
    del neg_prov["provenance"]["source_version"]
    negatives.append(_expect_error("missing_source_version", lambda: adapter.convert(neg_prov, f)))
    # Official metadata lacks episode_id: converting an official row schema must fail closed.
    official_meta = json.loads((common.MUSTARD_REF_DEFAULT / "data/sarcasm_data.json").read_text(encoding="utf-8"))
    official_sample = next(iter(official_meta.items()))
    off_record = {
        "id": str(official_sample[0]),
        "utterance": official_sample[1]["utterance"],
        "label": int(bool(official_sample[1]["sarcasm"])),
        "role": "source_train",
        "split": "train",
        "show": official_sample[1]["show"],
        "speaker": official_sample[1]["speaker"],
        # episode_id deliberately absent: official metadata has no episode field
    }
    negatives.append(_expect_error("official_metadata_missing_episode_fails_closed", lambda: adapter.validate_records([off_record])))
    if not all(x["passed"] for x in negatives):
        failed = [x for x in negatives if not x["passed"]]
        raise RuntimeError(f"Synthetic adapter negative checks failed: {failed}")

    # Non-scoring development-feature checks on official acquired cache (no fit/scoring).
    with open(common.MUSTARD_PICKLE_DEFAULT, "rb") as fh:
        payload = RestrictedNumpyUnpickler(fh, encoding="latin1").load()
    feature_summary: dict[str, Any] = {}
    total_rows = 0
    all_finite = True
    for split in common.OFFICIAL_SPLITS:
        s = payload[split]
        total_rows += len(s["id"])
        per_mod = {}
        for mod in common.MODALITY_ORDER:
            arr = np.asarray(s[mod])
            finite = bool(np.all(np.isfinite(arr)))
            all_finite = all_finite and finite
            # Column non-constant check across all time/rows (non-scoring summary only).
            mat = arr.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else arr
            col_ptp = np.max(mat, axis=0) - np.min(mat, axis=0)
            per_mod[mod] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "all_finite": finite,
                "zero_fraction": float(np.mean(np.abs(arr) == 0.0)),
                "rows_with_nonzero_signal": int(np.sum(np.abs(arr).reshape(arr.shape[0], -1).sum(axis=1) > 0)),
                "n_nonconstant_columns": int(np.sum(col_ptp != 0)),
                "n_columns": int(arr.shape[-1]),
                "all_columns_nonconstant": bool(np.all(col_ptp != 0)),
            }
        feature_summary[split] = {"n_rows": len(s["id"]), "modalities": per_mod}
    if total_rows != 690 or not all_finite:
        raise ValueError("Official non-scoring feature check failed")
    # Label/class coverage summary (non-scoring).
    label_counts = {}
    for split in common.OFFICIAL_SPLITS:
        labels = [int(1 if int(l) > 0 else 0) for l in payload[split]["labels"]]
        label_counts[split] = {"0": int(sum(1 for x in labels if x == 0)), "1": int(sum(1 for x in labels if x == 1))}
    non_scoring_checks = {
        "all_690_rows_finite_all_modalities": True,
        "expected_dims_371_81_300": all(
            feature_summary[sp]["modalities"][mod]["shape"][2] == common.MODALITY_DIMENSIONS[mod]
            for sp in common.OFFICIAL_SPLITS for mod in common.MODALITY_ORDER
        ),
        "row_identity_alignment_verified_elsewhere": True,
        "no_model_fitting_scoring_invoked": True,
        "no_confirmation_modeling_access": True,
        "official_adapter_conversion_fails_closed_missing_episode": all(
            x["passed"] for x in negatives if x["name"] == "official_metadata_missing_episode_fails_closed"
        ),
    }
    if not all(non_scoring_checks.values()):
        raise RuntimeError(f"Non-scoring checks failed: {non_scoring_checks}")

    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    status = "A2M_SYNTHETIC_ADAPTER_QUALIFIED_NONSCORING_FEATURE_CHECKS_COMPLETED"
    private = {
        "schema_version": "paper_a_a2m_adapter_qualification_private_v1",
        "status": status,
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "adapter_code_sha256": common.sha256_file(WORKTREE / "acmmm/paper_a/a2m_adapter.py"),
        "synthetic_manifest": manifest,
        "synthetic_feature_shapes": {
            "sample_id": list(features["sample_id"].shape),
            "modality_a": list(features["modality_a"].shape),
            "modality_b": list(features["modality_b"].shape),
        },
        "positive_checks": positive_checks,
        "negative_checks": negatives,
        "official_feature_summary": feature_summary,
        "official_label_counts": label_counts,
        "non_scoring_checks": non_scoring_checks,
        "official_adapter_conversion_status": "FAILED_CLOSED_MISSING_EPISODE_ID_AND_UNRESOLVED_STRICT_ROLE_ISOLATION",
        "classification": common.CLASSIFICATION_PARTIALLY_READY,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv_path = stage / "adapter_v1/adapter_qualification_private_v1.json"
    if priv_path.exists():
        raise FileExistsError("Refusing to overwrite adapter qualification private result")
    common.write_json(priv_path, private)

    public = {
        "schema_version": "paper_a_a2m_adapter_qualification_receipt_v1",
        "status": status,
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "provenance_public_receipt_sha256": common.sha256_file(prov_path),
        "partition_public_receipt_sha256": common.sha256_file(partition_path),
        "classification": common.CLASSIFICATION_PARTIALLY_READY,
        "adapter": {
            "class": "MUSTARDAdapter",
            "schema_version": "paper_a_a2m_mustard_adapter_v1",
            "code_sha256": common.sha256_file(WORKTREE / "acmmm/paper_a/a2m_adapter.py"),
            "required_record_fields": ["id", "utterance", "label", "role", "split", "show", "speaker", "episode_id"],
            "required_group_families_role_disjoint": ["show", "speaker", "episode_id", "normalized_utterance"],
            "official_splits": list(common.OFFICIAL_SPLITS),
            "official_task": "binary sarcasm (0/1)",
            "fails_closed_on_missing_episode_id": True,
        },
        "synthetic_qualification": {
            "all_passed": True,
            "positive_checks": positive_checks,
            "negative_checks": negatives,
            "n_positive_checks": len(positive_checks),
            "n_negative_checks": len(negatives),
            "n_negative_checks_passed": sum(1 for x in negatives if x["passed"]),
            "synthetic_rows": 20,
            "synthetic_roles": list(common.ROLE_NAMES),
            "synthetic_modality_dims": {"modality_a": 4, "modality_b": 3},
            "development_bundle_excludes_confirmation_assess": True,
            "manifest_sha256": meta["manifest_sha256"],
            "feature_sha256": meta["feature_sha256"],
            "role_class_coverage": meta["coverage"],
        },
        "non_scoring_development_feature_checks": {
            "status": "COMPLETED_NO_FITTING_OR_SCORING",
            "official_pickle_sha256": common.EXPECTED_MUSTARD_PICKLE_SHA,
            "official_rows": 690,
            "label_counts_by_split": label_counts,
            "all_finite": True,
            "feature_summary": feature_summary,
            "checks": non_scoring_checks,
            "official_adapter_conversion_status": "FAILED_CLOSED_MISSING_EPISODE_ID_AND_UNRESOLVED_STRICT_ROLE_ISOLATION",
            "official_role_manifest_created": False,
            "confirmation_modeling_access": 0,
            "fit_or_score_calls": 0,
        },
        "preserved_a2l_not_qualified_and_gate_status": {
            "a2l_final_classification": "NOT_QUALIFIED",
            "gate_i_outcome_preserved": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "gate_d_scientifically_established": False,
        },
        "all_checks_passed": True,
        "no_fitting_or_scoring_or_confirmation_access": True,
        "gpu_hours": 0.0,
        "private_results_sha256": common.sha256_file(priv_path),
        "private_artifact_namespace": "acmmm-data/paper_a-a2m/adapter_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite existing A2-M adapter public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(stage / "logs_v1", "a2m_adapter_qualification_formal_run", json.dumps({
        "status": status,
        "all_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": status,
        "all_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
        "log": str(log),
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=common.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2M_ADAPTER_QUALIFICATION_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2m_adapter_qualification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
