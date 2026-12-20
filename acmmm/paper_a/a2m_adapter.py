"""A2-M MUStARD Paper A adapter (synthetic/qualification only).

No real-data fitting or scoring is performed here. The adapter requires explicit
official-provider group columns ``show``, ``speaker`` and ``episode_id`` and enforces
strict role disjointness across every family, plus unique ids and normalized
utterances. It fails closed for official metadata that lacks episode identifiers.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from acmmm.paper_a.adapter import PaperABundle
from acmmm.paper_a.q0_safeguards import (
    Q0_REQUIRED_ROLES,
    make_q0_bundle,
    make_role_safe_bundle,
    validate_integer_labels_pre_conversion,
    validate_role_class_coverage,
)

A2M_ADAPTER_SCHEMA_VERSION = "paper_a_a2m_mustard_adapter_v1"
MUSTARD_SPLITS = ("train", "valid", "test")
MUSTARD_ROLES = (
    "source_train",
    "source_select",
    "source_assess",
    "development_assess",
    "confirmation_assess",
)


def _sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _validate_feature_alignment(records: list[dict[str, Any]], features: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    required = ("sample_id", "modality_a", "modality_b")
    if not isinstance(features, dict) or any(k not in features for k in required):
        raise ValueError("MUSTARD features must contain sample_id, modality_a, modality_b")
    n_rows = len(records)
    fids = np.asarray(features["sample_id"], dtype=str)
    if fids.ndim != 1 or len(fids) != n_rows:
        raise ValueError("MUSTARD feature sample_id length mismatch")
    rec_ids = np.asarray([str(r["id"]) for r in records], dtype=str)
    if not np.array_equal(fids, rec_ids):
        raise ValueError("MUSTARD feature/sample row identity mismatch or order drift")
    a = np.asarray(features["modality_a"])
    b = np.asarray(features["modality_b"])
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != n_rows or b.shape[0] != n_rows:
        raise ValueError("MUSTARD feature array shape/row mismatch")
    if a.shape[1] < 1 or b.shape[1] < 1:
        raise ValueError("MUSTARD feature dimensions must be >= 1")
    if not (np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number)):
        raise ValueError("MUSTARD features must be numeric")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Non-finite MUSTARD feature values")
    return a, b


def _check_role_family_disjoint(roles: list[str], families: dict[str, list[str]]) -> dict[str, Any]:
    present = sorted(set(roles))
    summary: dict[str, Any] = {}
    for family, values in families.items():
        if len(values) != len(roles):
            raise ValueError(f"Family {family} length mismatch")
        role_sets = {role: {str(v) for r, v in zip(roles, values) if r == role} for role in present}
        for i, r1 in enumerate(present):
            for r2 in present[i + 1:]:
                overlap = role_sets[r1] & role_sets[r2]
                if overlap:
                    raise ValueError(
                        f"Role/group leakage in family {family} between {r1} and {r2}: {sorted(overlap)[:5]}"
                    )
        summary[family] = {
            "n_roles": len(present),
            "n_groups_total": int(len(set(str(v) for v in values))),
            "pairwise_disjoint": True,
        }
    return summary


class MUSTARDAdapter:
    """Deterministic MUStARD adapter for PaperABundle synthetic qualification only.

    Required record fields: ``id, utterance, label (int 0/1), role, split, show,
    speaker, episode_id``. ``split`` must be one of the official MultiBench/MUStARD
    split names (train/valid/test); ``role`` is the authoritative Paper A role.
    Missing episode_id/speaker/show or any role/family overlap fails closed.
    """

    dataset_id = "mustard"

    def __init__(self, n_classes: int = 2) -> None:
        if int(n_classes) != 2:
            raise ValueError("Official MUStARD sarcasm task requires binary n_classes=2")
        self.n_classes = int(n_classes)

    def validate_records(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(records, list) or len(records) == 0:
            raise ValueError("MUSTARD records must be a non-empty list")
        required = {"id", "utterance", "label", "role", "split", "show", "speaker", "episode_id"}
        ids: list[str] = []
        utterances: list[str] = []
        labels: list[int] = []
        roles: list[str] = []
        splits: list[str] = []
        shows: list[str] = []
        speakers: list[str] = []
        episodes: list[str] = []
        for i, rec in enumerate(records):
            if not isinstance(rec, dict) or not required.issubset(rec.keys()):
                missing = sorted(required - set(rec.keys())) if isinstance(rec, dict) else ["record_dict"]
                raise ValueError(f"MUStARD record {i} missing required fields {missing}")
            rid = str(rec["id"]).strip()
            utt = str(rec["utterance"]).strip()
            role = str(rec["role"])
            split = str(rec["split"])
            if not rid or not utt:
                raise ValueError(f"MUStARD record {i} has empty id/utterance")
            if role not in MUSTARD_ROLES:
                raise ValueError(f"Invalid Paper A role {role!r} in MUStARD record {i}")
            if split not in MUSTARD_SPLITS:
                raise ValueError(f"Invalid official split {split!r} in MUStARD record {i}")
            raw_label = rec["label"]
            if isinstance(raw_label, bool) or not isinstance(raw_label, (int, np.integer)):
                raise ValueError(f"MUStARD label must be integer in record {i}")
            lab = int(raw_label)
            if lab not in (0, 1):
                raise ValueError(f"MUStARD label outside 0/1 in record {i}")
            for key, target in (
                ("show", shows),
                ("speaker", speakers),
                ("episode_id", episodes),
            ):
                val = str(rec[key]).strip()
                if not val:
                    raise ValueError(f"Empty {key} in MUStARD record {i}")
                target.append(val)
            ids.append(rid)
            utterances.append(utt)
            labels.append(lab)
            roles.append(role)
            splits.append(split)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate MUStARD id detected")
        norm_utts = [" ".join(u.lower().split()) for u in utterances]
        if len(set(norm_utts)) != len(norm_utts):
            raise ValueError("Duplicate normalized MUStARD utterance detected")
        families = {
            "show": shows,
            "speaker": speakers,
            "episode_id": episodes,
            "normalized_utterance": norm_utts,
        }
        family_summary = _check_role_family_disjoint(roles, families)
        return {
            "n_rows": len(records),
            "roles": roles,
            "splits": splits,
            "labels": labels,
            "group_ids": [f"{sh}::{sp}::{ep}" for sh, sp, ep in zip(shows, speakers, episodes)],
            "shows": shows,
            "speakers": speakers,
            "episode_ids": episodes,
            "normalized_utterances": norm_utts,
            "role_family_summary": family_summary,
        }

    def convert(self, manifest: dict[str, Any], features: dict[str, Any]) -> tuple[PaperABundle, dict[str, Any]]:
        if not isinstance(manifest, dict) or "records" not in manifest:
            raise ValueError("MUSTARD manifest must be a dict with records")
        records = manifest["records"]
        provenance_meta = manifest.get("provenance", {})
        if not isinstance(provenance_meta, dict) or not str(provenance_meta.get("source_version", "")).strip():
            raise ValueError("MUSTARD manifest requires provenance.source_version")
        val = self.validate_records(records)
        n_rows = len(records)
        a, b = _validate_feature_alignment(records, features)
        labels = validate_integer_labels_pre_conversion(
            np.asarray(val["labels"], dtype=np.int64), self.n_classes, label="mustard.label"
        )
        manifest_hash = _sha256_json({"records": records, "provenance": provenance_meta})
        feature_hash = hashlib.sha256(
            _sha256_json({"sample_id": list(np.asarray(features["sample_id"], dtype=str))}).encode("utf-8")
            + np.ascontiguousarray(a).tobytes()
            + np.ascontiguousarray(b).tobytes()
        ).hexdigest()
        prov_text = (
            f"MUSTARDAdapter v1; source_version={provenance_meta.get('source_version')}; "
            f"manifest_sha256={manifest_hash}; feature_sha256={feature_hash}; "
            f"all_role_group_families_disjoint=verified; episode_provenance=required_explicit"
        )
        bundle = make_q0_bundle(
            dataset_id=self.dataset_id,
            raw_sample_id=np.asarray([r["id"] for r in records], dtype=str),
            raw_group_id=np.asarray(val["group_ids"], dtype=str),
            raw_environment_id=np.asarray([str(r["split"]) for r in records], dtype=str),
            raw_modality_a=a,
            raw_modality_b=b,
            raw_target=labels,
            raw_split_role=np.asarray(val["roles"], dtype=str),
            observation_provenance=prov_text,
            n_classes=self.n_classes,
            validate_all_roles_coverage=True,
            extra={
                "adapter_schema": A2M_ADAPTER_SCHEMA_VERSION,
                "split": np.asarray(val["splits"], dtype=str),
                "show": np.asarray(val["shows"], dtype=str),
                "speaker": np.asarray(val["speakers"], dtype=str),
                "episode_id": np.asarray(val["episode_ids"], dtype=str),
                "manifest_sha256": manifest_hash,
                "feature_sha256": feature_hash,
            },
        )
        coverage = validate_role_class_coverage(bundle)
        meta = {
            "schema_version": A2M_ADAPTER_SCHEMA_VERSION,
            "dataset_id": self.dataset_id,
            "n_rows": n_rows,
            "n_classes": self.n_classes,
            "manifest_sha256": manifest_hash,
            "feature_sha256": feature_hash,
            "coverage": coverage,
            **val,
        }
        return bundle, meta

    @staticmethod
    def to_development_bundle(bundle: PaperABundle) -> tuple[PaperABundle, dict[str, Any]]:
        return make_role_safe_bundle(bundle, keep_roles=Q0_REQUIRED_ROLES)
