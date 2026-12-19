"""A1-Q Q3 deterministic synthetic/metadata-only benchmark adapters.

Thin converters from authorized manifests/features to PaperABundle using Q0 safeguards.
No real-data loading, fitting, or scoring is performed here. Official reference details
are in A1Q_REFERENCE_PROVENANCE.md and A1Q_BENCHMARK_ACQUISITION_MANIFEST.md.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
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

Q3_ADAPTER_SCHEMA_VERSION = "paper_a_a1q_q3_adapter_v1"
CREMAD_BASE_CLASSES = ("NEU", "HAP", "SAD", "FEA", "DIS", "ANG")
CREMAD_ALL_CLASSES = CREMAD_BASE_CLASSES + ("SAR",)
CREMAD_CLASS_TO_INT = {name: i for i, name in enumerate(CREMAD_ALL_CLASSES)}
# Official SynIB Irony_Cremad dataloader contradiction_map (base label indices).
CREMAD_CONTRADICTION_MAP: dict[int, tuple[int, ...]] = {
    0: (),
    1: (2, 3, 4, 5),
    2: (1,),
    3: (1,),
    4: (1,),
    5: (1,),
}
CREMAD_IRONIC_LABEL_ID = 6
HM_SPLITS = ("train", "dev_seen", "dev_unseen", "test_seen", "test_unseen")
HM_LABELLED_SPLITS = ("train", "dev_seen", "dev_unseen", "test_seen")


def _sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _hash_feature_arrays(records: list[dict[str, Any]], features: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(_sha256_json(records).encode("utf-8"))
    for key in ("sample_id", "modality_a", "modality_b"):
        arr = np.ascontiguousarray(np.asarray(features[key]))
        h.update(key.encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _validate_features_alignment(
    records: list[dict[str, Any]],
    features: dict[str, Any],
    *,
    n_rows: int,
    id_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(features, dict) or any(k not in features for k in ("sample_id", "modality_a", "modality_b")):
        raise ValueError("features must contain sample_id, modality_a, modality_b")
    fids = np.asarray(features["sample_id"], dtype=str)
    if fids.ndim != 1 or len(fids) != n_rows:
        raise ValueError("Feature sample_id length mismatch")
    rec_ids = np.asarray([str(r[id_key]) for r in records], dtype=str)
    if not np.array_equal(fids, rec_ids):
        raise ValueError("Feature/sample row identity mismatch or order drift")
    a = np.asarray(features["modality_a"])
    b = np.asarray(features["modality_b"])
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != n_rows or b.shape[0] != n_rows:
        raise ValueError("Feature array shape/row mismatch")
    if a.shape[1] < 1 or b.shape[1] < 1:
        raise ValueError("Feature dimensions must be >= 1")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Non-finite feature values")
    return a, b


def _check_group_disjoint_role_families(
    roles: list[str],
    family_maps: dict[str, list[str]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    present_roles = sorted(set(roles))
    for family, values in family_maps.items():
        if len(values) != len(roles):
            raise ValueError(f"Family {family} length mismatch")
        role_sets: dict[str, set[str]] = {}
        for role in present_roles:
            role_sets[role] = {str(v) for r, v in zip(roles, values) if r == role}
        for i, r1 in enumerate(present_roles):
            for r2 in present_roles[i + 1:]:
                overlap = role_sets[r1] & role_sets[r2]
                if overlap:
                    raise ValueError(
                        f"Role/group leakage in family {family} between {r1} and {r2}: "
                        f"{sorted(overlap)[:5]}"
                    )
        out[family] = {
            "n_roles": len(present_roles),
            "n_groups_total": int(len(set(str(v) for v in values))),
            "pairwise_disjoint": True,
        }
    return out


class CremaDIronyAdapter:
    """Deterministic CREMA-D-Irony (SynIB reference) adapter, synthetic/metadata only.

    Manifest records fields:
      sample_id, video_clip_id, video_speaker_id, original_emotion (int 0..5),
      label (int 0..6), role (Paper A role), split (SynIB mode), audio_source_clip_id.
    Optional: is_ironic (bool; if omitted inferred as audio_source_clip_id != video_clip_id
    or label == 6), donor_clip (alias of audio_source_clip_id), fold.
    """

    dataset_id = "crema_d_irony"

    def __init__(self, n_classes: int = 7) -> None:
        if int(n_classes) != 7:
            raise ValueError("Official CREMA-D-Irony adapter requires n_classes=7 (6 emotions + SAR)")
        self.n_classes = int(n_classes)

    def validate_records(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(records, list) or len(records) == 0:
            raise ValueError("CREMA records must be a non-empty list")
        required = {
            "sample_id", "video_clip_id", "video_speaker_id", "original_emotion",
            "label", "role", "split", "audio_source_clip_id",
        }
        sids: list[str] = []
        video_clips: list[str] = []
        audio_sources: list[str] = []
        video_speakers: list[str] = []
        audio_speakers: list[str] = []
        original_emotions: list[int] = []
        labels: list[int] = []
        roles: list[str] = []
        splits: list[str] = []
        is_ironic_flags: list[bool] = []
        for i, rec in enumerate(records):
            if not isinstance(rec, dict) or not required.issubset(rec.keys()):
                missing = sorted(required - set(rec.keys())) if isinstance(rec, dict) else ["record_dict"]
                raise ValueError(f"CREMA record {i} missing required fields {missing}")
            sid = str(rec["sample_id"])
            vclip = str(rec["video_clip_id"])
            vspeaker = str(rec["video_speaker_id"])
            asrc = str(rec["audio_source_clip_id"])
            role = str(rec["role"])
            split = str(rec["split"])
            if not sid or not vclip or not vspeaker or not asrc or not role or not split:
                raise ValueError(f"CREMA record {i} has empty required identifier")
            if role not in ("source_train", "source_select", "source_assess", "development_assess", "confirmation_assess"):
                raise ValueError(f"Invalid Paper A role {role!r} in CREMA record {i}")
            try:
                orig_em = int(rec["original_emotion"])
            except Exception as exc:
                raise ValueError(f"original_emotion must be integer in record {i}") from exc
            if orig_em not in range(6):
                raise ValueError(f"original_emotion outside 0..5 in record {i}")
            raw_label = rec["label"]
            if isinstance(raw_label, bool) or not isinstance(raw_label, (int, np.integer)):
                raise ValueError(f"label must be integer in CREMA record {i}")
            lab = int(raw_label)
            if lab not in range(7):
                raise ValueError(f"label outside 0..6 in record {i}")
            inferred_ironic = (asrc != vclip) or (lab == CREMAD_IRONIC_LABEL_ID)
            if "is_ironic" in rec and bool(rec["is_ironic"]) != inferred_ironic:
                raise ValueError(f"is_ironic inconsistent with donor/label in CREMA record {i}")
            if inferred_ironic:
                if lab != CREMAD_IRONIC_LABEL_ID:
                    raise ValueError(f"Ironic record {i} must carry SAR label id 6")
                if asrc == vclip:
                    raise ValueError(f"Ironic record {i} cannot be self-donor")
            else:
                if lab != orig_em:
                    raise ValueError(f"Non-ironic record {i} label must equal original_emotion")
                if asrc != vclip:
                    raise ValueError(f"Non-ironic record {i} audio_source_clip_id must equal video_clip_id")
            donor_rec = rec.get("donor_clip")
            if donor_rec is not None and str(donor_rec) != asrc:
                raise ValueError(f"donor_clip/audio_source_clip_id mismatch in record {i}")
            sids.append(sid)
            video_clips.append(vclip)
            audio_sources.append(asrc)
            video_speakers.append(vspeaker)
            audio_speakers.append(f"{asrc.split('_')[0]}" if "audio_speaker_id" not in rec else str(rec["audio_speaker_id"]))
            original_emotions.append(orig_em)
            labels.append(lab)
            roles.append(role)
            splits.append(split)
            is_ironic_flags.append(bool(inferred_ironic))
        if len(set(sids)) != len(sids):
            raise ValueError("Duplicate CREMA sample_id detected")
        if len(set(video_clips)) != len(video_clips):
            raise ValueError("Duplicate CREMA video_clip_id detected")
        if any(not s for s in audio_speakers):
            raise ValueError("Empty CREMA audio speaker identity")
        # Donor role-closure and contradiction-map checks.
        clip_to_idx = {clip: i for i, clip in enumerate(video_clips)}
        for i, rec in enumerate(records):
            donor_clip = audio_sources[i]
            if donor_clip not in clip_to_idx:
                raise ValueError(f"Audio donor clip {donor_clip!r} not found in manifest (record {i})")
            j = clip_to_idx[donor_clip]
            if roles[j] != roles[i]:
                raise ValueError(
                    f"Role/group leakage: audio donor clip {donor_clip!r} crosses roles "
                    f"{roles[i]} -> {roles[j]}"
                )
            if is_ironic_flags[i]:
                donor_orig = original_emotions[j]
                src_orig = original_emotions[i]
                allowed = CREMAD_CONTRADICTION_MAP[src_orig]
                if allowed:
                    if donor_orig not in allowed:
                        raise ValueError(
                            f"Ironic donor emotion {donor_orig} not in official contradiction_map "
                            f"for source emotion {src_orig} (record {i})"
                        )
                else:
                    if donor_orig == src_orig:
                        raise ValueError(
                            f"Ironic donor emotion must contradict source emotion (record {i})"
                        )
        # Group/leakage families: speaker identities in both roles, clip identity, donor closure.
        families = {
            "video_speaker_id": video_speakers,
            "audio_speaker_id": audio_speakers,
            "video_clip_id": video_clips,
            "audio_source_clip_id": audio_sources,
        }
        family_summary = _check_group_disjoint_role_families(roles, families)
        # Ensure donor clip role closure summary and target/feature class coverage via Q0 later.
        return {
            "n_rows": len(records),
            "roles": roles,
            "splits": splits,
            "labels": labels,
            "original_emotions": original_emotions,
            "is_ironic": is_ironic_flags,
            "video_speakers": video_speakers,
            "audio_speakers": audio_speakers,
            "video_clips": video_clips,
            "audio_sources": audio_sources,
            "role_family_summary": family_summary,
            "n_ironic": int(sum(is_ironic_flags)),
            "n_donors": int(sum(1 for a, v in zip(audio_sources, video_clips) if a != v)),
            "all_donor_role_closed": True,
            "contradiction_map_verified": True,
        }

    def convert(self, manifest: dict[str, Any], features: dict[str, Any]) -> tuple[PaperABundle, dict[str, Any]]:
        if not isinstance(manifest, dict) or "records" not in manifest:
            raise ValueError("CREMA manifest must be a dict with records")
        records = manifest["records"]
        provenance_meta = manifest.get("provenance", {})
        if not isinstance(provenance_meta, dict) or not str(provenance_meta.get("source_version", "")).strip():
            raise ValueError("CREMA manifest requires provenance.source_version")
        val = self.validate_records(records)
        n_rows = len(records)
        a, b = _validate_features_alignment(records, features, n_rows=n_rows, id_key="sample_id")
        labels = validate_integer_labels_pre_conversion(
            np.asarray(val["labels"], dtype=np.int64), self.n_classes, label="crema.label"
        )
        # Use video_speaker_id as PaperABundle group_id (audio speaker disjointness separately verified).
        group_ids = val["video_speakers"]
        # environment/domain identifier: source versus target-style roles; original emotion stored in extra.
        env_ids = [
            "src" if role in ("source_train", "source_select", "source_assess") else "tgt"
            for role in val["roles"]
        ]
        manifest_hash = _sha256_json({"records": records, "provenance": provenance_meta})
        feature_hash = _hash_feature_arrays(records, features)
        prov_text = (
            f"CremaDIronyAdapter v1; source_version={provenance_meta.get('source_version')}; "
            f"manifest_sha256={manifest_hash}; feature_sha256={feature_hash}; "
            f"group_id=video_speaker_id; audio_speaker_disjointness=verified"
        )
        bundle = make_q0_bundle(
            dataset_id=self.dataset_id,
            raw_sample_id=np.asarray([r["sample_id"] for r in records], dtype=str),
            raw_group_id=np.asarray(group_ids, dtype=str),
            raw_environment_id=np.asarray(env_ids, dtype=str),
            raw_modality_a=a,
            raw_modality_b=b,
            raw_target=labels,
            raw_split_role=np.asarray(val["roles"], dtype=str),
            observation_provenance=prov_text,
            n_classes=self.n_classes,
            validate_all_roles_coverage=True,
            extra={
                "adapter_schema": Q3_ADAPTER_SCHEMA_VERSION,
                "video_clip_id": np.asarray(val["video_clips"], dtype=str),
                "audio_source_clip_id": np.asarray(val["audio_sources"], dtype=str),
                "audio_speaker_id": np.asarray(val["audio_speakers"], dtype=str),
                "video_speaker_id": np.asarray(val["video_speakers"], dtype=str),
                "original_emotion": np.asarray(val["original_emotions"], dtype=np.int64),
                "is_ironic": np.asarray(val["is_ironic"], dtype=bool),
                "manifest_sha256": manifest_hash,
                "feature_sha256": feature_hash,
            },
        )
        # Re-validate coverage for all present roles including confirmation (full manifest freeze).
        coverage = validate_role_class_coverage(bundle)
        meta = {
            "schema_version": Q3_ADAPTER_SCHEMA_VERSION,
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


class HatefulMemesAdapter:
    """Deterministic Hateful Memes (MMF/SynIB reference) adapter, synthetic/metadata only.

    Manifest records fields:
      id, text, label (int 0/1), role, split, group_id, template_group_id,
      phrase_group_id, source_group_id, image_sha256, image_subdir ('img_clean').
    `test_unseen` is unlabeled and cannot enter a Paper A role; missing labels fail closed.
    `image_subdir` must be 'img_clean' (the 'img' variant bakes meme text into pixels and
    leaks OCR text; SynIB's own hm_utils warns against it).
    """

    dataset_id = "hateful_memes"

    def __init__(self, n_classes: int = 2) -> None:
        if int(n_classes) != 2:
            raise ValueError("Official Hateful Memes adapter requires binary n_classes=2")
        self.n_classes = int(n_classes)

    def validate_records(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(records, list) or len(records) == 0:
            raise ValueError("HM records must be a non-empty list")
        required = {
            "id", "text", "label", "role", "split", "group_id", "template_group_id",
            "phrase_group_id", "source_group_id", "image_sha256", "image_subdir",
        }
        ids: list[str] = []
        texts: list[str] = []
        labels: list[int] = []
        roles: list[str] = []
        splits: list[str] = []
        group_ids: list[str] = []
        template_ids: list[str] = []
        phrase_ids: list[str] = []
        source_ids: list[str] = []
        image_hashes: list[str] = []
        for i, rec in enumerate(records):
            if not isinstance(rec, dict) or not required.issubset(rec.keys()):
                missing = sorted(required - set(rec.keys())) if isinstance(rec, dict) else ["record_dict"]
                raise ValueError(f"HM record {i} missing required fields {missing}")
            rid = str(rec["id"]).strip()
            text = str(rec["text"]).strip()
            role = str(rec["role"])
            split = str(rec["split"])
            if not rid or not text:
                raise ValueError(f"HM record {i} has empty id/text")
            if role not in ("source_train", "source_select", "source_assess", "development_assess", "confirmation_assess"):
                raise ValueError(f"Invalid Paper A role {role!r} in HM record {i}")
            if split not in HM_SPLITS:
                raise ValueError(f"Invalid HM split {split!r} in record {i}")
            if split == "test_unseen":
                raise ValueError(f"HM test_unseen has no public labels and cannot enter a target role (record {i})")
            if split != "test_unseen" and rec["label"] is None:
                raise ValueError(f"Missing HM label in labelled split record {i}")
            if rec["image_subdir"] != "img_clean":
                raise ValueError(
                    "HM image_subdir must be 'img_clean'; 'img' bakes text into pixels and leaks OCR (record {})".format(i)
                )
            raw_label = rec["label"]
            if isinstance(raw_label, bool) or not isinstance(raw_label, (int, np.integer)):
                raise ValueError(f"HM label must be integer in record {i}")
            lab = int(raw_label)
            if lab not in (0, 1):
                raise ValueError(f"HM label outside 0/1 in record {i}")
            for key in ("group_id", "template_group_id", "phrase_group_id", "source_group_id", "image_sha256"):
                if not str(rec[key]).strip():
                    raise ValueError(f"Empty {key} in HM record {i}")
            ids.append(rid)
            texts.append(text)
            labels.append(lab)
            roles.append(role)
            splits.append(split)
            group_ids.append(str(rec["group_id"]))
            template_ids.append(str(rec["template_group_id"]))
            phrase_ids.append(str(rec["phrase_group_id"]))
            source_ids.append(str(rec["source_group_id"]))
            image_hashes.append(str(rec["image_sha256"]))
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate HM id detected")
        norm_texts = [" ".join(t.lower().split()) for t in texts]
        if len(set(norm_texts)) != len(norm_texts):
            raise ValueError("Duplicate normalized HM text detected")
        if len(set(image_hashes)) != len(image_hashes):
            raise ValueError("Duplicate HM image hash detected")
        families = {
            "group_id": group_ids,
            "template_group_id": template_ids,
            "phrase_group_id": phrase_ids,
            "source_group_id": source_ids,
            "image_sha256": image_hashes,
            "normalized_text": norm_texts,
        }
        family_summary = _check_group_disjoint_role_families(roles, families)
        # Split/role consistency check for known labelled splits can be extended; role assignment
        # is authoritative role-group manifest binding.
        return {
            "n_rows": len(records),
            "roles": roles,
            "splits": splits,
            "labels": labels,
            "group_ids": group_ids,
            "role_family_summary": family_summary,
            "image_subdir": "img_clean",
        }

    def convert(self, manifest: dict[str, Any], features: dict[str, Any]) -> tuple[PaperABundle, dict[str, Any]]:
        if not isinstance(manifest, dict) or "records" not in manifest:
            raise ValueError("HM manifest must be a dict with records")
        records = manifest["records"]
        provenance_meta = manifest.get("provenance", {})
        if not isinstance(provenance_meta, dict) or not str(provenance_meta.get("source_version", "")).strip():
            raise ValueError("HM manifest requires provenance.source_version")
        val = self.validate_records(records)
        n_rows = len(records)
        a, b = _validate_features_alignment(records, features, n_rows=n_rows, id_key="id")
        labels = validate_integer_labels_pre_conversion(
            np.asarray(val["labels"], dtype=np.int64), self.n_classes, label="hm.label"
        )
        manifest_hash = _sha256_json({"records": records, "provenance": provenance_meta})
        feature_hash = _hash_feature_arrays(records, features)
        prov_text = (
            f"HatefulMemesAdapter v1; source_version={provenance_meta.get('source_version')}; "
            f"manifest_sha256={manifest_hash}; feature_sha256={feature_hash}; image_subdir=img_clean; "
            f"all_group_families_role_disjoint=verified"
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
                "adapter_schema": Q3_ADAPTER_SCHEMA_VERSION,
                "split": np.asarray(val["splits"], dtype=str),
                "manifest_sha256": manifest_hash,
                "feature_sha256": feature_hash,
                "image_subdir": "img_clean",
            },
        )
        coverage = validate_role_class_coverage(bundle)
        meta = {
            "schema_version": Q3_ADAPTER_SCHEMA_VERSION,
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
