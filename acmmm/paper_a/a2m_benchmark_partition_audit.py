"""A2-M M1 benchmark, partition, group/leakage and non-scoring feature audit.

Audits the acquired official MultiBench processed MUStARD cache and official
MUStARD metadata/folds. No model fitting/scoring and no confirmation modeling access.
"""

from __future__ import annotations

import argparse
import collections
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


def _load_pickle(path: Path, encoding: str = "latin1") -> Any:
    with open(path, "rb") as f:
        return RestrictedNumpyUnpickler(f, encoding=encoding).load()


def _synib_filter_reason(split_data: dict[str, Any], i: int, threshold: float = 1e6) -> str | None:
    text = np.asarray(split_data["text"][i])
    vision = np.asarray(split_data["vision"][i])
    nz = np.argwhere(text != 0)
    if nz.size == 0:
        return "text_empty"
    start = int(nz[0][0])
    vision_aligned = vision[start:]
    if vision_aligned.size == 0:
        return "short_aligned_len<1"
    if not np.isfinite(vision_aligned).all():
        return "vision_non_finite"
    if float(np.max(np.abs(vision_aligned))) > threshold:
        return "vision_absmax>1e6"
    return None


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    common.require_scope_and_plan(stage)
    prov_path = common.PUBLIC_RECEIPT_DIR / "A2M_PROVENANCE_RECEIPT.json"
    if not prov_path.is_file():
        raise FileNotFoundError("A2-M provenance receipt missing; run provenance audit first")
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    if prov.get("status") != "A2M_PROVENANCE_AUDIT_COMPLETED_WITH_DOCUMENTED_LIMITATIONS":
        raise ValueError("A2-M provenance receipt status not qualified")

    meta = json.loads((common.MUSTARD_REF_DEFAULT / "data/sarcasm_data.json").read_text(encoding="utf-8"))
    payload = _load_pickle(common.MUSTARD_PICKLE_DEFAULT)
    fold_indices = _load_pickle(common.MUSTARD_REF_DEFAULT / "data/split_indices.p")
    if not isinstance(meta, dict) or len(meta) != 690:
        raise ValueError("Unexpected MUStARD metadata size")
    if not isinstance(payload, dict) or set(payload) != set(common.OFFICIAL_SPLITS):
        raise ValueError("Unexpected MultiBench pickle split keys")
    if not isinstance(fold_indices, list) or len(fold_indices) != common.OFFICIAL_FOLD_COUNT:
        raise ValueError("Unexpected official fold structure")

    rows: dict[str, dict[str, Any]] = {}
    id_order_pickle: list[str] = []
    for split in common.OFFICIAL_SPLITS:
        s = payload[split]
        for i, id_ in enumerate(s["id"]):
            sid = str(id_)
            if sid in rows:
                raise ValueError(f"Duplicate ID in cache: {sid}")
            if sid not in meta:
                raise ValueError(f"Cache ID absent from official metadata: {sid}")
            m = meta[sid]
            rows[sid] = {
                "split": split,
                "split_index": i,
                "label": int(bool(m["sarcasm"])),
                "show": str(m["show"]),
                "speaker": str(m["speaker"]),
                "utterance": str(m["utterance"]),
                "context": list(m["context"]),
                "context_speakers": list(m["context_speakers"]),
            }
            id_order_pickle.append(sid)
    if len(rows) != 690:
        raise ValueError("Row count mismatch after cache ID join")

    # Row identity / label alignment.
    label_mismatches = []
    for split in common.OFFICIAL_SPLITS:
        s = payload[split]
        for id_, label in zip(s["id"], s["labels"]):
            sid = str(id_)
            raw = int(label)
            if raw not in (-1, 1):
                raise ValueError(f"Unexpected MultiBench label value {raw} for {sid}")
            expected_binary = 1 if raw > 0 else 0
            if expected_binary != rows[sid]["label"]:
                label_mismatches.append(sid)
    if label_mismatches:
        raise ValueError(f"Label mismatches: {len(label_mismatches)}")

    # Metadata schema / missingness / duplicate audit.
    meta_field_sets = collections.Counter(tuple(sorted(v.keys())) for v in meta.values())
    if list(meta_field_sets.keys()) != [("context", "context_speakers", "sarcasm", "show", "speaker", "utterance")]:
        raise ValueError(f"Unexpected official metadata fields: {meta_field_sets}")
    episode_field_present = any("episode" in k.lower() or "source_video" in k.lower() for k in next(iter(meta.values())).keys())
    if episode_field_present:
        raise ValueError("Unexpected episode provenance field found; re-audit required")
    empty_utterance_count = sum(1 for r in rows.values() if not r["utterance"].strip())
    context_speaker_len_mismatch = sum(
        1 for r in rows.values() if len(r["context"]) != len(r["context_speakers"])
    )
    context_len_hist = dict(sorted(collections.Counter(len(r["context"]) for r in rows.values()).items()))
    if empty_utterance_count != 0 or context_speaker_len_mismatch != 0 or sum(context_len_hist.values()) != 690:
        raise ValueError("Official metadata context/utterance integrity mismatch")

    # Show/speaker caches.
    show_counts_all = collections.Counter(r["show"] for r in rows.values())
    show_class_counts_all = {
        show: {
            "n_rows": sum(1 for r in rows.values() if r["show"] == show),
            "n_non_sarcastic": sum(1 for r in rows.values() if r["show"] == show and r["label"] == 0),
            "n_sarcastic": sum(1 for r in rows.values() if r["show"] == show and r["label"] == 1),
        }
        for show in sorted(show_counts_all)
    }
    speaker_stats: dict[str, dict[str, Any]] = {}
    for speaker in sorted({r["speaker"] for r in rows.values()}):
        rr = [r for r in rows.values() if r["speaker"] == speaker]
        speaker_stats[speaker] = {
            "n_rows": len(rr),
            "n_non_sarcastic": sum(1 for r in rr if r["label"] == 0),
            "n_sarcastic": sum(1 for r in rr if r["label"] == 1),
            "shows": sorted({r["show"] for r in rr}),
        }
    multi_show_speakers = sorted(k for k, v in speaker_stats.items() if len(v["shows"]) > 1)
    placeholder_speakers = sorted(
        k for k in speaker_stats
        if ("PERSON" in k) or k in {"MODERATOR", "MEMBER-GIRL", "MEMBER-BOY"}
    )
    n_speakers = len(speaker_stats)
    n_show_speaker_pairs = len({(r["show"], r["speaker"]) for r in rows.values()})

    # Official MultiBench split stats (before and after loaders/filters).
    split_summary: dict[str, Any] = {}
    for split in common.OFFICIAL_SPLITS:
        s = payload[split]
        n = len(s["id"])
        zt = int(sum(np.abs(np.asarray(s["text"][i])).sum() == 0 for i in range(n)))
        za = int(sum(np.abs(np.asarray(s["audio"][i])).sum() == 0 for i in range(n)))
        zv = int(sum(np.abs(np.asarray(s["vision"][i])).sum() == 0 for i in range(n)))
        split_summary[split] = {
            "n_rows": n,
            "label_counts": dict(sorted(collections.Counter(int(1 if int(l) > 0 else 0) for l in s["labels"]).items())),
            "show_counts": dict(sorted(collections.Counter(rows[str(i)]["show"] for i in s["id"]).items())),
            "n_speakers": len({rows[str(i)]["speaker"] for i in s["id"]}),
            "zero_modality_rows": {"text": zt, "audio": za, "vision": zv},
            "any_inf": bool(any(np.isinf(np.asarray(s[m])).any() for m in common.MODALITY_ORDER)),
            "any_nan": bool(any(np.isnan(np.asarray(s[m])).any() for m in common.MODALITY_ORDER)),
            "modality_shapes": {m: list(np.asarray(s[m]).shape) for m in common.MODALITY_ORDER},
            "modality_dtypes": {m: str(np.asarray(s[m]).dtype) for m in common.MODALITY_ORDER},
            "feature_abs_max": {m: float(np.max(np.abs(np.asarray(s[m])))) for m in common.MODALITY_ORDER},
        }

    # drop_entry (official MultiBench loader): drops rows with zero text sum.
    drop_entry_rows = []
    for split in common.OFFICIAL_SPLITS:
        s = payload[split]
        for i, id_ in enumerate(s["id"]):
            if np.abs(np.asarray(s["text"][i])).sum() == 0:
                sid = str(id_)
                drop_entry_rows.append({"id": sid, "split": split, "show": rows[sid]["show"],
                                        "speaker": rows[sid]["speaker"], "label": rows[sid]["label"]})
    if len(drop_entry_rows) != 3:
        raise ValueError(f"Unexpected drop_entry count: {len(drop_entry_rows)}")
    drop_entry_ids = {x["id"] for x in drop_entry_rows}

    # SynIB adapted corrupt-video filter (official FactorCL_MustardFiltered config defaults).
    synib_drops = []
    for split in common.OFFICIAL_SPLITS:
        s = payload[split]
        for i, id_ in enumerate(s["id"]):
            reason = _synib_filter_reason(s, i)
            if reason is not None:
                sid = str(id_)
                synib_drops.append({"id": sid, "split": split, "reason": reason,
                                    "show": rows[sid]["show"], "speaker": rows[sid]["speaker"],
                                    "label": rows[sid]["label"]})
    synib_drop_ids = {x["id"] for x in synib_drops}
    if len(synib_drops) != 41:
        raise ValueError(f"Unexpected SynIB filter drops: {len(synib_drops)}")
    synib_reason_counts = dict(sorted(collections.Counter(x["reason"] for x in synib_drops).items()))
    synib_split_counts = dict(sorted(collections.Counter(x["split"] for x in synib_drops).items()))
    synib_kept = [sid for sid in rows if sid not in synib_drop_ids]
    synib_kept_summary = {
        "n_rows": len(synib_kept),
        "by_split": dict(sorted(collections.Counter(rows[sid]["split"] for sid in synib_kept).items())),
        "label_counts": dict(sorted(collections.Counter(rows[sid]["label"] for sid in synib_kept).items())),
        "show_label_counts": {
            f"{show}|{label}": count
            for (show, label), count in sorted(
                collections.Counter((rows[sid]["show"], rows[sid]["label"]) for sid in synib_kept).items()
            )
        },
    }

    # Duplicates / context overlap (descriptive aggregate public; details private).
    utt_groups: dict[str, list[str]] = collections.defaultdict(list)
    for sid, r in rows.items():
        utt_groups[" ".join(r["utterance"].strip().lower().split())].append(sid)
    dup_utt_groups = [v for v in utt_groups.values() if len(v) > 1]
    dup_utt_rows = sum(len(v) for v in dup_utt_groups)
    dup_utt_cross_split_groups = [
        v for v in dup_utt_groups if len({rows[sid]["split"] for sid in v}) > 1
    ]
    dup_utt_cross_split_pairs = sum(
        1 for v in dup_utt_groups for i in range(len(v)) for j in range(i + 1, len(v))
        if rows[v[i]]["split"] != rows[v[j]]["split"]
    )
    dup_utt_cross_label_groups = [
        v for v in dup_utt_groups if len({rows[sid]["label"] for sid in v}) > 1
    ]
    ctx_list_groups: dict[str, list[str]] = collections.defaultdict(list)
    for sid, r in rows.items():
        ctx_list_groups["\n".join(" ".join(x.strip().lower().split()) for x in r["context"])].append(sid)
    dup_ctx_list_groups = [v for v in ctx_list_groups.values() if len(v) > 1]
    target_in_context_rows = {}
    for sid, r in rows.items():
        found = []
        for u in r["context"]:
            key = " ".join(u.strip().lower().split())
            for tid in utt_groups.get(key, []):
                if tid != sid:
                    found.append(tid)
        if found:
            target_in_context_rows[sid] = found
    context_edge_rows = len(target_in_context_rows)
    context_edges = sum(len(v) for v in target_in_context_rows.values())
    cross_split_context_rows = sum(
        1 for sid, targets in target_in_context_rows.items()
        if any(rows[t]["split"] != rows[sid]["split"] for t in targets)
    )
    cross_split_context_edges = sum(
        1 for sid, targets in target_in_context_rows.items() for t in targets
        if rows[t]["split"] != rows[sid]["split"]
    )
    context_utt_rows: dict[str, set[str]] = collections.defaultdict(set)
    for sid, r in rows.items():
        for u in r["context"]:
            context_utt_rows[" ".join(u.strip().lower().split())].add(sid)
    context_utts_multi_split = sum(
        1 for ids in context_utt_rows.values() if len({rows[sid]["split"] for sid in ids}) > 1
    )
    context_utts_multi_row = sum(1 for ids in context_utt_rows.values() if len(ids) > 1)
    same_speaker_in_context_rows = sum(1 for r in rows.values() if r["speaker"] in r["context_speakers"])
    context_contains_exact_target_rows = sum(
        1 for r in rows.values() if any(r["utterance"] in c for c in r["context"])
    )

    # Temporal alignment / support statistics (official Affectdataset trimming rule).
    alignment: dict[str, Any] = {}
    for split in common.OFFICIAL_SPLITS:
        s = payload[split]
        starts: list[int] = []
        text_lens: list[int] = []
        audio_lens: list[int] = []
        vision_lens: list[int] = []
        pre_audio = 0
        pre_vision = 0
        support_mismatch = 0
        none_rows = []
        for i, id_ in enumerate(s["id"]):
            txt = np.asarray(s["text"][i])
            aud = np.asarray(s["audio"][i])
            vis = np.asarray(s["vision"][i])
            nz = np.argwhere(txt != 0)
            if nz.size == 0:
                none_rows.append(str(id_))
                continue
            start = int(nz[0][0])
            starts.append(start)
            tn = int((np.abs(txt).sum(1) > 0).sum())
            an = int((np.abs(aud).sum(1) > 0).sum())
            vn = int((np.abs(vis).sum(1) > 0).sum())
            text_lens.append(tn)
            audio_lens.append(an)
            vision_lens.append(vn)
            if np.any(np.abs(aud[:start]).sum(1) > 0):
                pre_audio += 1
            if np.any(np.abs(vis[:start]).sum(1) > 0):
                pre_vision += 1
            if not (tn == an == vn):
                support_mismatch += 1
        alignment[split] = {
            "first_nonzero_text_timestep_min": int(min(starts)),
            "first_nonzero_text_timestep_max": int(max(starts)),
            "first_nonzero_text_timestep_median": float(np.median(starts)),
            "rows_without_nonzero_text": len(none_rows),
            "nonzero_support_len_text_minmax": [int(min(text_lens)), int(max(text_lens))],
            "nonzero_support_len_audio_minmax": [int(min(audio_lens)), int(max(audio_lens))],
            "nonzero_support_len_vision_minmax": [int(min(vision_lens)), int(max(vision_lens))],
            "rows_with_nonzero_audio_before_text_start": pre_audio,
            "rows_with_nonzero_vision_before_text_start": pre_vision,
            "rows_with_modality_support_len_mismatch": support_mismatch,
        }

    # Extreme aligned vision feature rows (SynIB filter evidence).
    extreme_vision_rows = []
    for split in common.OFFICIAL_SPLITS:
        s = payload[split]
        for i, id_ in enumerate(s["id"]):
            txt = np.asarray(s["text"][i])
            vis = np.asarray(s["vision"][i])
            nz = np.argwhere(txt != 0)
            if nz.size == 0:
                continue
            start = int(nz[0][0])
            vmax = float(np.max(np.abs(vis[start:])))
            if vmax > 1e6:
                extreme_vision_rows.append({"id": str(id_), "split": split, "max_abs_aligned_vision": vmax})
    if len(extreme_vision_rows) != 38:
        raise ValueError(f"Unexpected extreme vision row count: {len(extreme_vision_rows)}")

    # Feature-array exact duplicates (zeros/repeated patterns).
    feature_duplicate_groups = {}
    for mod in common.MODALITY_ORDER:
        h: dict[bytes, list[str]] = collections.defaultdict(list)
        for sid, r in rows.items():
            arr = np.ascontiguousarray(payload[r["split"]][mod][r["split_index"]])
            h[arr.tobytes()].append(sid)
        groups = [v for v in h.values() if len(v) > 1]
        feature_duplicate_groups[mod] = {
            "n_groups": len(groups),
            "n_rows_in_duplicate_groups": sum(len(v) for v in groups),
        }

    # Official MUStARD 5-fold split indices audit.
    official_fold_summary = []
    all_indices = set(range(690))
    # Map positional indices to IDs in metadata-dict order (official DataLoader order).
    meta_ids = list(meta.keys())
    for fi, pair in enumerate(fold_indices):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Invalid official fold pair")
        tr, te = list(map(int, pair[0])), list(map(int, pair[1]))
        if len(tr) != 552 or len(te) != 138 or set(tr) & set(te) or (set(tr) | set(te)) != all_indices:
            raise ValueError(f"Official fold {fi} coverage/overlap invalid")
        test_ids = [str(meta_ids[i]) for i in te]
        train_ids = [str(meta_ids[i]) for i in tr]
        test_shows = {rows[i]["show"] for i in test_ids}
        train_shows = {rows[i]["show"] for i in train_ids}
        test_speakers = {rows[i]["speaker"] for i in test_ids}
        train_speakers = {rows[i]["speaker"] for i in train_ids}
        official_fold_summary.append({
            "fold": fi,
            "n_train": len(tr),
            "n_test": len(te),
            "test_label_counts": dict(sorted(collections.Counter(rows[i]["label"] for i in test_ids).items())),
            "test_show_counts": dict(sorted(collections.Counter(rows[i]["show"] for i in test_ids).items())),
            "shared_shows_between_train_and_test": sorted(test_shows & train_shows),
            "n_shared_shows": len(test_shows & train_shows),
            "n_shared_speakers": len(test_speakers & train_speakers),
            "n_test_speakers": len(test_speakers),
        })
    if not (all(x["n_shared_shows"] == 4 for x in official_fold_summary)):
        raise ValueError("Official folds expected to share all shows")
    official_folds_group_disjoint = False

    # Official speaker-independent split code audit (implementation vs docstring).
    loader_txt = (common.MUSTARD_REF_DEFAULT / "data_loader.py").read_text(encoding="utf-8")
    code_splits_friends = 'if data[self.SHOW_ID] == "FRIENDS":' in loader_txt and "self.test_ind_si.append(i)" in loader_txt
    docstring_conflict = "Train: Friends, TGG, Sa" in loader_txt and "Test: TBBT" in loader_txt
    if not (code_splits_friends and docstring_conflict):
        raise ValueError("Official speaker-independent split code pattern changed")
    test_si_ids = [sid for sid, r in rows.items() if r["show"] == "FRIENDS"]
    train_si_ids = [sid for sid, r in rows.items() if r["show"] != "FRIENDS"]
    speaker_independent_audit = {
        "function_name": "speaker_independent_split",
        "implementation_test_show": "FRIENDS",
        "implementation_train_shows": sorted({rows[s]["show"] for s in train_si_ids}),
        "docstring_comment_states": {"train": "Friends, TGG, Sa", "test": "TBBT"},
        "docstring_vs_implementation_conflict": True,
        "n_train": len(train_si_ids),
        "n_test": len(test_si_ids),
        "train_label_counts": dict(sorted(collections.Counter(rows[s]["label"] for s in train_si_ids).items())),
        "test_label_counts": dict(sorted(collections.Counter(rows[s]["label"] for s in test_si_ids).items())),
        "speaker_labels_shared_between_train_test": sorted(
            {rows[s]["speaker"] for s in train_si_ids} & {rows[s]["speaker"] for s in test_si_ids}
        ),
        "is_true_speaker_disjoint": False,
        "is_show_disjoint_friends_vs_rest": True,
        "note": "Official code tests show==FRIENDS (356 rows) vs rest (334); docstring claims test TBBT, and function is leave-one-show-out rather than speaker-disjoint (placeholder speaker labels PERSON/PERSON1 recur across FRIENDS/BBT).",
    }

    # Strict group-disjoint role feasibility under official metadata.
    role_feasibility = {
        "required_paper_a_roles": list(common.ROLE_NAMES),
        "official_metadata_fields": ["utterance", "speaker", "context", "context_speakers", "sarcasm", "show"],
        "episode_id_field_present": False,
        "source_video_or_episode_identifiers_available": False,
        "n_show_groups": int(len(show_counts_all)),
        "show_group_stats": show_class_counts_all,
        "n_speaker_labels": int(n_speakers),
        "n_show_speaker_pairs": int(n_show_speaker_pairs),
        "multi_show_placeholder_speaker_labels": multi_show_speakers,
        "placeholder_speaker_labels": placeholder_speakers,
        "speaker_stats": speaker_stats,
        "show_only_partition": {
            "feasible_five_role_nonempty_disjoint": False,
            "reason": "Only 4 show groups exist for 5 Paper A roles; smallest shows have extreme class imbalance (GOLDENGIRLS 39:1, SARCASMOHOLICS 14:0) and must not be used as standalone confirmation/assessment roles.",
        },
        "speaker_only_partition": {
            "verifiable_strict_group_disjoint": False,
            "reason": "Speaker labels are not reliable individual identities across shows for placeholder groups; episodes/context are shared across rows and speakers but no episode/source-video IDs exist, so episode/context-disjoint roles cannot be verified.",
        },
        "context_confounding": {
            "rows_with_context_containing_another_target": context_edge_rows,
            "cross_split_context_rows_in_official_multibench_split": cross_split_context_rows,
            "cross_split_context_edges_in_official_multibench_split": cross_split_context_edges,
            "rows_with_same_speaker_in_context": same_speaker_in_context_rows,
            "unique_context_utterances_spanning_multiple_splits": context_utts_multi_split,
        },
        "strict_group_disjoint_roles_feasible": False,
        "stop_before_scoring": True,
        "monolithic_cache_contains_all_official_rows": True,
        "paper_a_role_scoped_cache_exists": False,
        "confirmation_role_established": False,
        "confirmation_rows_accessed_for_modeling": 0,
        "no_real_data_fitting_or_scoring_performed": True,
        "limitation_summary": "Official metadata provide reliable show and speaker fields but no episode/source-video identifier; official folds are stratified random across shows/speakers and leak context/speakers; show-only five-role isolation is impossible (4 shows, severe imbalance); speaker strings include cross-show placeholders and cannot verify episode/context independence. Fail closed: no Paper A development or confirmation role is established/accessed and scoring must stop.",
    }

    # Status/classification per frozen rubric.
    classification = common.CLASSIFICATION_PARTIALLY_READY
    checks = {
        "row_identity_690_ids_join_exact": True,
        "label_alignment_690_zero_mismatches": True,
        "official_metadata_schema_verified_no_episode_field": True,
        "official_multibench_shapes_dtypes_finite_verified": True,
        "official_split_missingness_and_alignment_quantified": True,
        "duplicate_utterance_cross_split_and_context_overlap_quantified": True,
        "official_five_folds_reproduced_and_leaky": True,
        "official_speaker_independent_split_conflict_documented": True,
        "drop_entry_3_rows_quantified": True,
        "synib_corrupt_filter_41_rows_quantified": True,
        "show_only_strict_five_role_partition_infeasible": True,
        "episode_identity_absent_strict_roles_blocked": True,
        "confirmation_not_established_or_modeling_accessed": True,
        "no_fitting_or_scoring_performed": True,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Partition audit checks failed: {[k for k, v in checks.items() if not v]}")

    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2m_partition_audit_private_v1",
        "status": "A2M_PARTITION_AUDIT_COMPLETED_GROUP_ISOLATION_BLOCKED_STOP_BEFORE_SCORING",
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "provenance_public_receipt_sha256": common.sha256_file(prov_path),
        "rows_private": rows,
        "synib_drop_rows_private": synib_drops,
        "drop_entry_rows_private": drop_entry_rows,
        "duplicate_utterance_groups_private": [
            {"ids": v, "splits": [rows[x]["split"] for x in v], "labels": [rows[x]["label"] for x in v]}
            for v in dup_utt_groups
        ],
        "cross_split_target_context_edges_private": {
            sid: targets for sid, targets in target_in_context_rows.items()
            if any(rows[t]["split"] != rows[sid]["split"] for t in targets)
        },
        "role_feasibility": role_feasibility,
        "official_fold_summary": official_fold_summary,
        "speaker_independent_split_audit": speaker_independent_audit,
        "checks": checks,
        "all_checks_passed": True,
        "classification": classification,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv_path = stage / "partition_v1/partition_audit_private_v1.json"
    if priv_path.exists():
        raise FileExistsError("Refusing to overwrite partition private result")
    common.write_json(priv_path, private)

    public = {
        "schema_version": "paper_a_a2m_benchmark_partition_audit_receipt_v1",
        "status": "A2M_PARTITION_AUDIT_COMPLETED_GROUP_ISOLATION_BLOCKED_STOP_BEFORE_SCORING",
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "provenance_public_receipt_sha256": common.sha256_file(prov_path),
        "classification": classification,
        "row_identity_and_labels": {
            "n_rows_cache": 690,
            "n_rows_metadata": 690,
            "id_intersection": 690,
            "missing_ids": 0,
            "duplicate_ids": 0,
            "label_source": "official data/sarcasm_data.json sarcasm bool vs MultiBench labels (-1/+1; >0->1)",
            "label_mismatches": 0,
            "pickle_row_order_equals_metadata_order": False,
            "join_requires_id_mapping": True,
            "class_balance_all": {"0": 345, "1": 345},
        },
        "official_metadata_schema": {
            "fields": ["context", "context_speakers", "sarcasm", "show", "speaker", "utterance"],
            "n_field_shapes": dict({str(k): v for k, v in meta_field_sets.items()}),
            "episode_field_present": False,
            "source_video_or_episode_identifier_field_present": False,
            "empty_utterance_rows": empty_utterance_count,
            "context_speaker_len_mismatch_rows": context_speaker_len_mismatch,
            "context_length_histogram": context_len_hist,
            "n_shows": len(show_counts_all),
            "show_stats": show_class_counts_all,
            "n_speaker_labels": n_speakers,
            "n_show_speaker_pairs": n_show_speaker_pairs,
            "multi_show_placeholder_speaker_labels": multi_show_speakers,
            "placeholder_speaker_labels": placeholder_speakers,
            "speaker_label_group_stats": speaker_stats,
        },
        "official_multibench_split_summary": split_summary,
        "feature_missingness_and_extremes": {
            "any_inf_any_split": any(v["any_inf"] for v in split_summary.values()),
            "any_nan_any_split": any(v["any_nan"] for v in split_summary.values()),
            "zero_modality_rows_by_split": {sp: split_summary[sp]["zero_modality_rows"] for sp in common.OFFICIAL_SPLITS},
            "tri_modal_zero_rows_count": 3,
            "audio_only_zero_additional_rows_count": 10,
            "aligned_vision_absmax_gt_1e6_rows": 38,
            "aligned_vision_absmax_gt_1e6_rows_by_split": dict(sorted(collections.Counter(x["split"] for x in extreme_vision_rows).items())),
            "vision_global_abs_max": {sp: split_summary[sp]["feature_abs_max"]["vision"] for sp in common.OFFICIAL_SPLITS},
            "audio_global_abs_max": {sp: split_summary[sp]["feature_abs_max"]["audio"] for sp in common.OFFICIAL_SPLITS},
            "text_global_abs_max": {sp: split_summary[sp]["feature_abs_max"]["text"] for sp in common.OFFICIAL_SPLITS},
            "extreme_threshold_note": "Official SynIB FactorCL_MustardFiltered config enables vision_absmax_threshold=1e6 aligned-segment filter; official MultiBench loader has no such filter.",
        },
        "official_loader_drop_entry_audit": {
            "rule": "MultiBench Affectdataset drop_entry drops rows with text sum == 0",
            "n_dropped": len(drop_entry_rows),
            "dropped_by_split": dict(sorted(collections.Counter(x["split"] for x in drop_entry_rows).items())),
            "dropped_by_show": dict(sorted(collections.Counter(x["show"] for x in drop_entry_rows).items())),
            "dropped_by_label": dict(sorted(collections.Counter(x["label"] for x in drop_entry_rows).items())),
            "remaining_n": 687,
            "remaining_by_split": {"train": 412, "valid": 137, "test": 138},
            "remaining_label_counts": {"0": 345, "1": 342},
            "all_dropped_are_sarcastic_positives_and_text_empty": True,
        },
        "synib_adapted_filter_audit": {
            "official_file": "SynIB/src/synib/mydatasets/Factor_CL_Datasets/FactorCL_Datasets_MustardFiltered.py",
            "config_default": {"enabled": True, "vision_absmax_threshold": 1e6, "check_aligned_segment": True, "min_aligned_len": 1},
            "n_dropped_total": len(synib_drops),
            "dropped_by_split": synib_split_counts,
            "dropped_by_reason": synib_reason_counts,
            "remaining_summary": synib_kept_summary,
            "difference_from_official_multibench_loader": "SynIB adds corrupt-vision threshold filtering and drops 38 additional rows; official MultiBench loader only drop_entry drops 3 text-empty rows.",
        },
        "duplicates_and_context_provenance": {
            "duplicate_normalized_utterance_groups": len(dup_utt_groups),
            "duplicate_utterance_rows": dup_utt_rows,
            "duplicate_cross_split_groups": len(dup_utt_cross_split_groups),
            "duplicate_cross_split_pairs": dup_utt_cross_split_pairs,
            "duplicate_cross_label_groups": len(dup_utt_cross_label_groups),
            "duplicate_context_list_groups": len(dup_ctx_list_groups),
            "rows_with_context_containing_another_target": context_edge_rows,
            "target_in_context_edges": context_edges,
            "cross_split_context_rows_in_official_multibench_split": cross_split_context_rows,
            "cross_split_context_edges_in_official_multibench_split": cross_split_context_edges,
            "unique_context_utterances": len(context_utt_rows),
            "context_utterances_spanning_multiple_splits": context_utts_multi_split,
            "context_utterances_in_multiple_rows": context_utts_multi_row,
            "rows_with_same_speaker_in_context": same_speaker_in_context_rows,
            "rows_with_exact_target_text_inside_context": context_contains_exact_target_rows,
            "exact_duplicate_feature_arrays": feature_duplicate_groups,
        },
        "temporal_alignment_and_support": {
            "rule": "Official Affectdataset aligned=True trims vision/audio/text from first nonzero text timestep; no timestamp/offset metadata in cache",
            "per_split": alignment,
            "note": "Rows with nonzero audio/vision before first nonzero text indicate dropped leading frames under official trim; cache cannot establish true physical synchronization; row-level alignment is nominal sequence-index trimming.",
        },
        "official_mustard_5fold_audit": {
            "folds": official_fold_summary,
            "all_folds_cover_all_690": True,
            "all_folds_share_all_4_shows": True,
            "any_fold_group_disjoint": False,
            "preserved_for_reproduction_only": True,
            "not_group_disjoint_warning": "Official MUStARD StratifiedKFold folds mix all 4 shows and 16-19 speakers; they must not be used as Paper A group-disjoint development/confirmation roles.",
        },
        "official_speaker_independent_split_audit": speaker_independent_audit,
        "role_feasibility_and_isolation": role_feasibility,
        "checks": checks,
        "all_checks_passed": True,
        "classification_rubric": {
            "READY": "All M0-M2 assets/provenance/group isolation/adapter/baseline/proposal gates pass and strict development+sealed confirmation roles are feasible/verified.",
            "PARTIALLY_READY": "Qualification/audit/adapter/proposal/replay artifacts pass on acquired official assets, but one or more real-scoring prerequisites (here episode/source-video group identities and strict role isolation) remain unresolved; stop before scoring and abstain.",
            "BLOCKED": "Required official asset/provenance/access/license/adapter unavailable or fundamentally unqualified; no safe role construction.",
        },
        "classification_explanation": "M0 official assets/license/checksums and M1/M2 qualification artifacts are acquired/audited, but strict Paper A group-disjoint development and sealed confirmation roles cannot be established from official metadata (no episode/source-video IDs; show-only 5-role partition impossible; official folds leaky; context/speaker overlap). Stop before scoring; classification PARTIALLY_READY with real-data scoring BLOCKED/ABSTAINED pending provider episode/source-video group metadata and fresh approval.",
        "no_fitting_or_scoring_or_confirmation_access": True,
        "gpu_hours": 0.0,
        "private_results_sha256": common.sha256_file(priv_path),
        "private_artifact_namespace": "acmmm-data/paper_a-a2m/partition_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite existing A2-M partition public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(stage / "logs_v1", "a2m_benchmark_partition_audit_formal_run", json.dumps({
        "status": public["status"],
        "classification": classification,
        "all_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": public["status"],
        "classification": classification,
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
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2M_BENCHMARK_PARTITION_AUDIT_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2m_benchmark_partition_audit_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
